"""검증 이미지 실패의 진단, 거절 분류, 재제출 차단을 원인별로 확인한다. 네트워크는 쓰지 않는다."""

import asyncio
import json
import socket
import traceback
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch
from urllib.parse import parse_qs, urlparse

from curl_cffi import CurlInfo
from curl_cffi.requests.exceptions import RequestException

from src.api import routes
from src.services import flow_errors, generation_handler
from src.services.file_cache import ImageCacheError
from src.services.flow_client import FlowClient
from src.services.flow_errors import (
    DAILY_QUOTA_CODE,
    POLICY_CODES,
    UNUSUAL_ACTIVITY_CODE,
    USER_QUOTA_CODE,
    explicit_image_refusal,
    image_diagnostic,
)
from src.services.flow_frontend import FlowFrontendMixin
from src.services.generation_handler import GenerationHandler
from src.services.load_balancer import LoadBalancer
from tests import test_lyra_image_delivery as lyra

CANARY = "canary7f3a"
SAFETY = "PUBLIC_ERROR_UNSAFE_GENERATION"
FIELDS = {"stage", "httpStatus", "curlCode", "rpcCode", "elapsedMs"}
ENVELOPE = [["di", 84], ["af.httprm", 83, CANARY, 1], ["e", 4, None, None, 200]]


def refusal(code=SAFETY, *extra, payload=None):
    detail = [8, None, [["type.googleapis.com/google.rpc.ErrorInfo", [code, *extra]]]]
    return ["wrb.fr", "ogiZ0b", payload, None, None, detail, "generic"]


def reply(*rows, envelope=True):
    return json.dumps([*rows, *(ENVELOPE if envelope else [])])


def curl_error(code):
    return RequestException(f"curl: ({code}) https://flow.google.com/?k={CANARY}", code)


GENERATED = lyra.frame("ogiZ0b", lyra.generation())
COOKIES = ["\t".join(("flow.google.com", "FALSE", "/", "TRUE", "0", "OSID", CANARY)).encode()]


class FakeFlow:
    """실제 전송 함수 아래의 AsyncSession만 대신한다. 값이 예외면 던지고, 정수면 그 HTTP 상태로 답한다."""

    def __init__(self, generate, lookup=None, *, boot=lyra.BOOT, lookup_boot=lyra.BOOT):
        self.replies = {
            "generate": generate, "lookup": lookup, "boot": boot, "lookup_boot": lookup_boot,
        }
        self.sent = []

    def __call__(self, **kwargs):
        return self

    curl_options = property(lambda self: {})

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    def answer(self, name, url):
        self.sent.append(name)
        value = self.replies[name]
        if isinstance(value, Exception):
            raise value
        status, text = (value, CANARY) if isinstance(value, int) else (200, value)
        return SimpleNamespace(
            status_code=status, text=text, url=url, infos={CurlInfo.COOKIELIST: COOKIES},
            headers={"location": f"https://accounts.google.com/{CANARY}", "x-debug": CANARY},
        )

    async def get(self, url, **kwargs):
        return self.answer("lookup_boot" if "/edit/" in url else "boot", url)

    async def post(self, url, **kwargs):
        rpc = parse_qs(urlparse(url).query)["rpcids"][0]
        return self.answer({"ogiZ0b": "generate", "as29s": "lookup"}[rpc], url)


def make_token(token_id):
    return SimpleNamespace(
        id=token_id, at=CANARY, email="fixture@example.invalid",
        google_cookies=json.dumps([{
            "name": "OSID", "value": CANARY, "domain": "flow.google.com", "path": "/", "secure": True,
        }]),
        user_paygate_tier="PAYGATE_TIER_TWO", image_concurrency=-1, credits=5,
    )


class Run:
    """실제 핸들러, 스트림 경로, 전송 함수를 한 번 실행하고 관찰 결과를 모은다."""

    def __init__(self, flow, *, model="gemini-nano-banana-3-landscape", balancer=None, cached=0):
        self.flow = flow
        self.model = model
        self.logged = []
        client = self.client = FlowClient(None)
        client._get_recaptcha_token = AsyncMock(return_value=(CANARY, "browser-1"))
        client._notify_browser_captcha_request_finished = AsyncMock()
        client._notify_browser_captcha_error = AsyncMock()
        client.prefill_remote_browser_pool = AsyncMock()
        client.record_media_origin = AsyncMock()
        client._get_runtime_config = MagicMock(return_value=SimpleNamespace(
            flow_max_retries=3, flow_image_request_timeout=10,
        ))
        handler = self.handler = GenerationHandler.__new__(GenerationHandler)
        handler.flow_client = client
        handler._upload_images_parallel = AsyncMock(return_value=([lyra.INPUT], cached, 1 - cached))
        handler._invalidate_uploaded_images = AsyncMock()
        handler._update_request_log_progress = AsyncMock()
        handler._get_base_url = MagicMock(return_value="http://127.0.0.1")
        handler._log_request = AsyncMock(return_value=1)
        handler.file_cache = MagicMock()
        handler.file_cache.cache_signed_image = AsyncMock(return_value="data:image/png;base64,iVBOR")
        manager = self.manager = handler.token_manager = MagicMock()
        manager.ensure_valid_token = AsyncMock(side_effect=lambda token: token)
        manager.ensure_project_exists = AsyncMock(return_value=lyra.PROJECT)
        manager.needs_at_refresh.return_value = False
        for name in ("record_error", "record_usage", "record_success", "persist_rotated_cookies"):
            setattr(manager, name, AsyncMock())
        manager.refresh_credits = AsyncMock(return_value=0)
        pool = self.pool = balancer or MagicMock()
        if balancer is None:
            pool.get_token_quota_exhausted_keys.return_value = set()
            pool.release_pending = AsyncMock()
        pool.select_token = AsyncMock(side_effect=[make_token(7), make_token(8), make_token(9)])
        handler.load_balancer = pool

    def patches(self):
        stack = ExitStack()
        for module in ("flow_client", "flow_frontend"):
            stack.enter_context(patch(f"src.services.{module}.AsyncSession", self.flow))
        self.loggers = [
            stack.enter_context(patch(f"src.services.{module}.debug_logger"))
            for module in ("flow_client", "flow_frontend", "flow_current", "generation_handler", "file_cache")
        ]
        stack.enter_context(patch.object(
            type(generation_handler.config), "debug_enabled", new_callable=PropertyMock, return_value=True
        ))
        blocked = AssertionError("network")
        stack.enter_context(patch.object(socket.socket, "connect", side_effect=blocked))
        stack.enter_context(patch.object(socket, "getaddrinfo", side_effect=blocked))
        stack.enter_context(patch.object(routes, "generation_handler", self.handler))
        classify = self.handler._classify_image_failure

        def spy(error, verified, **kwargs):
            self.error = error
            return classify(error, verified, **kwargs)

        self.handler._classify_image_failure = spy
        return stack

    def stream(self):
        return routes._iterate_openai_stream(routes.NormalizedGenerationRequest(
            model=self.model, prompt="sample", images=[b"sample"],
        ))

    async def go(self):
        with self.patches():
            self.chunks = [chunk async for chunk in self.stream()]
        return self.finish()

    def finish(self):
        args, kwargs = self.handler._log_request.await_args
        self.row, self.row_status, self.row_text = args[3], args[4], kwargs["status_text"]
        errors = [
            json.loads(chunk[6:])["error"] for chunk in self.chunks
            if chunk.startswith("data: {") and "error" in json.loads(chunk[6:])
        ]
        self.reply = errors[0] if errors else None
        return self

    def visible_text(self):
        chain, error = [], getattr(self, "error", None)
        while error is not None:
            chain += [repr(error), str(vars(error)), *traceback.format_exception(error, chain=False)]
            error = error.__cause__ or error.__context__
        logs = [str(call) for logger in self.loggers for call in logger.mock_calls]
        return "\n".join([*self.chunks, json.dumps(self.row, default=str), *logs, *chain])


UNKNOWN = (409, "outcome_unknown")
UNSENT = (503, "submission_not_sent")
BLOCKED = (400, "content_policy_violation")

# 이름: (응답, 단계, httpStatus, curlCode, rpcCode, 결과)
CASES = {
    **{f"http {s}": (FakeFlow(s), "generate_http", s, None, None, UNKNOWN) for s in (302, 400, 401, 403, 429, 500)},
    **{f"curl {c}": (FakeFlow(curl_error(c)), "generate_transport", None, c, None, UNSENT) for c in (6, 7, 35)},
    **{f"curl {c}": (FakeFlow(curl_error(c)), "generate_transport", None, c, None, UNKNOWN) for c in (28, 56, 97)},
    "timeout": (FakeFlow(TimeoutError(CANARY)), "generate_transport", None, None, None, UNKNOWN),
    "er row": (FakeFlow(reply(["er", None, None, None, None, 8, CANARY])),
               "generate_rejected", None, None, 8, UNKNOWN),
    "er 401": (FakeFlow(reply(["er", None, None, None, None, 401])), "generate_rejected", None, None, 401, UNKNOWN),
    "er beside refusal": (FakeFlow(reply(["er", None, None, None, None, 500], refusal())),
                          "generate_rejected", None, None, 500, UNKNOWN),
    "unlisted code": (FakeFlow(reply(refusal("PUBLIC_ERROR_" + CANARY))),
                      "generate_rejected", None, None, "unlisted", UNKNOWN),
    "suffixed code": (FakeFlow(reply(refusal(SAFETY + "_" + CANARY))),
                      "generate_rejected", None, None, "unlisted", UNKNOWN),
    "status without code": (FakeFlow(reply(["wrb.fr", "ogiZ0b", None, None, None, [13, CANARY]])),
                            "generate_rejected", None, None, 13, UNKNOWN),
    "two codes": (FakeFlow(reply(refusal(SAFETY, USER_QUOTA_CODE))),
                  "generate_rejected", None, None, SAFETY, UNKNOWN),
    "refusal beside payload": (FakeFlow(reply(refusal(payload=json.dumps(lyra.generation())))),
                               "generate_rejected", None, None, SAFETY, UNKNOWN),
    "refusal beside row": (FakeFlow(reply(refusal(), json.loads(GENERATED)[0])),
                           "generate_rejected", None, None, SAFETY, UNKNOWN),
    "two rows": (FakeFlow(reply(*json.loads(GENERATED) * 2)), "generate_response", None, None, None, UNKNOWN),
    "no payload": (FakeFlow(reply(["wrb.fr", "ogiZ0b", None])), "generate_response", None, None, None, UNKNOWN),
    "empty body": (FakeFlow(CANARY), "generate_response", None, None, None, UNKNOWN),
    "xsrf": (FakeFlow(f'["xsrf","{CANARY}"]'), "generate_challenge", None, None, None, UNKNOWN),
    "bad layout": (FakeFlow(lyra.frame("ogiZ0b", [[[lyra.OUTPUT]]])), "generate_layout", None, None, None, UNKNOWN),
    "bootstrap http 302": (FakeFlow(None, boot=302), "generate_bootstrap", 302, None, None, UNSENT),
    "bootstrap http 502": (FakeFlow(None, boot=502), "generate_bootstrap", 502, None, None, UNSENT),
    "bootstrap curl 28": (FakeFlow(None, boot=curl_error(28)), "generate_bootstrap", None, 28, None, UNSENT),
    "bootstrap metadata": (FakeFlow(None, boot=CANARY), "generate_bootstrap", None, None, None, UNSENT),
    "lookup bootstrap http": (FakeFlow(GENERATED, lookup_boot=403), "lookup_bootstrap", 403, None, None, UNKNOWN),
    "lookup bootstrap curl 6": (FakeFlow(GENERATED, lookup_boot=curl_error(6)),
                                "lookup_bootstrap", None, 6, None, UNKNOWN),
    "lookup http": (FakeFlow(GENERATED, 429), "lookup_http", 429, None, None, UNKNOWN),
    "lookup curl 7": (FakeFlow(GENERATED, curl_error(7)), "lookup_transport", None, 7, None, UNKNOWN),
    "lookup refusal text": (
        FakeFlow(GENERATED, reply(["wrb.fr", "as29s", None, None, None, [3, [SAFETY]]])),
        "lookup_rejected", None, None, SAFETY, UNKNOWN,
    ),
    "lookup quota text": (
        FakeFlow(GENERATED, reply(["wrb.fr", "as29s", None, None, None, [8, [USER_QUOTA_CODE]]])),
        "lookup_rejected", None, None, USER_QUOTA_CODE, UNKNOWN,
    ),
    "lookup record": (FakeFlow(GENERATED, lyra.frame("as29s", [CANARY])), "lookup_record", None, None, None, UNKNOWN),
    **{f"policy {code}": (FakeFlow(reply(refusal(code))), "generate_rejected", None, None, code, BLOCKED)
       for code in sorted(POLICY_CODES)},
    "policy, bare frame": (FakeFlow(reply(refusal(), envelope=False)),
                           "generate_rejected", None, None, SAFETY, BLOCKED),
    "user quota": (FakeFlow(reply(refusal(USER_QUOTA_CODE))),
                   "generate_rejected", None, None, USER_QUOTA_CODE, (403, "quota_exhausted")),
    "daily quota": (FakeFlow(reply(refusal(DAILY_QUOTA_CODE))),
                    "generate_rejected", None, None, DAILY_QUOTA_CODE, (403, "quota_exhausted")),
    "unusual activity": (FakeFlow(reply(refusal(UNUSUAL_ACTIVITY_CODE))),
                         "generate_rejected", None, None, UNUSUAL_ACTIVITY_CODE, (403, "unusual_activity")),
}
TOKEN_FAULTS = {"bootstrap http 302", "bootstrap http 502", "bootstrap metadata"}


class FailureTableTests(unittest.IsolatedAsyncioTestCase):
    async def check(self, name, model, cached):
        flow, stage, http, curl, rpc, (status, code) = CASES[name]
        flow = FakeFlow(
            flow.replies["generate"], flow.replies["lookup"],
            boot=flow.replies["boot"], lookup_boot=flow.replies["lookup_boot"],
        )
        run = await Run(flow, model=model, cached=cached).go()
        diagnostic = run.reply["diagnostic"]
        self.assertEqual(set(diagnostic), FIELDS)
        self.assertEqual(
            (diagnostic["stage"], diagnostic["httpStatus"], diagnostic["curlCode"], diagnostic["rpcCode"]),
            (stage, http, curl, rpc),
        )
        self.assertIs(type(diagnostic["elapsedMs"]), int)
        self.assertEqual((run.reply["status_code"], run.reply["code"]), (status, code))
        self.assertEqual(run.reply.get("outcome_unknown", False), status == 409)

        # 로그에는 응답과 같은 진단, 상태, 생성 소요 시간이 남는다.
        performance = run.row["performance"]
        self.assertEqual(performance["diagnostic"], diagnostic)
        self.assertEqual(run.row["error"], run.reply["message"])
        text = "outcome_unknown" if status == 409 else "failed"
        self.assertEqual((run.row_status, run.row_text, performance["status"]), (status, text, text))
        self.assertIs(type(performance["image_generation"]["generate_api_ms"]), int)

        # 계정 선택과 생성 POST는 한 번을 넘지 않는다.
        self.assertEqual(flow.sent.count("generate"), 0 if stage == "generate_bootstrap" else 1)
        self.assertLessEqual(flow.sent.count("lookup"), 1)
        run.pool.select_token.assert_awaited_once()
        run.handler._invalidate_uploaded_images.assert_not_awaited()
        self.assertEqual(run.manager.record_error.await_count, int(name in TOKEN_FAULTS))

        self.assertEqual(run.pool.mark_quota_cooldown.call_count, int(name == "user quota"))
        self.assertEqual(run.pool.mark_token_quota_exhausted.call_count, int(name == "daily quota"))
        self.assertEqual(run.pool.mark_risk_cooldown.call_count, int(name == "unusual activity"))
        notices = run.client._notify_browser_captcha_error.await_args_list
        self.assertEqual(
            [call.kwargs["error_message"] for call in notices],
            [UNUSUAL_ACTIVITY_CODE] if name == "unusual activity" else [],
        )
        self.assertNotIn(CANARY, run.visible_text())
        self.assertNotIn(lyra.OUTPUT, "".join(run.chunks) + json.dumps(run.row))

    async def test_every_cause_keeps_its_stage_and_code(self):
        for name in CASES:
            with self.subTest(cause=name):
                await self.check(name, "gemini-nano-banana-3-landscape", 0)

    async def test_native_2k_with_cached_reference_never_sends_twice(self):
        for name in CASES:
            with self.subTest(cause=name):
                await self.check(name, "gemini-nano-banana-3-landscape-2k", 1)

    async def test_canary_check_sees_the_raw_inputs(self):
        # 누출 검사가 빈 문자열만 보고 통과하지 않는지 확인한다.
        run = Run(FakeFlow(500))
        run.chunks, run.row, run.loggers = [CANARY], {}, []
        self.assertIn(CANARY, run.visible_text())


class RefusalLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_disconnect_during_credit_refresh_keeps_the_refusal(self):
        run = Run(FakeFlow(reply(refusal(USER_QUOTA_CODE))))
        entered, release = asyncio.Event(), asyncio.Event()

        async def slow_refresh(*args, **kwargs):
            entered.set()
            await release.wait()
            return 0

        run.manager.refresh_credits = AsyncMock(side_effect=slow_refresh)
        with run.patches():
            async def consume():
                async for _ in run.stream():
                    pass

            task = asyncio.create_task(consume())
            await asyncio.wait_for(entered.wait(), 5)
            task.cancel()
            await asyncio.sleep(0)
            release.set()
            with self.assertRaises(asyncio.CancelledError):
                await task
        run.chunks = []
        run.finish()
        self.assertEqual((run.row_status, run.row_text), (403, "failed"))
        self.assertEqual(run.row["performance"]["diagnostic"]["rpcCode"], USER_QUOTA_CODE)
        run.pool.update_quota_credit_baseline.assert_called_once()
        run.pool.release_pending.assert_awaited()

    async def test_stop_before_upload_is_a_quota_refusal_without_new_cooldown(self):
        flow = FakeFlow(None)
        run = Run(flow)
        run.pool.get_token_quota_exhausted_keys.return_value = {(7, "image")}
        await run.go()
        self.assertEqual((run.reply["status_code"], run.reply["code"]), (403, "quota_exhausted"))
        self.assertEqual(run.reply["diagnostic"]["stage"], "pre_submission")
        self.assertEqual(run.reply["diagnostic"]["rpcCode"], USER_QUOTA_CODE)
        self.assertEqual(flow.sent, [])
        run.pool.select_token.assert_awaited_once()
        run.pool.mark_quota_cooldown.assert_not_called()
        run.manager.record_error.assert_not_awaited()

    async def test_failures_before_submission_hide_upstream_text(self):
        rejected = FlowFrontendMixin._rpc_rejection(f"rejected {CANARY}", 13)
        cases = (
            # 예외, 상태와 코드, httpStatus, curlCode, rpcCode, 계정 오류로 세는지
            (Exception(f"HTTP Error 403: {CANARY}"), UNSENT, 403, None, None, 1),
            (Exception(f"request failed: curl: (28) {CANARY}"), UNSENT, None, 28, None, 0),
            (rejected, UNSENT, None, None, 13, 1),
            (RuntimeError(f"Failed to obtain reCAPTCHA token {CANARY}"), UNSENT, None, None, None, 0),
            (ValueError(CANARY), UNSENT, None, None, None, 1),
            (Exception(f"{SAFETY}: {CANARY}"), BLOCKED, None, None, SAFETY, 0),
            (Exception(f"content_policy_violation {CANARY}"), BLOCKED, None, None, None, 0),
        )
        for error, result, http, curl, rpc, faults in cases:
            for step in ("upload", "project"):
                with self.subTest(error=str(error), step=step):
                    flow = FakeFlow(None)
                    run = Run(flow)
                    if step == "upload":
                        run.handler._upload_images_parallel.side_effect = error
                    else:
                        run.manager.ensure_project_exists.side_effect = error
                    await run.go()
                    self.assertEqual((run.reply["status_code"], run.reply["code"]), result)
                    self.assertEqual(run.reply["diagnostic"], {
                        "stage": "pre_submission", "httpStatus": http, "curlCode": curl,
                        "rpcCode": rpc, "elapsedMs": None,
                    })
                    self.assertEqual(run.row["performance"]["diagnostic"], run.reply["diagnostic"])
                    self.assertEqual((run.row_status, run.row_text), (result[0], "failed"))
                    self.assertEqual("captcha failed" in run.row["error"], "reCAPTCHA" in str(error))
                    self.assertEqual(run.manager.record_error.await_count, faults)
                    run.pool.select_token.assert_awaited_once()
                    self.assertEqual(flow.sent, [])
                    run.error = None
                    self.assertNotIn(CANARY, run.visible_text())

    async def test_untyped_failure_after_acceptance_is_never_reported_as_unsent(self):
        # 문구가 할당량이나 정책 거절처럼 보여도 이미지가 이미 만들어졌을 수 있다.
        for text in (CANARY, USER_QUOTA_CODE, SAFETY):
            with self.subTest(text=text):
                run = Run(FakeFlow(GENERATED, lyra.frame("as29s", lyra.record())))

                async def progress(state, *, status_text, **kwargs):
                    if status_text == "image_generated":
                        raise RuntimeError(text)

                run.handler._update_request_log_progress = progress
                await run.go()
                self.assertEqual((run.reply["status_code"], run.reply["code"]), UNKNOWN)
                self.assertEqual(run.reply["diagnostic"]["stage"], "result_processing")
                self.assertEqual(run.flow.sent.count("generate"), 1)
                run.pool.select_token.assert_awaited_once()
                run.pool.mark_quota_cooldown.assert_not_called()

    async def test_daily_quota_blocks_every_variant_and_releases_the_probe(self):
        balancer = LoadBalancer(MagicMock(), None)
        balancer.release_pending = AsyncMock()
        balancer.release_quota_probe = MagicMock(wraps=balancer.release_quota_probe)
        run = Run(FakeFlow(reply(refusal(DAILY_QUOTA_CODE))), balancer=balancer)
        lease = object()

        async def select(**kwargs):
            kwargs["probe_lease_out"].update(lease_token=lease, qkeys=[(7, "image:nano-banana-3")])
            return make_token(7)

        balancer.select_token = AsyncMock(side_effect=select)
        await run.go()
        self.assertEqual(run.reply["code"], "quota_exhausted")
        for model in ("gemini-nano-banana-3-square", "gemini-nano-banana-3-landscape-2k", "nano-banana-3"):
            self.assertTrue(balancer.is_token_quota_exhausted(7, "image", model=model), model)
        self.assertFalse(balancer.is_token_quota_exhausted(7, "image", model="gemini-3.0-pro-image-landscape"))
        self.assertFalse(balancer.is_token_quota_exhausted(8, "image", model="nano-banana-3"))
        balancer.release_quota_probe.assert_called_once()
        self.assertIs(balancer.release_quota_probe.call_args.kwargs["lease_token"], lease)

    async def test_other_models_keep_account_failover(self):
        flow = FakeFlow(reply(refusal(USER_QUOTA_CODE)))
        run = Run(flow, model="gemini-3.0-pro-image-landscape")
        run.pool.select_token = AsyncMock(side_effect=[make_token(7), make_token(8), None])
        await run.go()
        self.assertEqual(flow.sent.count("generate"), 2)
        self.assertEqual(run.pool.mark_quota_cooldown.call_count, 2)


class DeliveryFailureTests(unittest.IsolatedAsyncioTestCase):
    CACHE = dict(stage="redirect", httpStatus=302, contentTypeClass="image/png", decodedFormat=None,
                 width=None, height=None, redirectClass="other")

    async def test_delivery_failure_is_logged_with_cache_detail(self):
        run = Run(FakeFlow(GENERATED, lyra.frame("as29s", lyra.record())))
        run.handler.file_cache.cache_signed_image.side_effect = ImageCacheError(self.CACHE, 12)
        await run.go()
        self.assertEqual(run.reply["code"], "outcome_unknown")
        self.assertEqual(run.reply["cache"], self.CACHE)
        self.assertEqual(run.reply["diagnostic"], {
            "stage": "image_delivery", "httpStatus": 302, "curlCode": None, "rpcCode": None, "elapsedMs": 12,
        })
        for key in ("diagnostic", "cache"):
            self.assertEqual(run.row["performance"][key], run.reply[key])
        self.assertEqual(run.row_text, "outcome_unknown")

    async def test_unexpected_delivery_error_hides_its_text(self):
        run = Run(FakeFlow(GENERATED, lyra.frame("as29s", lyra.record())))
        run.handler.file_cache.cache_signed_image.side_effect = KeyError(CANARY)
        await run.go()
        self.assertEqual(run.reply["diagnostic"]["stage"], "image_delivery")
        self.assertNotIn(CANARY, run.visible_text())

    async def test_failed_upscale_names_its_stage_and_hides_raw_text(self):
        run = Run(FakeFlow(GENERATED, lyra.frame("as29s", lyra.record())), model="gemini-nano-banana-3-landscape-4k")
        run.client.upsample_image = AsyncMock(side_effect=RuntimeError("upscale " + CANARY))
        run.handler.file_cache.cache_signed_image.side_effect = ImageCacheError(self.CACHE, 3)
        await run.go()
        self.assertEqual(run.reply["diagnostic"]["stage"], "upsample_result")
        self.assertEqual(run.flow.sent.count("generate"), 1)
        self.assertNotIn(CANARY, run.visible_text())

    async def test_failed_upscale_still_delivers_a_verified_original(self):
        run = Run(FakeFlow(GENERATED, lyra.frame("as29s", lyra.record())), model="gemini-nano-banana-3-landscape-4k")
        run.client.upsample_image = AsyncMock(side_effect=RuntimeError("upscale " + CANARY))
        await run.go()
        self.assertIsNone(run.reply)
        self.assertIn("data:image/png;base64,iVBOR", "".join(run.chunks))
        self.assertEqual((run.row_status, run.row_text), (200, "completed"))


class ContractTests(unittest.TestCase):
    def test_builder_keeps_only_enums_and_bounded_integers(self):
        empty = dict(stage="unclassified", httpStatus=None, curlCode=None, rpcCode=None, elapsedMs=None)
        for value in (True, "200", 200.0, -1, 10**12, CANARY, [CANARY], {CANARY: 1}, object()):
            with self.subTest(value=str(value)):
                result = image_diagnostic(value, http_status=value, curl_code=value, elapsed_ms=value)
                self.assertEqual(result, empty)
        for value, expected in (
            (8, 8), ("8", 8), ([8, None], 8), (SAFETY, SAFETY), ([], None), (None, None),
            (True, "unlisted"), (SAFETY + "X", "unlisted"), (SAFETY.lower(), "unlisted"),
            (1234567890123, "unlisted"), ("1234567890123", "unlisted"), ("٣", "unlisted"),
            ([CANARY], "unlisted"), ({CANARY: 1}, "unlisted"),
        ):
            with self.subTest(rpc=str(value)):
                self.assertEqual(image_diagnostic("generate_http", rpc_code=value)["rpcCode"], expected)

    def test_refusal_needs_the_generation_rpc(self):
        row = refusal()
        self.assertEqual(explicit_image_refusal([[row]], "ogiZ0b"), SAFETY)
        self.assertIsNone(explicit_image_refusal([[["wrb.fr", "as29s", *row[2:]]]], "as29s"))
        self.assertIsNone(explicit_image_refusal([[["wrb.fr", "maseQ", *row[2:]]]], "ogiZ0b"))
        self.assertIsNone(explicit_image_refusal([[row], [row]], "ogiZ0b"))
        self.assertIsNone(explicit_image_refusal([], "ogiZ0b"))

    def test_existing_parser_still_raises_the_same_message(self):
        with self.assertRaisesRegex(RuntimeError, "^Flow frontend RPC rejected: rpc=ogiZ0b, error=" + SAFETY + "$"):
            FlowFrontendMixin._raise_batchexecute_error([[refusal()]], "ogiZ0b")

    def test_refusal_codes_match_the_failover_markers(self):
        handler = GenerationHandler.__new__(GenerationHandler)
        for code in flow_errors.REFUSAL_CODES:
            kinds = (
                generation_handler.is_content_policy_error(code),
                handler._is_quota_exhausted_error(code),
                handler._is_unusual_activity_error(code),
            )
            self.assertEqual(sum(kinds), 1, code)


if __name__ == "__main__":
    unittest.main()
