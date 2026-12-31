"""검증 이미지의 14개 비율, 1~4장 생성, 사고 수준, 실제 실행 모델 보고를 확인한다. 네트워크는 쓰지 않는다."""

import asyncio
import json
import re
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import parse_qs, urlparse

from fastapi import HTTPException

from src.api import admin, routes
from src.core.config import config
from src.core.model_resolver import resolve_model_name
from src.core.models import ChatCompletionRequest, GeminiGenerateContentRequest
from src.core.monitoring import IMAGE_CONTRACT
from src.services import file_cache
from src.services.file_cache import ImageCacheError
from src.services.flow_client import FlowClient
from src.services.generation_handler import MODEL_CONFIG, GenerationHandler
from tests import test_lyra_image_delivery as lyra
from tests.test_image_failure_diagnostics import CANARY, FakeFlow, Run

FAMILY = "gemini-nano-banana-3"
# 비율: (모델 접미사, enum, 요청 슬롯의 숫자, 공개된 1K/2K/4K 크기)
ASPECTS = {
    "16:9": ("landscape", "LANDSCAPE", 3, ((1344, 756), (2720, 1530), (5440, 3060))),
    "9:16": ("portrait", "PORTRAIT", 2, ((756, 1344), (1530, 2720), (3060, 5440))),
    "1:1": ("square", "SQUARE", 1, ((1024, 1024), (2048, 2048), (4096, 4096))),
    "4:3": ("four-three", "LANDSCAPE_FOUR_THREE", 5, ((1152, 864), (2336, 1752), (4672, 3504))),
    "3:4": ("three-four", "PORTRAIT_THREE_FOUR", 4, ((864, 1152), (1752, 2336), (3504, 4672))),
    "2:3": ("two-three", "PORTRAIT_TWO_THREE", None, ((832, 1248), (1664, 2496), (3328, 4992))),
    "3:2": ("three-two", "LANDSCAPE_THREE_TWO", None, ((1248, 832), (2496, 1664), (4992, 3328))),
    "4:5": ("four-five", "PORTRAIT_FOUR_FIVE", None, ((895, 1120), (1817, 2272), (3634, 4544))),
    "5:4": ("five-four", "LANDSCAPE_FIVE_FOUR", None, ((1120, 895), (2272, 1817), (4544, 3634))),
    "21:9": ("ultrawide", "ULTRAWIDE", None, ((1493, 640), (3061, 1312), (6122, 2624))),
    "1:4": ("one-four", "PORTRAIT_ONE_FOUR", None, ((512, 2048), (1024, 4096), (2048, 8192))),
    "4:1": ("four-one", "LANDSCAPE_FOUR_ONE", None, ((2048, 512), (4096, 1024), (8192, 2048))),
    "1:8": ("one-eight", "PORTRAIT_ONE_EIGHT", None, ((352, 2816), (704, 5632), (1408, 11264))),
    "8:1": ("eight-one", "LANDSCAPE_EIGHT_ONE", None, ((2816, 352), (5632, 704), (11264, 1408))),
}
TIERS = ("1K", "2K", "4K")
SECRET = "sig" + CANARY


def output(number):
    return f"a{number}234567-89ab-cdef-0123-456789abcdef"


def signed(number):
    return f"https://flow-content.google/image/{output(number)}?signature={SECRET}{number}"


def inline_row(number, *extra):
    return [output(number), [signed(number)], *extra]


def capability_row(number):
    row = lyra.generation()[0][0]
    row[0] = output(number)
    return row


def lookup_record(number, *extra):
    metadata = [None] * 10 + [signed(number)]
    image = [[None] * 13 + [signed(number)], None, None, None, None, [None, signed(number)], *extra]
    return [output(number), lyra.PROJECT, "fixture", None, None, metadata, image]


def generated(*rows):
    return lyra.frame("ogiZ0b", [list(rows)])


class CandidateFlow(FakeFlow):
    """조회 응답을 UUID별로 고르고, 보낸 요청 본문을 보관한다."""

    def __init__(self, generate, lookups=None):
        super().__init__(generate, None)
        self.lookups = lookups or {}
        self.bodies = []

    async def post(self, url, **kwargs):
        raw = kwargs.get("data") or kwargs.get("content") or ""
        raw = raw.decode() if isinstance(raw, bytes) else raw
        rpc, = json.loads(parse_qs(raw)["f.req"][0])[0]
        self.bodies.append((rpc[0], json.loads(rpc[1])))
        if parse_qs(urlparse(url).query)["rpcids"][0] == "as29s":
            self.replies["lookup"] = lyra.frame("as29s", self.lookups[json.loads(rpc[1])[0]])
        return await super().post(url, **kwargs)


class CandidateRun(Run):
    """요청 옵션을 바꿀 수 있고, 요청 로그는 실제 직렬화 함수로 기록한다."""

    def __init__(self, flow, *, model=FAMILY + "-landscape", images=(b"sample",), **request):
        super().__init__(flow, model=model)
        self.request = {"prompt": "sample", "image_count": 1, **request}
        self.images = list(images)
        del self.handler._log_request
        self.handler.db = SimpleNamespace(
            add_request_log=AsyncMock(return_value=1), update_request_log=AsyncMock()
        )

        async def deliver(url, aspect, resolution, *, persist):
            number = re.search(r"/image/a(\d)", url).group(1)
            return f"{number * 48}.png" if persist else f"data:image/png;base64,iVBOR{number}AA"

        self.handler.file_cache.cache_signed_image = AsyncMock(side_effect=deliver)

    def normalized(self):
        count = self.request["image_count"]
        return routes.NormalizedGenerationRequest(
            model=self.model, images=self.images, separate_image_choices=count > 1, **self.request
        )

    def stream(self):
        return routes._iterate_openai_stream(self.normalized())

    def finish(self):
        self.log_text = "\n".join(
            str(call.kwargs) + str([vars(a) for a in call.args if hasattr(a, "__dict__")])
            for mock in (self.handler.db.add_request_log, self.handler.db.update_request_log)
            for call in mock.await_args_list
        )
        self.row = json.loads(self.handler.db.update_request_log.await_args.kwargs["response_body"])
        events = [json.loads(chunk[6:]) for chunk in self.chunks if chunk.startswith("data: {")]
        errors = [event["error"] for event in events if "error" in event]
        self.reply = errors[0] if errors else None
        self.events = [event for event in events if "error" not in event]
        self.final = self.events[-1] if self.events else {}
        return self

    def images_out(self):
        return [
            re.findall(r"!\[Generated Image\]\(([^)]+)\)", choice["delta"].get("content", ""))
            for choice in self.final["choices"]
        ]

    def sent(self, rpc="ogiZ0b"):
        return [body for name, body in self.flow.bodies if name == rpc]


class CatalogTests(unittest.TestCase):
    def test_every_aspect_and_size_resolves_to_its_own_variant(self):
        expected = set()
        for ratio, (suffix, enum, slot, _) in ASPECTS.items():
            for tier in TIERS:
                name = f"{FAMILY}-{suffix}" + ("" if tier == "1K" else f"-{tier.lower()}")
                expected.add(name)
                with self.subTest(name=name):
                    entry = MODEL_CONFIG[name]
                    self.assertEqual(entry["aspect_ratio"], "IMAGE_ASPECT_RATIO_" + enum)
                    self.assertEqual(entry.get("upsample", "1K").rsplit("_", 1)[-1], tier)
                    self.assertTrue(entry["verified_image"])
                    self.assertEqual(entry["thinking_level"], "medium")
                    request = SimpleNamespace(
                        generationConfig=SimpleNamespace(aspectRatio=ratio, imageSize=tier)
                    )
                    self.assertEqual(resolve_model_name(FAMILY, request=request, model_config=MODEL_CONFIG), name)
                    mapped = FlowClient._map_frontend_image_aspect_ratio(entry["aspect_ratio"])
                    self.assertEqual(mapped, FlowClient._map_frontend_image_aspect_ratio(ratio))
                    if slot:
                        self.assertEqual(mapped, slot)
        self.assertEqual({name for name in MODEL_CONFIG if name.startswith(FAMILY + "-")}, expected)
        slots = {FlowClient._map_frontend_image_aspect_ratio(ratio) for ratio in ASPECTS}
        self.assertEqual(len(slots), len(ASPECTS))

    def test_tester_page_lists_the_same_aspects(self):
        page = (Path(__file__).parents[1] / "static/test.html").read_text(encoding="utf-8")
        block = re.search(r"for \(const aspect of \[([^\]]+)\]\) \{\s+for \(const size", page).group(1)
        self.assertEqual(set(re.findall(r'"([a-z-]+)"', block)), {row[0] for row in ASPECTS.values()})


class SizeTests(unittest.TestCase):
    """실제 디코더 대신 크기만 가진 이미지를 넣어 모든 비율과 등급의 경계를 확인한다."""

    def check(self, aspect, tier, size):
        image = MagicMock(size=size, format="PNG", n_frames=1, has_transparency_data=False)
        image.__enter__.return_value = image
        image.convert.return_value.save.side_effect = lambda target, format: target.write(b"png")
        diag = {}
        with patch.object(file_cache, "HTTPSConnection") as factory, patch("PIL.Image.open", return_value=image):
            factory.return_value.getresponse.return_value.__enter__.return_value = lyra.response(b"png")
            try:
                file_cache._read_signed_image(lyra.SIGNED, "IMAGE_ASPECT_RATIO_" + aspect, tier, diag)
            except ValueError:
                return diag["stage"]
        return "ok"

    def test_published_sizes_pass_and_other_shapes_fail(self):
        for ratio, (_, enum, _, sizes) in ASPECTS.items():
            for tier, (width, height) in zip(TIERS, sizes):
                with self.subTest(ratio=ratio, tier=tier):
                    self.assertEqual(self.check(enum, tier, (width, height)), "ok")
                    self.assertEqual(self.check(enum, tier, (width * 108 // 100, height)), "aspect")
                    # 등급 상한은 픽셀 수다. 같은 비율로 상한을 넘기면 거부한다.
                    limit = file_cache._IMAGE_TIERS[tier][1]
                    scale = (limit * 1.01 / (width * height)) ** 0.5
                    self.assertEqual(
                        self.check(enum, tier, (int(width * scale) + 1, int(height * scale) + 1)), "dimensions"
                    )
                    self.assertEqual(self.check(enum, tier, (width // 3, height // 3)), "dimensions")

    def test_new_aspects_accept_an_upscaler_that_stops_at_4096(self):
        # 확대기의 실제 4K 크기는 확인되지 않았다. 긴 변이 4096인 결과도 2K 하한 이상이면 받는다.
        self.assertEqual(self.check("LANDSCAPE_EIGHT_ONE", "4K", (4096, 512)), "ok")
        self.assertEqual(self.check("ULTRAWIDE", "4K", (4096, 1755)), "ok")
        self.assertEqual(self.check("LANDSCAPE_EIGHT_ONE", "4K", (2816, 352)), "dimensions")

    def test_byte_cap_grows_only_for_4k(self):
        for tier, limit in (("1K", 24), ("2K", 24), ("4K", 64)):
            for extra, stage in ((0, "body_length"), (1, "declared_length")):
                with self.subTest(tier=tier, extra=extra):
                    reply = lyra.response(b"png", Content_Length=str(limit * 1024 * 1024 + extra))
                    diag = {}
                    with patch.object(file_cache, "HTTPSConnection") as factory:
                        factory.return_value.getresponse.return_value.__enter__.return_value = reply
                        with self.assertRaises(ValueError):
                            file_cache._read_signed_image(lyra.SIGNED, lyra.ASPECT, tier, diag)
                    self.assertEqual(diag["stage"], stage)


class CandidateTests(unittest.IsolatedAsyncioTestCase):
    async def test_one_post_returns_every_image_in_order(self):
        for count in (1, 2, 3, 4):
            for inline in (True, False):
                with self.subTest(count=count, inline=inline):
                    order = [3, 1, 4, 2][:count]
                    rows = [(inline_row if inline else capability_row)(n) for n in order]
                    flow = CandidateFlow(generated(*rows), {output(n): lookup_record(n) for n in order})
                    run = await CandidateRun(flow, image_count=count, thinking_level="high").go()
                    self.assertIsNone(run.reply)
                    argument, = run.sent()
                    self.assertEqual((len(argument[1]), argument[2]), (count, count))
                    for request in argument[1]:
                        self.assertEqual((request[5], request[14], request[17]), ("BELUGA_THINKING_MED", 4, 1))
                    self.assertEqual([body[0] for body in run.sent("as29s")], [] if inline else [output(n) for n in order])
                    self.assertEqual(run.images_out(), [[f"data:image/png;base64,iVBOR{n}AA"] for n in order])
                    self.assertEqual([c["index"] for c in run.final["choices"]], list(range(count)))
                    self.assertEqual(run.final["model"], FAMILY + "-landscape")
                    self.assertEqual(run.final["delivered_sizes"], ["1K"] * count)
                    self.assertNotIn("upstream_model", run.final)
                    text = run.visible_text() + run.log_text
                    for secret in (SECRET, CANARY, "flow-content.google", "data:image/png;base64,iVBOR"):
                        self.assertNotIn(secret, run.log_text)
                    self.assertNotIn(SECRET, text)
                    self.assertNotIn(output(order[0]), run.log_text)
                    run.client.record_media_origin.assert_not_awaited()

    async def test_unconfirmed_rows_stop_with_one_post(self):
        same_url = [output(2), [signed(1)]]
        cases = {
            "missing": [inline_row(1), inline_row(2)],
            "extra": [inline_row(n) for n in (1, 2, 3, 4)],
            "same id": [inline_row(1), inline_row(2), inline_row(2)],
            "same url": [inline_row(1), same_url, inline_row(3)],
            "reference": [inline_row(1), inline_row(2), [lyra.INPUT, [signed(3)]]],
            "project": [inline_row(1), inline_row(2), [lyra.PROJECT, [signed(3)]]],
            "not a row": [inline_row(1), inline_row(2), None],
            "bare id": [inline_row(1), inline_row(2), [output(3)]],
        }
        for name, rows in cases.items():
            with self.subTest(case=name):
                run = await CandidateRun(CandidateFlow(generated(*rows)), image_count=3).go()
                self.assertEqual((run.reply["status_code"], run.reply["code"]), (409, "outcome_unknown"))
                self.assertEqual(run.flow.sent.count("generate"), 1)
                run.pool.select_token.assert_awaited_once()
                run.handler.file_cache.cache_signed_image.assert_not_awaited()
                self.assertNotIn(SECRET, run.visible_text() + run.log_text)

    async def test_one_bad_image_fails_the_whole_call(self):
        cache = dict(stage="aspect", httpStatus=200, contentTypeClass="image/png", decodedFormat="PNG",
                     width=10, height=10, redirectClass="none")
        for bad in range(4):
            with self.subTest(bad=bad):
                run = CandidateRun(CandidateFlow(generated(*(inline_row(n) for n in range(4)))), image_count=4)
                good = "data:image/png;base64,iVBOR"
                run.handler.file_cache.cache_signed_image.side_effect = [
                    ImageCacheError(cache, 5) if n == bad else good for n in range(4)
                ]
                await run.go()
                self.assertEqual((run.reply["code"], run.reply["cache"]["stage"]), ("outcome_unknown", "aspect"))
                self.assertNotIn("iVBOR", "".join(run.chunks))
                self.assertEqual(run.flow.sent.count("generate"), 1)

    async def test_bad_lookup_among_candidates_is_not_repeated(self):
        broken = lookup_record(2)
        broken[1] = lyra.INPUT
        flow = CandidateFlow(
            generated(capability_row(1), capability_row(2), capability_row(3)),
            {output(1): lookup_record(1), output(2): broken},
        )
        run = await CandidateRun(flow, image_count=3).go()
        self.assertEqual((run.reply["code"], run.reply["diagnostic"]["stage"]), ("outcome_unknown", "lookup_record"))
        self.assertEqual(len(run.sent("as29s")), 2)
        self.assertEqual(run.flow.sent.count("generate"), 1)

    async def test_thinking_level_defaults_to_medium(self):
        for level, slot in ((None, 3), ("low", 2), ("medium", 3), ("high", 4)):
            run = await CandidateRun(CandidateFlow(generated(inline_row(1))), thinking_level=level).go()
            self.assertEqual(run.sent()[0][1][0][14], slot)


class ExecutedModelTests(unittest.IsolatedAsyncioTestCase):
    async def test_names_in_any_row_decide_the_model(self):
        cases = (
            ([[], []], FAMILY + "-landscape", None),
            ([["BELUGA_THINKING_MED"], []], FAMILY + "-landscape", "BELUGA_THINKING_MED"),
            ([["BELUGA_THINKING_MED"], ["BELUGA"]], "gemini-3.1-flash-image", "BELUGA"),
            ([["BELUGA_VERTEX"], ["BELUGA_THINKING_MED"]], "gemini-3.1-flash-image", "BELUGA_VERTEX"),
            ([[], ["HARBOR_SEAL"]], "gemini-3.1-flash-lite-image", "HARBOR_SEAL"),
            ([["GEM_PIX_2_VERTEX"], []], "gemini-3.0-pro-image", "GEM_PIX_2_VERTEX"),
            ([["PAPER_VOLCANO_VERTEX"], []], "PAPER_VOLCANO_VERTEX", "PAPER_VOLCANO_VERTEX"),
            ([["GEM_PIX_VERTEX"], []], "GEM_PIX_VERTEX", "GEM_PIX_VERTEX"),
            ([["model BELUGA", "NEW_" + CANARY], ["beluga"]], FAMILY + "-landscape", None),
        )
        for names, model, upstream in cases:
            for inline in (True, False):
                with self.subTest(names=names, inline=inline):
                    if inline:
                        flow = CandidateFlow(generated(inline_row(1, names[0]), inline_row(2, [[names[1]]])))
                    else:
                        flow = CandidateFlow(
                            generated(capability_row(1), capability_row(2)),
                            {output(1): lookup_record(1, names[0]), output(2): lookup_record(2, names[1])},
                        )
                    run = await CandidateRun(flow, image_count=2).go()
                    self.assertIsNone(run.reply)
                    self.assertEqual((run.final["model"], run.final.get("upstream_model")), (model, upstream))
                    self.assertEqual(run.row["generated_assets"].get("upstream_model"), upstream)
                    self.assertNotIn(CANARY, "".join(run.chunks) + run.log_text)

    async def test_echoed_prompt_is_not_a_model_name(self):
        flow = CandidateFlow(generated(inline_row(1, ["BELUGA"])))
        run = await CandidateRun(flow, prompt="BELUGA").go()
        self.assertEqual(run.final["model"], FAMILY + "-landscape")

    async def test_concurrent_requests_keep_their_own_model(self):
        shared = CandidateRun(CandidateFlow(generated(inline_row(1, ["BELUGA"]))))
        gate = asyncio.Event()
        original = shared.client.generate_image

        async def slow(*args, **kwargs):
            result = await original(*args, **kwargs)
            if kwargs["aspect_ratio"].endswith("LANDSCAPE"):
                await gate.wait()
            else:
                result[0]["upstreamModel"] = None
                gate.set()
            return result

        async def one(model):
            request = routes.NormalizedGenerationRequest(model=model, prompt="sample", images=[])
            events = [json.loads(c[6:]) async for c in routes._iterate_openai_stream(request) if c.startswith("data: {")]
            return {event["model"] for event in events[:-1]}, events[-1]["model"]

        shared.client.generate_image = slow
        with shared.patches():
            swapped, plain = await asyncio.gather(one(FAMILY + "-landscape"), one(FAMILY + "-square-2k"))
        self.assertEqual(swapped, ({FAMILY + "-landscape"}, "gemini-3.1-flash-image"))
        self.assertEqual(plain, ({FAMILY + "-square-2k"}, FAMILY + "-square-2k"))

    async def test_non_stream_and_gemini_replies_use_the_same_name(self):
        for names, model in ((["BELUGA"], "gemini-3.1-flash-image"), ([], FAMILY + "-square")):
            for kind in ("openai", "gemini", "gemini stream"):
                with self.subTest(kind=kind, model=model):
                    run = CandidateRun(CandidateFlow(generated(inline_row(1, names), inline_row(2))))
                    raw = SimpleNamespace(headers={}, url=SimpleNamespace(scheme="http"))
                    body = {"contents": [{"role": "user", "parts": [{"text": "sample"}]}],
                            "generationConfig": {"candidateCount": 2}}
                    with run.patches():
                        if kind == "openai":
                            reply = await routes.create_chat_completion(ChatCompletionRequest(
                                model=FAMILY + "-square", messages=[{"role": "user", "content": "sample"}], n=2,
                            ), raw, "fixture")
                            payload = json.loads(reply.body)
                            self.assertEqual((payload["model"], len(payload["choices"])), (model, 2))
                            self.assertEqual(payload["delivered_sizes"], ["1K", "1K"])
                        elif kind == "gemini":
                            reply = await routes.generate_content(
                                FAMILY + "-square", GeminiGenerateContentRequest(**body), raw, "fixture"
                            )
                            payload = json.loads(reply.body)
                            self.assertEqual((payload["modelVersion"], len(payload["candidates"])), (model, 2))
                        else:
                            normalized = await routes._normalize_gemini_request(
                                FAMILY + "-square", GeminiGenerateContentRequest(**body)
                            )
                            events = [c async for c in routes._iterate_gemini_stream(normalized, normalized.model)]
                            self.assertEqual(json.loads(events[-1][6:])["modelVersion"], model)


class UpscaleTests(unittest.IsolatedAsyncioTestCase):
    async def upscale(self, results, count, cache=False, model="-landscape-4k"):
        rows = [inline_row(n) for n in range(1, count + 1)]
        run = CandidateRun(CandidateFlow(generated(*rows)), model=FAMILY + model, image_count=count)
        run.client.upsample_image = AsyncMock(side_effect=results)
        with patch("src.services.generation_handler.asyncio.sleep", AsyncMock()), \
             patch.object(type(config), "cache_enabled", property(lambda _: cache)):
            await run.go()
        return run

    @staticmethod
    def big(number):
        return signed(number + 5)

    async def test_every_candidate_is_upscaled_and_stored_as_a_file(self):
        run = await self.upscale([self.big(n) for n in (1, 2, 3, 4)], 4)
        self.assertEqual(run.final["delivered_sizes"], ["4K"] * 4)
        self.assertEqual(run.images_out(), [[f"http://127.0.0.1/tmp/{str(n) * 48}.png"] for n in (6, 7, 8, 9)])
        calls = run.handler.file_cache.cache_signed_image.await_args_list
        self.assertEqual([(c.args[0], c.args[2], c.kwargs["persist"]) for c in calls],
                         [(self.big(n), "4K", True) for n in (1, 2, 3, 4)])
        for call, number in zip(run.client.upsample_image.await_args_list, (1, 2, 3, 4)):
            self.assertEqual((call.kwargs["media_id"], call.kwargs["verified_image"]), (output(number), True))
        self.assertEqual(run.row["generated_assets"]["upscaled_image"]["delivery_mode"], "verified_png")
        self.assertNotIn(SECRET, run.visible_text() + run.log_text)

    async def test_single_4k_and_2k_stay_inline_when_the_cache_is_off(self):
        run = await self.upscale([self.big(1)], 1)
        self.assertEqual(run.images_out(), [["data:image/png;base64,iVBOR6AA"]])
        run = await self.upscale([], 4, model="-landscape-2k")
        self.assertEqual(run.final["delivered_sizes"], ["2K"] * 4)
        self.assertTrue(all(url.startswith("data:") for url, in run.images_out()))
        self.assertTrue(run.row["generated_assets"]["native_2k"])

    async def test_failed_upscale_reports_the_real_tier(self):
        error = RuntimeError("upscale " + SECRET)
        run = await self.upscale([self.big(1), error, self.big(3), None], 4)
        self.assertIsNone(run.reply)
        self.assertEqual(run.final["delivered_sizes"], ["4K", "1K", "4K", "1K"])
        marker = run.row["generated_assets"]["upscaled_image"]
        self.assertEqual((marker["delivery_mode"], marker["fallback_indices"]), ("partial_fallback", [1, 3]))
        calls = run.handler.file_cache.cache_signed_image.await_args_list
        self.assertEqual([c.args[2] for c in calls], ["4K", "1K", "4K", "1K"])
        self.assertNotIn(SECRET, run.visible_text() + run.log_text)
        self.assertEqual(run.flow.sent.count("generate"), 1)
        run = await self.upscale([error], 1)
        self.assertEqual(run.final["delivered_sizes"], ["1K"])
        self.assertEqual(run.row["generated_assets"]["upscaled_image"]["delivery_mode"], "origin_fallback")

    async def test_repeated_or_raw_upscale_results_are_refused(self):
        for results in ([self.big(1), self.big(1)], [self.big(1), "aGVsbG8="]):
            run = await self.upscale(results, 2)
            self.assertEqual(run.reply["code"], "outcome_unknown")
            self.assertEqual(run.flow.sent.count("generate"), 1)

    async def test_media_origin_waits_for_verification(self):
        client = lyra.synthetic_client()
        client._get_runtime_config.return_value.upsample_timeout = 90
        client._current_rpc = AsyncMock(return_value=[signed(7)])
        for verified, calls in ((True, 0), (False, 1)):
            client.record_media_origin.reset_mock()
            url = await client.upsample_image("at", lyra.PROJECT, output(1), token_id=7, verified_image=verified)
            self.assertEqual((url, client.record_media_origin.await_count), (signed(7), calls))


class RequestTests(unittest.IsolatedAsyncioTestCase):
    async def test_thinking_level_is_checked_before_any_work(self):
        def openai(**extra):
            return routes._normalize_openai_request(ChatCompletionRequest(
                model=FAMILY + "-square", messages=[{"role": "user", "content": "sample"}], **extra
            ))

        def contents(**extra):
            return routes._normalize_openai_request(ChatCompletionRequest(
                model=FAMILY + "-square", contents=[{"role": "user", "parts": [{"text": "sample"}]}], **extra
            ))

        def gemini(**extra):
            return routes._normalize_gemini_request(FAMILY + "-square", GeminiGenerateContentRequest(
                contents=[{"role": "user", "parts": [{"text": "sample"}]}], **extra
            ))

        for send in (openai, contents, gemini):
            for level in ("low", "medium", "high"):
                for extra in ({"thinkingLevel": level}, {"generationConfig": {"thinkingLevel": level}},
                              {"generationConfig": {"thinkingConfig": {"thinkingLevel": level}}}):
                    if send is gemini and "thinkingLevel" in extra:
                        continue
                    with self.subTest(send=send.__name__, extra=extra):
                        self.assertEqual((await send(**extra)).thinking_level, level)
            self.assertIsNone((await send()).thinking_level)
            for level in ("", 0, False, "med", "minimal", "HIGH", " high", 3, [], {"a": 1}):
                for extra in ({"thinkingLevel": level}, {"generationConfig": {"thinkingLevel": level}}):
                    if send is gemini and "thinkingLevel" in extra:
                        continue
                    with self.subTest(send=send.__name__, extra=extra), self.assertRaises(HTTPException) as caught:
                        await send(**extra)
                    self.assertEqual(caught.exception.status_code, 400)
            with self.assertRaises(HTTPException):
                await send(generationConfig={"thinkingLevel": "low", "thinkingConfig": {"thinkingLevel": "high"}})

    async def test_other_models_keep_their_lenient_thinking_values(self):
        request = ChatCompletionRequest(
            model="nano-banana-3", messages=[{"role": "user", "content": "sample"}], thinkingLevel="med"
        )
        self.assertEqual((await routes._normalize_openai_request(request)).thinking_level, "medium")

    async def test_count_is_a_strict_integer(self):
        for count in (0, 5, True, "2", 1.0):
            with self.subTest(count=count), self.assertRaises((HTTPException, ValueError)):
                await routes._normalize_openai_request(ChatCompletionRequest(
                    model=FAMILY + "-square", messages=[{"role": "user", "content": "sample"}],
                    generationConfig={"candidateCount": count},
                ))

    async def test_health_reports_the_contract_on_both_paths(self):
        rows = SimpleNamespace(get_all_tokens_with_stats=AsyncMock(return_value=[]))
        for database in (rows, None):
            with patch.object(admin, "db", database):
                body = await admin.health_check()
            self.assertEqual((body["image_contract"], body["backend_running"]), (IMAGE_CONTRACT, True))
        self.assertEqual(IMAGE_CONTRACT, 2)

    async def test_log_never_keeps_inline_images(self):
        handler = GenerationHandler.__new__(GenerationHandler)
        handler.db = SimpleNamespace(add_request_log=AsyncMock(return_value=1))
        inline = "data:image/png;base64," + CANARY
        data = {"url": inline, "urls": [inline, "http://127.0.0.1/tmp/a.png"], "generated_assets": {"x": [inline]}}
        await handler._log_request(7, "generate_image", {}, data, 200, 1.0)
        saved = handler.db.add_request_log.await_args.args[0].response_body
        self.assertNotIn(CANARY, saved)
        self.assertEqual(json.loads(saved)["urls"], [None, "http://127.0.0.1/tmp/a.png"])
        self.assertEqual(data["urls"][0], inline)


if __name__ == "__main__":
    unittest.main()
