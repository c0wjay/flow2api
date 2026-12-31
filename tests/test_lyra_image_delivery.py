"""서명 이미지의 신뢰 경계와 실패 시 재제출 차단 검증."""

import io
import json
import ssl
import tempfile
import unittest
from email.message import Message
from urllib.parse import parse_qs
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from PIL import Image

from src.services.file_cache import FileCache, ImageCacheError, original_image_query, signed_image_location
from src.core.model_resolver import resolve_model_name
from src.services.flow_client import FlowClient
from src.services.flow_current import ImageResultError
from src.services.generation_handler import MODEL_CONFIG
from src.services.generation_handler import GenerationHandler


SIGNED = "https://flow-content.google/image/private?signature=private"
ASPECT = "IMAGE_ASPECT_RATIO_LANDSCAPE"
OUTPUT = "a1234567-89ab-cdef-0123-456789abcdef"


def image_bytes(fmt="PNG", size=(1280, 720)):
    target = io.BytesIO()
    Image.new("RGB", size, "blue").save(target, format=fmt)
    return target.getvalue()


def response(data, mime="image/png", status=200, **headers):
    message = Message()
    message["Content-Type"] = mime
    for key, value in headers.items():
        message[key.replace("_", "-")] = value
    body = io.BytesIO(data)
    return SimpleNamespace(status=status, headers=message, read1=body.read1)


class SignedImageTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache = FileCache(tmp.name)
        self.root = Path(tmp.name)
        connection = patch("src.services.file_cache.HTTPSConnection")
        self.factory = connection.start()
        self.addCleanup(connection.stop)
        self.conn = self.factory.return_value

    def serve(self, reply):
        self.conn.getresponse.return_value.__enter__.return_value = reply

    def test_reject_transform_ambiguity_and_malformed_signatures(self):
        for field in (
            "w=1280", "height=720", "imageSize=1K", "s=0", "sizing=1", "preView=true",
            "thumbnail=1", "thumb=1", "crop=none", "scale=1", "fit=inside", "resize=1",
            "transform=none", "format=png", "quality=100", "X-Goog-Transform=none",
            "redirect=elsewhere", "opaque=1", "%77=256", "keyname=", "keyname",
            "keyname=abc%26preview=1", "keyname=abc;w=1", "keyname=abc%3Bresize=1",
            "keyname=%0a", "keyname=%25", "keyname=%XX", "signature=second",
            "sig=another", "X-Goog-Signature=second", "KeyName=A&keyname=B",
        ):
            with self.subTest(field=field):
                self.assertFalse(original_image_query(signed_image_location(SIGNED + "&" + field)))

    async def test_transforms_blocked_again_at_cache_boundary(self):
        for query in ("signature=a&preview=1", "signature=b&width=256", "keyname=no-signature"):
            await self.reject(SIGNED.split("?")[0] + "?" + query)
        self.factory.assert_not_called()

    async def test_verified_single_get_and_real_png(self):
        for fmt in ("PNG", "JPEG", "WEBP"):
            data = image_bytes(fmt)
            self.serve(response(data, "image/" + fmt.lower(), Content_Length=str(len(data))))
            name = await self.cache.cache_signed_image(SIGNED, ASPECT, "1K", persist=True)
            self.assertRegex(name, r"^[0-9a-f]{48}\.png$")
            with Image.open(self.root / name) as saved:
                saved.load()
                self.assertEqual((saved.format, saved.size), ("PNG", (1280, 720)))
            self.assertEqual(self.factory.call_args.args, ("flow-content.google",))
            ssl_context = self.factory.call_args.kwargs["context"]
            self.assertTrue(ssl_context.check_hostname)
            self.assertEqual(ssl_context.verify_mode, ssl.CERT_REQUIRED)
            self.conn.request.assert_called_once_with(
                "GET", "/image/private?signature=private",
                headers={"Accept": "image/png,image/jpeg,image/webp,application/octet-stream;q=0.8",
                         "Referer": "https://flow.google.com/"},
            )
            self.conn.close.assert_called_once()
            self.conn.reset_mock()

    async def reject(self, url=SIGNED):
        with self.assertRaisesRegex(ValueError, "^Image cache verification failed$"):
            await self.cache.cache_signed_image(url, ASPECT, "1K", persist=True)
        self.assertFalse(list(self.root.iterdir()))

    async def test_never_send_secrets_or_follow_untrusted_origins(self):
        for url in (
            SIGNED.replace("https", "http"), SIGNED + "#private", SIGNED + "\r\n",
            SIGNED.replace("google/", "google.private/"), SIGNED.replace("google/", "google:443/"),
            SIGNED.replace("flow-content", "private@flow-content"),
            SIGNED.replace("flow-content.google", "lh3.googleusercontent.com"),
            SIGNED.replace("/image/", "/video/"), SIGNED.replace("/image/", "/image/../"),
            SIGNED.replace("/image/", "/image/%2e%2e/"), SIGNED.replace("/image/", "/image/\\"),
        ):
            await self.reject(url)
        self.factory.assert_not_called()

    async def test_http_response_chunked_binary_body(self):
        from http.client import HTTPResponse
        blob = image_bytes("JPEG", (1376, 768))
        stream = io.BytesIO(
            b"HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\n"
            b"Transfer-Encoding: chunked\r\n\r\n"
            + ("%x\r\n" % len(blob)).encode() + blob + b"\r\n0\r\n\r\n"
        )
        reply = HTTPResponse(SimpleNamespace(makefile=lambda _: stream))
        reply.begin()
        self.serve(reply)
        result = await self.cache.cache_signed_image(SIGNED, ASPECT, "1K", persist=False)
        self.assertTrue(result.startswith("data:image/png;base64,iVBOR"))
        self.conn.request.assert_called_once()

    async def test_binary_container_decodes_and_preserves_1k_dimensions(self):
        for fmt, size in (("JPEG", (1376, 768)), ("WEBP", (1408, 768)), ("PNG", (1280, 720))):
            blob = image_bytes(fmt, size)
            self.serve(response(blob, "application/octet-stream", Content_Length=str(len(blob))))
            name = await self.cache.cache_signed_image(SIGNED, ASPECT, "1K", persist=True)
            with Image.open(self.root / name) as saved:
                saved.load()
                self.assertEqual((saved.format, saved.size), ("PNG", size))
        self.assertEqual(self.conn.request.call_count, 3)

    async def diagnostic(self, stage, reply):
        self.serve(reply)
        with self.assertRaises(ImageCacheError) as result:
            await self.cache.cache_signed_image(SIGNED, ASPECT, "1K", persist=False)
        err = result.exception
        self.assertEqual(err.diagnostic["stage"], stage)
        self.assertEqual(set(err.diagnostic), {
            "stage", "httpStatus", "contentTypeClass", "decodedFormat", "width", "height", "redirectClass",
        })
        for secret in ("private", "https:", "signature", "cookie"):
            self.assertNotIn(secret, (json.dumps(err.diagnostic) + repr(err)).lower())
        self.assertIsNone(err.__context__)
        return err.diagnostic

    async def test_native_resolution_limits(self):
        # 등급의 상한은 변 길이가 아니라 픽셀 수다. 16:9에서는 각각 이 크기가 마지막으로 통과한다.
        for tier, size in (("1K", (3072, 1728)), ("2K", (4096, 2304)), ("4K", (6528, 3672))):
            with self.subTest(tier=tier):
                self.serve(response(image_bytes("JPEG", size), "image/jpeg"))
                name = await self.cache.cache_signed_image(SIGNED, ASPECT, tier, persist=True)
                with Image.open(self.root / name) as image:
                    image.load()
                    self.assertEqual((image.format, image.size), ("PNG", size))
                self.serve(response(image_bytes("JPEG", (size[0] + 16, size[1])), "image/jpeg"))
                with self.assertRaises(ImageCacheError) as error:
                    await self.cache.cache_signed_image(SIGNED, ASPECT, tier, persist=False)
                self.assertEqual(error.exception.diagnostic["stage"], "dimensions")

    async def test_cache_failure_classification(self):
        blob = image_bytes()
        for stage, reply in (
            ("http_status", response(b"private", "text/html", 403)),
            ("content_type", response(blob, "text/private")),
            ("content_encoding", response(blob, Content_Encoding="gzip")),
            ("framing", response(blob, Content_Range="private")),
            ("declared_length", response(blob, Content_Length="987654321")),
            ("body_length", response(blob, Content_Length=str(len(blob)+1))),
            ("identify", response(b"private", "application/octet-stream")),
            ("identify", response(image_bytes("GIF"), "application/octet-stream")),
            ("format_match", response(blob, "image/jpeg")),
            ("dimensions", response(image_bytes(size=(520, 290)))),
            ("aspect", response(image_bytes(size=(1280, 900)))),
        ):
            with self.subTest(stage=stage):
                diag = await self.diagnostic(stage, reply)
                if stage == "aspect":
                    self.assertEqual((diag["decodedFormat"], diag["width"], diag["height"]), ("PNG",1280,900))
        for location, kind in (("https://example.invalid/private", "other"),
                               ("/private", "relative"), (SIGNED, "same_origin")):
            diag = await self.diagnostic("redirect", response(blob, status=307, Location=location))
            self.assertEqual((diag["httpStatus"], diag["redirectClass"]), (307, kind))
        self.assertEqual(self.conn.request.call_count, 14)

    async def test_redact_transport_failures(self):
        import socket
        for stage, exc in (("tls_certificate", ssl.SSLCertVerificationError),
                           ("tls_transport", ssl.SSLError), ("connection", ConnectionResetError),
                           ("dns", socket.gaierror), ("timeout", TimeoutError)):
            self.conn.request.side_effect = exc("private")
            diag = await self.diagnostic(stage, response(b"private"))
            self.assertIsNone(diag["httpStatus"])
            self.assertEqual(diag["contentTypeClass"], "unknown")

    async def test_invalid_or_partial_content_never_published(self):
        data = image_bytes()
        for reply in (
            response(data, status=302, Location=SIGNED), response(data, status=206),
            response(data, Content_Length=str(len(data) + 1)),
            response(data, Content_Length="999999999"),
            response(data, Content_Encoding="gzip"), response(data, Content_Range="bytes 0-9/10"),
            response(data, Transfer_Encoding="chunked", Content_Length=str(len(data))),
            response(data, "text/html"), response(data, "image/jpeg"), response(data[:100]),
            response(b"private"), response(image_bytes(size=(512, 288))),
            response(image_bytes(size=(1024, 1024))), response(image_bytes(size=(3073, 1728))),
        ):
            self.serve(reply)
            await self.reject()
            self.conn.request.assert_called_once()
            self.conn.reset_mock()
        self.serve(response(data))
        with patch("src.services.file_cache._MAX_IMAGE_BYTES", len(data) - 1):
            await self.reject()
        self.conn.request.side_effect = ssl.SSLError("private")
        await self.reject()

    async def test_nonpersistent_delivery_verifies_without_writing(self):
        self.serve(response(image_bytes()))
        value = await self.cache.cache_signed_image(SIGNED, ASPECT, "1K", persist=False)
        self.assertTrue(value.startswith("data:image/png;base64,iVBOR"))
        self.assertFalse(list(self.root.iterdir()))
        self.serve(response(b"private"))
        with self.assertRaises(ValueError):
            await self.cache.cache_signed_image(SIGNED, ASPECT, "1K", persist=False)

    async def test_write_failure_is_sanitized(self):
        self.serve(response(image_bytes()))
        with patch.object(self.cache, "_write_cached_content", side_effect=OSError("private")):
            await self.reject()


PROJECT = "c1234567-89ab-cdef-0123-456789abcdef"
INPUT = "b1234567-89ab-cdef-0123-456789abcdef"
REF = [{"name": "media/" + INPUT.upper()}]
CAP = "https://lh3.googleusercontent.com/asb/private"
ORIGINAL = "https://flow-content.google/image/" + OUTPUT + "?signature=private"
BOOT = 'boq_labs-ai-sandbox-frontend_fixture {"FdrFJe":"123","SNlM0e":"private"}'


def generation():
    first = [None] * 11
    first[5] = CAP + "1"
    first[10] = CAP + "2"
    second = [[None] * 13 + [CAP + "3"], None, None, None, None, [CAP + "4"]]
    return [[[OUTPUT.upper(), None, None, None, None, first, second]]]


def record():
    return [OUTPUT, PROJECT.upper(), None, None, None, [None] * 8 + [[3]], [ORIGINAL], None]


def image_record(url=ORIGINAL):
    # 실제 응답에서 보존한 위치만 재현한다. URL 동일성은 합성 조건이다.
    metadata = [None] * 10 + [url]
    image = [[None] * 13 + [url], None, None, None, None, [None, url]]
    return [OUTPUT, PROJECT, "fixture", None, None, metadata, image]


def frame(tag, payload):
    return json.dumps([["wrb.fr", tag, json.dumps(payload)]])


def synthetic_client():
    client = FlowClient(None)
    client._frontend_cookie = AsyncMock(return_value="OSID=private")
    client._get_recaptcha_token = AsyncMock(return_value=("private", None))
    client._notify_browser_captcha_request_finished = AsyncMock()
    client._load_flow_frontend_bootstrap = AsyncMock(return_value=BOOT)
    client._make_text_request = AsyncMock()
    client._handle_retryable_generation_error = AsyncMock(return_value=True)
    client.record_media_origin = AsyncMock()
    client._get_runtime_config = MagicMock(return_value=SimpleNamespace(
        flow_max_retries=3, flow_image_request_timeout=10,
    ))
    return client


class RecoveryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.client = synthetic_client()

    async def generate(self, rpc, *responses, project=PROJECT, refs=REF, account=7):
        self.client._make_text_request.reset_mock()
        self.client._make_text_request.side_effect = [rpc, *responses]
        return await self.client.generate_image(
            "private", project, "private", "BELUGA_THINKING_MED",
            "IMAGE_ASPECT_RATIO_LANDSCAPE", image_inputs=refs, token_id=account,
            google_cookies="OSID=private", verified_image=True,
        )

    async def test_verified_single_lookup(self):
        result, _, _ = await self.generate(frame("ogiZ0b", generation()), frame("as29s", record()))
        self.assertEqual(result["media"][0]["image"]["generatedImage"]["fifeUrl"], ORIGINAL)
        calls = self.client._make_text_request.await_args_list
        self.assertEqual(len(calls), 2)
        self.assertTrue(all(call.kwargs["single_send"] for call in calls))
        self.client.record_media_origin.assert_not_awaited()

    async def test_image_record_one_candidate_no_video_echo(self):
        raw = image_record()
        self.client._current_rpc = AsyncMock(return_value=raw)
        result = await self.client.get_media(
            "private", OUTPUT, google_cookies="private", project_id=PROJECT,
            token_id=7, verified_image=True,
        )
        self.assertNotIn("video", result)
        self.assertEqual(result["image"]["generatedImage"]["fifeUrl"], ORIGINAL)
        self.client._current_rpc.assert_awaited_once()
        self.assertTrue(self.client._current_rpc.await_args.kwargs["single_send"])

    def test_image_slot_summary_is_structural_only(self):
        raw = image_record()
        raw[6][0][13] += "&w=256"
        summary = self.client.image_slot_summary(raw, OUTPUT)
        self.assertEqual(summary, {
            "equal": [False, True, False],
            "output_path": [True, True, True],
            "signature_only": [True, False, True],
        })
        for secret in (OUTPUT, PROJECT, "private", "https", "w=256"):
            self.assertNotIn(secret, json.dumps(summary))

    async def test_no_retry_for_invalid_result(self):
        for index, value in ((0, INPUT), (1, OUTPUT), (5, []), (6, [CAP]),
                             (6, [ORIGINAL, ORIGINAL]), (7, [1])):
            with self.subTest(index=index):
                raw = record()
                raw[index] = value
                with self.assertRaises(ImageResultError):
                    await self.generate(frame("ogiZ0b", generation()), frame("as29s", raw))
                self.assertEqual(self.client._make_text_request.await_count, 2)
        self.client._handle_retryable_generation_error.assert_not_awaited()

    async def test_no_lookup_on_ambiguous_generation(self):
        for payload in ([[[INPUT]]], [[[PROJECT]]], [[["bogus"]]], [[[], []]], []):
            with self.assertRaises(ImageResultError):
                await self.generate(frame("ogiZ0b", payload))
            self.assertEqual(self.client._make_text_request.await_count, 1)
        self.client._handle_retryable_generation_error.assert_not_awaited()

    async def test_challenge_timeout_and_duplicate_frame_no_replay(self):
        ok = frame("ogiZ0b", generation())
        for rpc in ('["xsrf","private"]', TimeoutError(), json.dumps(json.loads(ok) * 2)):
            with self.assertRaises(ImageResultError):
                await self.generate(rpc)
            self.assertEqual(self.client._make_text_request.await_count, 1)
        self.client._handle_retryable_generation_error.assert_not_awaited()

    async def test_unconfirmed_capabilities_and_reference(self):
        for candidate in (INPUT, PROJECT, OUTPUT):
            row = generation()
            row[0][0][0] = candidate
            if candidate == OUTPUT:
                row[0][0][5][5] = CAP.replace("lh3", "lh4")
            with self.assertRaises(ImageResultError):
                await self.generate(frame("ogiZ0b", row))
            self.assertEqual(self.client._make_text_request.await_count, 1)

    async def test_inline_and_invalid_signed_urls(self):
        result, _, _ = await self.generate(frame("ogiZ0b", [[[OUTPUT, [ORIGINAL]]]]))
        self.assertEqual(result["frontendRpc"], "ogiZ0b")
        self.assertEqual(self.client._make_text_request.await_count, 1)
        for url in (ORIGINAL.split("?")[0], ORIGINAL.replace("/image/", "/image/thumb/"),
                    ORIGINAL.replace("google/", "google.invalid/")):
            raw = record()
            raw[6] = [url]
            with self.assertRaises(ImageResultError):
                await self.generate(frame("ogiZ0b", generation()), frame("as29s", raw))
            self.assertEqual(self.client._make_text_request.await_count, 2)

    async def test_concrete_models(self):
        from src.api import routes
        catalog = await routes.list_models("fixture")
        listed = {item["id"] for item in json.loads(catalog.body)["data"]}
        names = {name for name in MODEL_CONFIG if name.startswith("gemini-nano-banana-3-")}
        self.assertEqual(len(names), 42)
        for name in names:
            self.assertEqual(resolve_model_name(name), name)
            self.assertTrue(MODEL_CONFIG[name]["verified_image"])
            self.assertIn(name, listed)
            self.assertEqual(MODEL_CONFIG[name]["model_name"], "BELUGA_THINKING_MED")


async def synthetic_sse(response_record, *, persist=False, http_status=200,
                        expected_query="signature=private", size=(1280, 720)):
    from src.api import routes
    client = synthetic_client()
    client._make_text_request.side_effect = [
        frame("ogiZ0b", generation()), frame("as29s", response_record),
    ]
    client.upload_image = AsyncMock(return_value=INPUT)
    client.prefill_remote_browser_pool = AsyncMock()
    handler = GenerationHandler.__new__(GenerationHandler)
    handler.flow_client = client
    handler._upload_images_parallel = AsyncMock(return_value=([INPUT], 0, 1))
    handler.token_manager = manager = MagicMock()
    token = SimpleNamespace(id=7, at="private", email="private", google_cookies="OSID=private",
                            user_paygate_tier="PAYGATE_TIER_TWO", image_concurrency=-1)
    manager.ensure_valid_token = AsyncMock(return_value=token)
    manager.ensure_project_exists = AsyncMock(return_value=PROJECT)
    manager.needs_at_refresh.return_value = False
    manager.refresh_credits = AsyncMock(return_value=10)
    manager.record_error = AsyncMock()
    manager.record_usage = AsyncMock()
    manager.record_success = AsyncMock()
    handler.load_balancer = pool = MagicMock()
    pool.get_token_quota_exhausted_keys.return_value = set()
    pool.select_token = AsyncMock(return_value=token)
    pool.release_pending = AsyncMock()
    handler._log_request = AsyncMock(return_value=1)
    handler._update_request_log_progress = AsyncMock()
    handler._get_base_url = MagicMock(return_value="http://127.0.0.1")
    handler.file_cache = FileCache.__new__(FileCache)
    handler.file_cache._write_cached_content = MagicMock()
    handler.file_cache.cache_dir = Path(".")
    handler.file_cache.download_and_cache = AsyncMock(side_effect=AssertionError("generic cache"))
    image = io.BytesIO()
    Image.new("RGB", size, "blue").save(image, format="JPEG")
    image.seek(0)
    headers = Message()
    headers["Content-Type"] = "image/jpeg"
    with patch("src.services.file_cache.HTTPSConnection") as factory, \
         patch("src.services.generation_handler.config") as settings, \
         patch("src.services.generation_handler.debug_logger"):
        settings.cache_enabled = persist
        conn = factory.return_value
        conn.getresponse.return_value.__enter__.return_value = SimpleNamespace(
            status=http_status, headers=headers, read1=image.read1,
        )
        request = routes.NormalizedGenerationRequest(
            model="gemini-nano-banana-3-landscape", prompt="private", images=[b"private"],
        )
        with patch.object(routes, "generation_handler", handler):
            chunks = [chunk async for chunk in routes._iterate_openai_stream(request)]
        if client._make_text_request.await_count != 2:
            raise AssertionError("Expected exactly one generation and one lookup")
        # 실제 직렬화된 프런트엔드 요청에서 단일 이미지와 해상도 필드를 검증한다.
        form = parse_qs(client._make_text_request.await_args_list[0].kwargs["raw_body"])
        rpc, = json.loads(form["f.req"][0])[0]
        request, = json.loads(rpc[1])[1]
        if rpc[0] != "ogiZ0b" or type(request[17]) is not int or request[17] != 1:
            raise AssertionError("Expected explicit native 1K")
        pool.select_token.assert_awaited_once()
        manager.record_error.assert_not_awaited()
        handler.file_cache.download_and_cache.assert_not_awaited()
        if conn.request.called:
            conn.request.assert_called_once_with(
                "GET", "/image/" + OUTPUT + "?" + expected_query,
                headers={"Accept": "image/png,image/jpeg,image/webp,application/octet-stream;q=0.8",
                         "Referer": "https://flow.google.com/"},
            )
        if persist and conn.request.called:
            handler.file_cache._write_cached_content.assert_called_once()
        else:
            handler.file_cache._write_cached_content.assert_not_called()
        return chunks, conn.request.call_count, handler._log_request.await_args.args[3]


class DeliveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_native_1k_alias_preserves_both_observed_sizes(self):
        import base64
        import re
        for size in ((1376, 768), (2720, 1530)):
            with self.subTest(size=size):
                chunks, gets, _ = await synthetic_sse(image_record(), size=size)
                self.assertEqual(gets, 1)
                encoded = re.search(r"data:image/png;base64,([A-Za-z0-9+/=]+)", "".join(chunks))
                self.assertIsNotNone(encoded)
                with Image.open(io.BytesIO(base64.b64decode(encoded.group(1), validate=True))) as result:
                    result.load()
                    self.assertEqual((result.format, result.size), ("PNG", size))

    async def test_signed_metadata_preserves_exact_request_target(self):
        for query in (
            "Expires=123&KeyName=fixture-key&Signature=a+b%2Fc%3D",
            "Signature=private&Key-Pair-Id=fixture&Policy=abc_123",
            "X-Goog-Algorithm=fixture&X-Goog-Credential=id%2Fday&X-Goog-Signature=private",
        ):
            url = ORIGINAL.split("?")[0] + "?" + query
            chunks, gets, logged = await synthetic_sse(image_record(url), expected_query=query)
            self.assertEqual(gets, 1)
            self.assertIn("data:image/png;base64,iVBOR", "".join(chunks))
            self.assertNotIn(query, "".join(chunks) + json.dumps(logged))

    async def test_three_identical_slots_one_verified_download(self):
        for persist in (False, True):
            chunks, gets, logged = await synthetic_sse(image_record(), persist=persist)
            self.assertEqual(gets, 1)
            self.assertIn("/tmp/" if persist else "data:image/png;base64,iVBOR", "".join(chunks))
            self.assertNotIn("private", "".join(chunks))
            self.assertNotIn("signature", json.dumps(logged))

    async def test_no_completion_until_single_full_download(self):
        chunks, gets, logged = await synthetic_sse(image_record(), http_status=302)
        self.assertEqual(gets, 1)
        error = json.loads(chunks[-2][6:])["error"]
        self.assertEqual(error["status_code"], 409)
        self.assertEqual(error["code"], "outcome_unknown")
        self.assertEqual(error["cache"], {
            "stage": "redirect", "httpStatus": 302, "contentTypeClass": "image/jpeg",
            "decodedFormat": None, "width": None, "height": None, "redirectClass": "missing",
        })
        self.assertNotIn("private", json.dumps(logged))

    async def test_divergent_or_incomplete_records_stop_before_delivery(self):
        cases = [
            image_record(ORIGINAL.replace(OUTPUT, INPUT)),
            image_record(ORIGINAL.replace(OUTPUT, OUTPUT + "/preview")),
            image_record(ORIGINAL + "&size=256"),
            image_record(ORIGINAL + "&thumbnail=true"),
            image_record(ORIGINAL + "&Signature=second"),
            image_record(ORIGINAL.replace("signature=private", "sig=")),
            image_record(ORIGINAL + "&unknown"),
            image_record(ORIGINAL + "&signature=private"),
            image_record(ORIGINAL.replace("signature", "width")),
            image_record(ORIGINAL.replace("flow-content.google", "other.example")),
        ]
        for path, value in (
            ((0,), INPUT), ((1,), INPUT), ((2,), None), ((3,), "video"),
            ((5, 8), [1]), ((5, 8), [None]), ((5, 8), []), ((5, 8), 1),
            ((5, 8), [9]), ((5, 10), None), ((6, 0, 13), ORIGINAL + "2"),
            ((6, 5, 1), ORIGINAL.replace("signature", "sig")),
            ((6, 2), ORIGINAL), ((6, 3), CAP), ((6, 4), [None] * 4100),
            ((6, 3), ORIGINAL.replace("/image/", "/video/")),
        ):
            raw = image_record()
            target = raw
            for index in path[:-1]:
                target = target[index]
            target[path[-1]] = value
            cases.append(raw)
        for index, raw in enumerate(cases):
            with self.subTest(case=index):
                chunks, gets, logged = await synthetic_sse(raw)
                self.assertEqual(gets, 0)
                error = json.loads(chunks[-2][6:])["error"]
                self.assertEqual(error["status_code"], 409)
                self.assertEqual(error["code"], "outcome_unknown")
                self.assertNotIn("private", "".join(chunks))
                self.assertNotIn("signature", json.dumps(logged))

    async def test_only_test_contract_reaches_validated_cache(self):
        for persist in (False, True):
            chunks, gets, logged = await synthetic_sse(record(), persist=persist)
            self.assertEqual(gets, 1)
            self.assertIn("/tmp/" if persist else "data:image/png;base64,iVBOR", "".join(chunks))
            self.assertNotIn("private", "".join(chunks))
            self.assertNotIn("data:", json.dumps(logged))
            self.assertNotIn("signature", json.dumps(logged))
            self.assertNotIn(OUTPUT, json.dumps(logged))

    async def test_failed_download_has_no_remote_fallback(self):
        chunks, gets, logged = await synthetic_sse(record(), http_status=302)
        self.assertEqual(gets, 1)
        reply = json.loads(chunks[-2].removeprefix("data: "))
        self.assertEqual(reply["error"]["code"], "outcome_unknown")
        self.assertEqual(reply["error"]["status_code"], 409)
        self.assertNotIn("private", "".join(chunks))
        self.assertNotIn("signature", json.dumps(logged))

    async def test_unknown_is_409_in_handler_without_download(self):
        for status in (1, None):
            raw = record()
            raw[5][8] = [status]
            chunks, gets, logged = await synthetic_sse(raw)
            self.assertEqual(gets, 0)
            reply = json.loads(chunks[-2].removeprefix("data: "))
            self.assertEqual(reply["error"]["code"], "outcome_unknown")
            self.assertEqual(reply["error"]["status_code"], 409)
            self.assertEqual(reply["error"]["message"], logged["error"])
            self.assertNotIn("private", "".join(chunks))
            self.assertNotIn(OUTPUT, json.dumps(logged))
