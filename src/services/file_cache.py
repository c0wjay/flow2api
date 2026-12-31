"""File caching service"""

import os
import re
import base64
import io
import secrets
import ssl
import socket
from http.client import HTTPSConnection
import asyncio
import hashlib
import time
import mimetypes
from pathlib import Path
from typing import Optional, Dict, Any
from datetime import datetime, timedelta
from urllib.parse import unquote_to_bytes, urlparse
from curl_cffi.requests import AsyncSession
from ..core.config import config
from ..core.logger import debug_logger


_MAX_IMAGE_BYTES = 24 * 1024 * 1024
# 1:1 4K 이미지는 1,670만 픽셀이라 PNG로는 24 MiB를 넘을 수 있다.
_MAX_4K_IMAGE_BYTES = 64 * 1024 * 1024
_IMAGE_ORIGIN = "flow-content.google"
_IMAGE_RATIOS = {
    "IMAGE_ASPECT_RATIO_LANDSCAPE": 16 / 9,
    "IMAGE_ASPECT_RATIO_PORTRAIT": 9 / 16,
    "IMAGE_ASPECT_RATIO_SQUARE": 1.0,
    "IMAGE_ASPECT_RATIO_LANDSCAPE_FOUR_THREE": 4 / 3,
    "IMAGE_ASPECT_RATIO_PORTRAIT_THREE_FOUR": 3 / 4,
    "IMAGE_ASPECT_RATIO_PORTRAIT_TWO_THREE": 2 / 3,
    "IMAGE_ASPECT_RATIO_LANDSCAPE_THREE_TWO": 3 / 2,
    "IMAGE_ASPECT_RATIO_PORTRAIT_FOUR_FIVE": 4 / 5,
    "IMAGE_ASPECT_RATIO_LANDSCAPE_FIVE_FOUR": 5 / 4,
    "IMAGE_ASPECT_RATIO_ULTRAWIDE": 21 / 9,
    "IMAGE_ASPECT_RATIO_PORTRAIT_ONE_FOUR": 1 / 4,
    "IMAGE_ASPECT_RATIO_LANDSCAPE_FOUR_ONE": 4.0,
    "IMAGE_ASPECT_RATIO_PORTRAIT_ONE_EIGHT": 1 / 8,
    "IMAGE_ASPECT_RATIO_LANDSCAPE_EIGHT_ONE": 8.0,
}
# 한 변 기준의 하한은 처음 지원한 다섯 비율에만 맞는다. 8:1의 1K 출력은 2816x352다.
_EDGE_FLOOR_ASPECTS = frozenset(list(_IMAGE_RATIOS)[:5])
# 등급별 (변 길이 배율, 최대 픽셀 수, 나머지 비율의 최소 픽셀 수).
# 나머지 비율에서 Flow 확대기의 실제 4K 크기는 확인되지 않아 4K도 2K 하한을 쓴다.
_IMAGE_TIERS = {
    "1K": (1, 5_308_416, 491_520),
    "2K": (2, 9_437_184, 1_966_080),
    "4K": (4, 24_000_000, 1_966_080),
}


def signed_image_location(url: str):
    if (not isinstance(url, str) or len(url) > 16384 or not url.isascii()
            or any(ord(c) <= 32 or ord(c) == 127 for c in url)
            or any(c in url for c in ("\\", "#"))):
        raise ValueError
    parsed = urlparse(url)
    if (parsed.scheme != "https" or parsed.netloc != _IMAGE_ORIGIN or parsed.params or not parsed.query
            or not parsed.path.startswith("/image/") or len(parsed.path) <= 7
            or any(part in ("", ".", "..") for part in parsed.path.split("/")[2:])
            or "%" in parsed.path):
        raise ValueError
    return parsed


_SIGNATURE_FIELDS = frozenset({"signature", "sig", "x-goog-signature"})
_SIGNING_METADATA = frozenset({
    "expires", "keyname", "keyid", "key-id", "key-pair-id", "policy", "googleaccessid",
    "x-goog-algorithm", "x-goog-credential", "x-goog-date", "x-goog-expires",
    "x-goog-signedheaders", "x-goog-security-token", "x-goog-keyname",
    "x-goog-key-id", "x-goog-user-project", "generation", "authuser",
})


def original_image_query(parsed) -> bool:
    # CDN 키 식별자는 서명과 함께 올 수 있다. 원본 크기를 바꾸는 옵션과 알 수 없는 키는 거부한다.
    # 검증 과정에서 원문 인코딩, 순서, 서명의 '+'를 변경하지 않는다.
    if parsed.query.count("&") >= 16:
        return False
    keys = set()
    for field in parsed.query.split("&"):
        key, _, raw = field.partition("=")
        key = key.lower()
        if (key in keys or not raw or key not in _SIGNATURE_FIELDS | _SIGNING_METADATA
                or re.search(r"%(?![0-9a-fA-F]{2})", raw)):
            return False
        value = unquote_to_bytes(raw)
        if any(c < 33 or c > 126 or c in b"&;#?\\%" for c in value):
            return False
        keys.add(key)
    return len(keys & _SIGNATURE_FIELDS) == 1


_IMAGE_FORMATS = {"image/png": "PNG", "image/jpeg": "JPEG", "image/webp": "WEBP"}
_BINARY_MIME = "application/octet-stream"


class ImageCacheError(ValueError):
    outcome_unknown = True

    def __init__(self, diagnostic, elapsed_ms=None):
        super().__init__("Image cache verification failed")
        self.diagnostic = diagnostic.copy()
        self.elapsed_ms = elapsed_ms
        self.stage = "image_delivery"


def _redirect_class(headers):
    locations = headers.get_all("Location", [])
    if not locations:
        return "missing"
    if len(locations) != 1 or len(locations[0]) > 16384:
        return "invalid"
    try:
        target = urlparse(locations[0])
    except ValueError:
        return "invalid"
    if not target.netloc and not target.scheme:
        return "relative"
    if target.scheme == "https" and target.netloc == _IMAGE_ORIGIN:
        return "same_origin"
    return "other"


def _read_signed_image(url: str, aspect: str, resolution: str, diag: dict) -> bytes:
    # 진단에는 고정된 단계, 분류, 숫자만 넣는다. 원문 URL과 예외 메시지는 제외한다.
    diag["stage"] = "decoder_import"
    from PIL import Image

    diag["stage"] = "origin"
    parsed = signed_image_location(url)
    diag["stage"] = "signed_query"
    if not original_image_query(parsed):
        raise ValueError
    diag["stage"] = "request_shape"
    ratio = _IMAGE_RATIOS[aspect]
    # 요청 등급은 출력 픽셀 수와 일치하지 않을 수 있다. 실제 크기를 검증하고 보존한다.
    scale, max_pixels, min_pixels = _IMAGE_TIERS[resolution]
    max_bytes = _MAX_4K_IMAGE_BYTES if resolution == "4K" else _MAX_IMAGE_BYTES
    target = parsed.path + "?" + parsed.query
    diag["stage"] = "tls_context"
    connection = HTTPSConnection(_IMAGE_ORIGIN, timeout=12, context=ssl.create_default_context())
    try:
        diag["stage"] = "request"
        connection.request("GET", target, headers={
            "Accept": "image/png,image/jpeg,image/webp,application/octet-stream;q=0.8",
            "Referer": "https://flow.google.com/",
        })
        diag["stage"] = "response"
        with connection.getresponse() as response:
            headers = response.headers
            status = response.status
            diag["httpStatus"] = status if type(status) is int and 100 <= status <= 599 else None
            mime = headers.get_content_type()
            fmt = _IMAGE_FORMATS.get(mime)
            diag["contentTypeClass"] = (
                "missing" if "Content-Type" not in headers else
                mime if fmt or mime in (_BINARY_MIME, "text/html", "application/json") else "other"
            )
            if 300 <= status < 400:
                diag.update(stage="redirect", redirectClass=_redirect_class(headers))
                raise ValueError
            diag["stage"] = "http_status"
            if status != 200:
                raise ValueError
            diag["stage"] = "content_type"
            if len(headers.get_all("Content-Type", [])) != 1 or (not fmt and mime != _BINARY_MIME):
                raise ValueError
            diag["stage"] = "content_encoding"
            encodings = [v.strip().lower() for v in headers.get_all("Content-Encoding", [])]
            if encodings not in ([], ["identity"]):
                raise ValueError
            diag["stage"] = "framing"
            lengths = headers.get_all("Content-Length", [])
            transfer = [v.strip().lower() for v in headers.get_all("Transfer-Encoding", [])]
            if ("Content-Range" in headers or transfer not in ([], ["chunked"])
                    or (transfer and lengths) or len(lengths) > 1):
                raise ValueError
            diag["stage"] = "declared_length"
            if lengths and (not lengths[0].isdigit() or not 0 < int(lengths[0]) <= max_bytes):
                raise ValueError
            data = io.BytesIO()
            deadline = time.monotonic() + 30
            diag["stage"] = "body_read"
            while True:
                chunk = response.read1(min(65536, max_bytes + 1 - data.tell()))
                if time.monotonic() > deadline:
                    raise TimeoutError
                if data.tell() + len(chunk) > max_bytes:
                    diag["stage"] = "byte_cap"
                    raise ValueError
                if not chunk:
                    break
                data.write(chunk)
            if not data.tell() or (lengths and data.tell() != int(lengths[0])):
                diag["stage"] = "body_length"
                raise ValueError
    finally:
        connection.close()

    # 일반 바이너리 응답은 허용한 세 디코더로만 식별한다. 명시된 이미지 형식은 반드시 일치해야 한다.
    diag["stage"] = "identify"
    data.seek(0)
    with Image.open(data, formats=list(_IMAGE_FORMATS.values())) as image:
        w, h = image.size
        detected = image.format
        diag.update(decodedFormat=detected if detected in _IMAGE_FORMATS.values() else "other",
                    width=w, height=h, stage="format_match")
        if detected not in _IMAGE_FORMATS.values() or (fmt and detected != fmt):
            raise ValueError
        diag["stage"] = "dimensions"
        too_small = (
            min(w, h) < 512 * scale or max(w, h) < 960 * scale
            if aspect in _EDGE_FLOOR_ASPECTS else w * h < min_pixels
        )
        if too_small or w * h > max_pixels:
            raise ValueError
        diag["stage"] = "aspect"
        if abs(w / h / ratio - 1) > 0.05:
            raise ValueError
        diag["stage"] = "frame_count"
        if getattr(image, "n_frames", 1) != 1:
            raise ValueError
        diag["stage"] = "verify"
        image.verify()
    diag["stage"] = "decode"
    data.seek(0)
    with Image.open(data, formats=[detected]) as image:
        image.load()
        pixels = image.convert("RGBA" if image.has_transparency_data else "RGB")
        pixels.info.clear()
        diag["stage"] = "encode_png"
        output = io.BytesIO()
        pixels.save(output, format="PNG")
        diag["stage"] = "png_cap"
        if output.tell() > max_bytes:
            raise ValueError
        return output.getvalue()


class FileCache:
    """File caching service for videos"""

    def __init__(
        self,
        cache_dir: str = "tmp",
        default_timeout: int = 7200,
        proxy_manager=None,
        flow_client=None,
    ):
        """
        Initialize file cache

        Args:
            cache_dir: Cache directory path
            default_timeout: Default cache timeout in seconds (default: 2 hours)
            proxy_manager: ProxyManager instance for downloading files
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        self.default_timeout = max(0, int(default_timeout))
        self.proxy_manager = proxy_manager
        self.flow_client = flow_client
        self._cleanup_task = None
        self._download_locks: Dict[str, asyncio.Lock] = {}
        self._download_lock_waiters: Dict[str, int] = {}
        self._http_session: Optional[AsyncSession] = None
        self._http_session_loop: Optional[asyncio.AbstractEventLoop] = None

    def _get_http_session(self) -> AsyncSession:
        loop = asyncio.get_running_loop()
        if self._http_session is None or self._http_session_loop is not loop:
            self._http_session = AsyncSession()
            self._http_session_loop = loop
        return self._http_session

    async def close(self) -> None:
        session = self._http_session
        loop = self._http_session_loop
        self._http_session = None
        self._http_session_loop = None
        if session is None:
            return
        try:
            current_loop = asyncio.get_running_loop()
        except RuntimeError:
            current_loop = None
        if current_loop is not None and loop is current_loop:
            try:
                await session.close()
            except Exception:
                pass

    def _is_cleanup_disabled(self) -> bool:
        return self.default_timeout <= 0

    def _get_request_fingerprint(self) -> Optional[Dict[str, Any]]:
        """读取当前请求链路里绑定的浏览器指纹。"""
        if not self.flow_client or not hasattr(
            self.flow_client, "get_request_fingerprint"
        ):
            return None

        try:
            fingerprint = self.flow_client.get_request_fingerprint()
            if isinstance(fingerprint, dict) and fingerprint:
                return fingerprint
        except Exception as e:
            debug_logger.log_warning(f"Get request fingerprint failed: {str(e)}")

        return None

    async def _resolve_download_proxy(
        self,
        media_type: str,
        fingerprint: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """根据媒体类型解析下载代理地址。"""
        if isinstance(fingerprint, dict):
            fingerprint_proxy = str(fingerprint.get("proxy_url") or "").strip()
            if fingerprint_proxy:
                return fingerprint_proxy

        if not self.proxy_manager:
            return None

        try:
            # 媒体下载（图片/视频）优先使用独立的上传/下载代理
            if media_type in ("image", "video") and hasattr(
                self.proxy_manager, "get_media_proxy_url"
            ):
                return await self.proxy_manager.get_media_proxy_url()

            # 其他下载走请求代理
            if hasattr(self.proxy_manager, "get_request_proxy_url"):
                return await self.proxy_manager.get_request_proxy_url()

            # 向后兼容旧实现
            if hasattr(self.proxy_manager, "get_proxy_url"):
                return await self.proxy_manager.get_proxy_url()
        except Exception as e:
            debug_logger.log_warning(f"Resolve download proxy failed: {str(e)}")

        return None

    def _guess_extension(self, url: str, media_type: str) -> str:
        """尽量保留原始扩展名，未知时回退到默认值。"""
        path = urlparse(url).path or ""
        guessed, _ = mimetypes.guess_type(path)
        suffix = Path(path).suffix.lower()

        if media_type == "video":
            if suffix in {".mp4", ".mov", ".webm", ".mkv", ".m4v"}:
                return suffix
            if guessed == "video/webm":
                return ".webm"
            if guessed == "video/quicktime":
                return ".mov"
            return ".mp4"

        if media_type == "image":
            if suffix in {".png", ".jpg", ".jpeg", ".webp", ".gif", ".avif", ".bmp"}:
                return suffix
            if guessed == "image/png":
                return ".png"
            if guessed == "image/webp":
                return ".webp"
            if guessed == "image/gif":
                return ".gif"
            if guessed == "image/avif":
                return ".avif"
            if guessed == "image/bmp":
                return ".bmp"
            return ".jpg"

        return suffix

    def _build_download_headers(
        self,
        media_type: str,
        fingerprint: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, str]:
        """构建媒体下载请求头，优先复用当前打码浏览器指纹。"""
        headers = {
            "Accept": (
                "image/avif,image/webp,image/apng,image/svg+xml,image/*,*/*;q=0.8"
                if media_type == "image"
                else "*/*"
            ),
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
            "Accept-Encoding": "gzip, deflate, br",
            "Connection": "keep-alive",
            "Referer": "https://flow.google.com/",
            "Sec-Fetch-Site": "same-origin",
            "Sec-Fetch-Mode": "cors",
        }

        if media_type == "image":
            headers["Sec-Fetch-Dest"] = "image"
        else:
            headers["Sec-Fetch-Dest"] = "video"

        if isinstance(fingerprint, dict):
            if fingerprint.get("user_agent"):
                headers["User-Agent"] = str(fingerprint["user_agent"])
            if fingerprint.get("accept_language"):
                headers["Accept-Language"] = str(fingerprint["accept_language"])
            if fingerprint.get("sec_ch_ua"):
                headers["sec-ch-ua"] = str(fingerprint["sec_ch_ua"])
            if fingerprint.get("sec_ch_ua_mobile"):
                headers["sec-ch-ua-mobile"] = str(fingerprint["sec_ch_ua_mobile"])
            if fingerprint.get("sec_ch_ua_platform"):
                headers["sec-ch-ua-platform"] = str(fingerprint["sec_ch_ua_platform"])

        headers.setdefault(
            "User-Agent",
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        )
        return headers

    def _write_cached_content(self, file_path: Path, content: bytes):
        """先写临时文件，再原子替换，避免并发读到半截文件。"""
        temp_path = file_path.with_suffix(f"{file_path.suffix}.part")
        try:
            with open(temp_path, "wb") as f:
                f.write(content)
            temp_path.replace(file_path)
        finally:
            if temp_path.exists():
                try:
                    temp_path.unlink()
                except Exception:
                    pass

    async def start_cleanup_task(self):
        """Start background cleanup task"""
        if self._is_cleanup_disabled():
            debug_logger.log_info(
                "Cache cleanup disabled (timeout <= 0), skip starting cleanup task"
            )
            return False
        if self._cleanup_task is None or self._cleanup_task.done():
            self._cleanup_task = asyncio.create_task(self._cleanup_loop())
            return True
        return True

    async def stop_cleanup_task(self):
        """Stop background cleanup task"""
        if self._cleanup_task:
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass
            self._cleanup_task = None

    async def refresh_cleanup_task(self) -> bool:
        """Apply the latest timeout setting to the cleanup background task."""
        if self._is_cleanup_disabled():
            await self.stop_cleanup_task()
            return False
        return await self.start_cleanup_task()

    async def _cleanup_loop(self):
        """Background task to clean up expired files"""
        while True:
            try:
                await asyncio.sleep(300)  # Check every 5 minutes
                await self._cleanup_expired_files()
            except asyncio.CancelledError:
                break
            except Exception as e:
                debug_logger.log_error(
                    error_message=f"Cleanup task error: {str(e)}",
                    status_code=0,
                    response_text="",
                )

    async def _cleanup_expired_files(self):
        """Remove expired cache files"""
        try:
            timeout = self.get_timeout()
            if timeout <= 0:
                return

            def _scan_and_remove() -> int:
                current_time = time.time()
                removed = 0
                for file_path in self.cache_dir.iterdir():
                    cur_timeout = self.get_timeout()
                    if cur_timeout <= 0:
                        break
                    if file_path.is_file():
                        if current_time - file_path.stat().st_mtime > cur_timeout:
                            try:
                                file_path.unlink()
                                removed += 1
                            except Exception:
                                pass
                return removed

            removed_count = await asyncio.to_thread(_scan_and_remove)
            if removed_count > 0:
                debug_logger.log_info(
                    f"Cleanup: removed {removed_count} expired cache files"
                )

        except Exception as e:
            debug_logger.log_error(
                error_message=f"Failed to cleanup expired files: {str(e)}",
                status_code=0,
                response_text="",
            )

    def _generate_cache_filename(self, url: str, media_type: str) -> str:
        """Generate unique filename for cached file"""
        # Use URL hash as filename
        url_hash = hashlib.md5(url.encode()).hexdigest()
        ext = self._guess_extension(url, media_type)

        return f"{url_hash}{ext}"

    def _normalize_cache_error(self, error: Exception) -> str:
        """整理缓存错误，避免将底层命令异常直接暴露给用户。"""
        if isinstance(error, FileNotFoundError):
            missing_name = Path(getattr(error, "filename", "") or "curl").name or "curl"
            return f"本机未安装 {missing_name}"

        message = str(error or "").strip()
        if not message:
            return "未知错误"

        if message.startswith("Failed to cache file:"):
            message = message.split(":", 1)[1].strip() or "未知错误"

        return message

    async def cache_signed_image(
        self, url: str, aspect: str, resolution: str, *, persist: bool
    ) -> str:
        diag = dict(stage="start", httpStatus=None, contentTypeClass="unknown",
                    decodedFormat=None, width=None, height=None, redirectClass="none")
        started_at = time.monotonic()
        try:
            content = await asyncio.wait_for(
                asyncio.to_thread(_read_signed_image, url, aspect, resolution, diag), timeout=50
            )
            if not persist:
                diag["stage"] = "inline_png"
                return "data:image/png;base64," + base64.b64encode(content).decode("ascii")
            diag["stage"] = "write_png"
            filename = secrets.token_hex(24) + ".png"
            await asyncio.to_thread(self._write_cached_content, self.cache_dir / filename, content)
            return filename
        except ssl.SSLCertVerificationError:
            diag["stage"] = "tls_certificate"
        except ssl.SSLError:
            diag["stage"] = "tls_transport"
        except socket.gaierror:
            diag["stage"] = "dns"
        except TimeoutError:
            diag = dict(diag, stage="timeout")
        except ConnectionError:
            diag["stage"] = "connection"
        except Exception:
            pass
        raise ImageCacheError(diag, int((time.monotonic() - started_at) * 1000)) from None

    async def download_and_cache(self, url: str, media_type: str) -> str:
        """
        Download file from URL and cache it locally

        Args:
            url: File URL to download
            media_type: 'image' or 'video'

        Returns:
            Local cache filename
        """
        if str(url or "").startswith("data:"):
            header, _, b64_payload = str(url).partition(",")
            if ";base64" in header.lower() and b64_payload:
                if media_type == "video":
                    return await self.cache_base64_video(b64_payload)
                return await self.cache_base64_image(b64_payload)

        filename = self._generate_cache_filename(url, media_type)
        file_path = self.cache_dir / filename
        download_lock = self._download_locks.setdefault(filename, asyncio.Lock())
        self._download_lock_waiters[filename] = (
            self._download_lock_waiters.get(filename, 0) + 1
        )

        try:
            async with download_lock:
                # Check if already cached and not expired
                if file_path.exists():
                    if self._is_cleanup_disabled():
                        return filename
                    file_age = time.time() - file_path.stat().st_mtime
                    if file_age < self.default_timeout:
                        debug_logger.log_info(f"Cache hit: {filename}")
                        return filename
                    try:
                        file_path.unlink()
                    except Exception:
                        pass

                # Download file
                debug_logger.log_info(f"Downloading file from: {url}")

                fingerprint = self._get_request_fingerprint()
                proxy_url = await self._resolve_download_proxy(
                    media_type, fingerprint=fingerprint
                )
                headers = self._build_download_headers(media_type, fingerprint=fingerprint)

                # Try method 1: pooled curl_cffi AsyncSession
                try:
                    session = self._get_http_session()
                    response = await session.get(
                        url,
                        timeout=60,
                        proxy=proxy_url,
                        headers=headers,
                        impersonate="chrome120",
                        verify=False,
                    )

                    if response.status_code == 200 and response.content:
                        content_bytes = response.content
                        await asyncio.to_thread(
                            self._write_cached_content, file_path, content_bytes
                        )
                        debug_logger.log_info(
                            f"File cached (curl_cffi): {filename} ({len(content_bytes)} bytes)"
                        )
                        return filename
                    debug_logger.log_warning(
                        f"curl_cffi failed with HTTP {response.status_code}, trying wget..."
                    )

                except Exception as e:
                    debug_logger.log_warning(f"curl_cffi failed: {str(e)}, trying wget...")

                # Try method 2: wget command (thread-offloaded)
                try:
                    import subprocess

                    wget_cmd = [
                        "wget",
                        "-q",
                        "-O",
                        str(file_path),
                        "--timeout=60",
                        "--tries=3",
                        f"--user-agent={headers.get('User-Agent', '')}",
                        f"--header=Accept: {headers.get('Accept', '*/*')}",
                        f"--header=Accept-Language: {headers.get('Accept-Language', 'zh-CN,zh;q=0.9,en;q=0.8')}",
                        f"--header=Connection: {headers.get('Connection', 'keep-alive')}",
                        f"--header=Referer: {headers.get('Referer', 'https://flow.google.com/')}",
                    ]

                    if "sec-ch-ua" in headers:
                        wget_cmd.append(f"--header=sec-ch-ua: {headers['sec-ch-ua']}")
                    if "sec-ch-ua-mobile" in headers:
                        wget_cmd.append(
                            f"--header=sec-ch-ua-mobile: {headers['sec-ch-ua-mobile']}"
                        )
                    if "sec-ch-ua-platform" in headers:
                        wget_cmd.append(
                            f"--header=sec-ch-ua-platform: {headers['sec-ch-ua-platform']}"
                        )

                    if proxy_url:
                        env = os.environ.copy()
                        env["http_proxy"] = proxy_url
                        env["https_proxy"] = proxy_url
                    else:
                        env = None

                    wget_cmd.append(url)
                    result = await asyncio.to_thread(
                        subprocess.run, wget_cmd, capture_output=True, timeout=90, env=env
                    )

                    if result.returncode == 0 and file_path.exists():
                        file_size = file_path.stat().st_size
                        if file_size > 0:
                            debug_logger.log_info(
                                f"File cached (wget): {filename} ({file_size} bytes)"
                            )
                            return filename
                        raise Exception("Downloaded file is empty")

                    error_msg = (
                        result.stderr.decode("utf-8", errors="ignore")
                        if result.stderr
                        else "Unknown error"
                    )
                    debug_logger.log_warning(f"wget failed: {error_msg}, trying curl...")

                except FileNotFoundError:
                    debug_logger.log_warning("wget not found, trying curl...")
                except Exception as e:
                    debug_logger.log_warning(f"wget failed: {str(e)}, trying curl...")

                # Try method 3: system curl command (thread-offloaded)
                try:
                    import subprocess

                    curl_cmd = [
                        "curl",
                        "-L",
                        "-s",
                        "-o",
                        str(file_path),
                        "--max-time",
                        "60",
                        "-H",
                        f"Accept: {headers.get('Accept', '*/*')}",
                        "-H",
                        f"Accept-Language: {headers.get('Accept-Language', 'zh-CN,zh;q=0.9,en;q=0.8')}",
                        "-H",
                        f"Connection: {headers.get('Connection', 'keep-alive')}",
                        "-H",
                        f"Referer: {headers.get('Referer', 'https://flow.google.com/')}",
                        "-A",
                        headers.get("User-Agent", ""),
                    ]

                    if "sec-ch-ua" in headers:
                        curl_cmd.extend(["-H", f"sec-ch-ua: {headers['sec-ch-ua']}"])
                    if "sec-ch-ua-mobile" in headers:
                        curl_cmd.extend(
                            ["-H", f"sec-ch-ua-mobile: {headers['sec-ch-ua-mobile']}"]
                        )
                    if "sec-ch-ua-platform" in headers:
                        curl_cmd.extend(
                            ["-H", f"sec-ch-ua-platform: {headers['sec-ch-ua-platform']}"]
                        )
                    if proxy_url:
                        curl_cmd.extend(["-x", proxy_url])

                    curl_cmd.append(url)
                    result = await asyncio.to_thread(
                        subprocess.run, curl_cmd, capture_output=True, timeout=90
                    )

                    if result.returncode == 0 and file_path.exists():
                        file_size = file_path.stat().st_size
                        if file_size > 0:
                            debug_logger.log_info(
                                f"File cached (curl): {filename} ({file_size} bytes)"
                            )
                            return filename
                        raise Exception("Downloaded file is empty")

                    error_msg = (
                        result.stderr.decode("utf-8", errors="ignore")
                        if result.stderr
                        else "Unknown error"
                    )
                    raise Exception(f"curl command failed: {error_msg}")

                except FileNotFoundError as e:
                    normalized_error = self._normalize_cache_error(e)
                    debug_logger.log_error(
                        error_message=f"Failed to download file: {str(e)}",
                        status_code=0,
                        response_text=str(e),
                    )
                    raise Exception(normalized_error) from e
                except Exception as e:
                    normalized_error = self._normalize_cache_error(e)
                    debug_logger.log_error(
                        error_message=f"Failed to download file: {str(e)}",
                        status_code=0,
                        response_text=str(e),
                    )
                    raise Exception(normalized_error) from e
        finally:
            remaining = self._download_lock_waiters.get(filename, 1) - 1
            if remaining <= 0:
                self._download_lock_waiters.pop(filename, None)
                self._download_locks.pop(filename, None)
            else:
                self._download_lock_waiters[filename] = remaining

    async def cache_base64_video(self, base64_data: str) -> str:
        """Cache base64 encoded video data to local file

        Args:
            base64_data: Base64 encoded video data (without data:video/... prefix)

        Returns:
            Local cache filename
        """
        import base64 as _b64
        import uuid as _uuid

        unique_id = hashlib.md5(f"{_uuid.uuid4()}{time.time()}".encode()).hexdigest()
        filename = f"{unique_id}.mp4"
        file_path = self.cache_dir / filename

        try:
            def _decode_and_write() -> int:
                video_data = _b64.b64decode(base64_data)
                self._write_cached_content(file_path, video_data)
                return len(video_data)

            written_len = await asyncio.to_thread(_decode_and_write)
            debug_logger.log_info(
                f"Base64 video cached: {filename} ({written_len} bytes)"
            )
            return filename
        except Exception as e:
            debug_logger.log_error(
                error_message=f"Failed to cache base64 video: {str(e)}",
                status_code=0,
                response_text="",
            )
            raise Exception(f"Failed to cache base64 video: {str(e)}")

    async def cache_base64_image(self, base64_data: str, resolution: str = "") -> str:
        """
        Cache base64 encoded image data to local file

        Args:
            base64_data: Base64 encoded image data (without data:image/... prefix)
            resolution: Resolution info for filename (e.g., "4K", "2K")

        Returns:
            Local cache filename
        """
        import base64
        import uuid

        # Generate unique filename
        unique_id = hashlib.md5(f"{uuid.uuid4()}{time.time()}".encode()).hexdigest()
        suffix = f"_{resolution}" if resolution else ""
        filename = f"{unique_id}{suffix}.jpg"
        file_path = self.cache_dir / filename

        try:
            def _decode_and_write() -> int:
                image_data = base64.b64decode(base64_data)
                self._write_cached_content(file_path, image_data)
                return len(image_data)

            written_len = await asyncio.to_thread(_decode_and_write)
            debug_logger.log_info(
                f"Base64 image cached: {filename} ({written_len} bytes)"
            )
            return filename
        except Exception as e:
            debug_logger.log_error(
                error_message=f"Failed to cache base64 image: {str(e)}",
                status_code=0,
                response_text="",
            )
            raise Exception(f"Failed to cache base64 image: {str(e)}")

    def get_cache_path(self, filename: str) -> Path:
        """Get full path to cached file"""
        return self.cache_dir / filename

    def set_timeout(self, timeout: int):
        """Set cache timeout in seconds"""
        self.default_timeout = max(0, int(timeout))
        debug_logger.log_info(f"Cache timeout updated to {timeout} seconds")

    def get_timeout(self) -> int:
        """Get current cache timeout"""
        return self.default_timeout

    async def clear_all(self):
        """Clear all cached files"""
        try:
            removed_count = 0
            for file_path in self.cache_dir.iterdir():
                if file_path.is_file():
                    try:
                        file_path.unlink()
                        removed_count += 1
                    except Exception:
                        pass

            debug_logger.log_info(f"Cache cleared: removed {removed_count} files")
            return removed_count

        except Exception as e:
            debug_logger.log_error(
                error_message=f"Failed to clear cache: {str(e)}",
                status_code=0,
                response_text="",
            )
            raise
