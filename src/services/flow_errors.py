"""검증 이미지 요청의 실패 계약.

진단에는 고정된 단계 이름, 허용한 오류 코드, 정수만 넣는다. 본문, URL, 헤더, 쿠키, ID, 예외 문구는 받지 않는다.
"""

import re
from typing import Any, Dict, List, Optional

from curl_cffi import CurlError

POLICY_CODES = frozenset({
    "PUBLIC_ERROR_UNSAFE_GENERATION",
    "PUBLIC_ERROR_PROMINENT_PEOPLE_FILTER_FAILED",
    "PUBLIC_ERROR_MINOR_DETECTED",
    "PUBLIC_ERROR_CHILD_SAFETY",
    "PUBLIC_ERROR_SEXUAL_CONTENT",
    "PUBLIC_ERROR_VIOLENCE",
    "PUBLIC_ERROR_HATE_SPEECH",
})
USER_QUOTA_CODE = "PUBLIC_ERROR_USER_QUOTA_REACHED"
DAILY_QUOTA_CODE = "PUBLIC_ERROR_PER_MODEL_DAILY_QUOTA_REACHED"
UNUSUAL_ACTIVITY_CODE = "PUBLIC_ERROR_UNUSUAL_ACTIVITY"
REFUSAL_CODES = POLICY_CODES | {USER_QUOTA_CODE, DAILY_QUOTA_CODE, UNUSUAL_ACTIVITY_CODE}

# 연결, DNS, TLS 단계의 실패. 요청마다 새 세션을 열기 때문에 본문을 보내기 전에 끝난다.
# 프록시 터널(97)이나 수신 오류(56)는 전송 여부를 알 수 없으므로 넣지 않는다.
NOT_SENT_CURL_CODES = frozenset({6, 7, 35})

_RPC_PHASES = {"ogiZ0b": "generate", "as29s": "lookup"}
STAGES = frozenset({
    *(f"{phase}_{step}" for phase in _RPC_PHASES.values()
      for step in ("bootstrap", "http", "transport", "challenge", "rejected", "response")),
    "generate_layout", "lookup_record", "result_processing", "image_delivery", "upsample_result",
    "pre_submission", "unclassified",
})


def _bounded(value: Any, low: int, high: int) -> Optional[int]:
    # bool은 int의 하위 타입이므로 따로 거른다.
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return int(value) if low <= value <= high else None


def _rpc_code(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    if value is None:
        return None
    if isinstance(value, str):
        if value in REFUSAL_CODES:
            return value
        value = int(value) if re.fullmatch(r"[0-9]{1,4}", value) else None
    # 긴 정수는 식별자일 수 있어 상태 코드 범위만 남긴다.
    number = _bounded(value, 0, 9999)
    return "unlisted" if number is None else number


def image_diagnostic(
    stage: str,
    *,
    http_status: Any = None,
    curl_code: Any = None,
    rpc_code: Any = None,
    elapsed_ms: Any = None,
) -> Dict[str, Any]:
    """다섯 개의 고정 필드만 반환한다. 범위를 벗어난 값은 버린다.

    elapsedMs는 RPC나 다운로드 단계에서는 해당 단계의 시간이고, 결과 검사 단계에서는 생성 호출을 시작한 뒤의 시간이다.
    """
    return {
        "stage": stage if isinstance(stage, str) and stage in STAGES else "unclassified",
        "httpStatus": _bounded(http_status, 100, 599),
        "curlCode": _bounded(curl_code, 1, 999),
        "rpcCode": _rpc_code(rpc_code),
        "elapsedMs": _bounded(elapsed_ms, 0, 86_400_000),
    }


class ImageResultError(RuntimeError):
    """생성 요청이 접수됐거나 접수 여부를 알 수 없다. 다시 제출하지 않는다."""

    outcome_unknown = True

    def __init__(self, message: str = "Image outcome unknown", diagnostic: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.diagnostic = diagnostic


class ImageRefusedError(RuntimeError):
    """Flow가 허용 목록의 코드로 생성을 명시적으로 거절했다."""

    def __init__(self, code: str, diagnostic: Dict[str, Any]):
        super().__init__(f"Flow refused the image request: {code}")
        self.code = code
        self.diagnostic = diagnostic


class ImageNotSentError(RuntimeError):
    """생성 요청 본문을 보내기 전에 실패했다."""

    def __init__(self, diagnostic: Dict[str, Any], *, token_fault: bool = False):
        super().__init__("Flow image request was not sent")
        self.diagnostic = diagnostic
        # 로그인 만료는 초기 페이지의 HTTP 상태나 누락된 메타데이터로 드러나므로 계정 오류로 센다.
        self.token_fault = token_fault


class GuardedTransportError(RuntimeError):
    """단일 전송의 HTTP 또는 연결 실패. 숫자 코드만 보관한다."""

    def __init__(self, *, http_status: Optional[int] = None, curl_code: Optional[int] = None):
        super().__init__("Flow image request failed")
        self.http_status = http_status
        self.curl_code = curl_code


def as_transport_error(exc: Exception) -> GuardedTransportError:
    if isinstance(exc, GuardedTransportError):
        return exc
    return GuardedTransportError(curl_code=exc.code if isinstance(exc, CurlError) else None)


def _code_strings(value: Any) -> List[str]:
    if isinstance(value, str):
        return [value] if value.startswith(("PUBLIC_ERROR_", "ERROR_")) else []
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, (list, tuple)):
        return [code for item in value for code in _code_strings(item)]
    return []


def explicit_image_refusal(frames: List[List[Any]], rpc_id: str) -> Optional[str]:
    """응답이 생성 거절 하나만 담고 있을 때만 그 코드를 반환한다.

    결과나 다른 행이 함께 있으면 이미지가 만들어졌을 수 있으므로 None을 반환한다. di, af.httprm 같은 봉투 행은 세지 않는다.
    """
    rows = [
        item for frame in frames for item in frame
        if isinstance(item, list) and item and item[0] in ("wrb.fr", "er")
    ]
    if rpc_id != "ogiZ0b" or len(rows) != 1:
        return None
    row = rows[0]
    if len(row) < 6 or row[:2] != ["wrb.fr", rpc_id] or row[2] is not None:
        return None
    codes = set(_code_strings(row[5]))
    return codes.pop() if len(codes) == 1 and codes <= REFUSAL_CODES else None


def guarded_image_failure(
    rpc_id: str, step: str, exc: Exception, elapsed_ms: int, refusal: Optional[str] = None
) -> RuntimeError:
    """단일 전송 RPC의 실패를 거절, 미전송, 결과 불명 중 하나로 바꾼다. 원래 예외는 연결하지 않는다."""
    network = isinstance(exc, (GuardedTransportError, CurlError, OSError))
    transport = as_transport_error(exc)
    phase = _RPC_PHASES.get(rpc_id)
    kind = "http" if step == "transport" and transport.http_status is not None else step
    diagnostic = image_diagnostic(
        f"{phase}_{kind}",
        http_status=transport.http_status,
        curl_code=transport.curl_code,
        rpc_code=refusal or getattr(exc, "rpc_code", None),
        elapsed_ms=elapsed_ms,
    )
    if phase == "generate":
        if refusal:
            return ImageRefusedError(refusal, diagnostic)
        if step == "bootstrap":
            return ImageNotSentError(
                diagnostic, token_fault=not network or transport.http_status is not None
            )
        if step == "transport" and transport.curl_code in NOT_SENT_CURL_CODES:
            return ImageNotSentError(diagnostic)
    return ImageResultError(diagnostic=diagnostic)
