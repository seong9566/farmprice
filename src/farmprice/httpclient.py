"""공통 HTTP 호출. 재시도와 키 마스킹을 담당한다."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlencode

import requests

SECRET_PARAMS = {"serviceKey", "p_cert_key", "apiKey"}
# URL 경로에 키가 들어가는 API(농림축산식품 공공데이터포털)용 자리표시
KEY_PLACEHOLDER = "{API_KEY}"


@dataclass
class Request:
    url: str
    params: dict[str, Any] = field(default_factory=dict)
    # 경로에 키가 들어가는 API는 url에 {API_KEY}를 두고 여기에 키를 넣는다.
    path_key: str | None = None

    def resolved_url(self) -> str:
        if self.path_key is None:
            return self.url
        return self.url.replace(KEY_PLACEHOLDER, self.path_key)

    def masked_params(self) -> dict[str, Any]:
        return {k: ("***" if k in SECRET_PARAMS and v else v) for k, v in self.params.items()}

    def display(self) -> str:
        return f"{self.url}?{urlencode(self.masked_params())}"


class ApiError(RuntimeError):
    pass


class ClientError(ApiError):
    """4xx 등 다시 시도해도 소용없는 오류 (키 오류, 없는 서비스 등)."""


def _gateway_error(resp: requests.Response) -> str:
    """공공데이터포털 게이트웨이 오류(OpenAPI_ServiceResponse)를 읽기 좋게 만든다."""
    try:
        header = resp.json()["OpenAPI_ServiceResponse"]["cmmMsgHeader"]
        return f"{header.get('errMsg')} ({header.get('returnAuthMsg')}, 코드 {header.get('returnReasonCode')})"
    except Exception:
        return resp.text[:300]


def fetch_json(
    req: Request,
    session: requests.Session | None = None,
    retries: int = 5,
    backoff: float = 1.0,
    timeout: float = 60.0,
) -> Any:
    """GET 요청 후 JSON을 돌려준다. 네트워크 오류와 5xx는 지수 백오프로 재시도."""
    s = session or requests.Session()
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            resp = s.get(req.resolved_url(), params=req.params, timeout=timeout)
            if resp.status_code >= 500:
                raise ApiError(f"{resp.status_code} from {req.display()}")
            if resp.status_code >= 400:
                raise ClientError(f"HTTP {resp.status_code}: {_gateway_error(resp)} ({req.display()})")
            try:
                return resp.json()
            except ValueError as exc:
                # 공공데이터포털은 키 오류 등을 XML로 돌려주는 경우가 있다.
                raise ClientError(
                    f"JSON이 아닌 응답: {resp.text[:300]!r} ({req.display()})"
                ) from exc
        except (requests.ConnectionError, requests.Timeout, ApiError) as exc:
            if isinstance(exc, ClientError):
                raise
            last_exc = exc
            if attempt < retries - 1:
                time.sleep(backoff * (2**attempt))
    raise ApiError(f"{retries}회 시도 후 실패: {req.display()}") from last_exc
