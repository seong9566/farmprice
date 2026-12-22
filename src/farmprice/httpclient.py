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


def xml_to_dict(text: str) -> Any:
    """XML 응답을 dict로 바꾼다. 같은 이름 자식이 여럿이면 리스트가 된다."""
    import xml.etree.ElementTree as ET

    def conv(el: "ET.Element") -> Any:
        children = list(el)
        if not children:
            return (el.text or "").strip()
        out: dict[str, Any] = {}
        for ch in children:
            v = conv(ch)
            if ch.tag in out:
                if not isinstance(out[ch.tag], list):
                    out[ch.tag] = [out[ch.tag]]
                out[ch.tag].append(v)
            else:
                out[ch.tag] = v
        return out

    root = ET.fromstring(text)
    return {root.tag: conv(root)}


def fetch_json(
    req: Request,
    session: requests.Session | None = None,
    retries: int = 8,
    backoff: float = 1.0,
    timeout: float = 60.0,
    xml: bool = False,
) -> Any:
    """GET 요청 후 JSON(xml=True면 XML을 dict로 바꾼 것)을 돌려준다.
    네트워크 오류와 5xx는 지수 백오프로 재시도."""
    s = session or requests.Session()
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            resp = s.get(req.resolved_url(), params=req.params, timeout=timeout)
            if resp.status_code >= 500:
                raise ApiError(f"{resp.status_code} from {req.display()}")
            if resp.status_code >= 400:
                raise ClientError(f"HTTP {resp.status_code}: {_gateway_error(resp)} ({req.display()})")
            if xml:
                try:
                    payload = xml_to_dict(resp.text)
                except Exception as exc:
                    raise ClientError(f"XML이 아닌 응답: {resp.text[:300]!r} ({req.display()})") from exc
                if "OpenAPI_ServiceResponse" in payload:  # 게이트웨이 오류가 200으로 오는 경우
                    h = payload["OpenAPI_ServiceResponse"].get("cmmMsgHeader", {})
                    raise ClientError(f"{h.get('errMsg')} ({h.get('returnAuthMsg')}) ({req.display()})")
                return payload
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
                time.sleep(min(backoff * (2**attempt), 15))
    raise ApiError(f"{retries}회 시도 후 실패: {req.display()}") from last_exc
