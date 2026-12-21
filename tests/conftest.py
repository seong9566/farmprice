from pathlib import Path

import pytest

from farmprice.config import Settings


class FakeResponse:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status
        self.text = str(payload)

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


class FakeSession:
    """요청을 기록하고 미리 준비한 응답을 순서대로 돌려준다."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, dict(params or {})))
        return self.responses.pop(0)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        data_go_kr_key="DGK",
        kamis_cert_key="KK",
        kamis_cert_id="KID",
        kosis_key="KOS",
        data_dir=tmp_path,
    )


@pytest.fixture
def no_key_settings(tmp_path: Path) -> Settings:
    return Settings(None, None, None, None, tmp_path)
