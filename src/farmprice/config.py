"""환경변수에서 인증키와 경로를 읽는다.

키는 코드나 저장소에 넣지 않는다. `.env.example`을 `.env`로 복사해 채우거나
셸에서 export 한다. 키가 없어도 `--dry-run`으로 요청 내용은 확인할 수 있다.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ENV_KEYS = {
    "data_go_kr": "DATA_GO_KR_SERVICE_KEY",
    "kamis_key": "KAMIS_CERT_KEY",
    "kamis_id": "KAMIS_CERT_ID",
    "kosis": "KOSIS_API_KEY",
    "mafra": "MAFRA_API_KEY",
}

KEY_HELP = {
    "DATA_GO_KR_SERVICE_KEY": "공공데이터포털(data.go.kr)에서 활용신청 후 받은 일반 인증키(Decoding)",
    "KAMIS_CERT_KEY": "KAMIS(kamis.or.kr) Open-API 인증키",
    "KAMIS_CERT_ID": "KAMIS Open-API 신청 시 등록한 요청자 ID",
    "KOSIS_API_KEY": "KOSIS(kosis.kr) Open API 인증키",
    "MAFRA_API_KEY": "농림축산식품 공공데이터포털(data.mafra.go.kr) 인증키",
}


class MissingKeyError(RuntimeError):
    """필요한 인증키 환경변수가 비어 있을 때."""

    def __init__(self, env_name: str):
        help_text = KEY_HELP.get(env_name, "")
        super().__init__(
            f"환경변수 {env_name}가 비어 있습니다. {help_text}을(를) 설정하거나 "
            "--dry-run으로 요청만 확인하세요."
        )
        self.env_name = env_name


def load_dotenv(path: str | Path = ".env") -> None:
    """간단한 .env 로더. 이미 설정된 환경변수는 덮어쓰지 않는다."""
    p = Path(path)
    if not p.is_file():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        os.environ.setdefault(name.strip(), value.strip().strip('"').strip("'"))


@dataclass(frozen=True)
class Settings:
    data_go_kr_key: str | None
    kamis_cert_key: str | None
    kamis_cert_id: str | None
    kosis_key: str | None
    data_dir: Path
    mafra_key: str | None = None

    @classmethod
    def from_env(cls) -> "Settings":
        def get(name: str) -> str | None:
            value = os.environ.get(name, "").strip()
            return value or None

        return cls(
            data_go_kr_key=get(ENV_KEYS["data_go_kr"]),
            kamis_cert_key=get(ENV_KEYS["kamis_key"]),
            kamis_cert_id=get(ENV_KEYS["kamis_id"]),
            kosis_key=get(ENV_KEYS["kosis"]),
            data_dir=Path(get("FARMPRICE_DATA_DIR") or "./data"),
            mafra_key=get(ENV_KEYS["mafra"]),
        )

    def require(self, env_name: str) -> str:
        """env_name에 해당하는 키를 돌려주고, 없으면 MissingKeyError."""
        mapping = {
            "DATA_GO_KR_SERVICE_KEY": self.data_go_kr_key,
            "KAMIS_CERT_KEY": self.kamis_cert_key,
            "KAMIS_CERT_ID": self.kamis_cert_id,
            "KOSIS_API_KEY": self.kosis_key,
            "MAFRA_API_KEY": self.mafra_key,
        }
        value = mapping.get(env_name)
        if not value:
            raise MissingKeyError(env_name)
        return value
