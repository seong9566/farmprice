from datetime import date

from farmprice import cli
from farmprice.collectors.base import CollectResult
from farmprice.storage import load_records, raw_path, save_records


def test_storage_roundtrip(tmp_path):
    path = raw_path(tmp_path, "asos", "onion", "2024-01-01", "2024-12-31")
    n = save_records(path, [{"a": "양파"}, {"a": "마늘"}])
    assert n == 2
    assert load_records(path) == [{"a": "양파"}, {"a": "마늘"}]


def test_cli_dry_run_without_keys(monkeypatch, capsys, tmp_path):
    for k in ("DATA_GO_KR_SERVICE_KEY", "KAMIS_CERT_KEY", "KAMIS_CERT_ID", "KOSIS_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.chdir(tmp_path)
    code = cli.main(["collect", "-s", "all", "-i", "onion",
                     "--start", "2024-01-01", "--end", "2024-01-02", "--dry-run"])
    out = capsys.readouterr().out
    assert code == 0
    assert "[kamis_retail/onion] 요청 1건" in out
    assert "[garak/onion] 건너뜀" in out


def test_cli_collect_saves_file(monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FARMPRICE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("KAMIS_CERT_KEY", "k")
    monkeypatch.setenv("KAMIS_CERT_ID", "id")

    def fake_collect(self, item, start, end):
        return CollectResult(self.source, item.key, [{"price": 1}], [])

    monkeypatch.setattr(cli.COLLECTORS["kamis_retail"], "collect", fake_collect)
    code = cli.main(["collect", "-s", "kamis_retail", "-i", "onion",
                     "--start", "2024-01-01", "--end", "2024-01-31"])
    assert code == 0
    saved = raw_path(tmp_path / "data", "kamis_retail", "onion", "2024-01-01", "2024-01-31")
    assert load_records(saved) == [{"price": 1}]


def test_cli_rejects_bad_range(capsys):
    assert cli.main(["collect", "-s", "asos", "--start", "2024-02-01", "--end", "2024-01-01"]) == 2
