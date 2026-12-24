"""명령줄 진입점.

  farmprice sources                       # 소스 목록과 키 설정 상태
  farmprice collect -s kamis_retail -i onion --start 2015-01-01 --end 2025-12-31
  farmprice collect -s all -i garlic --start 2024-01-01 --end 2024-12-31 --dry-run
  farmprice panel                         # 원본을 월별 표로 합치기 (양파·마늘)
  farmprice forecast --year 2027          # 다음 해 월별 도매가·소매가 예측
  farmprice livestock --year 2027         # 한우·돼지의 다음 해 월별 도매가·소매가 예측
  farmprice refresh --published web/data/crops   # 새로 받아 가장 최근 달 기준으로 다시 예측
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from farmprice.collectors import COLLECTORS, NotReadyError
from farmprice.config import MissingKeyError, Settings, load_dotenv
from farmprice.items import ITEMS, get_item
from farmprice.storage import raw_path, save_records


def _parse_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"날짜 형식은 YYYY-MM-DD: {value}") from None


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="farmprice", description="팜프라이스 데이터 수집")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("sources", help="수집 소스와 인증키 설정 상태 보기")

    c = sub.add_parser("collect", help="데이터 수집")
    c.add_argument("-s", "--source", required=True, help=f"all 또는 {', '.join(COLLECTORS)}")
    c.add_argument("-i", "--item", default="all", help=f"all 또는 {', '.join(ITEMS)}")
    c.add_argument("--start", type=_parse_date, required=True)
    c.add_argument("--end", type=_parse_date, required=True)
    c.add_argument("--dry-run", action="store_true", help="호출하지 않고 보낼 요청만 출력")

    sub.add_parser("panel", help="원본을 양파·마늘 월별 표 하나로 합치기")
    f = sub.add_parser("forecast", help="한 해의 월별 시세 예측")
    f.add_argument("--year", type=int, required=True, help="예측할 해")
    f.add_argument("--as-of", metavar="YYYY-MM", help="이 달 가격까지 알고 예측 (기본: 전년 11월)")
    a = sub.add_parser("livestock", help="한우·돼지의 한 해 월별 시세 예측")
    a.add_argument("--ai-model", help="돼지 도매가에 섞는 AI 모델 이름이나 받아 둔 폴더 (기본: amazon/chronos-2)")
    a.add_argument("--year", type=int, required=True, help="예측할 해")
    a.add_argument("--as-of", metavar="YYYY-MM", help="이 달 가격까지 알고 예측 (기본: 전년 11월)")
    for name, items, folder in (("refresh", "양파·마늘", "crops"), ("refresh-fruit", "사과·배", "fruit"),
                                ("refresh-livestock", "한우·돼지", "livestock")):
        r = sub.add_parser(name, help=f"{items}을 새로 받아 가장 최근 달 기준으로 다시 예측 (자동 갱신용)")
        r.add_argument("--published", type=Path, required=True, help=f"공개된 예측 폴더 (web/data/{folder})")
        r.add_argument("--today", type=_parse_date, default=None, help="오늘 날짜 (기본: 한국 날짜)")
        r.add_argument("--skip-collect", action="store_true", help="받아 둔 원본으로만 계산")
        r.add_argument("--accept-changes", action="store_true", help="공개된 가격과의 비교를 건너뛴다")
        if name == "refresh-livestock":
            r.add_argument("--ai-model", help="돼지 도매가에 섞는 AI 모델 이름이나 받아 둔 폴더")
    return p


def save_tables(tables: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        path = out_dir / f"{name}.csv"
        table.to_csv(path, index=False)
        print(f"{len(table)}행 저장 → {path}")


def cmd_livestock(args: argparse.Namespace, settings: Settings) -> int:
    try:
        from farmprice.model import forecast as fc
        from farmprice.model import livestock as ls
        ai = ls.load_ai(args.ai_model or ls.AI_MODEL)
    except ModuleNotFoundError as exc:
        print(f'오류: {exc.name}이 없습니다. pip install -e ".[ai]"', file=sys.stderr)
        return 2
    try:
        if args.command == "refresh-livestock":
            panel, cut = _refresh_livestock(args, settings)
            last = cut + ls.HORIZON
            print(f"{cut} 가격까지 반영해 {last}까지 예측합니다")
        else:
            cut = fc.first_cut(args.year)
            if args.as_of:
                cut = fc.check_cut(args.year, fc.pd.Period(args.as_of, freq="M"))
            last = fc.ym(args.year, 12)
            panel = ls.build_panel(settings.data_dir)
        tested = ls.backtest(panel, ai)
        accuracy = ls.accuracy(tested)
        tables = {"livestock_panel": panel.round({"wholesale": 0, "retail": 0}),
                  f"livestock_forecast_{last.year}": ls.forecast(panel, last, tested, cut, ai),
                  f"livestock_accuracy_{last.year}": accuracy}
    except (FileNotFoundError, ValueError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1
    print("평균 오차율(%)")
    print(accuracy.to_string(index=False))
    save_tables(tables, settings.data_dir / "processed")
    return 0


def cmd_fruit(args: argparse.Namespace, settings: Settings) -> int:
    try:
        import pandas as pd

        from farmprice import refresh
        from farmprice.model import fruit as fr
    except ModuleNotFoundError as exc:
        print(f'오류: {exc.name}이 없습니다. pip install -e ".[model]"', file=sys.stderr)
        return 2
    try:
        today = _collect_for_refresh(args, settings, refresh.collect_fruit)
        fruits = {i: fr.Fruit(fr.load_prices(settings.data_dir, i), fr.load_supply(settings.data_dir, i), i)
                  for i in fr.ITEMS}
        cut = refresh.fruit_cut(fruits, today)
        year = refresh.fruit_year(fruits, cut)
        parts = [fr.web_tables(f, year, cut, refresh.fruit_recent(settings.data_dir, f, cut, today),
                               refresh.fruit_running(settings.data_dir, f, cut, today))
                 for f in fruits.values()]
        tables = {name: pd.concat([p[name] for p in parts], ignore_index=True) for name in parts[0]}
        if not args.accept_changes:
            history = tables["fruit_history"].assign(month=lambda d: pd.PeriodIndex(d.month, freq="M"))
            refresh.check_against_published(
                history, cut, args.published / "history.csv", fr.ITEMS, ("wholesale",))
    except (FileNotFoundError, ValueError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1
    print(f"{cut} 가격까지 반영해 {year}년을 예측합니다")
    save_tables(tables, settings.data_dir / "processed")
    return 0


def cmd_model(args: argparse.Namespace, settings: Settings) -> int:
    try:
        from farmprice.model import forecast as fc
        from farmprice.model.panel import build_panel
    except ModuleNotFoundError as exc:
        print(f'오류: {exc.name}이 없습니다. pip install -e ".[model]"', file=sys.stderr)
        return 2
    out_dir = settings.data_dir / "processed"
    try:
        if args.command == "refresh":
            panel, year, cut, moves, running = _refresh(args, settings)
            print(f"{cut} 가격까지 반영해 {year}년을 예측합니다")
        else:
            panel, moves, running = build_panel(settings.data_dir), None, None
        tables = {"monthly_panel": panel}
        if args.command == "forecast":
            year = args.year
            cut = fc.first_cut(year)
            if args.as_of:
                cut = fc.check_cut(year, fc.pd.Period(args.as_of, freq="M"))
        if args.command != "panel":
            tested = fc.backtest(panel, year - 1, cut)
            tables[f"forecast_{year}"] = fc.forecast(panel, year, tested, cut, moves, running)
            tables[f"reasons_{year}"] = fc.reasons(panel, year, cut)
            tables[f"backtest_{year}"] = tested.round(
                {c: 0 for c in tested.select_dtypes("float").columns})
            tables[f"accuracy_{year}"] = fc.accuracy(tested)
            print("평균 오차율(%)")
            print(tables[f"accuracy_{year}"].to_string(index=False))
            print("\n예측 범위에 실제 가격이 들어온 비율(%)")
            print(fc.interval_coverage(tested).to_string(index=False))
    except (FileNotFoundError, ValueError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1
    save_tables(tables, out_dir)
    return 0


def _collect_for_refresh(args: argparse.Namespace, settings: Settings, collect) -> date:
    from farmprice.refresh import RefreshError

    today = args.today or datetime.now(ZoneInfo("Asia/Seoul")).date()
    if not args.skip_collect:
        try:
            collect(settings, today)
        except (RuntimeError, ValueError) as exc:
            raise RefreshError(f"수집 실패: {exc}") from None
        except Exception as exc:  # 요청 주소에 든 키가 기록에 남지 않게 종류만 적는다
            raise RefreshError(f"수집 실패: {type(exc).__name__}") from None
    return today


def _refresh_livestock(args: argparse.Namespace, settings: Settings):
    from farmprice import refresh
    from farmprice.model import livestock as ls

    today = _collect_for_refresh(args, settings, refresh.collect_livestock)
    panel = ls.build_panel(settings.data_dir)
    cut = refresh.latest_cut(panel, today, ls.ITEMS)
    refresh.check_no_gap(panel, cut)
    if not args.accept_changes:
        refresh.check_against_published(panel, cut, args.published / "history.csv", ls.ITEMS)
    return panel[panel.month <= cut], cut


def _refresh(args: argparse.Namespace, settings: Settings):
    from farmprice import refresh
    from farmprice.model.panel import build_panel

    today = _collect_for_refresh(args, settings, refresh.collect_all)
    panel = build_panel(settings.data_dir, weather=False)
    cut = refresh.latest_cut(panel, today)
    year = refresh.choose_year(panel, cut)
    if not args.accept_changes:
        refresh.check_against_published(panel, cut, args.published / "history.csv")
    moves = refresh.recent_moves(settings.data_dir, cut, today)
    running = refresh.crop_running(settings.data_dir, panel, cut, today)
    # 화면의 지난 가격과 예측이 같은 달에서 이어지게 기준 달 뒤는 뺀다.
    return panel[panel.month <= cut], year, cut, moves, running


def cmd_sources(settings: Settings) -> int:
    for name, cls in COLLECTORS.items():
        missing = [k for k in cls.required_keys if not _has_key(settings, k)]
        status = "키 준비됨" if not missing else f"키 없음: {', '.join(missing)}"
        print(f"{name:18} {cls.title}  [{status}]\n{'':18} {cls.dataset_url}")
    return 0


def _has_key(settings: Settings, env_name: str) -> bool:
    try:
        settings.require(env_name)
        return True
    except MissingKeyError:
        return False


def cmd_collect(args: argparse.Namespace, settings: Settings) -> int:
    if args.start > args.end:
        print("오류: --start가 --end보다 늦습니다", file=sys.stderr)
        return 2
    sources = list(COLLECTORS) if args.source == "all" else [args.source]
    unknown = [s for s in sources if s not in COLLECTORS]
    if unknown:
        print(f"오류: 알 수 없는 소스 {unknown}", file=sys.stderr)
        return 2
    try:
        items = list(ITEMS.values()) if args.item == "all" else [get_item(args.item)]
    except ValueError as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 2

    failures = 0
    for source in sources:
        collector = COLLECTORS[source](settings)
        for item in items:
            label = f"[{source}/{item.key}]"
            if args.item == "all" and not collector.supports(item):
                continue
            try:
                if args.dry_run:
                    reqs = collector.plan(item, args.start, args.end)
                    print(f"{label} 요청 {len(reqs)}건 (첫 페이지 기준)")
                    for r in reqs[:3]:
                        print(f"  {r.display()}")
                    if len(reqs) > 3:
                        print(f"  ... 외 {len(reqs) - 3}건")
                    continue
                result = collector.collect(item, args.start, args.end)
                path = raw_path(
                    settings.data_dir, source, item.key,
                    args.start.isoformat(), args.end.isoformat(),
                )
                n = save_records(path, result.records)
                print(f"{label} {n}건 저장 → {path}")
            except NotReadyError as exc:
                print(f"{label} 건너뜀: {exc}")
            except MissingKeyError as exc:
                print(f"{label} 건너뜀: {exc}")
                failures += 1
            except Exception as exc:  # 한 소스 실패가 전체를 멈추지 않게
                print(f"{label} 실패: {exc}", file=sys.stderr)
                failures += 1
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = build_parser().parse_args(argv)
    settings = Settings.from_env()
    if args.command == "sources":
        return cmd_sources(settings)
    if args.command in ("panel", "forecast", "refresh"):
        return cmd_model(args, settings)
    if args.command == "refresh-fruit":
        return cmd_fruit(args, settings)
    if args.command in ("livestock", "refresh-livestock"):
        return cmd_livestock(args, settings)
    return cmd_collect(args, settings)


if __name__ == "__main__":
    sys.exit(main())
