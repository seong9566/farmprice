"""7차 서비스 엔진과 실전 기록: 가장 최근 기준일의 예측을 화면에 낼 열두 가지 항목으로 묶고, 덧붙이기만 하는 기록에 남긴다.

    python scripts/research/r7/live7.py card --out out/r7                    # service7.json, service7.md (지시문 5절의 열두 항목)
    python scripts/research/r7/live7.py snapshot --out out/r7                # docs/research/round7/live/forecasts.jsonl 에 덧붙임
    python scripts/research/r7/live7.py score --data-dir data                # 정답이 나온 것만 채점
    python scripts/research/r7/live7.py verify

값은 농산물은 도매가(aT 중도매인 판매가격), 한우·돼지는 경락가다. 소매가와 가게의 실제 매입가가 아니다.
기록의 규칙(시각은 한국 시각, 자료 공개 전 예측 거절, 이미 시작한 기간 거절, 해시 사슬)은 6차 live6과 같고 그 함수를 그대로 쓴다. 예약 실행은 등록하지 않았다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import data7 as X
import score7 as S
from live6 import KST, append, read, verify

ROOT = Path(__file__).parents[3]
LIVE = ROOT / "docs/research/round7/live"
CODE = ("data7.py", "frame7.py", "model7.py", "unc7.py", "fm7.py")
DEFINITION = {"onion": "양파 도매가(aT 5개 도시 중도매인 판매가격, 상품), 원/kg", "clove": "깐마늘 도매가(같은 조사, 상품), 원/kg", "apple": "사과 후지 도매가(같은 조사, 상품), 원/kg",
              "pear": "배 신고 도매가(같은 조사, 상품), 원/kg", "bulb": "통마늘(난지) 도매가 월평균, 원/kg", "pork": "돼지 탕박 경락가(제주·등외 제외), 원/kg", "beef": "한우 거세 경락가(등외 제외), 원/kg"}
EXPERT = {"now": "현재 가격이 이어진다고 본 값", "ma7": "최근 7일 평균으로 돌아간다고 본 값", "season_half": "평년 이맘때 계절 움직임의 절반", "ridge": "최근 가격 흐름(선형 모델)", "lgbm": "가격 흐름과 계절 무늬(나무 모델)",
          "fm": "시계열 AI 모델 세 종의 평균", "base": "운영 화면의 예측(계절·수급 식)", "S_last": "최근 가격이 운영 예측과 벌어진 만큼의 절반", "mtd_05": "이번 달 누적 평균이 운영 예측과 벌어진 만큼의 절반",
          "ridge_e": "운영 예측의 지난 오차 무늬(선형 모델)", "lgbm_e": "운영 예측의 지난 오차 무늬(나무 모델)"}
DAY_LABEL = {"d7": "7일 뒤", "d30": "30일 뒤", "avg7": "앞 7일 평균", "avg30": "앞 30일 평균"}


def won(x: float) -> float | None:
    return None if x is None or not np.isfinite(x) else round(float(np.exp(x)), 1)


def pct(a: float, b: float) -> float | None:
    """로그 a가 로그 b보다 몇 % 높은가."""
    return None if not (np.isfinite(a) and np.isfinite(b)) else round(float(np.exp(a - b) - 1) * 100, 2)


def grade(width: float | None, covered: float | None) -> str:
    """80% 범위의 폭과, 과거에 그 범위가 실제로 80%쯤 맞았는지로 정한다."""
    if width is None or covered is None or not np.isfinite(covered):
        return "판단 보류(범위를 검증할 이력이 모자람)"
    if not 75 <= covered <= 85:
        return f"낮음(과거 80% 범위의 실제 포함률이 {covered:.0f}%라 범위를 그대로 믿기 어려움)"
    return "높음" if width < 6 else "보통" if width < 15 else "낮음(범위가 넓음)"


def reasons(row: pd.Series, weights: pd.DataFrame, item: str, target: str, ref: float, names: list[str]) -> list[dict]:
    """예측이 현재 가격과 달라진 몫을 전문가마다 나눈다(무게 × (전문가 값 − 현재 가격))."""
    w = weights[(weights["item"] == item) & (weights.target == target)]
    if w.empty:
        return []
    w = w.iloc[-1]
    parts = [{"요인": EXPERT[n], "무게": round(float(w[n]), 3), "현재가 대비 기여(%p)": round(float(w[n] * (row[n] - ref)) * 100, 2), "이 요인만 본 예상가": won(row[n])}
             for n in names if n in w and np.isfinite(w.get(n, np.nan)) and np.isfinite(row.get(n, np.nan))]
    return sorted(parts, key=lambda p: -abs(p["현재가 대비 기여(%p)"]))


def history(t: pd.DataFrame, pred: str = "pred") -> dict:
    """대표 기간(2022-01~2026-11, 한우 2023-04~)에 같은 조건으로 낸 예측의 정확도."""
    q = t[(t.period == "head")].dropna(subset=[pred, "actual"])
    if q.empty:
        return {}
    e = X.ape(q[pred], q.actual)
    cover = q.dropna(subset=["lo80"])
    return {"평균 오차(MAPE %)": round(float(e.mean()), 2), "중앙 오차(%)": round(float(np.median(e)), 2), "가장 크게 틀린 10%의 평균 오차(%)": round(float(np.sort(e)[-max(1, len(e) // 10):].mean()), 2),
            "예측 수": int(len(q)), "정답 달 수": int(q.block.nunique()), "80% 범위의 실제 포함률(%)": round(float(((cover.actual >= cover.lo80) & (cover.actual <= cover.hi80)).mean() * 100), 1) if len(cover) else None,
            "방향(오름·보합·내림) 적중률(%)": round(float((q[["p_down", "p_flat", "p_up"]].to_numpy().argmax(axis=1) == q.cls.to_numpy())[q.cls.notna() & q.p_up.notna()].mean() * 100), 1) if q.p_up.notna().any() else None}


def forecast_block(r: pd.Series, ref: float, hist: dict) -> dict:
    width = pct(r.hi80, r.lo80) if np.isfinite(r.get("lo80", np.nan)) else None
    return {"예상 가격": won(r.pred), "현재 가격 대비 변동률(%)": pct(r.pred, ref), "50% 범위": [won(r.lo50), won(r.hi50)], "80% 범위": [won(r.lo80), won(r.hi80)], "90% 범위": [won(r.lo90), won(r.hi90)],
            "확률(%)": {"상승": round(float(r.p_up) * 100), "보합": round(float(r.p_flat) * 100), "하락": round(float(r.p_down) * 100)} if np.isfinite(r.p_up) else None,
            "급등 가능성(%)": round(float(r.p_spike_up) * 100) if np.isfinite(r.p_spike_up) else None, "급락 가능성(%)": round(float(r.p_spike_down) * 100) if np.isfinite(r.p_spike_down) else None,
            "신뢰 수준": grade(width, hist.get("80% 범위의 실제 포함률(%)")), "과거 같은 조건의 정확도": hist}


def cards(out: Path) -> dict:
    ud, um = pd.read_parquet(out / "unc_day.parquet"), pd.read_parquet(out / "unc_mon.parquet")
    pd_, pm = pd.read_parquet(out / "day7_pred.parquet"), pd.read_parquet(out / "mon7_pred.parquet")
    weights, ann = pd.read_csv(out / "stack_weights.csv"), pd.read_parquet(out / "ann7.parquet")
    annual = pd.read_csv(out / "annual.csv") if (out / "annual.csv").exists() else pd.DataFrame()
    result = {}
    for item in X.SERIES:
        m = um[um["item"] == item]
        origin = m.origin.max()
        mrow = pm[(pm["item"] == item) & (pm.origin == origin)].set_index("k")
        band = np.log1p(0.015 if item in ("clove", "beef") else 0.03)
        card = {"품목": X.KO[item], "가격 정의": DEFINITION[item], "주의": "경락가·도매가 기준이며 소매가나 가게의 실제 매입가가 아님. 과거 자료로 만든 예측이고 실전 검증 전임"}
        if item != "bulb":
            d = ud[ud["item"] == item]
            day = d.date.max()
            now = float(d[d.date == day].now.iloc[0])
            card |= {"기준일": str(day.date()), "1 현재 가격": won(now), "보합의 기준": f"±{(np.exp(band) - 1) * 100:.1f}%", "급등락의 기준": f"±{unc_spike(item):.0f}%"}
            short = {}
            for target, label in DAY_LABEL.items():
                r = d[(d.date == day) & (d.target == target)].iloc[0]
                raw = pd_[(pd_["item"] == item) & (pd_.date == day) & (pd_.target == target)].iloc[0]
                if not np.isfinite(r.pred):
                    continue
                short[label] = forecast_block(r, now, history(d[d.target == target])) | {
                    "목표일": str((day + pd.Timedelta(days=int(target.lstrip("davg")))).date()),
                    "7 예측의 근거": reasons(raw, weights, item, target, now, ["now", "ma7", "season_half", "ridge", "lgbm", "fm"])}
            card["2~9 단기 예측"] = short
        else:
            now = float(mrow.month_last.iloc[0])
            card |= {"기준일": str(origin.date()), "1 현재 가격": won(now), "현재 가격의 뜻": "지난달(공식) 월평균. 통마늘은 일별 조사가 없음"}
        months = {}
        for k in (1, 2, 3, 6):
            if k not in mrow.index:
                continue
            r, raw = m[(m.origin == origin) & (m.k == k)].iloc[0], mrow.loc[k]
            near = m[(m.k == k) & ((m.on - origin.day).abs() <= 3)] if item != "bulb" else m[m.k == k]
            block = forecast_block(r, now, history(near)) | {"목표 달": r.goal, "운영 화면의 예측": won(raw.base), "운영 예측과의 차이(%)": pct(r.pred, raw.base)}
            if item != "bulb":
                block["7 예측의 근거"] = reasons(raw, weights, item, f"k{k}", now, ["base", "S_last", "mtd_05", "ridge_e", "lgbm_e", "season_half", "fm"])
                before = pm[(pm["item"] == item) & (pm.k == k) & (pm.goal == r.goal) & (pm.origin == origin - pd.Timedelta(days=7))]
                if len(before) and np.isfinite(before.r7_served.iloc[0]):
                    b = before.iloc[0]
                    moved = {EXPERT[n]: round(float(raw[n] - b[n]) * 100, 2) for n in ("base", "S_last", "mtd_05", "ridge_e", "lgbm_e", "season_half", "fm") if n in raw and np.isfinite(raw.get(n, np.nan)) and np.isfinite(b.get(n, np.nan))}
                    top = max(moved, key=lambda n: abs(moved[n])) if moved else None
                    block["10 이전 예측(7일 전)과 달라진 이유"] = {"7일 전 예측": won(b.r7_served), "변화(%)": pct(r.pred, b.r7_served), "그 사이 현재 가격의 변화(%)": pct(raw["last"], b["last"]),
                                                          "가장 크게 움직인 요인": top, "요인별 변화(%p)": moved}
            months[f"{k}개월 뒤 월평균" if k > 1 else "다음 달 월평균"] = block
        card["2~9 월 예측"] = months
        if item != "bulb" and "2~9 단기 예측" in card:
            s = card["2~9 단기 예측"]
            options = {"오늘 삼": won(now)}
            for label, name in (("앞 7일에 나눠 삼", "앞 7일 평균"), ("앞 30일에 나눠 삼", "앞 30일 평균")):
                if name in s:
                    options[label] = {"예상 단가": s[name]["예상 가격"], "오늘 대비(%)": s[name]["현재 가격 대비 변동률(%)"], "80% 범위": s[name]["80% 범위"]}
            if "다음 달 월평균" in months:
                options["다음 달에 삼"] = {"예상 단가": months["다음 달 월평균"]["예상 가격"], "오늘 대비(%)": months["다음 달 월평균"]["현재 가격 대비 변동률(%)"], "80% 범위": months["다음 달 월평균"]["80% 범위"]}
            card["11 구매 시점별 예상 비용 차이"] = options | {"주의": "보관비·폐기·이자는 넣지 않은 단가 비교. 과거 모의에서 이 예측으로 산 쪽이 주 1회 구매보다 싸다는 것은 확인되지 않음(보고서 구매 절)"}
        a = ann[(ann["item"] == item) & (ann.cut == ann.cut.max()) & ann.actual.isna()]
        acc = annual[(annual["item"] == item) & (annual.period == "2017-2026") & (annual.method == "oper")].mape if len(annual) else pd.Series(dtype=float)
        card["12 장기 전망"] = {"기준": f"{a.cut.iloc[0]} 가격까지 알고 12월 초에 낸 운영 예측" if len(a) else None, "월별 예상 가격": {r.month: won(r.oper) for r in a.itertuples()},
                            "연평균 대비 현재(%)": pct(float(np.log(np.exp(a.oper).mean())), now) if len(a) else None,
                            "과거 같은 방식의 평균 오차(MAPE %, 2017~2026)": round(float(acc.iloc[0]), 2) if len(acc) else None, "주의": "먼 달일수록 범위가 넓고, 7차에서도 연간 예측을 더 낫게 만든 방법은 없음"}
        result[item] = card
    return result


def unc_spike(item: str) -> float:
    from unc7 import SPIKE

    return SPIKE.get(item, 0.05) * 100


def markdown(cards_: dict) -> str:
    lines = ["# 7차 최신 예측 (서비스 엔진 출력 예시)", "", "값은 도매가(농산물)·경락가(축산)이고 소매가나 실제 매입가가 아니다. 과거 자료로 만든 예측이며 실전 채점은 아직 0건이다.", ""]
    for c in cards_.values():
        lines += [f"## {c['품목']}", "", f"- 가격 정의: {c['가격 정의']}", f"- 기준일 {c['기준일']}, 현재 가격 {c['1 현재 가격']:,.0f}원", "",
                  "| 대상 | 목표 | 예상 가격 | 변동률 | 80% 범위 | 상승/보합/하락 | 급등/급락 | 신뢰 수준 | 과거 오차 |", "|---|---|---:|---:|---|---|---|---|---:|"]
        rows = [*((k, v.get("목표일"), v) for k, v in c.get("2~9 단기 예측", {}).items()), *((k, v.get("목표 달"), v) for k, v in c["2~9 월 예측"].items())]
        for name, goal, v in rows:
            p, h = v["확률(%)"], v["과거 같은 조건의 정확도"]
            lo, hi = v["80% 범위"]
            lines.append(f"| {name} | {goal} | {v['예상 가격']:,.0f} | {v['현재 가격 대비 변동률(%)']:+.1f}% | {f'{lo:,.0f}~{hi:,.0f}' if lo else '-'} | {f'''{p['상승']}/{p['보합']}/{p['하락']}''' if p else '-'} | "
                         f"{v['급등 가능성(%)'] if v['급등 가능성(%)'] is not None else '-'}/{v['급락 가능성(%)'] if v['급락 가능성(%)'] is not None else '-'} | {v['신뢰 수준'].split('(')[0]} | {h.get('평균 오차(MAPE %)', float('nan')):.1f}% |")
        far = c["12 장기 전망"]["월별 예상 가격"]
        if far:
            lines += ["", "2027년 월별(12월 초 운영 예측): " + ", ".join(f"{m[5:]}월 {v:,.0f}" for m, v in far.items() if v)]
        lines.append("")
    return "\n".join(lines)


def code_version() -> str:
    return hashlib.sha256(b"".join((Path(__file__).parent / n).read_bytes() for n in CODE)).hexdigest()[:12]


def build(cards_: dict, now: datetime, version: str, old: list[dict]) -> tuple[list[dict], list[str]]:
    """카드에서 순수 미래 예측만 기록 줄로 만든다. 거절한 까닭도 돌려준다."""
    rows, refused, today = [], [], now.date()
    before = {(r["commodity"], r["target_name"], r["target_period_start"]): r for r in old}
    keys = {v: k for k, v in X.KO.items()}
    for c in cards_.values():
        item, seen = keys[c["품목"]], pd.Timestamp(c["기준일"])
        ready = datetime.combine(seen.date() + pd.Timedelta(days=1), datetime.min.time(), KST)
        if now < ready:
            refused.append(f"{item}: 자료 공개({ready:%Y-%m-%d %H:%M}) 전에 만들 수 없음")
            continue
        blocks = [("D7" if "7일" in k else "D30", v["목표일"], v["목표일"], v) for k, v in c.get("2~9 단기 예측", {}).items() if "뒤" in k]
        for k, v in c["2~9 월 예측"].items():
            g = pd.Period(v["목표 달"], freq="M")
            blocks.append((f"M+{(g.year - seen.year) * 12 + g.month - seen.month}", str(g.start_time.date()), str(g.end_time.date()), v))
        for name, start, end, v in blocks:
            tag = f"{item} {name} {start}"
            if pd.Timestamp(start).date() <= today:
                refused.append(f"{tag}: 이미 시작한 기간(PURE_FUTURE 아님)")
                continue
            if v["예상 가격"] is None:
                continue
            inputs = hashlib.sha256(json.dumps([item, name, start, str(seen.date()), v["예상 가격"], c["1 현재 가격"]]).encode()).hexdigest()[:12]
            last = before.get((item, name, start))
            if last and last["input_data_version"] == inputs and last["model_version"] == version:
                refused.append(f"{tag}: 앞 기록과 입력·모델이 같음(묵은 입력)")
                continue
            monthly = name.startswith("M+")
            p = v["확률(%)"] or {}
            rows.append({
                "forecast_id": f"r7:{today}:{item}:{name}:{start}:{version[:6]}:{inputs[:6]}", "research_round": "R7", "commodity": item, "model_name": "r7_served" if monthly else "r7_stack", "model_version": version,
                "model_changed": bool(last and last["model_version"] != version), "input_data_version": inputs, "observation_time": str(seen.date()), "data_available_at": ready.isoformat(), "prediction_origin": str(today),
                "issued_at": now.isoformat(timespec="seconds"), "data_age_days": (today - seen.date()).days, "target_name": name, "target_period_start": start, "target_period_end": end, "target_definition": DEFINITION[item],
                "current_price": c["1 현재 가격"], "predicted_price": v["예상 가격"], "operating_price": v.get("운영 화면의 예측"), "predicted_p10": v["80% 범위"][0], "predicted_p90": v["80% 범위"][1],
                "p_up": p.get("상승"), "p_flat": p.get("보합"), "p_down": p.get("하락"), "p_spike_up": v["급등 가능성(%)"], "p_spike_down": v["급락 가능성(%)"],
                "actual_available_at": str((pd.Period(end[:7], freq="M") + 1).to_timestamp().date() + pd.Timedelta(days=2)) if monthly else str(pd.Timestamp(end).date() + pd.Timedelta(days=4)), "evaluation_status": "PURE_FUTURE"})
    return rows, refused


def actual_of(f: dict, monthly: dict[str, pd.Series], daily: dict[str, pd.Series]) -> float | None:
    """정답(원). 월 대상은 공식 월평균, 일 대상은 그날(쉬면 사흘 안의 다음 거래일) 가격."""
    if f["target_name"].startswith("M+"):
        v = monthly[f["commodity"]].get(pd.Period(f["target_period_end"][:7], freq="M"))
    else:
        s, day = daily[f["commodity"]], pd.Timestamp(f["target_period_end"])
        hit = s[(s.index >= day) & (s.index <= day + pd.Timedelta(days=3))]
        v = hit.iloc[0] if len(hit) else None
    return None if v is None or not np.isfinite(v) else round(float(np.exp(v)), 1)


def evaluate(forecasts: list[dict], monthly: dict, daily: dict, now: datetime, old: list[dict]) -> tuple[list[dict], dict[str, int]]:
    done, rows, skipped = {r["forecast_id"]: r for r in old}, [], {"공개 전": 0, "정답 없음": 0, "그대로": 0}
    for f in forecasts:
        if str(now.date()) < f["actual_available_at"]:
            skipped["공개 전"] += 1
            continue
        a = actual_of(f, monthly, daily)
        if a is None:
            skipped["정답 없음"] += 1
            continue
        last = done.get(f["forecast_id"])
        if last and last["actual_price"] == a:
            skipped["그대로"] += 1
            continue
        err = lambda p: None if p is None else round(abs(p / a - 1) * 100, 3)  # noqa: E731, B023
        move = a / f["current_price"] - 1
        rows.append({"forecast_id": f["forecast_id"], "revision": last["revision"] + 1 if last else 0, "previous_actual": last["actual_price"] if last else None, "evaluated_at": now.isoformat(timespec="seconds"),
                     "actual_price": a, "ape": err(f["predicted_price"]), "ape_current_price": err(f["current_price"]), "ape_operating": err(f.get("operating_price")),
                     "inside_80": bool(f["predicted_p10"] <= a <= f["predicted_p90"]) if f.get("predicted_p10") else None, "actual_move_pct": round(move * 100, 3)})
    return rows, skipped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("card", "snapshot", "score", "verify"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--live", type=Path, default=LIVE)
    args = parser.parse_args()
    now = datetime.now(KST)
    if args.command in ("card", "snapshot"):
        c = cards(args.out)
        (args.out / "service7.json").write_text(json.dumps(c, ensure_ascii=False, indent=1, allow_nan=False, default=lambda o: None if isinstance(o, float) and math.isnan(o) else str(o)) + "\n", encoding="utf-8")
        (args.out / "service7.md").write_text(markdown(c), encoding="utf-8")
        if args.command == "snapshot":
            rows, refused = build(c, now, code_version(), read(args.live, "forecasts.jsonl"))
            print("새로 적은 줄", append(args.live, "forecasts.jsonl", rows, ("forecast_id",)), "거절", len(refused), refused[:8])
        else:
            print(markdown(c))
    elif args.command == "score":
        monthly = X.official(args.data_dir)
        daily = {i: X.days(args.data_dir, i).x_raw for i in X.DAILY}
        rows, skipped = evaluate(read(args.live, "forecasts.jsonl"), monthly, daily, now, read(args.live, "scores.jsonl"))
        print("새로 채점한 줄", append(args.live, "scores.jsonl", rows, ("forecast_id", "revision")), "건너뜀", skipped)
    else:
        verify(args.live)
        print("ok")


if __name__ == "__main__":
    main()
