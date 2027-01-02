"""같은 달·같은 기준일(23일 9시)에서 배우는 방식 여섯 가지를 나란히 견준다 → ladder13.csv. 그리고 시도한 모든 후보를 모은 experiments13.csv, 목표표 goals13.csv.

    python scripts/research/r13/ladder13.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from common13 import OUT

SIX = ["onion", "clove", "apple", "pear", "beef", "pork"]
HYP = {"learn13": "H1·H2 배우기", "memory13": "H4 기억", "failure13_feedback": "H3 실패 되먹임", "expert_dev_NM": "H5·H6 전문가 선택(개발)", "expert_head_NM": "H5·H6 전문가 선택(채점)", "state13_price": "H7 상태 먼저", "state13_month": "H7 상태 변수", "agent13_behav": "H8 행동", "agent13_price": "H8 가격", "spike13": "H9 급변", "purchase13": "H10 구매", "purchase13_sens": "H10 구매 민감도", "final13": "H11 최종", "cut13": "돼지 부위", "bulb13": "통마늘", "annual13": "연간", "online13": "새 자료"}


def ladder() -> pd.DataFrame:
    f = pd.read_parquet(OUT / "final_NM.parquet")
    f["goal"] = f.goal.astype(str)
    f = f[f.goal.between("2022-01", "2026-11") & f["item"].isin(SIX)]
    keep = ["item", "date", "goal", "actual", "r12", "r13", "o_oper"]
    d = f[keep].copy()
    for n in ("tree", "ridge"):
        l = pd.read_parquet(OUT / f"learn_{n}_m1.parquet")
        c = [x for x in ("2017년 말에 멈춤", "해마다", "분기마다", "날마다", "최근 3년") if x in l]
        l = l[~l.key.isin(["apple", "pear"])].assign(key=lambda q: q.key.replace({"apple_rep": "apple", "pear_rep": "pear"}))   # 정답이 대표 품종 값이라 재료도 대표 품종 줄
        l = l[["key", "date", "now", *c]].rename(columns={"key": "item", "now": "lnow", **{x: f"{n}|{x}" for x in c}})
        d = pd.merge_asof(d.sort_values("date"), l.sort_values("date"), on="date", by="item", direction="backward", tolerance=pd.Timedelta(days=7))   # 그날 조사가 없으면 바로 앞 조사일의 예측
        for x in c:
            d[f"{n}|{x}"] += d.lnow
        d = d.rename(columns={"lnow": f"now_{n}"})
    e = pd.read_parquet(OUT / "expert_pred_head_NM.parquet")
    for m in ("전문가 무게 갱신 h12 e10", "밴딧 h36", "개발에서 정한 고정 무게"):
        d = d.merge(e[e.method == m][["item", "date", "pred"]].rename(columns={"pred": f"고르기|{m}"}), on=["item", "date"], how="left")
    names = {"now_tree": ("지금 가격 그대로", "기준"), "o_oper": ("지금 운영 모델", "기존 FARMPRICE"), "ridge|2017년 말에 멈춤": ("릿지, 2017년 말에 멈춤", "배우지 않는 고정 모델"), "tree|2017년 말에 멈춤": ("트리, 2017년 말에 멈춤", "배우지 않는 고정 모델"), "ridge|해마다": ("릿지, 해마다", "정기적으로 다시 학습"), "tree|해마다": ("트리, 해마다", "정기적으로 다시 학습"), "tree|분기마다": ("트리, 분기마다", "정기적으로 다시 학습"), "ridge|날마다": ("릿지, 날마다", "계속 배우는 모델"), "고르기|전문가 무게 갱신 h12 e10": ("전문가 무게를 달마다 갱신", "스스로 고르는 모델"), "고르기|밴딧 h36": ("밴딧(하나를 골라 써 보며 배움)", "스스로 고르는 모델"), "r12": ("12차 최종", "기존 FARMPRICE"), "r13": ("13차 최종", "13차")}
    ok = d[[*names, "actual"]].notna().all(axis=1)
    print("모든 방식이 값을 낸 칸", int(ok.sum()), "/", len(d))
    d = d[ok]
    o = []
    for c, (n, g) in names.items():
        a = np.abs(np.expm1(d[c] - d.actual)) * 100
        r = {"구분": g, "방식": n, "n": len(d), "여섯 품목": a.groupby(d["item"]).mean().mean()}
        for i in SIX:
            r[i] = a[d["item"] == i].mean()
        r["가장 큰 10%"] = a.nlargest(max(1, len(a) // 10)).mean()
        o.append(r)
    t = pd.DataFrame(o)
    t.to_csv(OUT / "ladder13.csv", index=False)
    return t


def experiments() -> pd.DataFrame:
    rows = []
    for n, h in HYP.items():
        d = pd.read_csv(OUT / f"{n}.csv")
        for r in d.to_dict("records"):
            who = "/".join(str(r[c]) for c in ("model", "memory", "way", "path", "method", "policy", "frozen", "signal", "event", "th", "case", "pick", "part", "lam", "alpha") if c in r and pd.notna(r[c]))
            what = "/".join(str(r[c]) for c in ("view", "target", "h", "h_month", "k", "group", "key", "item", "variable", "goal", "period") if c in r and pd.notna(r[c]))
            err = next((r[c] for c in ("cand", "r13", "mape", "won_per_kg", "auc", "spearman") if c in r and pd.notna(r[c])), None)
            ref = next((r[c] for c in ("ref", "r12", "naive_mape", "auc_r12") if c in r and pd.notna(r[c])), None)
            rows.append({"묶음": h, "대상": what, "후보": who, "값": err, "비교 값": ref, "개선(%)": r.get("gain_pct", r.get("saving_pct")), "p": r.get("p"), "p(보정)": r.get("p_holm"), "판정": r.get("decision") or r.get("raw_decision"), "출처": f"{n}.csv"})
    for t in ("NM", "D1", "D3", "D7", "D14", "D30", "A7", "A30", "M3", "M6"):
        d = pd.read_csv(OUT / f"pick_{t}.csv")
        for r in d.to_dict("records"):
            rows.append({"묶음": "H11 개발 기간에서 고르기", "대상": f"{t}/{r.get('item', '')}", "후보": "/".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items() if k not in ("item", "target")), "출처": f"pick_{t}.csv"})
    for i in ("onion", "pork"):
        for l in (0, 1, 2):
            for s in (0, 1):
                d = pd.read_csv(OUT / f"calib_{i}_{l}_{s}.csv")
                c = [x for x in d if "score" in x.lower() or "loss" in x.lower() or "obj" in x.lower() or x == "f"]
                for k, r in enumerate(d.to_dict("records")):
                    rows.append({"묶음": "H8 가상 시장 맞추기(개발)", "대상": i, "후보": f"배움 {l}, 씨앗 {s}, {k}번째", "값": r[c[0]] if c else None, "출처": f"calib_{i}_{l}_{s}.csv"})
    t = pd.DataFrame(rows)
    t.insert(0, "번호", range(1, len(t) + 1))
    t.to_csv(OUT / "experiments13.csv", index=False)
    return t


if __name__ == "__main__":
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(ladder().round(2).to_string())
    t = experiments()
    print(t.groupby("묶음").size())
