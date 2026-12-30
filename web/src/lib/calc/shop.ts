import { CUTS, feastMeat } from "../content";
import { fmt, man, sign, won } from "../format";
import { futureIndex, latestOf, monthOf, yearOf, type LiveItem, type Market } from "../types";
import { F, S, range, type Choice, type RawInput } from "./choice";
import { NONE, OWN_VALUE } from "./sources";

/** 부위별 매입가 처음 값(원/kg). CUTS와 순서가 같고, 자료가 없으면 빈칸 */
const BUY: Record<LiveItem, string[]> = {
  beef: ["66,200", "", "96,000", "39,000", "29,725", "20,000"],
  pork: ["", "", "", ""],
};

/**
 * 돼지 부위 매입가가 경매 낙찰가를 따라 움직인 정도. CUTS와 순서가 같고, 칸은 마지막 실제 가격에서 2·3·4달 뒤다.
 * follow: 낙찰가가 1% 움직일 때 매입가가 움직인 %, spread: 과거 예측의 80%가 이 안에 든 로그 오차.
 * scripts/compare_cuts.py 결과(2018-10~2026-11). 한우는 시험하지 않아 낙찰가와 같은 비율로 본다.
 */
const PORK_CUTS = [
  { follow: [0.63, 0.709, 0.756], spread: [0.095, 0.111, 0.106] },
  { follow: [0.707, 0.814, 0.876], spread: [0.116, 0.143, 0.137] },
  { follow: [0.306, 0.31, 0.33], spread: [0.087, 0.095, 0.098] },
  { follow: [0.034, 0.051, 0.093], spread: [0.107, 0.096, 0.09] },
];

export function shopChoices(item: LiveItem, market: Market): Choice[] {
  const cuts = CUTS[item].map((cut): [string, number] => [cut.name, cut.price]);
  const buyOf = (q: RawInput) => BUY[item][Number(q.i || 0)] ?? "";
  const buyS = (q: RawInput) => (item === "pork" ? OWN_VALUE : !buyOf(q) ? NONE : q.i === "5" ? "sg" : "sb");
  const now = latestOf(market).wholesale;
  const cutS = S(
    "i",
    "부위",
    "0",
    cuts.map((c, i) => [String(i), c[0]]),
  );
  const pointAt = (m: number) => market.future[futureIndex(market, { months: m })];
  const at = (m: number) => monthOf(pointAt(m).month);
  const monthLabel = (m: number) => {
    const { month } = pointAt(m);
    const feast = feastMeat(month);
    return `${yearOf(month)}년 ${at(m)}월${feast ? ` (${feast})` : ""}`;
  };
  return [
    {
      id: "price",
      t: "얼마에 팔까",
      fields: [
        cutS,
        F("p", "매입가", "원/kg", buyOf, buyS),
        F("q", "매입한 양", "kg", "20"),
        F("l", "손질 손실률", "%", "", NONE, "손질 손실"),
        F("g", "판매가에서 남길 비율", "%", item === "beef" ? "30" : "", item === "beef" ? "mg" : NONE),
      ],
      calc: (v) => {
        const c = cuts[v.i],
          l = Math.min(v.l, 95) / 100,
          g = Math.min(v.g, 95) / 100,
          cost = v.p / (1 - l),
          sell = cost / (1 - g),
          hun = Math.ceil(sell / 100) * 10,
          d = hun / c[1] - 1,
          all = v.q * (1 - l) * (hun * 10 - cost),
          rib = c[0] === "갈비 1등급";
        return {
          label: rib
            ? c[0] + ", 소매 갈비와 손질 상태가 달라 비교 안 함"
            : c[0] + ", 요즘 평균 소매가 " + won(c[1]) + "/100g",
          head: v.p
            ? !v.l
              ? "손실이 없다고 보면 100g에 " + won(hun) + "이에요"
              : rib
                ? "100g에 " + won(hun) + "이면 목표만큼 남아요"
                : Math.abs(d) < 0.03
                  ? "평균 소매가와 비슷하게 팔면 돼요"
                  : d > 0
                    ? "평균 소매가보다 " + (d * 100).toFixed(0) + "% 비싸게 팔아야 해요"
                    : "평균 소매가보다 " + (-d * 100).toFixed(0) + "% 싸게 팔아도 돼요"
            : "매입가를 적어 주세요",
          rows: [
            ["손실 반영 원가", won(cost) + "/kg"],
            ["1kg 팔 때 이익", won(hun * 10 - cost)],
            ...((rib || !v.l
              ? []
              : [
                  ["평균 소매가에 팔 때 남는 비율", cost ? (100 * (1 - cost / (c[1] * 10))).toFixed(0) + "%" : "0%"],
                ]) as [string, string][]),
            [fmt(v.q) + "kg 다 팔면 남는 돈", man(all)],
          ],
          last: ["적정 판매가 (100g)", won(hun)],
          note: "남길 비율은 마진율과 같은 말이에요. 30%면 1만 원에 팔아 3천 원이 남아요. 가게 임대료와 인건비는 넣지 않았어요.",
        };
      },
    },
    {
      id: "wait",
      t: "지금 살까 기다릴까",
      fields: [
        cutS,
        F("p", "지금 매입가", "원/kg", buyOf, buyS),
        F("q", "필요한 양", "kg", "50"),
        S(
          "m",
          "언제 쓸 고기",
          "1",
          range(1, 3).map((m) => [String(m), monthLabel(m)]),
        ),
        F("l", "보관하며 떨어지는 값", "%", "", NONE, "값 하락"),
        F("c", "한 달 보관비", "원/kg", "", NONE, "보관비"),
      ],
      calc: (v) => {
        const p = pointAt(v.m).wholesale,
          // 부위별 시험은 마지막 실제 가격에서 2~4달 뒤만 했다. 그보다 먼 달은 4달 뒤 값을 쓴다.
          lead = Math.min(futureIndex(market, { months: v.m }), 3) - 1,
          l = Math.min(v.l, 95) / 100,
          a = v.q * (v.p / (1 - l) + v.c * v.m),
          cut = item === "pork" ? PORK_CUTS[v.i] : null,
          follow = cut?.follow[Math.max(lead, 0)] ?? 1,
          mid = v.q * v.p * (p.mid / now) ** follow,
          [lo, hi] = cut
            ? [-1, 1].map((side) => mid * Math.exp(side * cut.spread[Math.max(lead, 0)]))
            : [p.lo, p.hi].map((x) => (v.q * v.p * x) / now),
          d = mid - a,
          r = a ? d / a : 0;
        return {
          label: `경매 낙찰가 ${monthOf(latestOf(market).month)}월 평균 ${won(now)}, ${at(v.m)}월 예측 ${won(p.mid)}`,
          head: !v.p
            ? "매입가를 적어 주세요"
            : Math.abs(r) < 0.02
              ? "지금 사도 기다려도 비슷해요"
              : d > 0
                ? "지금 사면 " + man(d) + " 아껴요"
                : "기다렸다 사면 " + man(-d) + " 아껴요",
          rows: [
            ["지금 사서 보관하면", man(a)],
            [at(v.m) + "월에 사면", man(mid)],
            [at(v.m) + "월에 살 때 범위", man(lo) + "~" + man(hi)],
          ],
          last: ["지금 샀을 때 차이", sign(d)],
          note: cut
            ? `지난 기록에서 경매 낙찰가가 10% 움직일 때 ${cuts[v.i][0]} 매입가는 ${(follow * 10).toFixed(1)}% 움직여서, 그만큼만 반영했어요. 거래처 값은 다를 수 있어요.`
            : "부위 매입가가 경매 낙찰가와 같은 비율로 움직인다고 봤어요. 실제로는 부위마다 다를 수 있어요.",
        };
      },
    },
  ];
}
