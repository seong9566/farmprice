import { CUTS, FEASTS } from "../content";
import { fmt, man, sign, won } from "../format";
import { latestOf, monthOf, yearOf, type LiveItem, type Market } from "../types";
import { F, S, range, type Choice, type RawInput } from "./choice";
import { NONE } from "./sources";

/** 부위별 매입가 처음 값(원/kg). CUTS와 순서가 같고, 자료가 없으면 빈칸 */
const BUY: Record<LiveItem, string[]> = {
  beef: ["66,200", "", "96,000", "39,000", "29,725", "20,000"],
  pork: ["18,784", "16,815", "9,594", "8,856"],
};

export function shopChoices(item: LiveItem, market: Market): Choice[] {
  const cuts = CUTS[item].map((cut): [string, number] => [cut.name, cut.price]);
  const buyOf = (q: RawInput) => BUY[item][Number(q.i || 0)] ?? "";
  const buyS = (q: RawInput) => (!buyOf(q) ? NONE : item === "pork" ? "sp" : q.i === "5" ? "sg" : "sb");
  const now = latestOf(market).wholesale;
  const cutS = S(
    "i",
    "부위",
    "0",
    cuts.map((c, i) => [String(i), c[0]]),
  );
  const at = (m: number) => monthOf(market.future[m].month);
  const monthLabel = (m: number) => {
    const { month } = market.future[m];
    const feast = FEASTS.find((f) => f.month === month);
    return `${yearOf(month)}년 ${at(m)}월${feast ? ` (${feast.name})` : ""}`;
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
        const p = market.future[v.m].wholesale,
          l = Math.min(v.l, 95) / 100,
          a = v.q * (v.p / (1 - l) + v.c * v.m),
          b = (x: number) => (v.q * v.p * x) / now,
          d = b(p.mid) - a,
          r = a ? d / a : 0;
        return {
          label: "경매 낙찰가 예측 " + won(now) + "에서 " + won(p.mid) + "으로",
          head: !v.p
            ? "매입가를 적어 주세요"
            : Math.abs(r) < 0.02
              ? "지금 사도 기다려도 비슷해요"
              : d > 0
                ? "지금 사면 " + man(d) + " 아껴요"
                : "기다렸다 사면 " + man(-d) + " 아껴요",
          rows: [
            ["지금 사서 보관하면", man(a)],
            [at(v.m) + "월에 사면", man(b(p.mid))],
            [at(v.m) + "월에 살 때 범위", man(b(p.lo)) + "~" + man(b(p.hi))],
          ],
          last: ["지금 샀을 때 차이", sign(d)],
          note: "부위 매입가가 경매 낙찰가와 같은 비율로 움직인다고 봤어요. 실제로는 부위마다 다를 수 있어요.",
        };
      },
    },
  ];
}
