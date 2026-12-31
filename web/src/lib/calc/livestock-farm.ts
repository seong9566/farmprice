import { clamp, fmt, man, num, sign, won } from "../format";
import { futureIndex, latestOf, monthOf, type LiveItem, type Market, type Range } from "../types";
import { F, S, range, type Choice, type FieldSpec } from "./choice";
import type { MonthList } from "./crop";
import { NONE, OWN_VALUE } from "./sources";

const PIGC = "30kg부터 드는 비용 자료를 못 찾았어요. 참고: 2025년 통계 302,469원(시작 무게를 몰라 넣지 않았어요).";
const WEAN = "젖 뗀 새끼 값은 못 찾았어요. 30kg 값을 넣으면 이익이 부풀어요.";
/** 자기 노동비와 자본·토지 비용까지 넣을 때 한 마리 한 달에 더해지는 돈 (2025년 축산물생산비조사) */
const OWN = { fat: 60600, cow: 90700 };
const cowCost = F("c", "한 마리 한 달 사육비", "원", "223,600", "cc");

/** 어린 가축을 들여 키워서 팔 때. unit은 v.p의 단위(원) */
const raise = (v: Record<string, number>, unit: number) => {
  const out = v.c * (v.m || 1);
  const revenue = v.w * v.s;
  const price = v.p * unit;
  return {
    cost: v.n * (price + out),
    out,
    rev: v.n * revenue,
    one: revenue - out - price,
    be: (price + out) / v.w,
    low: v.n * (revenue * 0.9 - out - price),
  };
};
/** 1+등급 도체 무게는 93kg 미만이다. 넘으면 등급이 떨어지는데 깎이는 값은 몰라서 추천에서 뺀다. */
const PORK_MAX = 93;

type Sale = { weight: number; cost: number; net: (price: number) => number };
type ShipCase = { key: number; name: string; price: Range; sale: Sale; heavy: boolean };

/** 팔 때 예상 낙찰가. 처음에는 우리 예측을, 지금 낙찰가를 고쳤으면 그 비율만큼 옮긴 값을 보여 준다. */
const saleField = (now: number, priceAt: (m: number) => Range): FieldSpec =>
  F(
    "f",
    "팔 때 예상 경매 낙찰가",
    "원/kg",
    (q) => fmt((priceAt(Number(q.m)).mid * num(q.s)) / now),
    "팜프라이스 예측이에요. 지금 낙찰가를 바꾸면 같은 비율로 따라가요.",
  );

/** 출하할 수 있는 때를 모두 견준다. price는 예측 그대로이고, 적은 낙찰가(f)에 맞춰 함께 옮긴다. */
function compareShip(cases: ShipCase[], picked: number, f: number, base: number) {
  const chosen = cases.find((c) => c.key === picked)!;
  const scale = f / chosen.price.mid;
  const all = cases.map((c) => {
    const diff = (price: number) => c.sale.net(price * scale) - base;
    return { ...c, mid: c.price.mid * scale, diff: diff(c.price.mid), lo: diff(c.price.lo), hi: diff(c.price.hi) };
  });
  const fit = all.filter((c) => !c.heavy);
  const best = fit.length ? fit.reduce((a, b) => (b.diff > a.diff ? b : a)) : null;
  // 예측 범위 안에서 이득과 손해가 갈리면 단정하지 않는다.
  const unsure = best && best.lo < 0 && best.hi > 0;
  const winner = best && best.diff > 0 ? best.name : "지금";
  const head = !best
    ? "더 키우면 1+등급 무게를 넘어요"
    : unsure && Math.abs(best.diff) < base * 0.02
      ? `지금과 ${best.name} 출하가 비슷해요`
      : `${winner} 출하가 ${unsure ? "나을 수 있어요" : "가장 나아요"}`;
  const top = Math.max(1, base, ...all.map((c) => base + c.diff));
  const width = (net: number) => clamp((net / top) * 100, 0, 100);
  const months: MonthList = {
    title: "출하 시기별로 견줘 보기",
    note: "사육비를 뺀 금액과 지금 출하할 때와의 차이예요. 맨 오른쪽은 값이 낮거나 높을 때의 차이예요. 누르면 계산기가 바뀌어요.",
    rows: [
      {
        key: 0,
        name: "지금",
        fixed: true,
        on: false,
        value: exact(base),
        diff: "기준",
        tone: "base",
        spread: "",
        width: width(base),
      },
      ...all.map((c): MonthList["rows"][number] => ({
        key: c.key,
        name: c.name,
        on: c === all.find((x) => x.key === picked),
        value: exact(base + c.diff),
        diff: sign(c.diff),
        tone: c.diff >= 0 ? "up" : "down",
        spread: c.heavy ? "등급 하락 위험" : `${fmt(c.lo / 1e4)} ~ ${fmt(c.hi / 1e4)}만`,
        width: width(base + c.diff),
      })),
    ],
  };
  return { current: all.find((c) => c.key === picked)!, head, months };
}
/** 때마다의 차이가 보이도록 억으로 줄이지 않는다. */
const exact = (n: number) => `${fmt(n / 1e4)}만 원`;
const moreOrLess = (d: number) => `지금보다 ${man(Math.abs(d))} ${d < 0 ? "덜" : "더"} 남아요`;

export function farmChoices(item: LiveItem, market: Market): Choice[] {
  const now = latestOf(market).wholesale;
  return item === "beef" ? beefChoices(market, now) : porkChoices(market, now);
}

function beefChoices(market: Market, now: number): Choice[] {
  const pointAt = (m: number) => market.future[futureIndex(market, { months: m })];
  const monthAt = (m: number) => `${monthOf(pointAt(m).month)}월`;
  const priceAt = (m: number) => pointAt(m).wholesale;
  return [
    {
      id: "ship",
      t: "언제 출하할까",
      fields: [
        F("n", "출하할 마릿수", "마리", "10"),
        F("a", "지금 나이", "개월", "29"),
        S(
          "m",
          "더 키울 기간",
          "1",
          range(1, 6).map((m) => [String(m), `${m}개월 (${monthAt(m)} 출하)`]),
        ),
        F("w", "지금 도체(잡은 뒤) 무게", "kg", "486", "cw"),
        F("g", "한 달에 느는 무게", "kg", "4.6", "cg"),
        cowCost,
        F("s", "지금 경매 낙찰가", "원/kg", fmt(now), "an"),
        saleField(now, priceAt),
      ],
      calc: (v) => {
        const base = v.n * v.w * v.s;
        const { current, head, months } = compareShip(
          range(1, 6).map((m) => {
            const weight = v.w + v.g * m;
            const cost = v.n * v.c * m;
            const sale = { weight, cost, net: (price: number) => v.n * weight * price - cost };
            return { key: m, name: monthAt(m), price: priceAt(m), sale, heavy: false };
          }),
          v.m,
          v.f,
          base,
        );
        const { weight, cost } = current.sale;
        const d = current.diff;
        return {
          label: `${fmt(v.n)}마리, ${v.m}개월 더 키우면 ${moreOrLess(d)}`,
          head,
          months,
          rows: [
            ["지금 출하하면", exact(base)],
            [`${monthAt(v.m)}에 출하하면`, exact(v.n * weight * current.mid)],
            ["더 키우는 비용", man(cost)],
            ["이 낙찰가를 넘어야 이득", `${won((base + cost) / (v.n * weight))}/kg`],
            ["값이 낮거나 높을 때", `${sign(current.lo)} ~ ${sign(current.hi)}`],
            ["자기 노동비·자본비까지 넣으면", sign(d - v.n * v.m * OWN.fat)],
          ],
          last: ["더 키웠을 때 차이", sign(d)],
          note: `출하 때 나이는 ${v.a + v.m}개월이에요. 등급이 오르내리는 것과 수수료, 도축비, 운송비는 넣지 않았어요.`,
        };
      },
    },
    {
      id: "buy",
      t: "송아지를 들일까",
      fields: [
        F("n", "들일 마릿수", "마리", "10"),
        F("p", "송아지 한 마리 값", "만 원", "553", "kc"),
        F("m", "키울 기간", "개월", "24", "cm"),
        cowCost,
        F("w", "출하 때 도체(잡은 뒤) 무게", "kg", "486", "cw"),
        F("s", "팔 때 경매 낙찰가", "원/kg", "24,500", "kf"),
      ],
      calc: (v) => {
        const r = raise(v, 1e4),
          d = v.n * r.one;
        return {
          label: "송아지 " + fmt(v.n) + "마리를 들일 때",
          head: d >= 0 ? "들이면 " + man(d) + " 남아요" : "들이면 " + man(-d) + " 손해예요",
          rows: [
            ["들어가는 돈", man(r.cost)],
            ["판매 금액", man(r.rev)],
            ["이 낙찰가를 넘어야 이득", won(r.be) + "/kg"],
            ["낙찰가가 10% 낮으면", sign(r.low)],
            ["자기 노동비·자본비까지 넣으면", sign(d - v.n * v.m * OWN.fat)],
          ],
          last: ["남는 돈", sign(d)],
          note:
            "송아지 값은 2026년 10월 수송아지(6~7개월령) 평균이에요. 파는 때는 약 " +
            v.m +
            "개월 뒤라 그때 값의 전망은 없어요. 2027년 전망으로 계산했어요.",
        };
      },
    },
    {
      id: "calf",
      t: "송아지, 팔까 키울까",
      fields: [
        F("n", "송아지 마릿수", "마리", "5"),
        F("p", "지금 송아지 값", "만 원", "553", "kc"),
        F("m", "키울 기간", "개월", "24", "cm"),
        cowCost,
        F("w", "출하 때 도체(잡은 뒤) 무게", "kg", "486", "cw"),
        F("s", "팔 때 경매 낙찰가", "원/kg", "24,500", "kf"),
      ],
      calc: (v) => {
        const r = raise(v, 1e4),
          d = v.n * r.one;
        return {
          label: "송아지 " + fmt(v.n) + "마리 기준",
          head: d >= 0 ? "키워서 팔면 " + man(d) + " 더 남아요" : "지금 파는 쪽이 " + man(-d) + " 더 남아요",
          rows: [
            ["지금 송아지로 팔면", man(v.n * v.p * 1e4)],
            ["키워서 판 금액", man(r.rev)],
            ["키우는 비용", man(v.n * r.out)],
            ["이 낙찰가를 넘어야 이득", won(r.be) + "/kg"],
            ["자기 노동비·자본비까지 넣으면", sign(d - v.n * v.m * OWN.fat)],
          ],
          last: ["키웠을 때 차이", sign(d)],
          note: "낙찰가가 10% 낮으면 " + sign(r.low) + "이에요. " + v.m + "개월 동안 돈이 묶이는 것도 생각해 주세요.",
        };
      },
    },
    {
      id: "cow",
      t: "암소, 더 둘까 출하할까",
      fields: [
        F("n", "암소 마릿수", "마리", "5"),
        S(
          "y",
          "더 두는 기간",
          "1",
          range(1, 3).map((y) => [String(y), y + "년"]),
        ),
        F("w", "암소 도체(잡은 뒤) 무게", "kg", "", OWN_VALUE),
        F("s", "암소 경매 낙찰가", "원/kg", "21,298", "kn"),
        F("p", "송아지 한 마리 값", "만 원", "475", "kc"),
        F("r", "한 해 송아지 낳는 비율", "%", "65.1", "cr"),
        F("c", "한 마리 한 달 사육비", "원", "192,300", "cc"),
        F("x", "한 해 암소 값 하락", "%", "", NONE, "암소 값 하락"),
      ],
      calc: (v) => {
        const cow = v.w * v.s,
          q = Math.pow(1 - Math.min(v.x, 100) / 100, v.y),
          calf = ((v.y * v.r) / 100) * v.p * 1e4,
          c = 12 * v.y * v.c,
          d = v.n * (cow * q + calf - c - cow);
        return {
          label: "암소 " + fmt(v.n) + "마리를 " + v.y + "년 더 둘 때",
          head: d >= 0 ? "더 두면 " + man(d) + " 더 남아요" : "지금 출하가 " + man(-d) + " 더 남아요",
          rows: [
            ["지금 출하하면", man(v.n * cow)],
            ["송아지 판 돈", man(v.n * calf)],
            ["사육비", man(v.n * c)],
            ["그 뒤 암소 값", man(v.n * cow * q)],
            [
              "송아지 값이 이만큼 넘어야 이득",
              v.r ? man((c + cow * (1 - q)) / ((v.y * v.r) / 100)) : "계산할 수 없어요",
            ],
            ["자기 노동비·자본비까지 넣으면", sign(d - v.n * v.y * 12 * OWN.cow)],
          ],
          last: ["더 뒀을 때 차이", sign(d)],
          note: "송아지 값은 2026년 10월 암수 평균, 암소 낙찰가는 11월 평균이에요.",
        };
      },
    },
    {
      id: "herd",
      t: "늘릴까 줄일까",
      fields: [
        S("z", "하려는 것", "up", [
          ["up", "암소 늘리기"],
          ["down", "암소 줄이기"],
        ]),
        F("n", "늘리거나 줄일 마릿수", "마리", "5"),
        F(
          "b",
          "들이거나 파는 암소 값",
          "만 원",
          (q) => (q.z === "down" ? "" : "398"),
          (q) => (q.z === "down" ? OWN_VALUE : "kc"),
        ),
        F("m", "첫 송아지 팔 때까지", "개월", "24", "cs"),
        F("p", "송아지 한 마리 값", "만 원", "475", "kc"),
        F("r", "한 해 송아지 낳는 비율", "%", "65.1", "cr"),
        F("c", "한 마리 한 달 사육비", "원", "192,300", "cc"),
      ],
      calc: (v, raw) => {
        const yr = (v.r / 100) * v.p * 1e4 - 12 * v.c,
          yl = (v.r / 100) * v.p * 8e3 - 12 * v.c,
          up = raw.z === "up",
          inv = v.b * 1e4 + (up ? v.m * v.c : 0),
          t = yr > 0 ? inv / yr : 0;
        return up
          ? {
              label: "암소 " + fmt(v.n) + "마리를 늘릴 때",
              head:
                yr > 0
                  ? "들인 돈을 되찾는 데 약 " + (v.m / 12 + t).toFixed(1) + "년 걸려요"
                  : "늘릴수록 해마다 " + man(-v.n * yr) + " 손해예요",
              rows: [
                ["처음에 들어가는 돈", man(v.n * inv)],
                ["이익과 손해가 갈리는 송아지 값", v.r ? man((12 * v.c) / (v.r / 100)) : "계산할 수 없어요"],
                ["송아지 값이 20% 떨어지면", "한 해 " + sign(v.n * yl)],
                ["자기 노동비·자본비까지 넣으면", "한 해 " + sign(v.n * (yr - 12 * OWN.cow))],
              ],
              last: ["자리 잡은 뒤 한 해", sign(v.n * yr)],
              note: "지금 암송아지를 들이면 그 새끼는 2030년 말쯤 출하돼요. 농업관측센터는 2029년부터 도축이 다시 늘 것으로 봐요. 암소 값은 2026년 10월 암송아지 평균이에요.",
            }
          : {
              label: "암소 " + fmt(v.n) + "마리를 줄일 때",
              head:
                yr > 0
                  ? "약 " + t.toFixed(1) + "년 안에 접을 거라면 줄이는 게 나아요"
                  : "줄이면 해마다 " + man(-v.n * yr) + " 아껴요",
              rows: [
                ["지금 팔아 받는 돈", man(v.n * inv)],
                ["이익과 손해가 갈리는 송아지 값", v.r ? man((12 * v.c) / (v.r / 100)) : "계산할 수 없어요"],
                ["자기 노동비·자본비까지 넣으면", "한 해 " + sign(-v.n * (yr - 12 * OWN.cow))],
              ],
              last: ["줄인 뒤 한 해 차이", sign(-v.n * yr)],
              note: "2027년 하반기부터 사육 마릿수가 다시 늘 전망이에요.",
            };
      },
    },
  ];
}

function porkChoices(market: Market, now: number): Choice[] {
  const pointAt = (weeks: number) => market.future[futureIndex(market, { weeks })];
  const priceAt = (weeks: number) => pointAt(weeks).wholesale;
  const WEEKS = [1, 2, 3, 4, 6, 8];
  return [
    {
      id: "ship",
      t: "언제 출하할까",
      fields: [
        F("n", "출하할 마릿수", "마리", "100"),
        S(
          "m",
          "더 키울 기간",
          "1",
          WEEKS.map((w) => [String(w), `${w}주 더 (${monthOf(pointAt(w).month)}월 출하)`]),
        ),
        F("w", "지금 살아 있는 무게", "kg", "115", "pw"),
        F("g", "하루에 느는 무게", "kg", "0.81", "pg"),
        F("y", "잡은 뒤 남는 무게", "%", "76.3", "py"),
        F("c", "한 마리 하루 사육비", "원", "2,480", "pc"),
        F("s", "지금 경매 낙찰가", "원/kg", fmt(now), "an"),
        saleField(now, priceAt),
      ],
      calc: (v) => {
        const share = v.y / 100;
        const base = v.n * v.w * share * v.s;
        const { current, head, months } = compareShip(
          WEEKS.map((w) => {
            const weight = (v.w + v.g * 7 * w) * share;
            const cost = v.n * v.c * 7 * w;
            const sale = { weight, cost, net: (price: number) => v.n * weight * price - cost };
            return { key: w, name: `${w}주 뒤`, price: priceAt(w), sale, heavy: weight >= PORK_MAX };
          }),
          v.m,
          v.f,
          base,
        );
        const { weight, cost } = current.sale;
        const d = current.diff;
        return {
          label: `${fmt(v.n)}마리, ${v.m}주 더 키우면 ${moreOrLess(d)}`,
          head,
          months,
          rows: [
            ["지금 출하하면", exact(base)],
            [`${v.m}주 뒤 판매 금액`, exact(v.n * weight * current.mid)],
            ["더 키우는 비용", man(cost)],
            ["이 낙찰가를 넘어야 이득", `${won((base + cost) / (v.n * weight))}/kg`],
            ["값이 낮거나 높을 때", `${sign(current.lo)} ~ ${sign(current.hi)}`],
          ],
          last: ["더 키웠을 때 차이", sign(d)],
          note:
            `잡은 뒤 무게(도체)는 약 ${weight.toFixed(1)}kg이에요. ` +
            (current.heavy
              ? "1+등급 기준(83kg 이상 93kg 미만)을 넘어 등급이 떨어질 수 있어요. 깎이는 값은 넣지 않아서, 무게가 넘는 때는 추천에서 뺐어요."
              : "1+등급 무게 기준은 83kg 이상 93kg 미만이에요. 무게가 넘는 때는 추천에서 뺐어요."),
        };
      },
    },
    {
      id: "buy",
      t: "새끼돼지를 들일까",
      fields: [
        F("n", "들일 마릿수", "마리", "100"),
        F("p", "새끼돼지 한 마리 값", "원", "250,000", "pp"),
        F("c", "출하까지 한 마리 비용", "원", "", PIGC),
        F("w", "출하 때 도체(잡은 뒤) 무게", "kg", "87.8", "pd"),
        F("s", "팔 때 경매 낙찰가", "원/kg", "5,850", "qf"),
      ],
      calc: (v) => {
        const r = raise(v, 1),
          d = v.n * r.one;
        return {
          label: "새끼돼지 " + fmt(v.n) + "마리를 들일 때",
          head: d >= 0 ? "들이면 " + man(d) + " 남아요" : "들이면 " + man(-d) + " 손해예요",
          rows: [
            ["들어가는 돈", man(r.cost)],
            ["판매 금액", man(r.rev)],
            ["이 낙찰가를 넘어야 이득", won(r.be) + "/kg"],
            ["낙찰가가 10% 낮으면", sign(r.low)],
          ],
          last: ["남는 돈", sign(d)],
          note: "팔 때 낙찰가는 2027년 연평균 전망(5,750~5,950원)의 가운데 값이에요.",
        };
      },
    },
    {
      id: "calf",
      t: "새끼돼지, 팔까 키울까",
      fields: [
        F("n", "새끼돼지 마릿수", "마리", "100"),
        F("p", "지금 새끼돼지 값", "원", "250,000", "pp"),
        F("c", "출하까지 한 마리 비용", "원", "", PIGC),
        F("w", "출하 때 도체(잡은 뒤) 무게", "kg", "87.8", "pd"),
        F("s", "팔 때 경매 낙찰가", "원/kg", "5,850", "qf"),
      ],
      calc: (v) => {
        const r = raise(v, 1),
          d = v.n * r.one;
        return {
          label: "새끼돼지 " + fmt(v.n) + "마리 기준",
          head: d >= 0 ? "키워서 팔면 " + man(d) + " 더 남아요" : "지금 파는 쪽이 " + man(-d) + " 더 남아요",
          rows: [
            ["지금 새끼돼지로 팔면", man(v.n * v.p)],
            ["키워서 판 금액", man(r.rev)],
            ["키우는 비용", man(v.n * v.c)],
            ["이 낙찰가를 넘어야 이득", won(r.be) + "/kg"],
          ],
          last: ["키웠을 때 차이", sign(d)],
          note: "낙찰가가 10% 낮으면 " + sign(r.low) + "이에요. 키우다 죽는 돼지는 넣지 않았어요.",
        };
      },
    },
    {
      id: "cow",
      t: "어미돼지, 더 둘까 출하할까",
      fields: [
        F("n", "어미돼지 마릿수", "마리", "10"),
        F("b", "지금 출하하면 받는 값", "원", "", NONE),
        F("r", "한 해 젖 떼는 새끼", "마리", "22.4", "pr"),
        F("p", "젖 뗀 새끼 한 마리 값", "원", "", WEAN),
        F("c", "한 마리 한 해 비용", "원", "", NONE),
        F("x", "한 해 뒤 값 하락", "%", "", NONE, "어미 값 하락"),
      ],
      calc: (v) => {
        const d = v.n * (v.r * v.p - v.c - (v.b * v.x) / 100);
        return {
          label: "어미돼지 " + fmt(v.n) + "마리를 1년 더 둘 때",
          head: d >= 0 ? "더 두면 " + man(d) + " 더 남아요" : "지금 출하가 " + man(-d) + " 더 남아요",
          rows: [
            ["지금 출하하면", man(v.n * v.b)],
            ["새끼돼지 판 돈", man(v.n * v.r * v.p)],
            ["한 해 비용", man(v.n * v.c)],
            [
              "한 해 새끼가 이만큼 넘어야 이득",
              v.p ? ((v.c + (v.b * v.x) / 100) / v.p).toFixed(1) + "마리" : "계산할 수 없어요",
            ],
          ],
          last: ["더 뒀을 때 차이", sign(d)],
          note: "새끼 수가 이보다 적은 어미돼지부터 바꾸는 게 유리해요.",
        };
      },
    },
    {
      id: "herd",
      t: "늘릴까 줄일까",
      fields: [
        S("z", "하려는 것", "up", [
          ["up", "어미돼지 늘리기"],
          ["down", "어미돼지 줄이기"],
        ]),
        F("n", "늘리거나 줄일 마릿수", "마리", "10"),
        F(
          "b",
          "들이거나 파는 값",
          "원",
          (q) => (q.z === "down" ? "" : "810,905"),
          (q) => (q.z === "down" ? NONE : "pb"),
        ),
        F("r", "한 해 젖 떼는 새끼", "마리", "22.4", "pr"),
        F("p", "젖 뗀 새끼 한 마리 값", "원", "", WEAN),
        F("c", "한 마리 한 해 비용", "원", "", NONE),
      ],
      calc: (v, raw) => {
        const yr = v.r * v.p - v.c,
          yl = v.r * v.p * 0.8 - v.c,
          up = raw.z === "up",
          t = yr > 0 ? v.b / yr : 0;
        return {
          label: "어미돼지 " + fmt(v.n) + "마리를 " + (up ? "늘릴" : "줄일") + " 때",
          head: up
            ? yr > 0
              ? "들인 돈을 되찾는 데 약 " + t.toFixed(1) + "년 걸려요"
              : "늘릴수록 해마다 " + man(-v.n * yr) + " 손해예요"
            : yr > 0
              ? "줄이면 해마다 " + man(v.n * yr) + " 덜 벌어요"
              : "줄이면 해마다 " + man(-v.n * yr) + " 아껴요",
          rows: [
            [up ? "처음에 들어가는 돈" : "지금 팔아 받는 돈", man(v.n * v.b)],
            ["이익과 손해가 갈리는 새끼돼지 값", v.r ? won(v.c / v.r) : "계산할 수 없어요"],
            ["새끼돼지 값이 20% 떨어지면", "한 해 " + sign((up ? 1 : -1) * v.n * yl)],
          ],
          last: [up ? "늘린 뒤 한 해" : "줄인 뒤 한 해", sign((up ? 1 : -1) * v.n * yr)],
          note: "지금 교배하면 그 새끼는 2027년 10월쯤 출하돼요. 2027년 도매가는 올해와 비슷할 전망이고, 돼지고기 재고와 수입은 늘고 있어요. 축사를 새로 짓는 돈은 넣지 않았어요.",
        };
      },
    },
  ];
}
