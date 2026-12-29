import { FEASTS } from "./content";
import { monthOf, type Range } from "./types";

/** 사과·배는 소매가가 없다. */
type Prices = {
  past: { month: string; wholesale: number; retail?: number }[];
  future: { month: string; wholesale: Range; retail?: Range | null }[];
  hold: boolean;
};

/** 그래프 한 점. 가격이 없는 칸은 비워서 선이 끊기게 한다. */
export type ChartRow = {
  x: number;
  month: string;
  isFuture: boolean;
  wholesale?: number;
  retail?: number;
  nextWholesale?: number;
  nextRetail?: number;
  wholesaleBand?: [number, number];
  retailBand?: [number, number];
  /** 풍선말에 쓰는 실제 범위. 이어 붙이려고 넣은 점에는 없다. */
  wholesaleRange?: Range;
  retailRange?: Range;
};

export function chartRows(market: Prices, pastMonths: number): { rows: ChartRow[]; split: number } {
  const past = market.past.slice(-pastMonths);
  const lastIndex = past.length - 1;
  const rows: ChartRow[] = past.map((p, x) => ({
    x,
    month: p.month,
    isFuture: false,
    wholesale: p.wholesale,
    retail: p.retail,
    // 예측 선과 폭이 마지막 실제 가격에서 이어지게 한다.
    ...(x === lastIndex && !market.hold
      ? {
          nextWholesale: p.wholesale,
          wholesaleBand: [p.wholesale, p.wholesale] as [number, number],
          ...(p.retail !== undefined && market.future[0].retail
            ? { nextRetail: p.retail, retailBand: [p.retail, p.retail] as [number, number] }
            : {}),
        }
      : {}),
  }));
  market.future.forEach((p, i) => {
    const row: ChartRow = { x: past.length + i, month: p.month, isFuture: true };
    if (!market.hold) {
      Object.assign(row, {
        nextWholesale: p.wholesale.mid,
        wholesaleBand: [p.wholesale.lo, p.wholesale.hi],
        wholesaleRange: p.wholesale,
      });
      if (p.retail)
        Object.assign(row, {
          nextRetail: p.retail.mid,
          retailBand: [p.retail.lo, p.retail.hi],
          retailRange: p.retail,
        });
    }
    rows.push(row);
  });
  return { rows, split: past.length - 0.5 };
}

/** 세로축 눈금을 보기 좋은 간격으로 맞춘다. */
export function niceTicks(values: number[]) {
  const lo = Math.min(...values);
  const hi = Math.max(...values);
  const raw = (hi - lo || 1) / 4;
  const power = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * power).find((s) => s >= raw)!;
  const from = Math.floor(lo / step) * step;
  const to = Math.ceil(hi / step) * step;
  return Array.from({ length: Math.round((to - from) / step) + 1 }, (_, i) => from + i * step);
}

/** 짧은 기간은 두 달마다, 긴 기간은 1월과 7월에만 달 이름을 적는다. */
export function monthLabels(rows: ChartRow[], dense: boolean) {
  const last = rows.findIndex((r) => r.isFuture) - 1;
  return rows.map((row, i) => ({
    x: row.x,
    text: (dense ? (i - last) % 2 === 0 : [1, 7].includes(monthOf(row.month)))
      ? row.month.slice(2).replace("-", ".")
      : "",
    /** 휴대폰처럼 좁은 화면에서는 겹치지 않게 숨기는 달 */
    minor: dense ? (i - last) % 4 !== 0 : monthOf(row.month) !== 1,
    now: i === last,
    feast: FEASTS.find((f) => f.month === row.month)?.name,
  }));
}
