import type { Fruit, FruitMarket } from "./fruit";
import { assertConsecutive, parseCsv, price, toRange } from "./parse-crop";
import { toScorecard } from "./scorecard";
import type { Reason } from "./types";

export type FruitFiles = { history: string; forecast: string; backtest: string; supply: string };

/** 생산량이 3% 안에서 다르면 비슷하다고 본다. */
const SIMILAR = 3;

function toReason(year: number, change: number, next: boolean): Reason {
  const size = `최근 5년 평균보다 ${Math.abs(change).toFixed(1)}% ${change < 0 ? "적어요" : "많아요"}`;
  return {
    kind: Math.abs(change) < SIMILAR ? "비슷" : change < 0 ? "오를 이유" : "내릴 이유",
    text: next ? `${year}년 가을에 거둘 양은 ${size}` : `${year}년에 거둔 양은 ${size}`,
    detail: next
      ? "지금까지 나온 자료로 어림한 양이고, 8월부터의 예측에 넣었어요"
      : "관측월보가 어림한 양이에요. 7월까지의 예측에는 넣지 않았어요",
  };
}

export function parseFruit(item: Fruit, files: FruitFiles): FruitMarket {
  const rows = (name: keyof FruitFiles, columns: string[]) =>
    parseCsv(files[name], `${name}.csv`, ["item", ...columns]).filter((row) => row.item === item);

  const past = rows("history", ["month", "variety", "wholesale"]).map((row) => ({
    month: row.month,
    variety: row.variety,
    wholesale: price(row.wholesale, `history.csv ${item} ${row.month}`),
  }));
  const future = rows("forecast", ["month", "variety", "stored", "mid", "low", "high"]).map((row) => ({
    month: row.month,
    variety: row.variety,
    stored: row.stored === "True",
    wholesale: toRange(row, `forecast.csv ${item} ${row.month}`),
  }));
  if (past.length < 13 || !future.length) throw new Error(`${item}: 가격 자료가 모자라요`);
  assertConsecutive(
    [...past, ...future].map((point) => point.month),
    item,
  );

  const scorecard = toScorecard(
    rows("backtest", ["target_year", "month", "h", "actual", "model"]).map((row) => {
      const where = `backtest.csv ${item} ${row.month}`;
      return {
        year: price(row.target_year, where),
        month: row.month,
        ahead: price(row.h, where),
        actual: price(row.actual, where),
        model: price(row.model, where),
      };
    }),
  );
  if (!scorecard) throw new Error(`${item}: 예측 성적이 없어요`);
  const months = scorecard.years.reduce((sum, y) => sum + y.months, 0);
  const errorPct = scorecard.years.reduce((sum, y) => sum + y.errorPct * y.months, 0) / months;

  const supply = rows("supply", ["crop_year", "change_pct"]);
  // 마지막 줄이 다음에 거둘 해다. 묵은 과일이 다 팔린 뒤에는 그 한 줄만 있다.
  const reasons = supply.map((row, i) => {
    const change = Number(row.change_pct);
    if (!row.change_pct || !Number.isFinite(change)) throw new Error(`supply.csv ${item}: 변화율이 잘못됐어요`);
    return toReason(price(row.crop_year, "supply.csv"), change, i === supply.length - 1);
  });
  return { item, past, future, reasons, scorecard, errorPct: Math.round(errorPct * 10) / 10 };
}
