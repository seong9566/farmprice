import { toScorecard } from "./scorecard";
import {
  SEASONS,
  type CropItem,
  type FuturePoint,
  type Item,
  type LiveItem,
  type Market,
  type PastPoint,
  type Range,
  type Reason,
  type Season,
} from "./types";

type PriceFiles = { history: string; forecast: string; accuracy: string };
export type CropFiles = PriceFiles & { reasons: string; backtest: string };
export type LiveFiles = PriceFiles;

type Row = Record<string, string>;

/** 따옴표가 없는 단순한 CSV만 다룬다. 칸 수가 다르면 멈춘다. */
export function parseCsv(text: string, name: string, required: string[]): Row[] {
  const [head, ...lines] = text
    .replace(/^\uFEFF/, "")
    .trim()
    .split(/\r?\n/);
  const columns = head.split(",");
  for (const column of required) if (!columns.includes(column)) throw new Error(`${name}: ${column} 칸이 없어요`);
  return lines.map((line, i) => {
    const cells = line.split(",");
    if (cells.length !== columns.length) throw new Error(`${name} ${i + 2}행: 칸 수가 달라요`);
    return Object.fromEntries(columns.map((column, j) => [column, cells[j]]));
  });
}

export function price(text: string, where: string) {
  const n = Number(text);
  if (!text || !Number.isFinite(n) || n <= 0) throw new Error(`${where}: 가격이 잘못됐어요 (${text})`);
  return Math.round(n);
}

const nextMonth = (month: string) => {
  const [y, m] = month.split("-").map(Number);
  return m === 12 ? `${y + 1}-01` : `${y}-${String(m + 1).padStart(2, "0")}`;
};

export function assertConsecutive(months: string[], name: string) {
  months.forEach((month, i) => {
    if (i && nextMonth(months[i - 1]) !== month) throw new Error(`${name}: ${months[i - 1]} 다음 달이 ${month}예요`);
  });
}

export function toRange(row: Row, where: string): Range {
  const range = { mid: price(row.mid, where), lo: price(row.low, where), hi: price(row.high, where) };
  if (range.lo > range.mid || range.mid > range.hi) throw new Error(`${where}: 범위가 뒤집혔어요`);
  return range;
}

const REASON_TEXT: [RegExp, string][] = [
  [/^예상 생산량/, "예상 생산량이 최근 5년 평균보다"],
  [/^생산량/, "올해 생산량이 최근 5년 평균보다"],
  [/재고/, "11월 말 재고가 1년 전보다"],
  [/수입량/, "최근 3개월 수입량이 5년 평균보다"],
];

function toReason(row: Row): Reason {
  if (row.direction !== "오를 이유" && row.direction !== "내릴 이유" && row.direction !== "비슷")
    throw new Error(`reasons.csv: 모르는 방향이에요 (${row.direction})`);
  const change = Number(row.change_pct);
  if (!row.change_pct || !Number.isFinite(change))
    throw new Error(`reasons.csv: 변화율이 잘못됐어요 (${row.change_pct})`);
  const subject = REASON_TEXT.find(([pattern]) => pattern.test(row.reason))?.[1] ?? `${row.reason}:`;
  return {
    kind: row.direction,
    text: `${subject} ${Math.abs(change).toFixed(1)}% ${change < 0 ? "적어요" : "많아요"}`,
    detail: row.in_price.toLowerCase() === "true" ? "예측 가격에 넣었어요" : "예측 가격에는 넣지 않았어요",
  };
}

type Prices = { past: PastPoint[]; future: FuturePoint[]; errorPct: number };

/** 지난 가격, 예측, 도매가 평균 오차를 읽는다. total은 accuracy.csv에서 전체 평균을 고르는 칸이다. */
function parsePrices(item: Item, files: PriceFiles, total: "season" | "lead"): Prices {
  const mine = (rows: Row[]) => rows.filter((row) => row.item === item);
  const garlic = item === "garlic";
  // 마늘은 농가가 파는 통마늘 도매가를 앞에 두고 깐마늘 도매가를 곁들인다.
  const main = garlic ? "bulb" : "wholesale";

  const past = mine(parseCsv(files.history, "history.csv", ["month", "item", "wholesale", "retail", main]))
    .map((row) => ({
      month: row.month,
      wholesale: price(row[main], `history.csv ${item} ${row.month}`),
      retail: price(row.retail, `history.csv ${item} ${row.month}`),
      ...(garlic && {
        peeled: price(row.wholesale, `history.csv ${item} ${row.month}`),
        carried: row.bulb_carried?.toLowerCase() === "true",
      }),
    }))
    .sort((a, b) => a.month.localeCompare(b.month));

  const rows = mine(
    parseCsv(files.forecast, "forecast.csv", [
      "item",
      "market",
      "month",
      ...(total === "season" ? ["season"] : []),
      "mid",
      "low",
      "high",
    ]),
  );
  const byMarket = (market: string) =>
    new Map(
      rows
        .filter((row) => row.market === market)
        .map((row): [string, { range: Range; season: Season | null }] => {
          const where = `forecast.csv ${item} ${row.month}`;
          const range = toRange(row, where);
          const season = SEASONS.find((s) => s === row.season) ?? null;
          if (total === "season" && !season) throw new Error(`${where}: 모르는 철이에요 (${row.season})`);
          return [row.month, { range, season }];
        }),
    );
  const wholesale = byMarket(main);
  const peeled = garlic ? byMarket("wholesale") : null;
  const retail = byMarket("retail");
  const future: FuturePoint[] = [...wholesale.keys()].sort().map((month) => {
    const w = wholesale.get(month)!;
    const r = retail.get(month);
    if (!r) throw new Error(`forecast.csv ${item} ${month}: 소매가가 없어요`);
    const p = peeled?.get(month);
    if (garlic && !p) throw new Error(`forecast.csv ${item} ${month}: 깐마늘 도매가가 없어요`);
    return { month, wholesale: w.range, retail: r.range, season: w.season, ...(p && { peeled: p.range }) };
  });
  if (past.length < 13 || !future.length) throw new Error(`${item}: 가격 자료가 모자라요`);
  assertConsecutive(
    [...past, ...future].map((point) => point.month),
    item,
  );

  const accuracy = parseCsv(files.accuracy, "accuracy.csv", ["item", "market", total, "model"]).find(
    (row) => row.item === item && row.market === main && row[total] === "all",
  );
  if (!accuracy) throw new Error(`accuracy.csv: ${item} 도매가 오차가 없어요`);

  return { past, future, errorPct: price(accuracy.model, "accuracy.csv") && Number(accuracy.model) };
}

export function parseCrop(item: CropItem, files: CropFiles): Market {
  const mine = (rows: Row[]) => rows.filter((row) => row.item === item);
  return {
    item,
    ...parsePrices(item, files, "season"),
    hold: false,
    reasons: mine(
      parseCsv(files.reasons, "reasons.csv", ["item", "reason", "change_pct", "direction", "in_price"]),
    ).map(toReason),
    scorecard: toScorecard(
      mine(parseCsv(files.backtest, "backtest.csv", ["item", "target_year", "month", "h", "actual", "model"])).map(
        (row) => {
          const where = `backtest.csv ${item} ${row.month}`;
          return {
            year: price(row.target_year, where),
            month: row.month,
            ahead: price(row.h, where),
            actual: price(row.actual, where),
            model: price(row.model, where),
          };
        },
      ),
    ),
  };
}

export function parseLive(item: LiveItem, files: LiveFiles, hold: boolean, reasons: Reason[]): Market {
  return { item, ...parsePrices(item, files, "lead"), hold, reasons, scorecard: null };
}
