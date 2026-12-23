import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { chartRows } from "@/lib/chart";
import { FRUITS } from "@/lib/fruit";
import { parseFruit, type FruitFiles } from "@/lib/parse-fruit";

const read = (name: string) => readFileSync(`data/fruit/${name}.csv`, "utf8");
const files: FruitFiles = {
  history: read("history"),
  forecast: read("forecast"),
  backtest: read("backtest"),
  supply: read("supply"),
};

describe("사과·배 자료", () => {
  it.each(FRUITS)("%s: 실제 파일을 읽고 성적표를 만든다", (item) => {
    const market = parseFruit(item, files);
    expect(market.scorecard.madeIn).toBe(12);
    expect(market.scorecard.years.length).toBeGreaterThanOrEqual(10);
    expect(market.reasons.length).toBeGreaterThan(0);
    // 저장 과일은 7월까지, 햇과일은 8월부터
    const last = market.future[market.future.length - 1].month.slice(0, 4);
    for (const p of market.future) expect(p.stored).toBe(p.month.slice(0, 4) !== last || Number(p.month.slice(5)) <= 7);
  });

  it("소매가가 없어도 예측 선이 마지막 도매가에서 이어진다", () => {
    const market = parseFruit("apple", files);
    const { rows } = chartRows({ ...market, hold: false }, 12);
    expect(rows[11].nextWholesale).toBe(rows[11].wholesale);
    expect(rows.every((row) => row.nextRetail === undefined && row.retailBand === undefined)).toBe(true);
  });

  it("범위가 뒤집히거나 달이 빠지면 멈춘다", () => {
    const swapped = files.forecast.replace(/^(apple,.*?),(\d+),(\d+),(\d+)$/m, "$1,$2,$4,$3");
    expect(() => parseFruit("apple", { ...files, forecast: swapped })).toThrow("범위가 뒤집혔어요");
    const missing = files.history.replace(/^2025-03,apple.*\n/m, "");
    expect(() => parseFruit("apple", { ...files, history: missing })).toThrow("다음 달이");
  });
});
