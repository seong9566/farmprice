import { expect, it } from "vitest";
import { chartRows } from "@/lib/chart";
import { getMarket } from "@/lib/market";
import { ITEMS } from "@/lib/types";

it.each(ITEMS)("%s: 저장소에 든 가격 파일을 읽고 그래프로 잇는다", (item) => {
  const market = getMarket(item);
  expect(market.past.length).toBeGreaterThanOrEqual(13);
  expect(market.future.length).toBeGreaterThanOrEqual(4);
  expect(market.reasons.length).toBeGreaterThan(0);
  const { rows, split } = chartRows(market, 12);
  const last = rows[Math.floor(split)];
  expect(last.nextWholesale).toBe(last.wholesale);
  expect(rows).toHaveLength(12 + market.future.length);
});

it.each(["onion", "garlic"] as const)("%s: 성적표의 평균이 공개한 오차와 맞는다", (item) => {
  const { scorecard, errorPct } = getMarket(item);
  const { years } = scorecard!;
  const months = years.reduce((sum, y) => sum + y.months, 0);
  const average = years.reduce((sum, y) => sum + y.errorPct * y.months, 0) / months;
  expect(Math.abs(average - errorPct!)).toBeLessThan(0.15);
});
