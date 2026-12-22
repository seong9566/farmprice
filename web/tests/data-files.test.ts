import { expect, it } from "vitest";
import { chartRows } from "@/lib/chart";
import { getMarket } from "@/lib/market";
import { ITEMS } from "@/lib/types";

it.each(ITEMS)("%s: 저장소에 든 가격 파일을 읽고 그래프로 잇는다", (item) => {
  const market = getMarket(item);
  expect(market.past.length).toBeGreaterThanOrEqual(13);
  expect(market.future.length).toBeGreaterThanOrEqual(9);
  expect(market.reasons.length).toBeGreaterThan(0);
  const { rows, split } = chartRows(market, 12);
  const last = rows[Math.floor(split)];
  expect(last.nextWholesale).toBe(last.wholesale);
  expect(rows).toHaveLength(12 + market.future.length);
});
