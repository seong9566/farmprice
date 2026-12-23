import { expect, it } from "vitest";
import { outlookRows, PORK_OUTLOOK } from "@/lib/outlook";
import type { Market } from "@/lib/types";

const point = (month: string) => ({
  month,
  wholesale: { mid: 5000, lo: 4500, hi: 5500 },
  retail: null,
  season: null,
});
const market = (months: string[], more: Partial<Market> = {}): Market => ({
  item: "pork",
  past: [],
  future: months.map(point),
  hold: false,
  reasons: [],
  errorPct: 8,
  scorecard: null,
  ...more,
});

it("월보가 전망한 달 가운데 아직 앞에 남은 달만, 월보 범위 그대로 보여 준다", () => {
  const rows = outlookRows(market(["2027-01", "2027-02", "2027-03"]));
  expect(rows.map((r) => r.month)).toEqual(["2027-01", "2027-02"]);
  expect(rows[0].theirs).toEqual(PORK_OUTLOOK.months["2027-01"]);
  expect(rows[0].ours.mid).toBe(5000);
});

it("전망한 달이 다 지났거나, 예측을 멈췄거나, 돼지가 아니면 비운다", () => {
  expect(outlookRows(market(["2027-03"]))).toEqual([]);
  expect(outlookRows(market(["2027-01"], { hold: true }))).toEqual([]);
  expect(outlookRows(market(["2027-01"], { item: "beef" }))).toEqual([]);
});
