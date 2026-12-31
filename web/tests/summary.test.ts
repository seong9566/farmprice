import { describe, expect, it } from "vitest";
import { feastMeat } from "@/lib/content";
import { getSummaries } from "@/lib/market";
import { CATEGORIES, countedSoFar } from "@/lib/summary";
import { futureIndex, type Market } from "@/lib/types";

describe("품목 목록", () => {
  it("분류에 넣은 품목은 모두 값이 있고, 값이 있는 품목은 모두 분류에 있다", () => {
    const ids = getSummaries().map((s) => s.id);
    expect(CATEGORIES.flatMap((c) => c.items).sort()).toEqual([...ids].sort());
    for (const s of getSummaries()) expect(s.wholesale).toBeGreaterThan(0);
  });
});

it("이번 달 값은 조사된 날이 들어간 뒤에만 '지금까지'라고 부른다", () => {
  expect(countedSoFar("2026-12", "2026-12-30")).toBe(true);
  expect(countedSoFar("2026-12", "2026-12-05")).toBe(false);
  expect(countedSoFar("2026-12", "2027-01-10")).toBe(false);
  expect(countedSoFar("2026-12", null)).toBe(false);
});

it("설이 달 초면 설 고기는 앞달에 산다고 알린다", () => {
  expect(["2027-01", "2027-02", "2027-03", "2027-09"].map(feastMeat)).toEqual(["설 고기", "설 지난 뒤", "", "추석"]);
});

it("오늘이 예측 첫 달을 지났으면 그만큼 뒤의 달을 고른다", () => {
  const future = ["2026-12", "2027-01", "2027-02", "2027-03"].map((month) => ({ month }));
  const at = (today: string | undefined, months: number) =>
    futureIndex({ future, today } as unknown as Market, { months });
  expect([at(undefined, 1), at("2026-12-30", 1), at("2027-01-03", 1), at("2027-01-03", 9)]).toEqual([1, 1, 2, 3]);
});
