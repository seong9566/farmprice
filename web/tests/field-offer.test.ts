import { describe, expect, it } from "vitest";
import { CROP_START } from "@/lib/calc/crop";
import { offerCalc, offerView } from "@/lib/calc/field-offer";
import { toScorecard } from "@/lib/scorecard";
import type { FuturePoint, Market, Season } from "@/lib/types";

const point = (month: string, season: Season): FuturePoint => ({
  month,
  season,
  wholesale: { mid: 1000, lo: 700, hi: 1300 },
  retail: null,
});
const market: Market = {
  item: "onion",
  past: [{ month: "2026-11", wholesale: 2000, retail: 3000 }],
  future: [point("2027-03", "old"), point("2027-06", "early"), point("2027-07", "main")],
  hold: false,
  reasons: [],
  errorPct: 20,
  scorecard: null,
};
// 100평에서 2,000kg. 평당 10,000원이면 kg당 500원이다.
const input = { ...CROP_START.onion, area: "100", yield: "2,000", offer: "10,000" };
const view = (edits: Partial<typeof input> = {}) => offerView("onion", market, { ...input, ...edits })!;

describe("밭떼기 제안가 비교", () => {
  it("드는 돈을 모르면 얼마부터 밭떼기가 나은지 알려 준다", () => {
    expect(view().label).toBe("부른 값은 kg당 500원이에요");
    expect(view().head).toBe("직접 팔 때 드는 돈이 kg당 500원을 넘으면 밭떼기가 나아요");
    expect(view().rows[2][1]).toBe("kg당 200원만 넘어도 밭떼기가 나아요");
    expect(view({ offer: "20,000" }).head).toBe("부른 값이 예상 값보다 높아요");
  });

  it("값이 낮거나 높을 때까지 보고 어느 쪽이 나은지 말한다", () => {
    // (1,000 − 300) × 2,000kg = 140만 원, 밭떼기 100만 원
    expect(view({ offerCost: "300" }).head).toBe(
      "어느 쪽이 나을지 확실하지 않아요. 예상대로면 직접 파는 쪽이 40만 원 더 남아요",
    );
    expect(view({ offerCost: "100" }).head).toBe("값이 낮게 나와도 직접 파는 쪽이 나아요");
    expect(view({ offerCost: "900" }).head).toBe("값이 높게 나와도 밭떼기가 나아요");
  });

  it("요즘 받는 값을 적으면 그 비율로 예상 값을 맞춘다", () => {
    expect(view({ price: "500" }).rows[1][1]).toBe("kg당 500원 (350~650원)");
  });

  it("계산기 모양으로 옮기고, 받는 값을 모르면 도매가로 쳤다고 말한다", () => {
    const calc = offerCalc("onion", market, { ...input, mode: "offer" })!;
    expect(calc.choices.find((c) => c.on)?.id).toBe("offer");
    expect(calc.head).toMatch(/^도매가로 치면, /);
    expect(calc.last).toEqual({ name: "밭떼기로 받는 돈", value: "100만 원", negative: false });
    expect(calc.rows.map(([name]) => name)).not.toContain("밭떼기로 받는 돈");
    expect(offerCalc("onion", market, { ...input, price: "500" })!.head).not.toContain("도매가로 치면");
    expect(offerCalc("onion", market, { ...input, offer: "" })!.ready).toBe(false);
  });

  it("칸이 비면 계산하지 않고, 수확 달 예측이 없으면 보이지 않는다", () => {
    expect(view({ offer: "" }).rows).toEqual([]);
    expect(view({ area: "", yield: "" }).head).toBe("땅 넓이를 적어 주세요");
    expect(offerView("garlic", market, { ...CROP_START.garlic, offer: "10,000", price: "" })?.rows).toEqual([]);
    expect(offerView("onion", { ...market, future: [point("2027-09", "main")] }, input)).toBeNull();
  });
});

it("성적표는 예측한 해의 1월부터 달마다의 오차를 평균 낸다", () => {
  const row = (year: number, month: string, ahead: number, actual: number, model: number) => ({
    year,
    month,
    ahead,
    actual,
    model,
  });
  const card = toScorecard([
    row(2025, "2024-12", 1, 100, 500),
    row(2025, "2025-01", 2, 100, 90),
    row(2025, "2025-02", 3, 100, 130),
    row(2026, "2026-01", 2, 200, 200),
  ])!;
  expect(card.madeIn).toBe(12);
  expect(card.years.map((y) => y.year)).toEqual([2026, 2025]);
  expect(card.years[1]).toMatchObject({ months: 2, lastMonth: 2, actual: 100, predicted: 110 });
  expect(card.years[1].errorPct).toBeCloseTo(20);
  expect(toScorecard([row(2025, "2025-08", 1, 100, 90)])?.madeIn).toBe(8);
  expect(toScorecard([])).toBeNull();
});
