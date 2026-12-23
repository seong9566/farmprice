import type { FuturePoint, PastPoint, Reason, Scorecard } from "./types";

/** 사과·배는 도매가 예측만 있고 계산기와 상담이 없어 Item과 따로 둔다. 농가용에만 보인다. */
export const FRUITS = ["apple", "pear"] as const;
export type Fruit = (typeof FRUITS)[number];
export const isFruit = (item: string): item is Fruit => FRUITS.some((fruit) => fruit === item);

export const FRUIT_NAME: Record<Fruit, string> = { apple: "사과", pear: "배" };

/** 달마다 그때 주로 팔리는 품종의 값이라 품종을 함께 적는다. */
type Variety = { variety: string };
export type FruitMarket = {
  item: Fruit;
  past: (Pick<PastPoint, "month" | "wholesale"> & Variety)[];
  /** stored는 올해 거둬 창고에 둔 과일이 팔리는 달 */
  future: (Pick<FuturePoint, "month" | "wholesale"> & Variety & { stored: boolean })[];
  reasons: Reason[];
  scorecard: Scorecard;
  /** 성적표에 나온 모든 달의 평균 오차(%) */
  errorPct: number;
};
