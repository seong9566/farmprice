export const ITEMS = ["onion", "garlic", "beef", "pork"] as const;
export type Item = (typeof ITEMS)[number];
export type CropItem = "onion" | "garlic";
export type LiveItem = "beef" | "pork";
export type Role = "farm" | "shop";

export const isCrop = (item: Item): item is CropItem => item === "onion" || item === "garlic";
/** 정육점용은 한우와 돼지만 있다. */
export const itemsFor = (role: Role): Item[] => (role === "shop" ? ["beef", "pork"] : [...ITEMS]);

export type Range = { mid: number; lo: number; hi: number };
/** old: 묵은 저장분, early: 조생종, main: 햇작물, next: 햇작물을 이듬해에 파는 저장분 */
export const SEASONS = ["old", "early", "main", "next"] as const;
export type Season = (typeof SEASONS)[number];

/** month는 "2026-11" 꼴 */
export type PastPoint = { month: string; wholesale: number; retail: number };
export type FuturePoint = { month: string; wholesale: Range; retail: Range | null; season: Season | null };

export type Reason = { kind: "오를 이유" | "내릴 이유" | "비슷"; text: string; detail: string };

export type Market = {
  item: Item;
  past: PastPoint[];
  future: FuturePoint[];
  /** 큰 가축 질병 등으로 예측을 멈춘 상태 */
  hold: boolean;
  reasons: Reason[];
  /** 과거 검증의 평균 오차(%). 양파·마늘만 있다. */
  errorPct: number | null;
  /** 내년 평균 전망. 한우·돼지만 있다. */
  nextYearAverage: number | null;
};

export const yearOf = (month: string) => Number(month.slice(0, 4));
export const monthOf = (month: string) => Number(month.slice(5, 7));
export const latestOf = (market: Market) => market.past[market.past.length - 1];
