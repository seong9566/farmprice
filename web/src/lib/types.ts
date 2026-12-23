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

/**
 * month는 "2026-11" 꼴. 농가가 파는 것에 맞춰 마늘의 wholesale은 통마늘 도매가이고,
 * peeled는 깐마늘 도매가다. carried는 통마늘 조사가 없어 앞달 값을 이은 달이다. 마늘 소매가는 깐마늘 값이다.
 */
export type PastPoint = { month: string; wholesale: number; retail: number; peeled?: number; carried?: boolean };
export type FuturePoint = {
  month: string;
  wholesale: Range;
  retail: Range | null;
  season: Season | null;
  peeled?: Range;
};

export type Reason = { kind: "오를 이유" | "내릴 이유" | "비슷"; text: string; detail: string };

/** 한 해의 도매가를 미리 예측했다고 치고 실제 값과 비교한 것 */
export type ScoreYear = {
  year: number;
  /** 비교한 달 수와 마지막 달 */
  months: number;
  lastMonth: number;
  actual: number;
  predicted: number;
  /** 달마다 빗나간 정도의 평균(%) */
  errorPct: number;
};
/** madeIn은 예측한 때(몇 월 초), years는 최근 해부터 */
export type Scorecard = { madeIn: number; years: ScoreYear[] };

export type Market = {
  item: Item;
  past: PastPoint[];
  future: FuturePoint[];
  /** 큰 가축 질병 등으로 예측을 멈춘 상태 */
  hold: boolean;
  reasons: Reason[];
  /** 과거 검증의 도매가 평균 오차(%) */
  errorPct: number;
  /** 해마다의 예측 성적. 양파·마늘만 있다. */
  scorecard: Scorecard | null;
};

export const yearOf = (month: string) => Number(month.slice(0, 4));
export const monthOf = (month: string) => Number(month.slice(5, 7));
export const latestOf = (market: Market) => market.past[market.past.length - 1];
