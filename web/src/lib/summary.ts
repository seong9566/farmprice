import { FACTS } from "./calc/crop";
import { INFO, LIVE_TEXT, PRICE_NAME } from "./content";
import { FRUIT_NAME, type Fruit, type FruitMarket } from "./fruit";
import { isCrop, latestOf, monthOf, yearOf, type FuturePoint, type Item, type Market, type Range } from "./types";

export type AnyItem = Item | Fruit;

/** 실제로 값이 있는 품목만 넣는다. 아직 없는 분류는 품목이 생길 때 더한다. */
export const CATEGORIES: { name: string; items: AnyItem[] }[] = [
  { name: "채소류", items: ["onion", "garlic"] },
  { name: "과일류", items: ["apple", "pear"] },
  { name: "축산물", items: ["beef", "pork"] },
];

export type Summary = {
  id: AnyItem;
  name: string;
  /** 목록에 보이는 도매가가 무엇의 값인지 드러나는 이름 */
  priced: string;
  unit: string;
  month: string;
  wholesale: number;
  change: number;
  retail: { value: number; per: string; change: number } | null;
  /** 앞날의 대표 값. 예측을 멈췄으면 null */
  next: { label: string; range: Range | null; mid: number } | null;
};

const mean = (values: number[]) => values.reduce((sum, v) => sum + v, 0) / values.length;

/** 수확 때 예측으로 보여 줄 달. 6월이 남아 있으면 6월, 아니면 남은 수확 달 가운데 마지막 */
export function harvestPoint(market: Market): FuturePoint | null {
  if (!isCrop(market.item)) return null;
  const { harvestMonths } = FACTS[market.item];
  const found = market.future.filter((p) => p.season !== "next" && harvestMonths.includes(monthOf(p.month)));
  return found.find((p) => monthOf(p.month) === 6) ?? found.at(-1) ?? null;
}

/** 앞으로 열두 달의 평균 도매가. 지난 열두 달 평균과 견준다. */
export function nextAverage(market: Market) {
  const next = market.future.slice(0, 12).map((p) => p.wholesale.mid);
  const change = mean(next) / mean(market.past.slice(-12).map((p) => p.wholesale)) - 1;
  return { months: next.length, mid: mean(next), change: Math.abs(change) < 0.0005 ? 0 : change };
}

/** 저장 과일이 끝나는 달. 이미 다 팔렸으면 마지막 예측 달 */
export const fruitTarget = (market: FruitMarket) => market.future.findLast((p) => p.stored) ?? market.future.at(-1)!;

const shortMonth = (month: string) => `${yearOf(month)}년 ${monthOf(month)}월`;

export function summarizeItem(market: Market): Summary {
  const { item, past, hold } = market;
  const now = latestOf(market);
  const before = past[past.length - 13];
  const harvest = harvestPoint(market);
  const average = nextAverage(market);
  return {
    id: item,
    name: INFO[item].name,
    priced: item === "garlic" ? "통마늘" : INFO[item].name,
    unit: INFO[item].unit,
    month: now.month,
    wholesale: now.wholesale,
    change: now.wholesale / before.wholesale - 1,
    retail: {
      value: now.retail,
      per: isCrop(item) ? `원/kg${item === "garlic" ? " (깐마늘)" : ""}` : `원/100g (${LIVE_TEXT[item].cut})`,
      change: now.retail / before.retail - 1,
    },
    next: hold
      ? null
      : harvest
        ? { label: `${shortMonth(harvest.month)} 예측`, range: harvest.wholesale, mid: harvest.wholesale.mid }
        : { label: `앞으로 ${average.months}달 평균 예측`, range: null, mid: average.mid },
  };
}

export function summarizeFruit(market: FruitMarket): Summary {
  const now = market.past[market.past.length - 1];
  const before = market.past[market.past.length - 13];
  const target = fruitTarget(market);
  return {
    id: market.item,
    name: FRUIT_NAME[market.item],
    priced: FRUIT_NAME[market.item],
    unit: "좋은 등급(상품) 1kg",
    month: now.month,
    wholesale: now.wholesale,
    change: now.wholesale / before.wholesale - 1,
    retail: null,
    next: { label: `${shortMonth(target.month)} 예측`, range: target.wholesale, mid: target.wholesale.mid },
  };
}

/**
 * 이번 달 도매가를 조사된 날까지 넣어 냈는지. 매달 8일 기준 값이 9일부터 화면에 나온다.
 * 통마늘은 이번 달 값도 달마다의 예측 그대로라 빼야 한다.
 */
export const countedSoFar = (month: string, today: string | null) =>
  today !== null && today.slice(0, 7) === month && Number(today.slice(8)) >= 9;

export const wholesaleName = (item: Item) => PRICE_NAME[item].wholesale;
