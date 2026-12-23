import { KREI_PIG } from "./content";
import type { FuturePoint, Market } from "./types";

// 농업관측센터 돼지 월보의 도매가 전망. 새 월보(3·6·9·12월 초)가 나오면 여기와 content.ts의 KREI_PIG를 고친다.
// 이용 조건이 "내용 변경 불가, 출처 표시"라서 월보에 적힌 범위를 그대로 옮기고, 우리 예측에는 섞지 않는다.

export type Outlook = { source: string; url: string; months: Record<string, { lo: number; hi: number }> };

export const PORK_OUTLOOK: Outlook = {
  source: "한국농촌경제연구원 농업관측센터 축산관측(돼지) 2026년 12월호",
  url: KREI_PIG,
  months: {
    "2026-12": { lo: 5450, hi: 5650 },
    "2027-01": { lo: 5200, hi: 5400 },
    "2027-02": { lo: 4950, hi: 5150 },
  },
};

export type OutlookRow = { month: string; ours: FuturePoint["wholesale"]; theirs: { lo: number; hi: number } };

/** 아직 실제 가격이 나오지 않은 달만 견준다. 예측을 멈춘 동안에는 우리 값이 없어 비운다. */
export function outlookRows(market: Market, outlook = PORK_OUTLOOK): OutlookRow[] {
  if (market.item !== "pork" || market.hold) return [];
  return market.future.flatMap(({ month, wholesale }) => {
    const theirs = outlook.months[month];
    return theirs ? [{ month, ours: wholesale, theirs }] : [];
  });
}
