import type { Item, Role } from "./types";
import type { Fruit } from "./fruit";

// 이 사이트를 쓸 사람이 있는지 알아보려고 방문 수를 세고 의견을 받는다.

/** 시작하는 날. 처리방침에 먼저 알리고 이날부터 켜진다. 바꾸면 처리방침의 날짜도 함께 바뀐다. */
export const LISTEN_FROM = "2027-01-06";

export const listening = (now = Date.now()) => now >= Date.parse(`${LISTEN_FROM}T00:00:00+09:00`);

/** 로그인하고 돌아온 주소에는 로그인 코드가 붙으므로, 방문 수를 셀 때는 화면 주소만 보낸다. */
export function pageOnly(url: string) {
  const { origin, pathname } = new URL(url);
  return origin + pathname;
}

export const WHO = [
  ["crop", "양파·마늘 농사"],
  ["fruit", "사과·배 농사"],
  ["livestock", "한우·돼지 농가"],
  ["shop", "정육점·식당·유통"],
  ["other", "그 밖"],
] as const;
export const PLAN = [
  ["yes", "쓸 것 같아요"],
  ["unsure", "잘 모르겠어요"],
  ["no", "안 쓸 것 같아요"],
] as const;
export const MAX_MESSAGE = 500;

export type Feedback = {
  screen: `${Role}/${Item | Fruit}`;
  who: (typeof WHO)[number][0];
  plan: (typeof PLAN)[number][0];
  message: string;
};
