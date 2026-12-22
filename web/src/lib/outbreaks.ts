import type { LiveItem } from "./types";

// 사람이 고르는 전염병 안내. 새 발생이 나오면 OUTBREAKS만 고친다. 확인일에서 28일이 지나면 '지금' 안내만 저절로 내려간다.

export type Outbreak = { title: string; date: string; detail: string; url: string };
export type PastCase = { when: string; what: string; moved: string; url?: string };

export const ALERT_DAYS = 28;

export const OUTBREAKS: Record<LiveItem, Outbreak | null> = {
  pork: {
    title: "돼지농장에서 구제역이 이어지고 있어요",
    date: "2026-12-20",
    detail:
      "12월에 경기 안성·용인과 충북 청주·충주 등에서 확인됐어요. 도매가는 11월 30일 5,591원에서 12월 2일 5,779원으로 올랐다가 17일 5,485원으로 내려왔어요.",
    url: "https://www.livesnews.com/news/article.html?no=67285",
  },
  beef: {
    title: "전남 강진 소 농장에서 구제역이 확인됐어요",
    date: "2026-12-22",
    detail: "올해 27번째 구제역이고, 그중 20건이 소 농장이에요. 12월에는 경기와 충북 돼지농장에서도 이어졌어요.",
    url: "https://www.pigpeople.net/news/article.html?no=20570",
  },
};

export const PAST_CASES: Record<LiveItem, PastCase[]> = {
  pork: [
    {
      when: "2019.09",
      what: "국내 첫 아프리카돼지열병",
      moved: "도매가가 이틀 만에 41% 올랐다가, 한 달 뒤에는 발생 전보다 33% 낮아졌어요",
      url: "https://kpinews.kr/newsView/179545546595115",
    },
    {
      when: "2018.03",
      what: "돼지농장 구제역",
      moved: "도매가가 사흘 동안 25% 올랐고, 1주 뒤에는 8% 높은 정도로 줄었어요",
    },
    {
      when: "2010.11",
      what: "구제역 대유행, 돼지 약 332만 마리 살처분",
      moved: "생산자 가격이 두 달 뒤 62%, 넉 달 뒤 77% 올랐어요",
      url: "https://seoul.co.kr/news/society/2011/03/25/20110325011017",
    },
  ],
  beef: [
    {
      when: "2025.03",
      what: "전남 영암 한우농장 구제역",
      moved: "등심 소매가가 석 달 사이 가장 낮을 때 발생 전보다 4~10% 내려갔어요 (등급마다 달라요)",
      url: "https://www.newsis.com/view/NISX20250314_0003098867",
    },
    {
      when: "2023.10",
      what: "국내 첫 럼피스킨",
      moved: "등심 소매가가 석 달 동안 발생 전보다 5% 낮은 날부터 8% 높은 날까지 있었어요",
      url: "https://www.mafra.go.kr/bbs/FMD-AI2/843/567921/artclView.do",
    },
    {
      when: "2010.11",
      what: "구제역 대유행, 소 약 15만 마리 살처분",
      moved: "생산자 가격이 여섯 달 뒤 20% 내려갔어요",
      url: "https://seoul.co.kr/news/society/2011/03/25/20110325011017",
    },
  ],
};

/** 확인일부터 28일 동안만 지금 도는 병으로 본다. today는 YYYY-MM-DD. */
export function activeOutbreak(item: LiveItem, today: string): Outbreak | null {
  const found = OUTBREAKS[item];
  if (!found) return null;
  const days = (Date.parse(today) - Date.parse(found.date)) / 86_400_000;
  return days >= 0 && days <= ALERT_DAYS ? found : null;
}
