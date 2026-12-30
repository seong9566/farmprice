import type { Item, LiveItem, Reason } from "./types";

// 사람이 고르는 글과 표. 새 관측 자료나 소식이 나오면 여기를 고친다.

const KREI = "https://aglook.krei.re.kr/main/uObserveMonth";
export const KREI_COW = `${KREI}/OVR0000000015/download/8796/ORGTEXT_FILE`;
export const KREI_PIG = `${KREI}/OVR0000000017/download/8795/ORGTEXT_FILE`;
const KREI_VEG = `${KREI}/OVR0000000036/download/8727/ORGTEXT_FILE`;
const MAFRA = "https://www.mafra.go.kr/bbs/home";

export type News = { title: string; date: string; url: string };
export type Info = {
  name: string;
  unit: string;
  tag: string;
  notice: string;
  /** 알림에 나온 일이 있던 달("2026-12"). 두 달이 지나면 알림을 숨긴다. */
  noticeMonth: string;
  reasonSource: string;
  news: News[];
};

export const INFO: Record<Item, Info> = {
  onion: {
    name: "양파",
    unit: "좋은 등급(상품) 1kg",
    tag: "수급",
    notice: "내년에 거둘 양파가 최근 5년 평균보다 10.9% 적을 것으로 보여요 (2026년 12월)",
    noticeMonth: "2026-12",
    reasonSource: "한국농촌경제연구원 농업관측 2026년 12월호, 국가데이터처, 관세청",
    news: [
      {
        title: "정부, 중만생종 양파 2만 톤 수매해 비축",
        date: "2026.06.04",
        url: "https://mobile.newsis.com/view/NISX20260602_0003653909",
      },
      {
        title: "넘치는 양파 4만 8천 톤, 출하를 멈춰 시장에서 빼기로",
        date: "2026.05",
        url: `${MAFRA}/793/578231/artclView.do`,
      },
      {
        title: "비축 양파 1만 5천 톤 수출, 9,600톤은 값이 크게 오를 때만 방출",
        date: "2026.02.04",
        url: `${MAFRA}/792/576795/artclView.do`,
      },
    ],
  },
  garlic: {
    name: "마늘",
    unit: "통마늘 1kg",
    tag: "정책과 수급",
    notice: "2027년산 마늘 심는 땅이 올해보다 1.1% 늘 것으로 조사됐어요 (2026년 12월)",
    noticeMonth: "2026-12",
    reasonSource: "한국농촌경제연구원 농업관측 2026년 12월호, 국가데이터처, 관세청",
    news: [
      { title: "2027년산 마늘 재배의향 조사 결과 23,082ha", date: "2026.08", url: KREI_VEG },
      {
        title: "마트·전통시장 국산 농산물 최대 40% 할인 지원",
        date: "2025.05.22",
        url: `${MAFRA}/792/574289/artclView.do`,
      },
      {
        title: "정부 비축 마늘 약 450톤, 깐마늘로 도매시장에 공급",
        date: "2025.05.19",
        url: `${MAFRA}/792/574289/artclView.do`,
      },
    ],
  },
  beef: {
    name: "한우",
    unit: "거세한 수소, 잡은 뒤 무게(도체) 1kg",
    tag: "시세 전망",
    notice: "농촌경제연구원은 2027년 한우 도매가가 올해보다 4.3% 안팎 오른다고 전망했어요 (2026년 12월)",
    noticeMonth: "2026-12",
    reasonSource: "한국농촌경제연구원 축산관측 2026년 12월호, 국가데이터처",
    news: [
      {
        title: "전남 강진 한우농장에서 구제역 확인, 가축시장 네 곳 닫힘",
        date: "2026.12.22",
        url: "https://www.newsis.com/view/NISX20261223_0003920969",
      },
      { title: "2027년 한우 도축 줄고 도매가 오를 전망", date: "2026.12.02", url: KREI_COW },
      {
        title: "전남 영암 한우농장에서 구제역 발생",
        date: "2025.03.14",
        url: "https://www.newsis.com/view/NISX20250314_0003098867",
      },
      {
        title: "사료구매자금 8천억 원 지원, 한우 한 마리당 단가도 올려",
        date: "2024.03.20",
        url: `${MAFRA}/792/569809/artclView.do`,
      },
    ],
  },
  pork: {
    name: "돼지",
    unit: "껍질째 잡은 뒤 무게(도체) 1kg",
    tag: "시세 전망",
    notice: "농촌경제연구원은 2027년 돼지 도매가를 올해와 비슷한 5,750~5,950원으로 전망했어요 (2026년 12월)",
    noticeMonth: "2026-12",
    reasonSource: "한국농촌경제연구원 축산관측 2026년 12월호",
    news: [
      {
        title: "경기 안성·용인, 충북 청주·충주 등 돼지농장에서 구제역",
        date: "2026.12.20",
        url: "https://www.livesnews.com/news/article.html?no=67285",
      },
      { title: "2027년 돼지 도매가 올해 수준 전망, 2월은 약세", date: "2026.12.02", url: KREI_PIG },
      {
        title: "스페인 아프리카돼지열병 발생, 발생지역 돼지고기 수입 제한",
        date: "2025.12",
        url: "https://www.newdaily.co.kr/site/data/html/2025/12/06/2025120600014.html",
      },
      { title: "사료구매자금 상반기 8천억 원 지원", date: "2024.03.20", url: `${MAFRA}/792/569809/artclView.do` },
    ],
  },
};

/** 화면에서 도매가와 소매가를 부르는 이름 */
export const PRICE_NAME: Record<Item, { wholesale: string; retail: string }> = {
  onion: { wholesale: "도매가", retail: "소매가" },
  garlic: { wholesale: "통마늘 도매가", retail: "깐마늘 소매가" },
  beef: { wholesale: "경매 낙찰가(경락가)", retail: "소매가" },
  pork: { wholesale: "경매 낙찰가(경락가)", retail: "소매가" },
};

/** 한우·돼지 이유. 양파·마늘 이유는 예측이 만든 reasons.csv에서 읽는다. */
export const LIVE_REASONS: Record<LiveItem, Reason[]> = {
  beef: [
    { kind: "오를 이유", text: "키우는 한우가 1년 전보다 4.5% 적어요", detail: "2026년 9월 318만 마리" },
    { kind: "오를 이유", text: "한우 농장이 1년 전보다 4.4% 줄었어요", detail: "2026년 9월" },
    { kind: "오를 이유", text: "내년에 잡는 소가 4.1% 줄어요", detail: "2027년 도축 82만 9천 마리 전망" },
    { kind: "내릴 이유", text: "소고기 수입이 6.4% 늘었어요", detail: "2026년 1~11월 45만 3천 톤" },
  ],
  pork: [
    { kind: "내릴 이유", text: "쌓여 있는 돼지고기가 23.9% 많아요", detail: "9월 말 재고 22만 3천 톤" },
    { kind: "내릴 이유", text: "돼지고기 수입이 16.6% 늘었어요", detail: "2026년 1~11월 47만 9천 톤" },
    { kind: "비슷", text: "내년에 잡는 돼지는 올해와 비슷해요", detail: "2027년 도축 1,859만~1,907만 마리 전망" },
  ],
};

/** 큰 가축 질병으로 예측을 멈출 때 true로 바꾼다. */
export const HOLD: Record<LiveItem, boolean> = { beef: false, pork: false };

/** 한우·돼지 화면에만 있는 말. outlook은 견줘 볼 농업관측센터 전망이다. */
export const LIVE_TEXT: Record<
  LiveItem,
  { cut: string; basis: string; method: string; outlook: { year: number; text: string }; feastNote: string }
> = {
  beef: {
    cut: "등심 1등급",
    basis: "거세한 수소가 경매에서 낙찰된 값(경락가)의 평균이에요",
    method: "가격에 계절마다의 흐름을 더해 직접 만든 예측이에요.",
    outlook: { year: 2027, text: "농촌경제연구원은 2027년 평균을 24,500원 안팎으로 전망했어요 (2026년 12월)." },
    feastNote: "최근 세 번의 추석에는 모두 전 달보다 도매가가 올랐고, 설에는 거의 그대로였어요.",
  },
  pork: {
    cut: "삼겹살",
    basis: "경매에서 낙찰된 값(경락가)의 평균이고, 제주와 등급 밖은 뺐어요",
    method: "가격에 계절마다의 흐름을 더해 직접 만든 예측이에요. 도매가는 공개된 시계열 AI의 예측을 반씩 섞었어요.",
    outlook: { year: 2027, text: "농촌경제연구원은 2027년 평균을 5,750~5,950원으로 전망했어요 (2026년 12월)." },
    feastNote: "최근 세 번 가운데 추석에는 두 번 올랐고, 설에는 두 번 내렸어요.",
  },
};

/** 2026년 11월 평균 소비자가격 (원/100g) */
export const CUTS_AS_OF = "2026년 11월";
type Cut = { name: string; price: number; lastYear: number; imported?: string };
export const CUTS: Record<LiveItem, Cut[]> = {
  beef: [
    { name: "등심 1등급", price: 11973, lastYear: 10100 },
    { name: "등심 1+등급", price: 13920, lastYear: 11865 },
    { name: "안심 1등급", price: 16631, lastYear: 13081 },
    { name: "양지 1등급", price: 6953, lastYear: 5945 },
    { name: "설도 1등급", price: 4997, lastYear: 4374 },
    { name: "갈비 1등급", price: 6980, lastYear: 6655, imported: "미국산 4,697 · 호주산 3,972" },
  ],
  pork: [
    { name: "삼겹살", price: 2795, lastYear: 2604, imported: "수입산 1,478" },
    { name: "목심", price: 2610, lastYear: 2444 },
    { name: "앞다리", price: 1567, lastYear: 1534 },
    { name: "갈비", price: 1545, lastYear: 1565 },
  ],
};

export const FEASTS = [
  { month: "2024-02", name: "설", label: "2024 설 (2/10)" },
  { month: "2024-09", name: "추석", label: "2024 추석 (9/17)" },
  { month: "2025-01", name: "설", label: "2025 설 (1/29)" },
  { month: "2025-10", name: "추석", label: "2025 추석 (10/6)" },
  { month: "2026-02", name: "설", label: "2026 설 (2/17)" },
  { month: "2026-09", name: "추석", label: "2026 추석 (9/25)" },
  { month: "2027-02", name: "설", label: "2027 설 (2/7)" },
  { month: "2027-09", name: "추석", label: "2027 추석 (9/15)" },
];

/**
 * 고기를 사 둘 달에 붙일 말. 명절이 열흘 안이면 명절 고기는 앞달에 사고 그달은 명절 뒤가 더 길다.
 */
export function feastMeat(month: string): string {
  const day = (f: (typeof FEASTS)[number]) => Number(f.label.match(/\/(\d+)\)/)?.[1]);
  const [y, m] = month.split("-").map(Number);
  const next = m === 12 ? `${y + 1}-01` : `${y}-${String(m + 1).padStart(2, "0")}`;
  const here = FEASTS.find((f) => f.month === month);
  if (here) return day(here) <= 10 ? `${here.name} 지난 뒤` : here.name;
  const ahead = FEASTS.find((f) => f.month === next && day(f) <= 10);
  return ahead ? `${ahead.name} 고기` : "";
}

const monthIndex = (text: string) => Number(text.slice(0, 4)) * 12 + Number(text.slice(5, 7));
/** 소식이 나온 지 몇 달 지났는지. 날짜는 "2026.06.04"나 "2026-06" 꼴 */
export const monthsSince = (date: string, today: string) => monthIndex(today) - monthIndex(date);
/** 여섯 달이 지난 소식은 '지난 소식'으로 내린다. */
export const isOldNews = (date: string, today: string) => monthsSince(date, today) >= 6;
