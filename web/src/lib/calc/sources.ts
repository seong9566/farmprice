import { KREI_COW, KREI_PIG } from "../content";

/** 계산기 처음 값의 근거. weak는 화면에 '근거 약함'으로 표시한다. */
export type Source = { label: string; url: string; weak?: boolean; hint?: string };

/** 자료가 없는 칸에 보이는 말. SOURCES의 이름이 아니면 그 글자를 그대로 보여 준다. */
export const NONE = "참고할 자료를 못 찾았어요.";

const COST = "https://mods.go.kr/boardDownload.es?bid=227&list_no=445127&seq=3",
  DABOM = "https://www.ekapepia.com/v3/price/livestock/",
  NH = "https://www.chuksannews.co.kr/news/article.html?no=274621",
  PIGP = "https://koreascience.kr/article/JAKO200616049040931.pdf",
  KMTA = "https://www.kmta.or.kr/kr/price/beef.php";
export const SOURCES: Record<string, Source> = {
  cw: { label: "농협 자료 보도, 2026년 11월", url: NH },
  cm: { label: "농협 출하 나이으로 계산", url: NH },
  cg: {
    label: "논문으로 계산, 2011~2019년",
    url: "https://www.kais99.org/jkais/journal/Vol25no05/Vol25no05p31.pdf",
    weak: true,
    hint: "32개월 뒤로는 거의 늘지 않아요.",
  },
  cc: { label: "공식 통계로 계산, 2025년", url: COST, hint: "자기 노동비는 뺀 값이에요." },
  cr: { label: "공식 통계, 2025년", url: COST },
  oc: { label: "공식 가격으로 계산, 2026년 10월", url: DABOM + "cow/producer.do" },
  ob: { label: "공식 가축시장 값, 2026년 10월", url: DABOM + "cow/producer.do" },
  kc: { label: "농촌경제연구원 축산관측, 2026년 10월", url: KREI_COW },
  cs: {
    label: "축산과학원 권장 기준으로 계산",
    url: "https://www.nias.go.kr/front/soboarddown.do?cmCode=M090814151125016&boardSeqNum=829&fileSeqNum=868",
    hint: "잘 관리했을 때 기준이에요.",
  },
  an: { label: "축산물품질평가원 경매 낙찰가, 최근 달 평균", url: "https://www.data.go.kr/data/15058822/openapi.do" },
  kn: { label: "농촌경제연구원 축산관측, 2026년 11월", url: KREI_COW },
  kf: { label: "농촌경제연구원 2027년 전망", url: KREI_COW },
  qf: { label: "농촌경제연구원 2027년 전망의 가운데 값", url: KREI_PIG },
  pw: { label: "공식 통계, 2025년", url: COST },
  pg: { label: "논문, 2006년", url: PIGP, weak: true },
  py: { label: "공식 환산 비율, 2026년 12월", url: DABOM + "pig/producer.do" },
  pc: { label: "2006년 논문과 2025년 사료값으로 계산", url: PIGP, weak: true, hint: "사료비만 넣었어요." },
  pp: {
    label: "업계 전언 보도, 2026년 2~4월",
    url: "https://www.chuksannews.co.kr/news/article.html?no=271166",
    weak: true,
    hint: "30kg 기준이에요.",
  },
  pd: {
    label: "공식 통계, 2024년",
    url: "https://www.ekape.or.kr/board/view.do?boardInfoNo=0025&boardNo=1175&menuId=menu160301",
  },
  pr: { label: "업계 집계 보도, 2025년", url: "https://www.farminsight.net/news/articleView.html?idxno=16380" },
  pb: { label: "업계 자료 보도, 2025년", url: "https://www.chuksannews.co.kr/news/article.html?no=272208" },
  sb: { label: "업계 단체 시세, 2026년 12월", url: KMTA },
  sg: { label: "뼈 있는 갈비 값으로 보여요, 2026년 12월", url: KMTA, weak: true },
  sp: { label: "공식 식육포장 가격, 2026년 11월", url: DABOM + "pig/wholesale/partPrice.do" },
  mg: { label: "공식 조사로 계산, 2018년", url: "https://www.mafra.go.kr/bbs/home/798/572920/download.do", weak: true },
};
