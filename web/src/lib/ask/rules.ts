import { CUTS } from "../content";
import { isCrop, type Item, type LiveItem, type Role } from "../types";
import type { Ask, AskContext, Topic } from "./types";

// AI 없이 질문을 알아듣는 규칙. AI를 켜기 전이나 AI가 답하지 못할 때 쓴다.

const ITEM_WORDS: [Item, RegExp][] = [
  ["onion", /양파/],
  ["garlic", /마늘/],
  ["pork", /돼지|돈육|삼겹|목살|목심|앞다리|모돈/],
  ["beef", /한우|소고기|쇠고기|송아지|암소|거세우|등심|안심|양지|설도|(^|\s)소(를|는|가|도)?(\s|$)/],
];
const OTHER_ITEMS =
  /배추|감자|고추|대파|쪽파|고구마|사과|쌀|콩|당근|오이|토마토|딸기|감귤|포도|복숭아|상추|시금치|호박|옥수수|인삼|닭|계란|달걀|오리|우유/;

const NUMBER = String.raw`(\d[\d,]*(?:\.\d+)?)\s*(만|천|백)?\s*(?:(\d+)\s*(천|백))?`;
const UNIT: Record<string, number> = { 만: 10000, 천: 1000, 백: 100 };
const HAN_NUMBER: Record<string, string> = {
  한: "1",
  두: "2",
  세: "3",
  네: "4",
  다섯: "5",
  여섯: "6",
  일곱: "7",
  여덟: "8",
  아홉: "9",
  열: "10",
};

function toNumber(match: RegExpMatchArray) {
  const [, digits, unit, more, moreUnit] = match;
  return Number(digits.replace(/,/g, "")) * (unit ? UNIT[unit] : 1) + (more ? Number(more) * UNIT[moreUnit] : 0);
}
const find = (text: string, after: string, before = "") => {
  const match = text.match(new RegExp(before + NUMBER + String.raw`\s*` + after));
  return match ? toNumber(match) : 0;
};
const asText = (n: number) => String(Math.round(n * 100) / 100);

const monthText = (year: number, month: number) => `${year}-${String(month).padStart(2, "0")}`;

/** "내년 8월", "다음 달", "8월"을 달로 바꾼다. 해가 없으면 지난 일을 묻는 말이 아닌 한 다가오는 달로 본다. */
function findMonth(text: string, today: Date): string | null {
  const year = today.getFullYear();
  const month = today.getMonth() + 1;
  if (/다음\s*달/.test(text)) return month === 12 ? monthText(year + 1, 1) : monthText(year, month + 1);
  if (/이번\s*달/.test(text)) return monthText(year, month);
  if (/지난\s*달/.test(text)) return month === 1 ? monthText(year - 1, 12) : monthText(year, month - 1);
  const m = Number(text.match(/(\d{1,2})\s*월/)?.[1]);
  if (!(m >= 1 && m <= 12)) return null;
  const named = text.match(/(20\d\d)\s*년/)?.[1];
  if (named) return monthText(Number(named), m);
  if (/내년/.test(text)) return monthText(year + 1, m);
  if (/작년|지난해/.test(text)) return monthText(year - 1, m);
  if (/올해/.test(text)) return monthText(year, m);
  if (/였|했|었/.test(text)) return monthText(m <= month ? year : year - 1, m);
  return monthText(m >= month ? year : year + 1, m);
}

function cropEdits(text: string) {
  const edits: Record<string, string> = {};
  const put = (key: string, n: number) => {
    if (n > 0) edits[key] = asText(n);
  };
  put("qty", find(text, "(?:톤|[tT](?![a-zA-Z]))") * 1000 || find(text, "(?:kg|㎏|킬로(?:그램)?)(?!\\s*(?:당|에))"));
  put(
    "area",
    find(text, "평") || find(text, "(?:ha|헥타르)") * 3025 || find(text, "(?:㎡|m2|제곱미터)") / (1000 / 302.5),
  );
  put("cost", find(text, "원", "(?:창고비|보관비|보관료)[^\\d]{0,8}"));
  if (!edits.cost) put("price", find(text, "원"));
  const harvest = text.match(/(\d{1,2})\s*월\s*(?:에|쯤|초|말)?\s*(?:수확|캐|캘|거두)/)?.[1];
  const sale = text.match(/(\d{1,2})\s*월\s*(?:에|쯤|초|말|까지)?\s*(?:팔|판매|출하|내다|보관|저장)/)?.[1];
  if (harvest) edits.harvest = String(Number(harvest));
  if (sale) edits.sel = String(Number(sale));
  if (/심었|심은|키우|재배|수확\s*전|밭/.test(text)) edits.mode = "grow";
  else if (/보관|저장|창고|캐\s*놓|수확한|수확해\s*(?:둔|놓)/.test(text) && !harvest && !edits.area)
    edits.mode = "stored";
  return edits;
}

const HERD = /늘리|늘릴|줄이|줄일/;
const YOUNG = /송아지|새끼/;
const MOTHER = /암소|어미|모돈|번식/;

function farmChoice(text: string) {
  if (HERD.test(text)) return "herd";
  if (YOUNG.test(text)) {
    if (/들이|들일|들여|사도|살까|사서|사는|구입|입식/.test(text)) return "buy";
    if (/팔|키우|키울/.test(text)) return "calf";
  }
  if (MOTHER.test(text) && /팔|출하|둘까|두는|도태|키우|키울/.test(text)) return "cow";
  return /출하|팔까|팔면|파는|팔아|내다|더\s*키/.test(text) ? "ship" : null;
}

function shopChoice(text: string) {
  if (/기다|미리\s*사|지금\s*사|쟁여|사\s*둘|사\s*놓/.test(text)) return "wait";
  return /얼마에\s*팔|판매가|마진|팔아야|팔면/.test(text) ? "price" : null;
}

function findCut(text: string, item: LiveItem) {
  const names = CUTS[item].map((cut) => cut.name);
  const word = text.replace(/목살/g, "목심").replace(/\s/g, "");
  const exact = names.findIndex((name) => word.includes(name.replace(/\s/g, "").replace("등급", "")));
  const plus = item === "beef" && /등심/.test(word) && /1\+|투뿔|원뿔/.test(word) ? 1 : -1;
  return plus >= 0 ? plus : exact >= 0 ? exact : names.findIndex((name) => word.includes(name.split(" ")[0]));
}

function liveEdits(text: string, item: LiveItem, role: Role, choice: string | null) {
  const edits: Record<string, string> = {};
  if (role === "shop") {
    const cut = findCut(text, item);
    if (cut >= 0) edits.i = String(cut);
    const buy = find(text, "원", "(?:매입가|사\\s*온|들여온)[^\\d]{0,8}");
    if (buy) edits.p = asText(buy);
    const qty = find(text, "(?:kg|㎏|킬로(?:그램)?)(?!\\s*(?:당|에))");
    if (qty) edits.q = asText(qty);
    return edits;
  }
  const heads = find(text, "(?:마리|두(?![\\d가-힣]))");
  if (heads) edits.n = asText(heads);
  const time = text.match(item === "beef" ? /(\d{1,2})\s*(?:개월|달)/ : /(\d{1,2})\s*주/)?.[1];
  if (time && choice === "ship") edits.m = String(Number(time));
  if (choice === "herd") edits.z = /줄/.test(text) ? "down" : "up";
  return edits;
}

export function readByRules(question: string, context: AskContext, today: Date): Ask {
  const text = question
    .trim()
    .replace(
      /(^|\s)(한|두|세|네|다섯|여섯|일곱|여덟|아홉|열)\s*(톤|마리|달|주(?=\s|$))/g,
      (_, space: string, n: string, unit: string) => `${space}${HAN_NUMBER[n]}${unit}`,
    );
  const { previous } = context;
  const named = ITEM_WORDS.find(([, pattern]) => pattern.test(text))?.[0];
  const item = named ?? previous?.item ?? context.item;
  const crop = isCrop(item);
  const base = { item, month: null, choice: null, edits: {} };
  if (!named && OTHER_ITEMS.test(text)) return { ...base, topic: "unsupported", role: "farm" };

  const shopWords = /정육점|가게|매입|마진|판매가/.test(text) || (!crop && findCut(text, item as LiveItem) >= 0);
  const role: Role = crop
    ? "farm"
    : shopWords
      ? "shop"
      : previous?.item === item
        ? previous.role
        : context.item === item
          ? context.role
          : "farm";
  const month = findMonth(text, today);
  const choice = crop ? null : role === "shop" ? shopChoice(text) : farmChoice(text);
  const edits = crop ? cropEdits(text) : liveEdits(text, item as LiveItem, role, choice);
  const hasEdits = Object.keys(edits).length > 0;

  const topic: Topic | null = /왜|이유|원인|까닭/.test(text)
    ? "why"
    : /정확|오차|맞아|맞나|맞을까|믿|틀리|빗나/.test(text)
      ? "accuracy"
      : crop
        ? /팔(?!리|려|린)|판매\s*시기|출하|보관|저장|창고|수확/.test(text) || edits.qty || edits.area
          ? "calc"
          : null
        : choice
          ? "calc"
          : null;
  if (topic) return { topic, item, role, month, choice, edits };
  if (/가격|시세|얼마|값|도매|소매|오를|내릴|오르|떨어|전망|예측/.test(text))
    return { topic: "price", item, role, month, choice, edits };

  // "그럼 9월은?", "마늘은?"처럼 짧게 이어 묻는 말
  if (previous && (named || month || hasEdits) && previous.topic !== "unknown" && previous.topic !== "unsupported") {
    const same = previous.item === item && previous.role === role;
    const next = { ...(same ? previous.edits : {}), ...edits };
    if (crop && previous.topic === "calc" && month) next.sel = String(Number(month.slice(5)));
    if (same || crop || previous.topic !== "calc")
      return { topic: previous.topic, item, role, month, choice: same ? previous.choice : null, edits: next };
  }
  if (month || (named && text.replace(/[?？!.\s]/g, "").length <= 6))
    return { topic: "price", item, role, month, choice, edits };
  return { ...base, topic: "unknown", role };
}
