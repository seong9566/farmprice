import { cleanNumber, num } from "../format";
import type { LiveItem, Market, Role } from "../types";
import type { Choice, Outcome, RawInput } from "./choice";
import { farmChoices } from "./livestock-farm";
import { shopChoices } from "./shop";
import { SOURCES, type Source } from "./sources";

/** 화면에 그릴 입력칸 하나 */
export type FieldView = {
  key: string;
  label: string;
  value: string;
  unit?: string;
  placeholder?: string;
  options?: [value: string, text: string][];
  source?: Source;
  hint?: string;
  warn?: boolean;
  readOnly?: boolean;
  wide?: boolean;
};

/** 계산기가 그대로 그리는 결과. 농작물과 축산이 같은 모양을 쓴다. */
export type CalcView = {
  title: string;
  question: string;
  choices: { id: string; t: string; on: boolean }[];
  choiceName: string;
  label: string;
  head: string;
  fields: FieldView[];
  moreFields: FieldView[];
  ready: boolean;
  rows: [string, string][];
  last: { name: string; value: string; negative: boolean };
  note: string;
};

export type Overview = { id: string; t: string; head: string; label: string; on: boolean };

/** 한우·돼지 입력: 고른 질문(pick)과 질문마다 직접 고친 칸(vals) */
export type LiveInput = { pick: string; vals: Record<string, RawInput> };
export const EMPTY_LIVE: LiveInput = { pick: "", vals: {} };

/** 0이면 계산할 수 없는 칸. 나머지(사육비, 증체 등)는 0을 적어도 된다. */
const MUST_BE_POSITIVE = ["n", "w", "s", "p", "q"];
/** 앞으로의 가격이 있어야 답할 수 있는 질문 */
const NEEDS_FORECAST = ["ship", "buy", "calf", "wait"];

function readInput(choice: Choice, box: RawInput = {}) {
  const raw: RawInput = {};
  const values: Record<string, number> = {};
  for (const field of choice.fields) {
    const initial = typeof field.initial === "function" ? field.initial(raw) : field.initial;
    const typed = box[field.k];
    raw[field.k] = field.options
      ? field.options.some(([value]) => value === typed)
        ? typed
        : initial
      : (typed ?? initial);
    values[field.k] = num(raw[field.k]);
  }
  return { raw, values };
}

function run(choice: Choice, box: RawInput | undefined, hold: boolean): Outcome & { ready: boolean } {
  const empty = { rows: [], last: ["", ""] as [string, string], note: "", ready: false };
  if (hold && NEEDS_FORECAST.includes(choice.id))
    return { ...empty, label: "예측 보류", head: "예측이 다시 나오면 계산해 드려요" };
  const { raw, values } = readInput(choice, box);
  const blank = choice.fields.find(
    (f) => !f.options && !f.optional && (raw[f.k] === "" || (!values[f.k] && MUST_BE_POSITIVE.includes(f.k))),
  );
  if (blank) return { ...empty, label: "아직 계산할 수 없어요", head: `${blank.label} 칸을 채워 주세요` };
  const result = choice.calc(values, raw);
  const missing = choice.fields.filter((f) => f.optional && raw[f.k] === "").map((f) => f.optional);
  return {
    ...result,
    label: missing.length ? `${result.label} (${missing.join(", ")} 미포함)` : result.label,
    ready: true,
  };
}

export function liveChoices(item: LiveItem, role: Role, market: Market) {
  return role === "shop" ? shopChoices(item, market) : farmChoices(item, market);
}

export function liveView(item: LiveItem, role: Role, market: Market, input: LiveInput) {
  const choices = liveChoices(item, role, market);
  const current = choices.find((c) => c.id === input.pick) ?? choices[0];
  const { raw } = readInput(current, input.vals[current.id]);
  const result = run(current, input.vals[current.id], market.hold);

  const fields = current.fields.map((f, i): FieldView => {
    const initial = typeof f.initial === "function" ? f.initial(raw) : f.initial;
    const sourceKey = typeof f.source === "function" ? f.source(raw) : f.source;
    const source = sourceKey ? SOURCES[sourceKey] : undefined;
    const untouched = raw[f.k] === initial;
    const missingNote = sourceKey && !source ? sourceKey : undefined;
    return {
      key: f.k,
      label: f.label,
      unit: f.unit,
      value: raw[f.k],
      options: f.options,
      placeholder: sourceKey && !initial ? "직접 입력" : undefined,
      source: untouched ? source : undefined,
      hint: untouched ? (source?.hint ?? missingNote) : sourceKey ? "직접 적은 값이에요." : undefined,
      wide: current.fields.length % 2 === 1 && i === 0,
    };
  });

  const view: CalcView = {
    title: role === "shop" ? "매입 · 판매가 계산기" : "농장 선택 계산기",
    question: "무엇을 정하려고 하세요?",
    choices: choices.map((c) => ({ id: c.id, t: c.t, on: c === current })),
    choiceName: current.t,
    label: result.label,
    head: result.head,
    fields,
    moreFields: [],
    ready: result.ready,
    rows: result.rows,
    last: { name: result.last[0], value: result.last[1], negative: result.last[1].startsWith("-") },
    note: [result.note, "처음 값은 전국 평균이나 조사 자료예요. 내 값으로 바꾸면 더 정확해요."]
      .filter(Boolean)
      .join(" "),
  };
  const overview: Overview[] =
    role === "shop"
      ? []
      : choices.map((c) => {
          const r = c === current ? result : run(c, input.vals[c.id], market.hold);
          return { id: c.id, t: c.t, head: r.head, label: r.label, on: c === current };
        });
  return { view, overview };
}

/** 칸 하나를 고친다. 부위나 늘리기·줄이기를 바꾸면 거기에 딸린 값은 처음 값으로 돌린다. */
export function editLive(input: LiveInput, choice: Choice, key: string, text: string): LiveInput {
  const field = choice.fields.find((f) => f.k === key);
  if (!field) return input;
  const next = { ...input.vals[choice.id], [key]: field.options ? text : cleanNumber(text) };
  if (key === "i") delete next.p;
  if (key === "z") delete next.b;
  return { ...input, vals: { ...input.vals, [choice.id]: next } };
}
