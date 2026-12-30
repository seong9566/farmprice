import { editCrop, type CropInput } from "../calc/crop";
import { editLive, liveChoices, type LiveInput } from "../calc/view";
import type { Choice } from "../calc/choice";
import { isCrop, itemsFor, type Item, type LiveItem, type Market, type Role } from "../types";

export type Markets = Record<Item, Market>;

/** price: 시세와 전망, why: 오르내리는 이유, accuracy: 얼마나 맞는지, calc: 계산기로 답할 질문 */
export const TOPICS = ["price", "why", "accuracy", "calc", "unsupported", "unknown"] as const;
export type Topic = (typeof TOPICS)[number];

/** 알아들은 질문. 규칙이든 AI든 이 모양으로만 넘기고, 가격과 금액은 answer.ts가 계산한다. */
export type Ask = {
  topic: Topic;
  item: Item;
  role: Role;
  /** 가격을 물은 달("2027-08"). 없으면 null */
  month: string | null;
  /** 한우·돼지 계산기의 질문 이름. 양파·마늘은 null */
  choice: string | null;
  /** 질문에 나온 값. 칸 이름은 계산기와 같다. */
  edits: Record<string, string>;
};

export type AskContext = { item: Item; role: Role; previous: Ask | null };

/** 질문으로 채울 수 있는 양파·마늘 칸 */
export const CROP_KEYS: Record<string, string> = {
  mode: "grow(심어서 키우는 중) 또는 stored(수확해서 보관 중)",
  qty: "보관 중이거나 수확할 양, kg",
  area: "심은 땅 넓이, 평",
  harvest: "수확하는 달, 숫자만",
  sel: "팔려는 달, 숫자만",
  price: "요즘 받는 값, 원/kg",
  cost: "한 달 창고비, 원/kg",
};

export const MAX_QUESTION = 200;

const isObject = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null && !Array.isArray(value);
const positive = (text: string) => /^\d[\d,]*(\.\d+)?$/.test(text) && Number(text.replace(/,/g, "")) > 0;

function validCropEdit(key: string, text: string) {
  if (key === "mode") return text === "grow" || text === "stored";
  if (key === "harvest" || key === "sel") return /^([1-9]|1[0-2])$/.test(text);
  return Object.hasOwn(CROP_KEYS, key) && positive(text);
}

/** 서버나 브라우저가 받은 값의 모양을 확인한다. 모르는 칸과 이상한 값은 버린다. */
export function toAsk(raw: unknown, markets: Markets): Ask | null {
  if (!isObject(raw)) return null;
  const topic = TOPICS.find((t) => t === raw.topic);
  const role: Role = raw.role === "shop" ? "shop" : "farm";
  const item = itemsFor("farm").find((i) => i === raw.item);
  if (!topic || !item) return null;
  const month = typeof raw.month === "string" && /^20\d\d-(0[1-9]|1[0-2])$/.test(raw.month) ? raw.month : null;
  const edits = Object.entries(isObject(raw.edits) ? raw.edits : {}).filter(
    (entry): entry is [string, string] => typeof entry[1] === "string" && entry[1].length <= 20,
  );
  if (isCrop(item))
    return {
      topic,
      item,
      role: "farm",
      month,
      choice: null,
      edits: Object.fromEntries(edits.filter(([key, text]) => validCropEdit(key, text))),
    };
  const choice = liveChoices(item, role, markets[item]).find((c) => c.id === raw.choice);
  return {
    // 무엇을 정하려는지 모르면 계산할 수 없다.
    topic: topic === "calc" && !choice ? "unknown" : topic,
    item,
    role,
    month,
    choice: choice?.id ?? null,
    edits: choice
      ? Object.fromEntries(
          edits.filter(([key, text]) => {
            const field = choice.fields.find((f) => f.k === key);
            return field?.options ? field.options.some(([value]) => value === text) : field && positive(text);
          }),
        )
      : {},
  };
}

/** 계산기에 적혀 있던 값에 질문에 나온 값을 덮어쓴다. */
export function applyToCrop(base: CropInput, edits: Record<string, string>): CropInput {
  const { sel, qty, ...rest } = edits;
  let input: CropInput = { ...base, sel: null };
  const mode =
    rest.mode ?? (rest.area || rest.harvest ? "grow" : qty ? "stored" : input.mode === "offer" ? "grow" : input.mode);
  input = editCrop(input, "mode", mode);
  // 새 넓이나 양을 말했으면 전에 적은 수확량은 맞지 않는다.
  if (rest.area) input = { ...input, yield: "", seed: "" };
  for (const key of ["area", "harvest", "price"]) if (rest[key]) input = editCrop(input, key, rest[key]);
  if (rest.cost) input = editCrop({ ...input, costMode: "kg" }, "cost", rest.cost);
  if (qty) input = editCrop(input, mode === "grow" ? "yield" : "qty", qty);
  return sel ? { ...input, sel: Number(sel) } : input;
}

export function applyToLive(base: LiveInput, choice: Choice, edits: Record<string, string>): LiveInput {
  // 부위나 늘리기·줄이기를 바꾸면 딸린 값이 지워지므로 고르는 칸부터 넣는다.
  const order = choice.fields.toSorted((a, b) => Number(Boolean(b.options)) - Number(Boolean(a.options)));
  return order
    .filter((f) => edits[f.k])
    .reduce((input, f) => editLive(input, choice, f.k, edits[f.k]), { ...base, pick: choice.id });
}

export const findChoice = (item: LiveItem, role: Role, markets: Markets, id: string | null) =>
  liveChoices(item, role, markets[item]).find((c) => c.id === id);
