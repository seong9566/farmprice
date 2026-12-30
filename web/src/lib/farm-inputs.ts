import { CROP_START, type CropInput } from "./calc/crop";
import type { RawInput } from "./calc/choice";
import { EMPTY_LIVE, type LiveInput } from "./calc/view";
import type { CropItem, Item, LiveItem, Role } from "./types";

/** 화면마다 하나씩 저장한다. farm_profiles 표의 scope 칸과 같은 이름이다. */
export type CropScope = `${CropItem}-farm`;
export type LiveScope = `${LiveItem}-${Role}`;
export type Scope = CropScope | LiveScope;

export type Inputs = Record<CropScope, CropInput> & Record<LiveScope, LiveInput>;

export const START_INPUTS: Inputs = {
  "onion-farm": CROP_START.onion,
  "garlic-farm": CROP_START.garlic,
  "beef-farm": EMPTY_LIVE,
  "pork-farm": EMPTY_LIVE,
  "beef-shop": EMPTY_LIVE,
  "pork-shop": EMPTY_LIVE,
};

export const isScope = (text: unknown): text is Scope => typeof text === "string" && Object.hasOwn(START_INPUTS, text);
export const scopeOf = (item: Item, role: Role) => `${item}-${role}` as Scope;

const isObject = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null && !Array.isArray(value);
/** 입력칸 하나에 들어갈 만한 짧은 글자만 받는다. */
const isShort = (value: unknown): value is string => typeof value === "string" && value.length <= 30;

function toCropInput(start: CropInput, saved: Record<string, unknown>): CropInput {
  const next: Record<string, unknown> = { ...start };
  for (const [key, value] of Object.entries(start)) {
    const candidate = saved[key];
    if (key === "sel") next.sel = Number.isInteger(candidate) ? candidate : null;
    else if (typeof value === "string" && isShort(candidate)) next[key] = candidate;
  }
  const input = next as CropInput;
  if (input.mode !== "grow" && input.mode !== "stored" && input.mode !== "offer") input.mode = start.mode;
  if (input.unit !== "plant" && input.unit !== "seed") input.unit = start.unit;
  if (input.costMode !== "kg" && input.costMode !== "rent") input.costMode = start.costMode;
  return input;
}

function toLiveInput(saved: Record<string, unknown>): LiveInput {
  const vals: LiveInput["vals"] = {};
  if (isObject(saved.vals)) {
    for (const [choice, box] of Object.entries(saved.vals)) {
      if (!isObject(box)) continue;
      vals[choice] = Object.fromEntries(Object.entries(box).filter(([, value]) => isShort(value))) as RawInput;
    }
  }
  return { pick: isShort(saved.pick) ? saved.pick : "", vals };
}

/** 저장해 둔 값을 화면에 넣기 전에 모양을 확인한다. 칸이 바뀌었거나 값이 이상하면 처음 값을 쓴다. */
export function restoreInput(scope: Scope, saved: unknown): Inputs[Scope] | null {
  if (!isObject(saved)) return null;
  const start = START_INPUTS[scope];
  return "mode" in start ? toCropInput(start, saved) : toLiveInput(saved);
}
