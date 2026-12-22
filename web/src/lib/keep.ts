import { isScope, restoreInput, type Inputs, type Scope } from "./farm-inputs";
import { itemsFor, type Item, type Role } from "./types";

// 계산기에 적은 값과 마지막에 본 화면을 이 브라우저에만 남긴다. 서버로는 보내지 않는다.

/** 남기기 시작하는 날. 처리방침에 먼저 알리고 이날부터 남긴다. 바꾸면 처리방침의 날짜도 함께 바뀐다. */
export const KEEP_FROM = "2026-12-30";
const INPUTS_KEY = "farmprice.inputs";
const SCREEN_KEY = "farmprice.screen";

const started = () => Date.now() >= Date.parse(`${KEEP_FROM}T00:00:00+09:00`);

/** 계정에 저장하지 않은 값. user가 null이면 로그인하지 않고 적은 값이다. */
export type Kept = { user: string | null; inputs: Partial<Record<Scope, Inputs[Scope]>> };

export function readKept(): Kept {
  const empty: Kept = { user: null, inputs: {} };
  try {
    const saved = JSON.parse(localStorage.getItem(INPUTS_KEY) ?? "null");
    if (typeof saved?.inputs !== "object" || !saved.inputs) return empty;
    const inputs: Kept["inputs"] = {};
    for (const [scope, value] of Object.entries(saved.inputs)) {
      const input = isScope(scope) && restoreInput(scope, value);
      if (input) inputs[scope as Scope] = input;
    }
    return { user: typeof saved.user === "string" ? saved.user : null, inputs };
  } catch {
    return empty;
  }
}

export function writeKept(kept: Kept) {
  if (!started()) return;
  try {
    localStorage.setItem(INPUTS_KEY, JSON.stringify(kept));
  } catch {
    // 저장 공간을 막아 둔 브라우저에서는 이번 화면에서만 보인다.
  }
}

/** 로그인했을 때 화면에 넣을 값과, 계속 남겨 둘 저장 전 값을 정한다. */
export function mergeOnLogin(kept: Kept, userId: string, account: Partial<Record<Scope, unknown>>) {
  const unsaved: Kept["inputs"] = {};
  for (const [scope, input] of Object.entries(kept.inputs) as [Scope, Inputs[Scope]][])
    // 로그인하기 전에 적은 값이 계정에 저장해 둔 값을 덮지 않게 한다.
    if (kept.user === userId || (kept.user === null && !account[scope])) unsaved[scope] = input;
  return { shown: { ...account, ...unsaved }, kept: { user: userId, inputs: unsaved } satisfies Kept };
}

export type Screen = { role: Role; item: Item };

export function keepScreen(screen: Screen) {
  if (!started()) return;
  try {
    localStorage.setItem(SCREEN_KEY, `${screen.role}/${screen.item}`);
  } catch {
    // 남기지 못하면 다음에 처음 화면부터 고르면 된다.
  }
}

export function toScreen(text: string | null): Screen | null {
  const [role, item] = (text ?? "").split("/");
  if (role !== "farm" && role !== "shop") return null;
  const found = itemsFor(role).find((i) => i === item);
  return found ? { role, item: found } : null;
}

export function lastScreenText() {
  try {
    return localStorage.getItem(SCREEN_KEY);
  } catch {
    return null;
  }
}

/** 로그아웃하면 같은 컴퓨터를 쓰는 다음 사람에게 남지 않게 지운다. */
export function clearKept() {
  try {
    localStorage.removeItem(INPUTS_KEY);
    localStorage.removeItem(SCREEN_KEY);
  } catch {
    // 저장 공간을 막아 둔 브라우저에는 지울 것도 없다.
  }
}
