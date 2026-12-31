import type { MonthList } from "./crop";

/** 계산기에 적힌 글자 그대로. 칸 이름(k)으로 찾는다. */
export type RawInput = Record<string, string>;

export type FieldSpec = {
  k: string;
  label: string;
  unit?: string;
  /** 처음 값. 자료가 없으면 빈칸 */
  initial: string | ((raw: RawInput) => string);
  /** SOURCES의 이름, 또는 자료가 없을 때 보일 말 */
  source?: string | ((raw: RawInput) => string);
  /** 비워도 계산하고, 결과에 "○○ 미포함"으로 알릴 때 쓰는 이름 */
  optional?: string;
  options?: [value: string, text: string][];
};

export type Outcome = {
  label: string;
  head: string;
  rows: [name: string, value: string][];
  last: [name: string, value: string];
  note: string;
  /** 고를 수 있는 때를 모두 견준 목록. key가 0이면 지금이다. */
  months?: MonthList;
};

export type Choice = {
  id: string;
  t: string;
  fields: FieldSpec[];
  calc: (v: Record<string, number>, raw: RawInput) => Outcome;
};

export const F = (
  k: string,
  label: string,
  unit: string,
  initial: FieldSpec["initial"],
  source?: FieldSpec["source"],
  optional?: string,
): FieldSpec => ({ k, label, unit, initial, source, optional });

export const S = (k: string, label: string, initial: string, options: [string, string][]): FieldSpec => ({
  k,
  label,
  initial,
  options,
});

export const range = (from: number, to: number) => Array.from({ length: to - from + 1 }, (_, i) => from + i);
