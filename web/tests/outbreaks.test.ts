import { expect, it } from "vitest";
import { activeOutbreak, OUTBREAKS } from "@/lib/outbreaks";

it("확인일부터 28일 동안만 전염병 안내를 띄운다", () => {
  const { date } = OUTBREAKS.pork ?? { date: "" };
  if (!date) return;
  const after = (days: number) => new Date(Date.parse(date) + days * 86_400_000).toISOString().slice(0, 10);
  expect(activeOutbreak("pork", after(-1))).toBeNull();
  expect(activeOutbreak("pork", after(0))).not.toBeNull();
  expect(activeOutbreak("pork", after(28))).not.toBeNull();
  expect(activeOutbreak("pork", after(29))).toBeNull();
});
