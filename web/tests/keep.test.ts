import { describe, expect, it } from "vitest";
import { isOldNews, monthsSince } from "@/lib/content";
import { START_INPUTS } from "@/lib/farm-inputs";
import { mergeOnLogin, toScreen } from "@/lib/keep";

describe("브라우저에 남긴 값", () => {
  const typed = { ...START_INPUTS["onion-farm"], area: "500" };
  const saved = { ...START_INPUTS["onion-farm"], area: "3,000" };

  it("로그인하기 전에 적은 값이 계정에 저장한 값을 덮지 않는다", () => {
    const result = mergeOnLogin({ user: null, inputs: { "onion-farm": typed } }, "me", { "onion-farm": saved });
    expect(result.shown["onion-farm"]).toBe(saved);
    expect(result.kept).toEqual({ user: "me", inputs: {} });
  });

  it("계정에 저장한 값이 없으면 적던 값을 이어서 쓴다", () => {
    const result = mergeOnLogin({ user: null, inputs: { "onion-farm": typed } }, "me", {});
    expect(result.shown["onion-farm"]).toBe(typed);
  });

  it("내가 고치고 저장하지 않은 값은 남고, 다른 사람이 적은 값은 버린다", () => {
    const kept = { user: "me", inputs: { "onion-farm": typed } };
    expect(mergeOnLogin(kept, "me", { "onion-farm": saved }).shown["onion-farm"]).toBe(typed);
    expect(mergeOnLogin(kept, "other", {}).shown).toEqual({});
  });

  it("없는 화면은 이어 보기로 권하지 않는다", () => {
    expect(toScreen("shop/beef")).toEqual({ role: "shop", item: "beef" });
    expect([toScreen("shop/onion"), toScreen("x"), toScreen(null)]).toEqual([null, null, null]);
  });
});

it("여섯 달이 지난 소식을 가려낸다", () => {
  expect(monthsSince("2026-12", "2027-01-03")).toBe(1);
  expect(isOldNews("2026.06.04", "2026-12-22")).toBe(true);
  expect(isOldNews("2026.08", "2026-12-22")).toBe(false);
});
