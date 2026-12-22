import Anthropic from "@anthropic-ai/sdk";
import { describe, expect, it, vi } from "vitest";
import { describeFailure, readByAi, systemPrompt } from "@/lib/ask/ai";
import { answerAsk, startersFor } from "@/lib/ask/answer";
import { createLimiter } from "@/lib/ask/limit";
import { readByRules } from "@/lib/ask/rules";
import { toAsk, type Ask, type AskContext } from "@/lib/ask/types";
import { START_INPUTS } from "@/lib/farm-inputs";
import { INFO } from "@/lib/content";
import { ITEMS, type Item, type Market } from "@/lib/types";

// 예측 파일은 매일 바뀔 수 있어서 시험용 가격을 따로 만든다. 지난 가격은 2026년 11월까지다.
const month = (i: number) => `${2024 + Math.floor(i / 12)}-${String((i % 12) + 1).padStart(2, "0")}`;
const makeMarket = (item: Item): Market => ({
  item,
  past: Array.from({ length: 35 }, (_, i) => ({ month: month(i), wholesale: 1000, retail: 2000 })),
  future: Array.from({ length: 13 }, (_, i) => ({
    month: month(35 + i),
    wholesale: { mid: 1200 + i * 10, lo: 900, hi: 1900 },
    retail: null,
    season: i < 4 ? "old" : i < 7 ? "early" : "main",
  })),
  hold: false,
  reasons: [{ kind: "오를 이유", text: "예상 생산량이 적어요", detail: "" }],
  errorPct: 20,
  scorecard: null,
  nextYearAverage: null,
});
const markets = Object.fromEntries(ITEMS.map((item) => [item, makeMarket(item)])) as Record<Item, Market>;
const TODAY = new Date(2026, 11, 22);
const screen: AskContext = { item: "onion", role: "farm", previous: null };
const read = (question: string, context: Partial<AskContext> = {}) =>
  readByRules(question, { ...screen, ...context }, TODAY);
const answer = (ask: Ask, from = markets) => answerAsk(ask, from, START_INPUTS);

describe("규칙으로 질문 알아듣기", () => {
  it.each<[string, Partial<Ask>]>([
    ["양파 5톤 언제 팔까요?", { topic: "calc", item: "onion", edits: { qty: "5000" } }],
    ["창고에 마늘 3천kg 있는데 2월에 팔면 얼마?", { item: "garlic", edits: { qty: "3000", sel: "2", mode: "stored" } }],
    ["양파 2만5천kg kg당 900원에 팔 수 있어", { edits: { qty: "25000", price: "900" } }],
    [
      "양파 1,000평 심었는데 6월에 수확해서 9월에 팔면?",
      { edits: { area: "1000", harvest: "6", sel: "9", mode: "grow" } },
    ],
    ["양파 두 톤 창고비 12원이면?", { edits: { qty: "2000", cost: "12", mode: "stored" } }],
    ["내년 8월 양파 가격은?", { topic: "price", month: "2027-08", edits: {} }],
    ["마늘 다음 달 시세", { topic: "price", item: "garlic", month: "2027-01" }],
    ["양파 3월 도매가 얼마였어?", { topic: "price", month: "2026-03" }],
    ["마늘값은 왜 움직여요?", { topic: "why", item: "garlic" }],
    ["예측 믿어도 돼?", { topic: "accuracy", item: "onion" }],
    ["한우 10마리 3개월 더 키울까요?", { topic: "calc", item: "beef", choice: "ship", edits: { n: "10", m: "3" } }],
    ["송아지 다섯 마리 들일까?", { item: "beef", choice: "buy", edits: { n: "5" } }],
    ["모돈 줄일까", { item: "pork", choice: "herd", edits: { z: "down" } }],
    ["삼겹살 얼마에 팔까요?", { item: "pork", role: "shop", choice: "price", edits: { i: "0" } }],
    ["목살 지금 살까 기다릴까", { item: "pork", role: "shop", choice: "wait", edits: { i: "1" } }],
    ["배추 가격 알려줘", { topic: "unsupported" }],
    ["안녕하세요", { topic: "unknown" }],
  ])("%s", (question, expected) => expect(read(question)).toMatchObject(expected));

  it("이어 묻는 말은 앞 질문에서 바뀐 것만 고친다", () => {
    const first = read("양파 5톤 언제 팔까요?");
    expect(read("2월은?", { previous: first })).toMatchObject({ topic: "calc", edits: { qty: "5000", sel: "2" } });
    expect(read("마늘은?", { previous: read("양파 왜 올라?") })).toMatchObject({ topic: "why", item: "garlic" });
  });
});

describe("답", () => {
  it("보관 중이면 판매 시점을 권하지 않고 이득이 되는 값을 보여 준다", () => {
    const result = answer(read("양파 5톤 언제 팔까요?"));
    expect(result.heard).toContain("보관 중 · 5,000kg");
    expect(result.head).toContain("권하지 못해요");
    expect(result.rows.length).toBeGreaterThan(0);
    expect(result.apply?.input).toMatchObject({ mode: "stored", qty: "5,000" });
  });

  it("수확 전이면 권하지 않고 미리 보기만 한다", () => {
    const result = answer(read("양파 1000평 심었는데 언제 팔까?"));
    expect(result.lines.join()).toContain("언제 팔라고 권하지 않아요");
    expect(result.apply?.input).toMatchObject({ mode: "grow", area: "1,000", yield: "" });
  });

  it("예측 파일의 값을 그대로 말하고, 범위를 벗어난 달은 지어내지 않는다", () => {
    const { wholesale } = markets.onion.future.find((p) => p.month === "2027-08")!;
    expect(answer(read("내년 8월 양파 가격은?")).head).toContain(wholesale.mid.toLocaleString("ko-KR"));
    expect(answer(read("2035년 8월 양파 가격")).head).toContain("자료는 없어요");
  });

  it("올해 수확이 끝난 뒤에는 키우는 중으로 답하지 않는다", () => {
    // 2027년 8월부터만 남은 예측
    const onion = {
      ...markets.onion,
      future: markets.onion.future.slice(8).map((p) => ({ ...p, month: p.month.replace("2027", "2028") })),
    };
    onion.future = onion.future.filter((p) => Number(p.month.slice(5)) > 7);
    const result = answer(read("양파 1000평 심었는데 언제 팔까?"), { ...markets, onion });
    expect(result.heard).toContain("보관 중");
    expect(result.lines.join()).not.toContain("수확 전");
  });

  it.each(ITEMS)("%s: 권하는 질문은 모두 답할 수 있다", (item) => {
    for (const question of startersFor(item, "farm", markets[item])) {
      const ask = read(question);
      expect(ask.item).toBe(item);
      expect(answer(ask).head).not.toMatch(/자료는 없어요|알아듣지 못했어요/);
      expect(question).toContain(INFO[item].name);
    }
  });

  it("예측을 보류하면 앞날의 값을 말하지 않는다", () => {
    const held = { ...markets, beef: { ...markets.beef, hold: true } };
    for (const question of ["한우 내년 7월 가격", "한우 시세", "한우 더 키울까요?"]) {
      const result = answer(read(question), held);
      expect(result.rows).toEqual([]);
      expect(result.head).toMatch(/보류|다시 나오면/);
    }
    expect(answer(read("한우 왜 올라?"), held).lines.join()).not.toContain("예상 도매가");
  });
});

describe("AI로 질문 알아듣기", () => {
  const reply = {
    topic: "calc",
    item: "onion",
    role: "shop",
    month: "8월",
    choice: null,
    edits: [
      { key: "qty", value: "5000" },
      { key: "price", value: "많이" },
      { key: "sel", value: "13" },
      { key: "__proto__", value: "1" },
    ],
  };
  const client = (parsed_output: unknown, stop_reason = "end_turn") => {
    const parse = vi.fn().mockResolvedValue({ stop_reason, parsed_output });
    return { parse, client: { messages: { parse } } as unknown as Anthropic };
  };

  it("모르는 칸과 이상한 값은 버린다", async () => {
    const fake = client(reply);
    const ask = await readByAi("양파 다섯 톤", screen, markets, TODAY, fake.client);
    expect(ask).toEqual({
      topic: "calc",
      item: "onion",
      role: "farm",
      month: null,
      choice: null,
      edits: { qty: "5000" },
    });
    expect(fake.parse.mock.calls[0][0]).toMatchObject({ model: "claude-haiku-5-5" });
  });

  it("답이 거절되거나 잘리면 쓰지 않는다", async () => {
    for (const reason of ["refusal", "max_tokens"])
      expect(await readByAi("양파", screen, markets, TODAY, client(reply, reason).client)).toBeNull();
  });

  it("실패하면 이유는 남기고 질문과 키는 남기지 않는다", () => {
    const failure = (message: string) =>
      describeFailure(
        Anthropic.APIError.generate(
          400,
          { type: "error", error: { type: "invalid_request_error", message } },
          undefined,
          new Headers({ "request-id": "req_1" }),
        ),
      );
    expect(failure("Your credit balance is too low")).toBe(
      "BadRequestError | 400 | invalid_request_error | Your credit balance is too low | req_1",
    );
    const hidden = failure("bad value: 양파 5톤 010-1234-5678 key sk-ant-api03-abc_DEF");
    expect(hidden).toContain("bad value:");
    expect(hidden).not.toMatch(/양파|1234|abc_DEF/);
  });

  it("한우·돼지는 계산기에 없는 선택을 받지 않는다", () => {
    const raw = { topic: "calc", item: "beef", role: "farm", month: null, edits: { n: "3", m: "99" } };
    expect(toAsk({ ...raw, choice: "ship" }, markets)?.edits).toEqual({ n: "3" });
    expect(toAsk({ ...raw, choice: "gamble" }, markets)?.topic).toBe("unknown");
  });

  it("설명에 계산기의 모든 질문이 들어간다", () => {
    const text = systemPrompt(markets);
    for (const id of ["ship", "buy", "calf", "cow", "herd", "price", "wait"]) expect(text).toContain(`choice "${id}"`);
  });
});

it("정해진 시간 안에 너무 많이 물으면 막고, 시간이 지나면 푼다", () => {
  const allow = createLimiter(2, 1000);
  expect([allow("a", 0), allow("a", 1), allow("a", 2), allow("b", 2), allow("a", 1500)]).toEqual([
    true,
    true,
    false,
    true,
    true,
  ]);
});
