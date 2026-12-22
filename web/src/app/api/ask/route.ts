import Anthropic from "@anthropic-ai/sdk";
import { readByAi } from "@/lib/ask/ai";
import { createLimiter } from "@/lib/ask/limit";
import { MAX_QUESTION, toAsk } from "@/lib/ask/types";
import { getMarkets } from "@/lib/market";
import { AI } from "@/lib/site";
import { isCrop, ITEMS } from "@/lib/types";

const allow = createLimiter(10, 60_000);
const fail = (status: number) => new Response(null, { status });

/** 질문을 Claude에 보내 알아듣는다. 질문 글은 저장하거나 기록에 남기지 않는다. */
export async function POST(request: Request) {
  if (!AI.enabled) return fail(503);
  // 다른 사이트에서 이 주소를 가져다 쓰지 못하게 한다.
  const origin = request.headers.get("origin");
  if (!origin || !URL.canParse(origin) || new URL(origin).host !== request.headers.get("host")) return fail(403);
  if (!allow(request.headers.get("x-forwarded-for")?.split(",")[0].trim() || "unknown")) return fail(429);

  const body: unknown = await request.json().catch(() => null);
  if (typeof body !== "object" || body === null) return fail(400);
  const { question, item, role, previous } = body as Record<string, unknown>;
  const text = typeof question === "string" ? question.trim() : "";
  const screen = ITEMS.find((i) => i === item);
  if (!text || text.length > MAX_QUESTION || !screen) return fail(400);

  const markets = getMarkets();
  try {
    const ask = await readByAi(
      text,
      {
        item: screen,
        role: role === "shop" && !isCrop(screen) ? "shop" : "farm",
        previous: toAsk(previous, markets),
      },
      markets,
      new Date(),
    );
    return ask ? Response.json(ask) : fail(502);
  } catch (error) {
    // 질문 글이 섞이지 않게 오류 종류만 남긴다.
    console.error(
      "AI 상담 실패:",
      error instanceof Anthropic.APIError ? `${error.name} ${error.status}` : "답 모양 오류",
    );
    return fail(502);
  }
}
