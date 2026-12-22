import { describeFailure, readByAi } from "@/lib/ask/ai";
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
    if (ask) return Response.json(ask);
    console.error("AI 상담 실패: 답이 거절되거나 잘렸거나 모양이 달라요");
    return fail(502);
  } catch (error) {
    console.error("AI 상담 실패:", describeFailure(error));
    return fail(502);
  }
}
