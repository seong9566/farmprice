"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useId, useState } from "react";
import { answerAsk, startersFor, type Answer } from "@/lib/ask/answer";
import { readByRules } from "@/lib/ask/rules";
import { MAX_QUESTION, type Ask, type AskContext, type Markets } from "@/lib/ask/types";
import type { Item, Role } from "@/lib/types";
import { useAppState } from "./app-state";
import { Button } from "./ui/button";
import { Card, CardDescription, CardTitle } from "./ui/card";

type Props = { item: Item; role: Role; markets: Markets; ai: boolean };

/** AI가 켜져 있으면 AI가 질문을 알아듣고, 꺼져 있거나 답하지 못하면 규칙으로 알아듣는다. */
async function readQuestion(question: string, context: AskContext, ai: boolean): Promise<Ask> {
  if (ai) {
    try {
      const response = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, ...context }),
        signal: AbortSignal.timeout(20_000),
      });
      if (response.ok) return (await response.json()) as Ask;
    } catch {
      // 아래 규칙으로 답한다.
    }
  }
  return readByRules(question, context, new Date());
}

export function AskPanel({ item, role, markets, ai }: Props) {
  const { inputs, setInput, talks, addTalk, clearTalks } = useAppState();
  const router = useRouter();
  const [text, setText] = useState("");
  const [waiting, setWaiting] = useState(false);
  const [more, setMore] = useState(false);
  const noteId = useId();
  const moreId = useId();

  const send = async (question: string) => {
    const trimmed = question.trim();
    if (!trimmed || waiting) return;
    setWaiting(true);
    const ask = await readQuestion(trimmed, { item, role, previous: talks[0]?.ask ?? null }, ai);
    addTalk({ question: trimmed, ask, answer: answerAsk(ask, markets, inputs) });
    setText("");
    setWaiting(false);
  };
  const openCalculator = (apply: NonNullable<Answer["apply"]>) => {
    setInput(apply.scope, () => apply.input);
    if (apply.item !== item || apply.role !== role) router.push(`/${apply.role}/${apply.item}#calc`);
    else document.getElementById("calc")?.scrollIntoView({ behavior: "smooth" });
  };

  return (
    <Card aria-label="시세 상담">
      <div className="flex items-baseline justify-between gap-4">
        <CardTitle>{ai ? "AI 시세 상담" : "시세 상담"}</CardTitle>
        {talks.length > 0 && (
          <Button variant="link" size="inline" onClick={clearTalks}>
            상담 지우기
          </Button>
        )}
      </div>
      <form
        className="mt-3 flex gap-2"
        onSubmit={(e) => {
          e.preventDefault();
          void send(text);
        }}
      >
        <input
          aria-label="질문"
          aria-describedby={noteId}
          value={text}
          onChange={(e) => setText(e.target.value)}
          maxLength={MAX_QUESTION}
          autoComplete="off"
          enterKeyHint="send"
          placeholder={`예: ${startersFor(item, role, markets[item])[0]}`}
          className="h-12 min-w-0 flex-1 rounded-md border border-line bg-background px-3.5 text-base outline-none placeholder:text-[#757575] focus:ring-2 focus:ring-ring"
        />
        <Button type="submit" size="lg" className="w-24 px-2" disabled={waiting || !text.trim()}>
          {waiting ? "읽는 중" : "물어보기"}
        </Button>
      </form>
      <CardDescription id={noteId} className="mt-2">
        {ai ? "이름이나 전화번호는 적지 마세요." : "질문은 이 브라우저 안에서만 읽고 밖으로 보내지 않아요."} 가격과
        금액은 이 사이트의 예측과 계산기로 답해요.{" "}
        {ai && (
          <button
            type="button"
            aria-expanded={more}
            aria-controls={moreId}
            onClick={() => setMore(!more)}
            className="underline underline-offset-[3px]"
          >
            {more ? "접기" : "자세히"}
          </button>
        )}
      </CardDescription>
      {ai && (
        <CardDescription id={moreId} hidden={!more} className="mt-2 rounded bg-muted px-3.5 py-3">
          질문 글은 외국에 있는 AI 서비스로 보내 알아듣는 데만 써요. 회원 정보는 보내지 않고, 팜프라이스는 질문을
          저장하지 않아요. AI 서비스에 남은 글은 보통 30일 안에 지워져요. 보관 기간과 맡긴 곳은{" "}
          <Link href="/privacy" className="underline underline-offset-[3px]">
            개인정보 처리방침
          </Link>
          에 있어요.
        </CardDescription>
      )}
      {talks.length === 0 && (
        <Questions list={startersFor(item, role, markets[item])} disabled={waiting} onPick={send} />
      )}

      <div aria-live="polite">
        {talks.map((talk, i) => (
          <article key={talk.id} className="mt-4 border-t pt-4">
            <h3 className="text-base font-semibold text-muted-foreground">{talk.question}</h3>
            {i === 0 ? (
              <>
                <AnswerBody answer={talk.answer} />
                {talk.answer.apply && (
                  <Button variant="outline" className="mt-3" onClick={() => openCalculator(talk.answer.apply!)}>
                    이 값으로 계산기 채우기
                  </Button>
                )}
                <Questions list={talk.answer.follow} disabled={waiting} onPick={send} />
              </>
            ) : (
              <p className="mt-0.5 text-base leading-6 font-semibold">{talk.answer.head}</p>
            )}
          </article>
        ))}
      </div>
    </Card>
  );
}

function AnswerBody({ answer }: { answer: Answer }) {
  return (
    <div className="mt-2 flex flex-col gap-2.5">
      {answer.heard && <CardDescription>이렇게 알아들었어요: {answer.heard}</CardDescription>}
      <strong className="text-xl leading-7 font-bold tracking-[-0.5px] text-foreground">{answer.head}</strong>
      {answer.lines.map((line) => (
        <p key={line} className="text-base leading-6">
          {line}
        </p>
      ))}
      {answer.rows.length > 0 && (
        <dl className="text-base leading-6 tabular-nums">
          {answer.rows.map((row) => (
            <div key={`${row.name}${row.value}`} className="flex gap-4 border-t py-2">
              <dt className="w-28 flex-none sm:w-[172px] text-muted-foreground">{row.name}</dt>
              <dd className="flex min-w-0 flex-1 flex-wrap items-baseline justify-between gap-x-4">
                <span className="font-bold">{row.value}</span>
                {row.note && <span className="text-[15px] text-muted-foreground">{row.note}</span>}
              </dd>
            </div>
          ))}
        </dl>
      )}
      {answer.note && <CardDescription>{answer.note}</CardDescription>}
    </div>
  );
}

function Questions({ list, disabled, onPick }: { list: string[]; disabled: boolean; onPick: (text: string) => void }) {
  if (list.length === 0) return null;
  return (
    <div role="group" aria-label="이렇게 물어보세요" className="mt-3 flex flex-wrap gap-2">
      {list.map((text) => (
        <Button
          key={text}
          variant="choice"
          size="sm"
          className="h-auto min-h-11 shrink py-2 text-left whitespace-normal"
          disabled={disabled}
          onClick={() => onPick(text)}
        >
          {text}
        </Button>
      ))}
    </div>
  );
}
