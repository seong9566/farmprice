"use client";

import Link from "next/link";
import { useId, useState, useSyncExternalStore } from "react";
import { listening, MAX_MESSAGE, PLAN, WHO, type Feedback } from "@/lib/listen";
import { getSupabase, loginEnabled } from "@/lib/supabase";
import { Button } from "./ui/button";
import { Card, CardDescription, CardTitle } from "./ui/card";

const never = () => () => {};

/** 누가 어디에 쓰려는지 이름 없이 묻는다. 저장할 곳이 없거나 시작일 전이면 보이지 않는다. */
export function FeedbackCard({ screen }: { screen: Feedback["screen"] }) {
  const on = useSyncExternalStore(
    never,
    () => loginEnabled && listening(),
    () => false,
  );
  const [who, setWho] = useState<Feedback["who"]>();
  const [plan, setPlan] = useState<Feedback["plan"]>();
  const [message, setMessage] = useState("");
  const [state, setState] = useState<"writing" | "sending" | "sent" | "failed">("writing");
  const id = useId();
  if (!on) return null;
  if (state === "sent")
    return (
      <Card role="status" className="mt-6 xl:ml-[272px]">
        <CardTitle>의견을 받았어요. 고마워요.</CardTitle>
      </Card>
    );

  const send = async () => {
    setState("sending");
    try {
      const supabase = await getSupabase();
      const { error } = await supabase.rpc("send_feedback", {
        p_screen: screen,
        p_who: who,
        p_plan: plan,
        p_message: message.trim(),
      });
      setState(error ? "failed" : "sent");
    } catch {
      setState("failed");
    }
  };

  return (
    <Card className="mt-6 xl:ml-[272px]">
      <CardTitle>이 화면, 실제로 쓸 만한가요?</CardTitle>
      <CardDescription className="mt-1">무엇을 고치고 더할지 정하는 데 써요. 두 가지만 골라도 돼요.</CardDescription>
      <form
        className="mt-4 flex max-w-[720px] flex-col gap-5"
        onSubmit={(e) => {
          e.preventDefault();
          void send();
        }}
      >
        <Choices title="팔거나 살 때를 정하는 데 쓸 것 같나요?" list={PLAN} value={plan} onPick={setPlan} />
        <Choices title="어떤 일을 하세요?" list={WHO} value={who} onPick={setWho} />
        <div className="flex flex-col gap-2">
          <label htmlFor={id} className="text-base font-semibold text-mid">
            그렇게 고른 이유나 더 있었으면 하는 것 (안 적어도 돼요)
          </label>
          <textarea
            id={id}
            rows={3}
            maxLength={MAX_MESSAGE}
            value={message}
            onChange={(e) => setMessage(e.target.value)}
            aria-describedby={`${id}-note`}
            className="rounded-md border border-line bg-background px-3.5 py-3 text-base outline-none focus:ring-2 focus:ring-ring"
          />
          <CardDescription id={`${id}-note`}>
            누가 보냈는지는 저장하지 않아요. 이름이나 전화번호는 적지 마세요.{" "}
            <Link href="/privacy" className="underline underline-offset-2">
              개인정보 처리방침
            </Link>
          </CardDescription>
        </div>
        <div className="flex flex-wrap items-center gap-3">
          <Button type="submit" size="lg" disabled={!who || !plan || state === "sending"}>
            {state === "sending" ? "보내는 중이에요" : "의견 보내기"}
          </Button>
          <p role="alert" className="text-[15px] text-loss empty:hidden">
            {state === "failed" && "보내지 못했어요. 잠시 뒤 다시 해 주세요."}
          </p>
        </div>
      </form>
    </Card>
  );
}

type ChoicesProps<T extends string> = {
  title: string;
  list: readonly (readonly [T, string])[];
  value: T | undefined;
  onPick: (value: T) => void;
};

function Choices<T extends string>({ title, list, value, onPick }: ChoicesProps<T>) {
  return (
    <div role="group" aria-label={title} className="flex flex-col gap-2">
      <span className="text-base font-semibold text-mid">{title}</span>
      <div className="flex flex-wrap gap-2">
        {list.map(([id, text]) => (
          <Button key={id} type="button" variant="choice" aria-pressed={value === id} onClick={() => onPick(id)}>
            {text}
          </Button>
        ))}
      </div>
    </div>
  );
}
