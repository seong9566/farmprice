"use client";

import { useSyncExternalStore } from "react";
import { activeOutbreak, PAST_CASES } from "@/lib/outbreaks";
import type { LiveItem } from "@/lib/types";
import { Card, CardDescription, CardTitle } from "./ui/card";

const never = () => () => {};
const koreaToday = () => new Date().toLocaleDateString("sv-SE", { timeZone: "Asia/Seoul" });

/** 화면은 미리 만들어 두므로, 오늘 날짜가 필요한 안내는 브라우저에서 고른다. */
export function OutbreakCard({ item }: { item: LiveItem }) {
  const today = useSyncExternalStore(never, koreaToday, () => null);
  const active = today && activeOutbreak(item, today);
  return (
    <Card>
      <CardTitle className="mb-3">전염병이 돌 때 가격은</CardTitle>
      {active && (
        <div className="mb-4 rounded-lg bg-[#fbeceb] px-4 py-3.5">
          <a
            href={active.url}
            target="_blank"
            rel="noopener noreferrer"
            className="text-[15px] leading-[22px] font-bold text-loss hover:underline"
          >
            {active.title}
          </a>
          <p className="mt-1 text-[14px] leading-[21px]">{active.detail}</p>
          <p className="mt-1 text-[14px] leading-[21px] font-semibold">
            하루이틀 오르내린 값만 보고 출하나 구매를 정하지 않는 게 좋아요.
          </p>
        </div>
      )}
      <ul>
        {PAST_CASES[item].map((c) => (
          <li key={c.when + c.what} className="flex items-start gap-4 border-t py-[13px]">
            <span className="w-14 flex-none text-[13px] leading-[22px] text-muted-foreground">{c.when}</span>
            <span className="flex flex-col gap-0.5">
              {c.url ? (
                <a
                  href={c.url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="text-[15px] leading-[22px] font-semibold hover:text-primary"
                >
                  {c.what}
                </a>
              ) : (
                <strong className="text-[15px] leading-[22px] font-semibold">{c.what}</strong>
              )}
              <span className="text-[14px] leading-[21px] text-[#444444]">{c.moved}</span>
            </span>
          </li>
        ))}
      </ul>
      <CardDescription className="border-t pt-3">
        사례가 적고 계절과 명절의 영향도 섞여 있어요. 그래서 예측 가격에는 넣지 않았어요.
        <br />
        자료: 언론 보도, 축산물품질평가원, 한국농수산식품유통공사, 한국은행 생산자물가지수
      </CardDescription>
    </Card>
  );
}
