"use client";

import Link from "next/link";
import { useSyncExternalStore } from "react";
import { INFO } from "@/lib/content";
import { lastScreenText, toScreen } from "@/lib/keep";

const ROLES = [
  { href: "/farm/onion", title: "농사를 지어요", detail: "양파·마늘 값과 언제 팔지, 사과·배 도매가 예측" },
  { href: "/farm/beef", title: "소·돼지를 키워요", detail: "한우·돼지 값과 언제 출하할지 계산" },
  { href: "/shop/beef", title: "정육점을 해요", detail: "부위별 판매가와 언제 사 둘지 계산" },
];
const never = () => () => {};

export function StartScreen() {
  const last = toScreen(useSyncExternalStore(never, lastScreenText, () => null));
  return (
    <main className="mx-auto max-w-[1080px] px-4 pt-8 pb-14 sm:px-8 sm:pt-16 sm:pb-20">
      <p className="text-2xl font-bold text-brand">팜프라이스</p>
      <h1 className="mt-4 text-[28px] sm:text-[40px] leading-[1.3] font-bold tracking-[-1px] text-[#111111]">
        앞으로의 시세를 보고,
        <br />내 농장과 가게의 돈을 미리 계산해요
      </h1>
      <p className="mt-4 text-lg text-[#555555]">
        양파, 마늘, 사과, 배, 한우, 돼지 값을 다뤄요. 로그인하지 않아도 모두 쓸 수 있어요.
      </p>
      {last && (
        <Link
          href={`/${last.role}/${last.item}`}
          className="mt-8 flex min-h-16 items-center justify-between gap-3 py-3 rounded-xl bg-primary px-6 text-lg font-bold text-primary-foreground hover:bg-primary-hover"
        >
          지난번에 보던 {INFO[last.item].name} 화면({last.role === "shop" ? "정육점용" : "농가용"}) 이어서 보기
          <span aria-hidden>→</span>
        </Link>
      )}
      <h2 className="mt-10 text-xl font-bold">어떤 일을 하세요?</h2>
      <ul className="mt-4 grid gap-4 md:grid-cols-3">
        {ROLES.map((role) => (
          <li key={role.href}>
            <Link
              href={role.href}
              className="flex h-full min-h-[104px] sm:min-h-[132px] flex-col justify-center gap-2 rounded-xl border-2 border-[#d9d9d9] px-6 py-5 hover:border-primary hover:bg-accent"
            >
              <strong className="text-2xl font-bold text-[#111111]">{role.title}</strong>
              <span className="text-base text-[#555555]">{role.detail}</span>
            </Link>
          </li>
        ))}
      </ul>
      <p className="mt-8 text-base text-muted-foreground">
        예측은 빗나갈 수 있어요. 그래서 값 하나가 아니라 오르내릴 수 있는 범위를 함께 보여 드려요.
      </p>
    </main>
  );
}
