"use client";

import Link from "next/link";
import { scopeOf } from "@/lib/farm-inputs";
import { isFruit } from "@/lib/fruit";
import type { AnyItem } from "@/lib/summary";
import type { Role } from "@/lib/types";
import { cn } from "@/lib/utils";
import { useAppState } from "./app-state";
import { KakaoButton } from "./kakao-button";
import { Button } from "./ui/button";

export function SiteHeader({ item, role }: { item: AnyItem | null; role: Role }) {
  const { account, signOut, loginError } = useAppState();
  // 과일과 전체 시세 화면에는 저장할 계산값이 없다.
  const scope = !item || isFruit(item) ? undefined : scopeOf(item, role);
  const shopItem = item === "pork" ? "pork" : "beef";
  const roles = [
    ["farm", "농가용", `/farm/${item ?? "onion"}`],
    ["shop", "정육점용", `/shop/${shopItem}`],
  ] as const;
  return (
    <>
      {loginError && (
        <div
          role="alert"
          className="flex flex-wrap items-center justify-center gap-x-5 gap-y-2 bg-alert px-4 py-3 text-lg font-bold text-loss sm:px-8"
        >
          {loginError}
          {account.status === "signedOut" && <KakaoButton scope={scope}>다시 로그인</KakaoButton>}
        </div>
      )}
      <header className="border-b px-4 sm:px-8">
        <div className="mx-auto flex min-h-16 max-w-[1376px] flex-wrap items-center justify-between gap-x-6 gap-y-2 py-2">
          <Link href="/" className="text-[22px] leading-7 font-bold tracking-[-0.5px] text-brand">
            팜프라이스
          </Link>
          <div className="flex flex-wrap items-center gap-x-[18px] gap-y-2">
            <span className="hidden text-sm text-muted-foreground lg:inline">
              자료: aT, 농촌경제연구원, 축산물품질평가원
            </span>
            <nav aria-label="보는 사람" className="flex rounded-lg bg-border p-[3px]">
              {roles.map(([id, text, href]) => (
                <Link
                  key={id}
                  href={href}
                  aria-current={id === role ? "page" : undefined}
                  className={cn(
                    "flex h-10 items-center rounded-md px-3.5 text-[15px] whitespace-nowrap",
                    id === role
                      ? "bg-background font-bold shadow-[0_1px_2px_rgba(22,24,26,.22),0_0_0_1px_var(--line)]"
                      : "font-medium text-mid",
                  )}
                >
                  {text}
                </Link>
              ))}
            </nav>
            {/* 휴대폰에서는 자리가 좁아, 저장할 때 쓰는 계산기 아래의 로그인 단추만 둔다. */}
            {account.status === "signedOut" && <KakaoButton scope={scope} className="hidden sm:inline-flex" />}
            {account.status === "signedIn" && (
              <span className="flex items-center gap-2.5 text-base">
                <Link
                  href="/account"
                  title="내 계정"
                  className="max-w-24 truncate font-semibold underline-offset-4 hover:underline"
                >
                  {account.name}
                </Link>
                <Button variant="outline" size="sm" onClick={signOut}>
                  로그아웃
                </Button>
              </span>
            )}
          </div>
        </div>
      </header>
    </>
  );
}

export type Notice = { tag: string; text: string; /** 가축 질병처럼 급한 소식의 기사 */ url?: string };

export function NoticeBar({ notice }: { notice: Notice }) {
  return (
    <div
      className={cn(
        "flex items-start justify-start gap-2.5 border-b px-4 py-2.5 text-[15px] leading-[22px] sm:items-center sm:justify-center sm:px-8",
        notice.url && "bg-alert",
      )}
    >
      <span className="mt-px flex-none rounded border border-foreground bg-background px-1.5 text-[13px] leading-[18px] font-bold sm:mt-0">
        {notice.tag}
      </span>
      <span>
        {notice.text}{" "}
        {notice.url && (
          <a
            href={notice.url}
            target="_blank"
            rel="noopener noreferrer"
            className="font-semibold whitespace-nowrap underline underline-offset-2"
          >
            기사 보기
          </a>
        )}
      </span>
    </div>
  );
}
