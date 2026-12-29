"use client";

import Link from "next/link";
import { INFO, monthsSince } from "@/lib/content";
import { scopeOf } from "@/lib/farm-inputs";
import { FRUIT_NAME, FRUITS, isFruit, type Fruit } from "@/lib/fruit";
import { useToday } from "@/lib/today";
import { itemsFor, type Item, type Role } from "@/lib/types";
import { cn } from "@/lib/utils";
import { useAppState } from "./app-state";
import { KakaoButton } from "./kakao-button";
import { Button } from "./ui/button";

type Props = {
  item: Item | Fruit;
  role: Role;
  hold: boolean;
  latest: string;
  /** 사과·배는 예측표가 늘 보여서 단추가 없다. */
  reportOpen?: boolean;
  onToggleReport?: () => void;
};

export function SiteHeader({ item, role, hold, latest, reportOpen, onToggleReport }: Props) {
  const { account, signOut, loginError } = useAppState();
  const info = isFruit(item) ? null : INFO[item];
  // 과일 화면에는 저장할 계산값이 없다.
  const scope = isFruit(item) ? undefined : scopeOf(item, role);
  const items = [
    ...itemsFor(role).map((id) => ({ id: id as string, name: INFO[id].name })),
    ...(role === "farm" ? FRUITS.map((id) => ({ id: id as string, name: FRUIT_NAME[id] })) : []),
  ];
  const today = useToday() ?? latest;
  const showNotice = info && (hold || monthsSince(info.noticeMonth, today) <= 1);
  const shopItem = item === "pork" ? "pork" : "beef";
  return (
    <>
      {loginError && (
        <div
          role="alert"
          className="flex flex-wrap items-center justify-center gap-x-5 gap-y-2 bg-[#fbeceb] px-4 py-3 text-lg sm:px-8 font-bold text-loss"
        >
          {loginError}
          {account.status === "signedOut" && <KakaoButton scope={scope}>다시 로그인</KakaoButton>}
        </div>
      )}
      {showNotice && (
        <div className="flex min-h-11 items-center justify-center gap-2.5 bg-notice px-4 py-2 sm:px-8 text-base font-medium text-notice-foreground">
          <span className="flex-none rounded-[3px] bg-[#756521]/15 px-1.5 py-px text-sm font-bold">
            {hold ? "예측 보류" : info.tag}
          </span>
          {hold ? "큰 가축 질병으로 예측을 잠시 멈췄어요" : info.notice}
        </div>
      )}
      <header className="flex min-h-[74px] items-center border-b px-4 py-3 sm:px-8">
        <div className="mx-auto flex w-full max-w-[1280px] flex-wrap items-center justify-between gap-x-6 gap-y-3">
          <div className="flex min-w-0 flex-wrap items-center gap-x-7 gap-y-2">
            <Link href="/" className="text-2xl leading-7 font-bold tracking-[-0.6px] text-brand">
              팜프라이스
            </Link>
            <nav aria-label="품목" className="flex flex-wrap gap-1 sm:gap-1.5">
              {items.map(({ id, name }) => (
                <Link
                  key={id}
                  href={`/${role}/${id}`}
                  aria-current={id === item ? "page" : undefined}
                  className={cn(
                    "flex h-11 items-center rounded px-2.5 text-[15px] sm:px-4 sm:text-base",
                    id === item
                      ? "bg-accent font-bold text-accent-foreground"
                      : "font-medium text-[#555555] hover:bg-muted",
                  )}
                >
                  {name}
                </Link>
              ))}
            </nav>
          </div>
          <div className="flex flex-wrap items-center gap-x-[18px] gap-y-2">
            <nav aria-label="보는 사람" className="inline-flex rounded bg-[#f2f2f2] p-[3px]">
              {(
                [
                  ["farm", "농가용", `/farm/${item}`],
                  ["shop", "정육점용", `/shop/${shopItem}`],
                ] as const
              ).map(([id, text, href]) => (
                <Link
                  key={id}
                  href={href}
                  aria-current={id === role ? "page" : undefined}
                  className={cn(
                    "flex h-11 items-center rounded-[3px] px-3.5 text-base",
                    id === role
                      ? "bg-background font-bold shadow-[0_1px_3px_rgba(0,0,0,.12)]"
                      : "font-medium text-[#555555]",
                  )}
                >
                  {text}
                </Link>
              ))}
            </nav>
            {onToggleReport && (
              <Button aria-expanded={reportOpen} onClick={onToggleReport}>
                {reportOpen ? "예측표 닫기" : "달별 예측표"}
              </Button>
            )}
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
