"use client";

import Link from "next/link";
import { INFO } from "@/lib/content";
import { scopeOf } from "@/lib/farm-inputs";
import { itemsFor, type Item, type Role } from "@/lib/types";
import { cn } from "@/lib/utils";
import { useAppState } from "./app-state";
import { KakaoButton } from "./kakao-button";
import { Button } from "./ui/button";

type Props = { item: Item; role: Role; hold: boolean; reportOpen: boolean; onToggleReport: () => void };

export function SiteHeader({ item, role, hold, reportOpen, onToggleReport }: Props) {
  const { account, signOut } = useAppState();
  const info = INFO[item];
  const shopItem = item === "pork" ? "pork" : "beef";
  return (
    <>
      <div className="flex min-h-[34px] items-center justify-center gap-2.5 bg-notice text-sm font-medium text-notice-foreground">
        <span className="rounded-[3px] bg-[#756521]/15 px-1.5 py-px text-xs font-bold">
          {hold ? "예측 보류" : info.tag}
        </span>
        {hold ? "큰 가축 질병으로 예측을 잠시 멈췄어요" : info.notice}
      </div>
      <header className="flex h-[74px] items-center border-b px-8">
        <div className="mx-auto flex w-full max-w-[1280px] items-center justify-between gap-6">
          <div className="flex items-center gap-7">
            <Link href="/farm/onion" className="text-2xl leading-7 font-bold tracking-[-0.6px] text-brand">
              팜프라이스
            </Link>
            <nav aria-label="품목" className="flex gap-1.5">
              {itemsFor(role).map((id) => (
                <Link
                  key={id}
                  href={`/${role}/${id}`}
                  aria-current={id === item ? "page" : undefined}
                  className={cn(
                    "flex h-10 items-center rounded px-4 text-[15px]",
                    id === item
                      ? "bg-accent font-bold text-accent-foreground"
                      : "font-medium text-[#555555] hover:bg-muted",
                  )}
                >
                  {INFO[id].name}
                </Link>
              ))}
            </nav>
          </div>
          <div className="flex items-center gap-[18px]">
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
                    "flex h-[34px] items-center rounded-[3px] px-3.5 text-sm",
                    id === role
                      ? "bg-background font-bold shadow-[0_1px_3px_rgba(0,0,0,.12)]"
                      : "font-medium text-[#555555]",
                  )}
                >
                  {text}
                </Link>
              ))}
            </nav>
            <span className="text-[13px] text-muted-foreground">자료: aT, KREI, 축산물품질평가원</span>
            <Button aria-expanded={reportOpen} onClick={onToggleReport}>
              {reportOpen ? "리포트 닫기" : "예측 리포트"}
            </Button>
            {account.status === "signedOut" && <KakaoButton scope={scopeOf(item, role)} />}
            {account.status === "signedIn" && (
              <span className="flex items-center gap-2.5 text-sm">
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
