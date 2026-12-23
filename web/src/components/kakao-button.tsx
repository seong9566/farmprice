"use client";

import type { Scope } from "@/lib/farm-inputs";
import { useAppState } from "./app-state";
import { Button } from "./ui/button";

/** 카카오 로그인 디자인 가이드의 색과 말풍선 모양을 따른다. */
export function KakaoButton({
  scope,
  className,
  children = "카카오 로그인",
}: {
  /** 로그인하는 동안 맡아 둘 계산값의 화면 */
  scope?: Scope;
  className?: string;
  children?: React.ReactNode;
}) {
  const { signIn } = useAppState();
  return (
    <Button variant="kakao" className={className} onClick={() => signIn(scope)}>
      <svg aria-hidden width="18" height="18" viewBox="0 0 18 18" fill="#000000">
        <path d="M9 1.5C4.6 1.5 1 4.3 1 7.7c0 2.2 1.5 4.2 3.8 5.2l-.8 3c-.1.3.2.5.5.3l3.5-2.3 1 .1c4.4 0 8-2.8 8-6.3S13.4 1.5 9 1.5Z" />
      </svg>
      {children}
    </Button>
  );
}
