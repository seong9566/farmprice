"use client";

import Link from "next/link";
import { useState } from "react";
import type { Scope } from "@/lib/farm-inputs";
import type { Role } from "@/lib/types";
import { useAppState } from "./app-state";
import { KakaoButton } from "./kakao-button";
import { Button } from "./ui/button";
import { CardDescription } from "./ui/card";

/** 계산기에 적은 값을 내 계정에 저장한다. */
export function FarmSave({ scope, role }: { scope: Scope; role: Role }) {
  const { account, stored, saveFarm, deleteFarm } = useAppState();
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const [asking, setAsking] = useState(false);
  if (account.status === "disabled" || account.status === "loading") return null;

  const name = role === "shop" ? "내 가게 정보" : "내 농장 정보";
  const act = async (action: () => Promise<boolean>, done: string) => {
    setBusy(true);
    setMessage("");
    const ok = await action().catch(() => false);
    setMessage(ok ? done : "처리하지 못했어요. 인터넷 연결을 확인하고 다시 해 주세요.");
    setBusy(false);
  };

  return (
    <div className="flex flex-col gap-2.5 border-t pt-3.5">
      <h3 className="text-base font-bold">{name}</h3>
      {account.status === "signedOut" ? (
        <>
          <CardDescription>
            로그인하면 위에 적은 값을 내 계정에 저장해, 다른 컴퓨터에서도 불러올 수 있어요. 저장한 값은 본인만 볼 수
            있어요.{" "}
            <Link href="/privacy" className="underline underline-offset-2">
              개인정보 처리방침
            </Link>
          </CardDescription>
          <KakaoButton scope={scope} />
        </>
      ) : (
        <>
          <CardDescription>
            {stored.has(scope)
              ? "저장해 둔 값이 있어요. 값을 고친 뒤 다시 저장하면 바뀌어요."
              : "위에 적은 값을 내 계정에 저장하면 다른 컴퓨터에서도 불러올 수 있어요. 본인만 볼 수 있어요."}
          </CardDescription>
          <div className="flex gap-2">
            <Button
              variant="outline"
              className="flex-1 font-semibold"
              disabled={busy}
              onClick={() => act(() => saveFarm(scope), "저장했어요.")}
            >
              {name} 저장
            </Button>
            {stored.has(scope) && !asking && (
              <Button variant="outline" disabled={busy} onClick={() => setAsking(true)}>
                지우기
              </Button>
            )}
          </div>
          {stored.has(scope) && asking && (
            <div className="flex flex-wrap items-center gap-2 rounded-lg bg-muted px-4 py-3">
              <span className="mr-auto font-semibold">계정에 저장한 값을 지울까요?</span>
              <Button
                className="bg-loss hover:bg-loss/90"
                disabled={busy}
                onClick={async () => {
                  await act(() => deleteFarm(scope), "저장한 값을 지웠어요. 위에 적힌 값은 그대로예요.");
                  setAsking(false);
                }}
              >
                지우기
              </Button>
              <Button variant="outline" disabled={busy} onClick={() => setAsking(false)}>
                취소
              </Button>
            </div>
          )}
        </>
      )}
      <p role="status" className="text-[15px] text-[#444444] empty:hidden">
        {message}
      </p>
    </div>
  );
}
