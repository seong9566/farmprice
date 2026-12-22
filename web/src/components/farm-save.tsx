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
  const { account, stored, saveFarm, deleteFarm, loginError } = useAppState();
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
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
      <h3 className="text-[15px] font-bold">{name}</h3>
      {account.status === "signedOut" ? (
        <>
          <CardDescription>
            로그인하면 위에 적은 값을 저장해 두고 다음에 다시 불러와요. 저장한 값은 본인만 볼 수 있어요.{" "}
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
              : "위에 적은 값을 저장해 두면 다음에 다시 불러와요. 본인만 볼 수 있어요."}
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
            {stored.has(scope) && (
              <Button
                variant="outline"
                disabled={busy}
                onClick={() => act(() => deleteFarm(scope), "저장한 값을 지웠어요.")}
              >
                지우기
              </Button>
            )}
          </div>
        </>
      )}
      <p role="status" className="text-[13px] text-[#444444] empty:hidden">
        {message || loginError}
      </p>
    </div>
  );
}
