"use client";

import Link from "next/link";
import { useState } from "react";
import { useAppState } from "./app-state";
import { Button } from "./ui/button";
import { Card, CardDescription, CardTitle } from "./ui/card";

export function AccountPanel() {
  const { account, stored, signOut, deleteAccount } = useAppState();
  const [asking, setAsking] = useState(false);
  const [busy, setBusy] = useState(false);
  const [failed, setFailed] = useState(false);
  const [deleted, setDeleted] = useState(false);

  if (deleted)
    return (
      <Card className="flex flex-col gap-3" role="status">
        <CardTitle>탈퇴했어요</CardTitle>
        <CardDescription>
          계정과 저장한 농장·가게 정보를 모두 지웠어요. 카카오에 남은 연결은 카카오톡의 더보기 &gt; MY &gt; 카카오계정
          &gt; 연결된 서비스 관리에서 끊을 수 있어요.
        </CardDescription>
        <HomeLink />
      </Card>
    );
  if (account.status === "loading") return <CardDescription>불러오는 중이에요.</CardDescription>;
  if (account.status !== "signedIn")
    return (
      <Card className="flex flex-col gap-3">
        <CardDescription>로그인하지 않았어요. 시세 화면에서 카카오로 로그인할 수 있어요.</CardDescription>
        <HomeLink />
      </Card>
    );

  const remove = async () => {
    setBusy(true);
    setFailed(false);
    const ok = await deleteAccount().catch(() => false);
    setBusy(false);
    if (ok) setDeleted(true);
    else setFailed(true);
  };

  return (
    <div className="flex flex-col gap-6">
      <Card className="flex flex-wrap items-center justify-between gap-x-6 gap-y-3">
        <div>
          <CardTitle>{account.name}</CardTitle>
          <CardDescription>카카오로 로그인했어요. 저장한 농장·가게 정보는 {stored.size}개예요.</CardDescription>
        </div>
        <Button variant="outline" disabled={busy} onClick={signOut}>
          로그아웃
        </Button>
      </Card>
      <Card className="flex flex-col items-start gap-3">
        <CardTitle>회원 탈퇴</CardTitle>
        <CardDescription>
          계정과 저장한 농장·가게 정보를 바로 지워요. 지운 정보는 되돌릴 수 없어요. 이 브라우저에 담아 둔 계산 결과도
          함께 지워요.
        </CardDescription>
        {asking ? (
          <div className="flex items-center gap-2">
            <Button className="bg-loss hover:bg-loss/90" disabled={busy} onClick={remove}>
              {busy ? "지우는 중이에요" : "모두 지우고 탈퇴"}
            </Button>
            <Button variant="outline" disabled={busy} onClick={() => setAsking(false)}>
              취소
            </Button>
          </div>
        ) : (
          <Button variant="outline" onClick={() => setAsking(true)}>
            회원 탈퇴
          </Button>
        )}
        <p role="alert" className="text-[15px] text-loss empty:hidden">
          {failed && "탈퇴하지 못했어요. 잠시 뒤 다시 해 주세요."}
        </p>
      </Card>
    </div>
  );
}

function HomeLink() {
  return (
    <Link href="/" className="font-semibold text-primary underline underline-offset-4">
      처음 화면으로 가기
    </Link>
  );
}
