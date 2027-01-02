import type { Metadata } from "next";
import { PrivacyPolicy } from "@/components/privacy-policy";
import { AI } from "@/lib/site";

export const metadata: Metadata = { title: "이전 개인정보 처리방침" };

/** 방문 수를 세고 의견을 받기 전의 처리방침. 9번에서 약속한 대로 남겨 둔다. */
export default function BeforeListenPrivacyPage() {
  return <PrivacyPolicy ai={AI.enabled} beforeListen />;
}
