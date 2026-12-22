import type { Metadata } from "next";
import { PrivacyPolicy } from "@/components/privacy-policy";
import { OPERATOR } from "@/lib/site";

export const metadata: Metadata = { title: "이전 개인정보 처리방침" };

/** AI 상담을 시작하기 전의 처리방침. 9번에서 약속한 대로 남겨 둔다. */
export default function PastPrivacyPage() {
  return <PrivacyPolicy ai={false} past={OPERATOR.effectiveDate} />;
}
