import type { Metadata } from "next";
import { PrivacyPolicy } from "@/components/privacy-policy";
import { AI, OPERATOR } from "@/lib/site";

export const metadata: Metadata = { title: "이전 개인정보 처리방침" };

/** 계산기에 적은 값을 브라우저에 남기기 전의 처리방침. 9번에서 약속한 대로 남겨 둔다. */
export default function BeforeKeepPrivacyPage() {
  return <PrivacyPolicy ai={AI.enabled} past={AI.enabled ? AI.startDate : OPERATOR.effectiveDate} />;
}
