import type { Metadata } from "next";
import { PrivacyPolicy } from "@/components/privacy-policy";
import { AI, assertReadyToPublish, OPERATOR } from "@/lib/site";

export const metadata: Metadata = { title: "개인정보 처리방침" };

// 빈칸이 있는 처리방침이 인터넷에 공개되지 않게 막는다.
assertReadyToPublish(OPERATOR, process.env.VERCEL_ENV);

export default function PrivacyPage() {
  return <PrivacyPolicy ai={AI.enabled} />;
}
