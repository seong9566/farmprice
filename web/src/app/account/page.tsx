import type { Metadata } from "next";
import { AccountPanel } from "@/components/account-panel";
import { PlainPage } from "@/components/plain-page";

export const metadata: Metadata = { title: "내 계정" };

export default function AccountPage() {
  return (
    <PlainPage title="내 계정">
      <AccountPanel />
    </PlainPage>
  );
}
