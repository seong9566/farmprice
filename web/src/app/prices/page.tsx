import type { Metadata } from "next";
import { AllPrices } from "@/components/all-prices";
import { getSummaries } from "@/lib/market";

export const metadata: Metadata = { title: "분류별 전체 시세" };

export default function PricesPage() {
  return <AllPrices summaries={getSummaries()} />;
}
