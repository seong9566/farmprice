import type { Metadata } from "next";
import { notFound } from "next/navigation";
import { FruitScreen } from "@/components/fruit-screen";
import { PriceScreen } from "@/components/price-screen";
import { INFO } from "@/lib/content";
import { FRUIT_NAME, FRUITS, isFruit, type Fruit } from "@/lib/fruit";
import { getFruitMarket, getMarkets, getSummaries } from "@/lib/market";
import { AI } from "@/lib/site";
import { itemsFor, type Item, type Role } from "@/lib/types";

const ROLES: Role[] = ["farm", "shop"];
type Params = { params: Promise<{ role: string; item: string }> };

export const dynamicParams = false;
export const generateStaticParams = () => [
  ...ROLES.flatMap((role) => itemsFor(role).map((item) => ({ role, item: item as string }))),
  ...FRUITS.map((item) => ({ role: "farm", item })),
];

async function parse(params: Params["params"]): Promise<{ role: Role; item: Item } | { role: "farm"; item: Fruit }> {
  const { role, item } = await params;
  if (role === "farm" && isFruit(item)) return { role, item };
  const foundRole = ROLES.find((r) => r === role);
  const foundItem = foundRole && itemsFor(foundRole).find((i) => i === item);
  if (!foundRole || !foundItem) notFound();
  return { role: foundRole, item: foundItem };
}

export async function generateMetadata({ params }: Params): Promise<Metadata> {
  const { role, item } = await parse(params);
  if (isFruit(item)) return { title: `${FRUIT_NAME[item]} 도매가 예측` };
  return { title: `${INFO[item].name} 시세 예측${role === "shop" ? " (정육점용)" : ""}` };
}

export default async function Page({ params }: Params) {
  const { role, item } = await parse(params);
  if (isFruit(item)) return <FruitScreen market={getFruitMarket(item)} summaries={getSummaries()} />;
  return <PriceScreen item={item} role={role} markets={getMarkets()} summaries={getSummaries()} ai={AI.enabled} />;
}
