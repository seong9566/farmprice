"use client";

import { useEffect, useState } from "react";
import { cropView, editCrop } from "@/lib/calc/crop";
import { editCurrent, liveView } from "@/lib/calc/view";
import { INFO } from "@/lib/content";
import type { CropScope, LiveScope } from "@/lib/farm-inputs";
import { keepScreen } from "@/lib/keep";
import { isCrop, latestOf, type CropItem, type Item, type LiveItem, type Market, type Role } from "@/lib/types";
import type { Markets } from "@/lib/ask/types";
import { useAppState } from "./app-state";
import { AskPanel } from "./ask-panel";
import { Calculator } from "./calculator";
import { FeedbackCard } from "./feedback-card";
import { FieldOffer } from "./field-offer";
import { OutbreakCard } from "./outbreak-card";
import { OutlookCard } from "./outlook-card";
import { PriceChart } from "./price-chart";
import { CutPrices, FarmOverview, FeastPrices, Kpis, Months, ReasonsAndNews, Report } from "./sections";
import { ScorecardCard } from "./scorecard-card";
import { SiteHeader } from "./site-header";

type ScreenProps = { item: Item; role: Role; markets: Markets; ai: boolean };

export function PriceScreen({ item, role, markets, ai }: ScreenProps) {
  const market = markets[item];
  const { hold } = market;
  const info = INFO[item];
  const crop = isCrop(item);
  const [report, setReport] = useState(false);
  useEffect(() => keepScreen({ role, item }), [role, item]);
  const ask = <AskPanel item={item} role={role} markets={markets} ai={ai} />;
  return (
    <div className="min-h-screen">
      <SiteHeader
        item={item}
        role={role}
        hold={hold}
        latest={latestOf(market).month}
        reportOpen={report}
        onToggleReport={() => setReport(!report)}
      />
      <main className="mx-auto max-w-[1280px] px-4 pt-6 pb-14 sm:px-8 sm:pt-8">
        <div className="mb-6 flex flex-wrap items-end justify-between gap-x-6 gap-y-5 border-b pb-5">
          <div className="flex flex-col gap-2">
            <div className="flex flex-wrap gap-2 text-[15px] leading-[22px]">
              <span className="rounded bg-[#f4f4f4] px-2 py-[3px] font-medium text-[#555555]">
                {crop ? "농산물" : "축산물"} · {info.unit}
              </span>
              <span className="rounded bg-accent px-2 py-[3px] font-semibold text-accent-foreground">
                {!crop && hold ? "예측 보류" : "시험 중인 예측"}
              </span>
            </div>
            <h1 className="text-[26px] leading-9 sm:text-[32px] sm:leading-10 font-bold tracking-[-0.7px] text-[#111111]">
              {info.name} 시세 예측
            </h1>
            <p className="text-base text-[#555555]">
              지난 값과 앞으로의 값을 보고, {role === "shop" ? "내 가게" : "내 농장"}의 돈을 미리 계산해요.
            </p>
          </div>
          <Kpis market={market} />
        </div>
        {report && <Report market={market} />}
        {crop ? (
          <CropBody item={item} market={market} ask={ask} />
        ) : (
          <LiveBody item={item} role={role} market={market} ask={ask} />
        )}
        <FeedbackCard screen={`${role}/${item}`} />
      </main>
    </div>
  );
}

type ColumnsProps = { top: React.ReactNode; right: React.ReactNode; children: React.ReactNode };

/** 넓으면 계산기를 오른쪽에 두고, 좁거나 화면을 확대하면 그래프 바로 아래로 내린다. */
export function Columns({ top, right, children }: ColumnsProps) {
  return (
    <div className="grid items-start gap-6 min-[1120px]:grid-cols-[minmax(0,1.6fr)_minmax(380px,1fr)] min-[1120px]:grid-rows-[auto_1fr] min-[1120px]:gap-x-7">
      <div className="flex min-w-0 flex-col gap-6">{top}</div>
      <div className="min-w-0 min-[1120px]:col-start-2 min-[1120px]:row-span-2 min-[1120px]:row-start-1">{right}</div>
      <div className="flex min-w-0 flex-col gap-6">{children}</div>
    </div>
  );
}

function CropBody({ item, market, ask }: { item: CropItem; market: Market; ask: React.ReactNode }) {
  const { inputs, setInput } = useAppState();
  const scope: CropScope = `${item}-farm`;
  const { view, months } = cropView(item, market, inputs[scope]);
  const edit = (key: string, text: string) => setInput(scope, (old) => editCrop(old, key, text));
  return (
    <Columns
      top={
        <>
          {ask}
          <PriceChart market={market} />
        </>
      }
      right={<Calculator item={item} role="farm" view={view} onChoose={(id) => edit("mode", id)} onEdit={edit} />}
    >
      <FieldOffer item={item} market={market} input={inputs[scope]} onEdit={edit} />
      {months && <Months {...months} onPick={(key) => edit("sel", String(key))} />}
      {market.scorecard && (
        <ScorecardCard
          name={item === "garlic" ? "통마늘" : INFO[item].name}
          scorecard={market.scorecard}
          errorPct={market.errorPct}
        />
      )}
      <ReasonsAndNews market={market} />
    </Columns>
  );
}

function LiveBody({ item, role, market, ask }: { item: LiveItem; role: Role; market: Market; ask: React.ReactNode }) {
  const { inputs, setInput } = useAppState();
  const scope: LiveScope = `${item}-${role}`;
  const { view, overview } = liveView(item, role, market, inputs[scope]);
  const pick = (id: string) => setInput(scope, (old) => ({ ...old, pick: id }));
  const edit = (key: string, text: string) => setInput(scope, (old) => editCurrent(item, role, market, old, key, text));
  // 계산에 필요한 칸이 비어 있으면 그 칸으로 바로 데려간다.
  const pickAndFill = (id: string) => {
    pick(id);
    requestAnimationFrame(() => document.querySelector<HTMLInputElement>("[data-missing] input")?.focus());
  };
  return (
    <Columns
      top={
        <>
          {ask}
          <PriceChart market={market} />
        </>
      }
      right={<Calculator item={item} role={role} view={view} onChoose={pick} onEdit={edit} />}
    >
      <OutlookCard market={market} />
      <OutbreakCard item={item} />
      {role === "shop" ? (
        <>
          <CutPrices item={item} />
          <FeastPrices item={item} market={market} />
        </>
      ) : (
        <FarmOverview choices={overview} onPick={pickAndFill} />
      )}
      <ReasonsAndNews market={market} />
    </Columns>
  );
}
