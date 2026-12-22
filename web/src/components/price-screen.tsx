"use client";

import { useState } from "react";
import { cropView, editCrop } from "@/lib/calc/crop";
import { editLive, liveChoices, liveView } from "@/lib/calc/view";
import { INFO } from "@/lib/content";
import type { CropScope, LiveScope } from "@/lib/farm-inputs";
import { isCrop, type CropItem, type LiveItem, type Market, type Role } from "@/lib/types";
import { useAppState } from "./app-state";
import { Calculator } from "./calculator";
import { PriceChart } from "./price-chart";
import { CutPrices, FarmOverview, FeastPrices, Kpis, Months, ReasonsAndNews, Report } from "./sections";
import { SiteHeader } from "./site-header";

export function PriceScreen({ market, role }: { market: Market; role: Role }) {
  const { item, hold } = market;
  const info = INFO[item];
  const crop = isCrop(item);
  const [report, setReport] = useState(false);
  return (
    <div className="min-h-screen min-w-[1200px]">
      <SiteHeader item={item} role={role} hold={hold} reportOpen={report} onToggleReport={() => setReport(!report)} />
      <main className="mx-auto max-w-[1280px] px-8 pt-8 pb-14">
        <div className="mb-6 flex items-end justify-between gap-6 border-b pb-5">
          <div className="flex flex-col gap-2">
            <div className="flex gap-2 text-[13px] leading-[18px]">
              <span className="rounded bg-[#f4f4f4] px-2 py-[3px] font-medium text-[#555555]">
                {crop ? "농산물" : "축산물"} · {info.unit}
              </span>
              <span className="rounded bg-accent px-2 py-[3px] font-semibold text-accent-foreground">
                {crop ? "시험 중인 예측" : hold ? "예측 보류" : "KREI 전망"}
              </span>
            </div>
            <h1 className="text-[32px] leading-10 font-bold tracking-[-0.7px] text-[#111111]">{info.name} 시세 예측</h1>
          </div>
          <Kpis market={market} />
        </div>
        {report && <Report market={market} />}
        {crop ? <CropBody item={item} market={market} /> : <LiveBody item={item} role={role} market={market} />}
      </main>
    </div>
  );
}

function Columns({ left, right }: { left: React.ReactNode; right: React.ReactNode }) {
  return (
    <div className="grid grid-cols-[minmax(0,1.68fr)_minmax(360px,1fr)] items-start gap-7">
      <div className="flex min-w-0 flex-col gap-6">{left}</div>
      {right}
    </div>
  );
}

function CropBody({ item, market }: { item: CropItem; market: Market }) {
  const { inputs, setInput } = useAppState();
  const scope: CropScope = `${item}-farm`;
  const { view, months } = cropView(item, market, inputs[scope]);
  const edit = (key: string, text: string) => setInput(scope, (old) => editCrop(old, key, text));
  return (
    <Columns
      left={
        <>
          <PriceChart market={market} />
          {months && <Months {...months} onPick={(key) => edit("sel", String(key))} />}
          <ReasonsAndNews market={market} />
        </>
      }
      right={<Calculator item={item} role="farm" view={view} onChoose={(id) => edit("mode", id)} onEdit={edit} />}
    />
  );
}

function LiveBody({ item, role, market }: { item: LiveItem; role: Role; market: Market }) {
  const { inputs, setInput } = useAppState();
  const scope: LiveScope = `${item}-${role}`;
  const { view, overview } = liveView(item, role, market, inputs[scope]);
  const pick = (id: string) => setInput(scope, (old) => ({ ...old, pick: id }));
  const edit = (key: string, text: string) =>
    setInput(scope, (old) => {
      const choices = liveChoices(item, role, market);
      return editLive(old, choices.find((c) => c.id === old.pick) ?? choices[0], key, text);
    });
  return (
    <Columns
      left={
        <>
          <PriceChart market={market} />
          {role === "shop" ? (
            <>
              <CutPrices item={item} />
              <FeastPrices item={item} market={market} />
            </>
          ) : (
            <FarmOverview choices={overview} onPick={pick} />
          )}
          <ReasonsAndNews market={market} />
        </>
      }
      right={<Calculator item={item} role={role} view={view} onChoose={pick} onEdit={edit} />}
    />
  );
}
