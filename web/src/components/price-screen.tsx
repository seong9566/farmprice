"use client";

import { useEffect, useMemo, useState } from "react";
import type { Markets } from "@/lib/ask/types";
import { cropView, editCrop, type MonthList } from "@/lib/calc/crop";
import { offerCalc } from "@/lib/calc/field-offer";
import { editCurrent, liveView, type CalcView, type Overview } from "@/lib/calc/view";
import { INFO, LIVE_TEXT, monthsSince, PRICE_NAME } from "@/lib/content";
import type { CropScope, LiveScope } from "@/lib/farm-inputs";
import { fmt, won } from "@/lib/format";
import { keepScreen } from "@/lib/keep";
import { activeOutbreak } from "@/lib/outbreaks";
import { countedSoFar, harvestPoint, nextAverage, type Summary } from "@/lib/summary";
import { useToday } from "@/lib/today";
import {
  futureIndex,
  isCrop,
  latestOf,
  monthOf,
  yearOf,
  type CropItem,
  type Item,
  type LiveItem,
  type Market,
  type Role,
} from "@/lib/types";
import { useAppState } from "./app-state";
import { AskPanel } from "./ask-panel";
import { Calculator } from "./calculator";
import { FeedbackCard } from "./feedback-card";
import { OutbreakCard } from "./outbreak-card";
import { OutlookCard } from "./outlook-card";
import { PriceChart } from "./price-chart";
import { ScorecardCard } from "./scorecard-card";
import { KpiCards, ScreenFrame, ScreenTitle, Tabs, type Kpi } from "./screen";
import { CutPrices, FarmOverview, FeastPrices, Months, ReasonsAndNews, Report } from "./sections";
import type { Notice } from "./site-header";

type ScreenProps = { item: Item; role: Role; markets: Markets; summaries: Summary[]; ai: boolean };

export function PriceScreen({ item, role, markets: files, summaries, ai }: ScreenProps) {
  const today = useToday();
  // 화면은 미리 만들어 두므로, 몇 달 뒤가 어느 달인지는 브라우저에서 오늘 날짜로 다시 센다.
  const markets = useMemo(
    () =>
      today ? (Object.fromEntries(Object.entries(files).map(([id, m]) => [id, { ...m, today }])) as Markets) : files,
    [files, today],
  );
  useEffect(() => keepScreen({ role, item }), [role, item]);
  const shared = { role, markets, summaries, ai, today };
  return isCrop(item) ? <CropScreen {...shared} item={item} /> : <LiveScreen {...shared} item={item} />;
}

type Shared = Omit<ScreenProps, "item"> & { today: string | null };

function CropScreen({ item, ...shared }: Shared & { item: CropItem }) {
  const { inputs, setInput } = useAppState();
  const market = shared.markets[item];
  const scope: CropScope = `${item}-farm`;
  const input = inputs[scope];
  const offer = input.mode === "offer" ? offerCalc(item, market, input) : null;
  const crop = cropView(item, market, input);
  const edit = (key: string, text: string) => setInput(scope, (old) => editCrop(old, key, text));
  return (
    <Body
      {...shared}
      item={item}
      view={offer ?? crop.view}
      months={offer ? null : crop.months}
      onChoose={(id) => edit("mode", id)}
      onEdit={edit}
      onMonth={(key) => edit("sel", key)}
    />
  );
}

function LiveScreen({ item, ...shared }: Shared & { item: LiveItem }) {
  const { inputs, setInput } = useAppState();
  const { role } = shared;
  const market = shared.markets[item];
  const scope: LiveScope = `${item}-${role}`;
  const { view, overview, months } = liveView(item, role, market, inputs[scope]);
  const pick = (id: string) => setInput(scope, (old) => ({ ...old, pick: id }));
  const edit = (key: string, text: string) => setInput(scope, (old) => editCurrent(item, role, market, old, key, text));
  // 계산에 필요한 칸이 비어 있으면 그 칸으로 바로 데려간다.
  const pickAndFill = (id: string) => {
    pick(id);
    requestAnimationFrame(() => document.querySelector<HTMLInputElement>("[data-missing] input")?.focus());
  };
  return (
    <Body
      {...shared}
      item={item}
      view={view}
      months={months}
      overview={overview}
      onChoose={pick}
      onEdit={edit}
      onMonth={(key) => edit("m", key)}
      onOverview={pickAndFill}
    />
  );
}

type BodyProps = Shared & {
  item: Item;
  view: CalcView;
  months: MonthList | null;
  overview?: Overview[];
  onChoose: (id: string) => void;
  onEdit: (key: string, text: string) => void;
  onMonth: (key: string) => void;
  onOverview?: (id: string) => void;
};

type Tab = "price" | "why" | "table";

function Body({ item, role, markets, summaries, ai, today, view, months, overview, ...on }: BodyProps) {
  const [tab, setTab] = useState<Tab>("price");
  const market = markets[item];
  const { hold } = market;
  const info = INFO[item];
  const crop = isCrop(item);
  const tabs = [
    ["price", "가격 흐름"],
    ["why", "변동 이유와 소식"],
    ["table", market.scorecard ? "표와 성적표" : "달별 예측표"],
  ] as const;
  return (
    <ScreenFrame
      item={item}
      role={role}
      summaries={summaries}
      notice={noticeFor(market, today)}
      side={<Calculator item={item} role={role} view={view} onChoose={on.onChoose} onEdit={on.onEdit} />}
      bottom={<FeedbackCard screen={`${role}/${item}`} />}
    >
      <ScreenTitle
        title={`${info.name} 시세 예측`}
        facts={[crop ? "농산물" : "축산물", info.unit, hold ? "예측 보류" : "시험 중인 예측"]}
      />
      <KpiCards items={kpisFor(market, role, today)} />
      <a
        href="#calc"
        className="flex h-12 items-center justify-center rounded-lg bg-action font-semibold hover:bg-action-hover lg:hidden"
      >
        {role === "shop" ? "내 가게 돈 계산하기" : "내 농장 돈 계산하기"}
      </a>
      <Tabs tabs={tabs} value={tab} onPick={setTab} />
      <div className="flex min-w-0 flex-col gap-6">
        {tab === "price" && (
          <>
            {months && <Months {...months} onPick={(key) => on.onMonth(String(key))} />}
            <PriceChart market={market} />
            {!isCrop(item) && role === "shop" && <CutPrices item={item} />}
            {role === "farm" && overview && on.onOverview && <FarmOverview choices={overview} onPick={on.onOverview} />}
          </>
        )}
        {tab === "why" && (
          <>
            <ReasonsAndNews market={market} />
            {!isCrop(item) && <OutbreakCard item={item} />}
          </>
        )}
        {tab === "table" && (
          <>
            <Report market={market} />
            {market.scorecard && (
              <ScorecardCard
                name={item === "garlic" ? "통마늘" : info.name}
                scorecard={market.scorecard}
                errorPct={market.errorPct}
              />
            )}
            <OutlookCard market={market} />
            {!isCrop(item) && role === "shop" && <FeastPrices item={item} market={market} />}
          </>
        )}
        <AskPanel item={item} role={role} markets={markets} ai={ai} />
      </div>
    </ScreenFrame>
  );
}

function noticeFor(market: Market, today: string | null): Notice | null {
  const { item, hold } = market;
  if (hold) return { tag: "예측 보류", text: "큰 가축 질병으로 예측을 잠시 멈췄어요" };
  const outbreak = !isCrop(item) && today && activeOutbreak(item, today);
  if (outbreak) {
    const [, m, d] = outbreak.date.split("-").map(Number);
    return { tag: "가축 질병", text: `${outbreak.title} (${m}월 ${d}일 확인)`, url: outbreak.url };
  }
  const info = INFO[item];
  return monthsSince(info.noticeMonth, today ?? latestOf(market).month) <= 1
    ? { tag: info.tag, text: info.notice }
    : null;
}

function kpisFor(market: Market, role: Role, today: string | null): Kpi[] {
  const { item, past, future, hold } = market;
  const now = latestOf(market);
  const month = monthOf(now.month);
  const before = past[past.length - 13];
  const name = PRICE_NAME[item];
  const stopped = (label: string): Kpi => ({
    label,
    value: "예측 보류",
    unit: "",
    note: "소식을 먼저 확인해 주세요",
    next: true,
  });
  const retail: Kpi = {
    label: `${month}월 ${name.retail}${isCrop(item) ? "" : ` (${LIVE_TEXT[item].cut})`}`,
    value: fmt(now.retail),
    unit: isCrop(item) ? "원/kg" : "원/100g",
    change: { from: `작년 ${month}월보다`, by: now.retail / before.retail - 1 },
  };

  if (isCrop(item)) {
    const [first] = future;
    const m = monthOf(first.month);
    const yearAgo = past[past.length - 12];
    // 통마늘의 이번 달 값은 조사된 날을 넣은 평균이 아니라 달마다의 예측이다.
    const soFar = item === "onion" && countedSoFar(first.month, today);
    const thisMonth: Kpi = {
      label: `${m}월 ${name.wholesale} ${soFar ? "(지금까지)" : "예측"}`,
      value: fmt(first.wholesale.mid),
      unit: "원/kg",
      change: { from: `작년 ${m}월보다`, by: first.wholesale.mid / yearAgo.wholesale - 1 },
      sub: `${month}월 평균은 ${won(now.wholesale)}`,
    };
    const harvest = harvestPoint(market);
    const points = harvest ?? future.reduce((a, b) => (b.wholesale.mid > a.wholesale.mid ? b : a));
    const next: Kpi = {
      label: `${yearOf(points.month)}년 ${monthOf(points.month)}월${harvest ? " 수확 때" : ""} ${item === "garlic" ? "통마늘 " : ""}예측`,
      value: fmt(points.wholesale.mid),
      unit: "원/kg",
      note: `${fmt(points.wholesale.lo)}~${won(points.wholesale.hi)} 사이`,
      sub: `과거 시험에서 평균 ${market.errorPct}% 빗나갔어요`,
      next: true,
    };
    return [thisMonth, next, retail];
  }

  const latest: Kpi = {
    label: `${month}월 평균 도매가(경매 낙찰가)`,
    value: fmt(now.wholesale),
    unit: "원/kg",
    change: { from: `작년 ${month}월보다`, by: now.wholesale / before.wholesale - 1 },
    sub: "이번 주 값이 아니라 한 달 평균이에요",
  };
  const point = future[futureIndex(market, { months: 1 })];
  const nextLabel = `${yearOf(point.month)}년 ${monthOf(point.month)}월 예측`;
  const next: Kpi = hold
    ? stopped(nextLabel)
    : {
        label: nextLabel,
        value: fmt(point.wholesale.mid),
        unit: "원/kg",
        note: `${fmt(point.wholesale.lo)}~${won(point.wholesale.hi)} 사이`,
        sub: `과거 시험에서 평균 ${market.errorPct}% 빗나갔어요`,
        next: true,
      };
  if (role === "shop") return [latest, retail, next];
  const average = nextAverage(market);
  const averageLabel = `앞으로 ${average.months}달 평균 예측`;
  return [
    latest,
    next,
    hold
      ? stopped(averageLabel)
      : {
          label: averageLabel,
          value: fmt(average.mid),
          unit: "원/kg",
          change: { from: "지난 12달보다", by: average.change },
          next: true,
        },
  ];
}
