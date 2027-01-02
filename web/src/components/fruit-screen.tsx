"use client";

import { useMemo, useState } from "react";
import { chartRows, monthLabels, type ChartRow } from "@/lib/chart";
import { fmt, pct, won } from "@/lib/format";
import { FRUIT_NAME, type FruitMarket } from "@/lib/fruit";
import { monthOf, yearOf } from "@/lib/types";
import { FeedbackCard } from "./feedback-card";
import { Legend, Panel, PeriodButtons, TooltipBox } from "./price-chart";
import { Columns } from "./price-screen";
import { ScorecardCard } from "./scorecard-card";
import { KpiList, ReasonList } from "./sections";
import { SiteHeader } from "./site-header";
import { Card, CardDescription, CardTitle } from "./ui/card";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow, TableRowName } from "./ui/table";

const monthName = (month: string) => `${yearOf(month)}년 ${monthOf(month)}월`;

export function FruitScreen({ market }: { market: FruitMarket }) {
  const name = FRUIT_NAME[market.item];
  const now = market.past[market.past.length - 1];
  const before = market.past[market.past.length - 13];
  // 저장 과일이 끝나는 달. 이미 다 팔렸으면 마지막 예측 달을 보인다.
  const target = market.future.findLast((p) => p.stored) ?? market.future[market.future.length - 1];
  return (
    <div className="min-h-screen">
      <SiteHeader item={market.item} role="farm" hold={false} latest={now.month} />
      <main className="mx-auto max-w-[1280px] px-4 pt-6 pb-14 sm:px-8 sm:pt-8">
        <div className="mb-6 flex flex-wrap items-end justify-between gap-x-6 gap-y-5 border-b pb-5">
          <div className="flex flex-col gap-2">
            <div className="flex flex-wrap gap-2 text-[15px] leading-[22px]">
              <span className="rounded bg-[#f4f4f4] px-2 py-[3px] font-medium text-[#555555]">
                농산물 · 좋은 등급(상품) 1kg
              </span>
              <span className="rounded bg-accent px-2 py-[3px] font-semibold text-accent-foreground">
                시험 중인 예측
              </span>
            </div>
            <h1 className="text-[26px] leading-9 sm:text-[32px] sm:leading-10 font-bold tracking-[-0.7px] text-[#111111]">
              {name} 도매가 예측
            </h1>
            <p className="text-base text-[#555555]">
              지난 도매가와 앞으로의 도매가를 봐요. {name} 소매가 예측과 계산기는 아직 없어요.
            </p>
          </div>
          <KpiList
            items={[
              {
                label: `${monthOf(now.month)}월 ${now.variety} 도매가`,
                value: fmt(now.wholesale),
                unit: "원/kg",
                note: `작년보다 ${pct(now.wholesale / before.wholesale - 1)}`,
                change: now.wholesale - before.wholesale,
              },
              {
                label: `${monthName(target.month)} ${target.variety} 예측 도매가`,
                value: `${fmt(target.wholesale.lo)}~${fmt(target.wholesale.hi)}`,
                unit: "원/kg",
                note: `가운데 값 ${won(target.wholesale.mid)} · 과거 평균 오차 ${market.errorPct}%`,
                change: 0,
                next: true,
              },
            ]}
          />
        </div>
        <Columns top={<FruitChart market={market} />} right={<FruitMonths market={market} />}>
          <ScorecardCard name={name} scorecard={market.scorecard} errorPct={market.errorPct} />
          <Card>
            <CardTitle className="mb-3">가격 변동 이유</CardTitle>
            <ReasonList reasons={market.reasons} />
            <CardDescription className="pt-1">
              자료: 농업관측센터 과일 관측월보, 국가데이터처 과실생산량
            </CardDescription>
          </Card>
        </Columns>
        <FeedbackCard screen={`farm/${market.item}`} />
      </main>
    </div>
  );
}

function FruitChart({ market }: { market: FruitMarket }) {
  const [long, setLong] = useState(false);
  const { rows, split } = useMemo(
    () => chartRows({ ...market, hold: false }, long ? market.past.length : 12),
    [market, long],
  );
  const labels = useMemo(() => monthLabels(rows, !long), [rows, long]);
  const varieties = useMemo(
    () => new Map([...market.past, ...market.future].map((p) => [p.month, p.variety])),
    [market],
  );
  const name = FRUIT_NAME[market.item];
  const latest = market.past[market.past.length - 1].month;
  const tooltip = (row: ChartRow) => (
    <TooltipBox
      row={row}
      nextName="예측"
      lines={[
        ["품종", varieties.get(row.month)!],
        ["도매가", won((row.isFuture ? row.nextWholesale : row.wholesale)!)],
        ...(row.wholesaleRange
          ? [["범위", `${fmt(row.wholesaleRange.lo)}~${won(row.wholesaleRange.hi)}`] as [string, string]]
          : []),
      ]}
    />
  );
  return (
    <Card>
      <div className="mb-2 flex flex-wrap items-center justify-between gap-x-4 gap-y-2">
        <CardTitle>도매가 추이와 앞으로의 예측</CardTitle>
        <PeriodButtons long={long} from={yearOf(market.past[0].month)} onChange={setLong} />
      </div>
      <div className="mb-4 flex flex-wrap gap-x-4 gap-y-1.5 text-[15px] text-[#666666]">
        <Legend mark="h-[3px] w-[18px] bg-primary">도매가</Legend>
        <Legend mark="w-[18px] border-t-[3px] border-dashed border-primary">예측</Legend>
        <Legend mark="h-3 w-[18px] bg-[#d5e7cd]">도매가가 오르내릴 수 있는 범위</Legend>
      </div>
      <div role="img" aria-label={`${name} 월별 도매가 그래프. 같은 숫자가 달별 예측표에 있어요.`}>
        <Panel
          rows={rows}
          split={split}
          series={["wholesale"]}
          height={280}
          dots={!long}
          labels={labels}
          nextName="예측"
          tooltip={tooltip}
        />
      </div>
      <CardDescription className="mt-3">
        {monthName(latest)} 가격까지 넣은 예측이에요. 달마다 그때 주로 팔리는 품종의 값이라, 품종이 바뀌는 8월 무렵에는
        값이 크게 달라져요. 도매가는 5대 도시 중도매인이 파는 값이라 농가가 받는 경매 낙찰가보다 높을 수 있어요. 색칠한
        폭은 지난 10년으로 시험했을 때 실제 값이 열 번 중 여덟 번 이상 들어간 범위예요. 냉해 같은 큰 피해가 나면 이
        범위도 벗어날 수 있어요.
      </CardDescription>
    </Card>
  );
}

function FruitMonths({ market }: { market: FruitMarket }) {
  const flat = new Set(market.future.filter((p) => p.stored).map((p) => p.wholesale.mid)).size === 1;
  return (
    <Card>
      <CardTitle>달별 예측표</CardTitle>
      <CardDescription className="mt-1 mb-2">
        단위는 원/kg이에요.{flat && " 7월까지는 달마다의 차이를 알기 어려워 가운데 값을 같게 뒀어요."}
      </CardDescription>
      <Table>
        <TableHeader>
          <TableRow>
            {["달", "품종", "도매가", "범위"].map((head) => (
              <TableHead key={head}>{head}</TableHead>
            ))}
          </TableRow>
        </TableHeader>
        <TableBody>
          {market.future.map((p) => (
            <TableRow key={p.month}>
              <TableRowName>{p.month.slice(2).replace("-", ".")}</TableRowName>
              <TableCell className="text-[#555555]">{p.variety.replace(/\(.*\)/, "")}</TableCell>
              <TableCell className="font-bold">{fmt(p.wholesale.mid)}</TableCell>
              <TableCell className="text-muted-foreground">
                {fmt(p.wholesale.lo)}~{fmt(p.wholesale.hi)}
              </TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
    </Card>
  );
}
