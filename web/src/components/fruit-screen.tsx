"use client";

import { useMemo, useState } from "react";
import { chartRows, monthLabels, type ChartRow } from "@/lib/chart";
import { fmt, won } from "@/lib/format";
import { FRUIT_NAME, type FruitMarket } from "@/lib/fruit";
import { countedSoFar, fruitTarget, type Summary } from "@/lib/summary";
import { useToday } from "@/lib/today";
import { monthOf, yearOf } from "@/lib/types";
import { FeedbackCard } from "./feedback-card";
import { Legend, Panel, PeriodButtons, TooltipBox } from "./price-chart";
import { ScorecardCard } from "./scorecard-card";
import { KpiCards, ScreenFrame, ScreenTitle, Tabs } from "./screen";
import { ReasonList } from "./sections";
import { Card, CardDescription, CardTitle } from "./ui/card";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow, TableRowName } from "./ui/table";

const monthName = (month: string) => `${yearOf(month)}년 ${monthOf(month)}월`;

const TABS = [
  ["price", "가격 흐름"],
  ["why", "변동 이유"],
  ["table", "예측 성적표"],
] as const;

export function FruitScreen({ market, summaries }: { market: FruitMarket; summaries: Summary[] }) {
  const today = useToday();
  const [tab, setTab] = useState<(typeof TABS)[number][0]>("price");
  const name = FRUIT_NAME[market.item];
  const now = market.past[market.past.length - 1];
  const yearAgo = market.past[market.past.length - 12];
  const [first] = market.future;
  const target = fruitTarget(market);
  const m = monthOf(first.month);
  const soFar = countedSoFar(first.month, today);
  const supply = market.reasons[0];
  return (
    <ScreenFrame
      item={market.item}
      role="farm"
      summaries={summaries}
      notice={supply && { tag: "수급", text: supply.text.replace(/양은/, `${name}는`) }}
      side={<FruitMonths market={market} />}
      bottom={<FeedbackCard screen={`farm/${market.item}`} />}
    >
      <ScreenTitle title={`${name} 도매가 예측`} facts={["농산물", "좋은 등급(상품) 1kg", "시험 중인 예측"]} />
      <KpiCards
        items={[
          {
            label: `${m}월 ${first.variety} 도매가 ${soFar ? "(지금까지)" : "예측"}`,
            value: fmt(first.wholesale.mid),
            unit: "원/kg",
            change: { from: `작년 ${m}월보다`, by: first.wholesale.mid / yearAgo.wholesale - 1 },
            sub: `${monthOf(now.month)}월 평균은 ${won(now.wholesale)}`,
          },
          {
            label: `${monthName(target.month)} ${target.variety} 예측`,
            value: fmt(target.wholesale.mid),
            unit: "원/kg",
            note: `${fmt(target.wholesale.lo)}~${won(target.wholesale.hi)} 사이`,
            sub: `과거 시험에서 평균 ${market.errorPct}% 빗나갔어요`,
            next: true,
          },
        ]}
      />
      <Tabs tabs={TABS} value={tab} onPick={setTab} />
      {tab === "price" && <FruitChart market={market} />}
      {tab === "why" && (
        <Card>
          <CardTitle className="mb-3">가격 변동 이유</CardTitle>
          <ReasonList reasons={market.reasons} />
          <CardDescription className="pt-1">자료: 농업관측센터 과일 관측월보, 국가데이터처 과실생산량</CardDescription>
        </Card>
      )}
      {tab === "table" && <ScorecardCard name={name} scorecard={market.scorecard} errorPct={market.errorPct} />}
    </ScreenFrame>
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
      <div className="mb-4 flex flex-wrap gap-x-4 gap-y-1.5 text-[15px] text-muted-foreground">
        <Legend mark="h-[3px] w-[18px] bg-primary">도매가</Legend>
        <Legend mark="w-[18px] border-t-[3px] border-dashed border-primary">예측</Legend>
        <Legend mark="h-3 w-[18px] bg-[#dbe6df]">도매가가 오르내릴 수 있는 범위</Legend>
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
        단위는 원/kg이에요. {FRUIT_NAME[market.item]} 소매가 예측과 계산기는 아직 없어요.
        {flat && " 7월까지는 달마다의 차이를 알기 어려워 가운데 값을 같게 뒀어요."}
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
              <TableCell className="text-muted-foreground">{p.variety.replace(/\(.*\)/, "")}</TableCell>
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
