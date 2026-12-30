"use client";

import { useMemo, useState } from "react";
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceArea,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { chartRows, monthLabels, niceTicks, type ChartRow } from "@/lib/chart";
import { INFO, LIVE_TEXT, PRICE_NAME } from "@/lib/content";
import { fmt, won } from "@/lib/format";
import { isCrop, latestOf, monthOf, yearOf, type Market } from "@/lib/types";
import { cn } from "@/lib/utils";
import { Button } from "./ui/button";
import { Card, CardDescription, CardTitle } from "./ui/card";

const WHOLESALE = "var(--primary)";
const RETAIL = "#8a9096";
const AXIS_WIDTH = 60;

type Series = "wholesale" | "retail";
type PanelProps = {
  rows: ChartRow[];
  split: number;
  series: Series[];
  height: number;
  title?: string;
  /** 앞날 칸이 비었을 때 보일 말 */
  emptyText?: string;
  labels?: ReturnType<typeof monthLabels>;
  dots: boolean;
  nextName: string;
  tooltip: (row: ChartRow) => React.ReactNode;
};

const COLOR: Record<Series, string> = { wholesale: WHOLESALE, retail: RETAIL };
const NEXT = { wholesale: "nextWholesale", retail: "nextRetail" } as const;
const BAND = { wholesale: "wholesaleBand", retail: "retailBand" } as const;

export function PriceChart({ market }: { market: Market }) {
  const [long, setLong] = useState(false);
  const { item, hold } = market;
  const crop = isCrop(item);
  const nextName = "예측";
  const { rows, split } = useMemo(() => chartRows(market, long ? market.past.length : 12), [market, long]);
  const labels = useMemo(() => monthLabels(rows, !long), [rows, long]);

  const wholesaleName = crop ? PRICE_NAME[item].wholesale : "경매 낙찰가";
  const retailName = PRICE_NAME[item].retail;
  const retailUnit = crop ? "원" : "원/100g";
  const tooltip = (row: ChartRow) => {
    const wholesale = row.isFuture ? row.nextWholesale : row.wholesale;
    const retail = row.isFuture ? row.nextRetail : row.retail;
    const lines: [string, string][] = [[wholesaleName, wholesale === undefined ? "예측 보류" : won(wholesale)]];
    if (row.wholesaleRange) lines.push(["범위", `${fmt(row.wholesaleRange.lo)}~${won(row.wholesaleRange.hi)}`]);
    if (retail !== undefined) lines.push([retailName, fmt(retail) + retailUnit]);
    if (row.retailRange) lines.push(["범위", `${fmt(row.retailRange.lo)}~${won(row.retailRange.hi)}`]);
    return <TooltipBox row={row} nextName={nextName} lines={lines} />;
  };

  const shared = { rows, split, nextName, tooltip };
  return (
    <Card>
      <div className="mb-2 flex flex-wrap items-center justify-between gap-x-4 gap-y-2">
        <CardTitle>
          {crop ? wholesaleName : "도매가"} · {retailName} 추이와 앞으로의 {nextName}
        </CardTitle>
        <PeriodButtons long={long} from={yearOf(market.past[0].month)} onChange={setLong} />
      </div>
      <div className="mb-4 flex flex-wrap gap-x-4 gap-y-1.5 text-[15px] text-muted-foreground">
        <Legend mark="h-[3px] w-[18px] bg-primary">{crop ? wholesaleName : "도매가"}</Legend>
        <Legend mark="h-[3px] w-[18px] bg-[#8a9096]">{retailName}</Legend>
        <Legend mark="w-[18px] border-t-[3px] border-dashed border-primary">{nextName}</Legend>
        <Legend mark="h-3 w-[18px] bg-[#dbe6df]">도매가가 오르내릴 수 있는 범위</Legend>
      </div>
      <div role="img" aria-label={`${INFO[item].name} 월별 도매가와 소매가 그래프. 같은 숫자가 달별 예측표에 있어요.`}>
        {crop ? (
          <Panel {...shared} series={["retail", "wholesale"]} height={280} dots={!long} labels={labels} />
        ) : (
          <>
            <Panel
              {...shared}
              title="도매가: 경매 낙찰가(경락가) · 원/kg"
              series={["wholesale"]}
              height={190}
              dots={!long}
              emptyText={hold ? "큰 질병 발생으로 예측을 멈췄어요" : undefined}
            />
            <Panel
              {...shared}
              title={`소매가(${LIVE_TEXT[item].cut}) · 원/100g`}
              series={["retail"]}
              height={130}
              dots={false}
              labels={labels}
              emptyText={hold ? "큰 질병 발생으로 예측을 멈췄어요" : undefined}
            />
          </>
        )}
      </div>
      <CardDescription className="mt-3">{chartNote(market)}</CardDescription>
    </Card>
  );
}

function chartNote(market: Market) {
  const { item, hold } = market;
  const latest = latestOf(market).month;
  if (hold) return "예측을 멈춘 동안에는 지난 가격만 보여 드려요. 도매가는 경매에서 낙찰된 값의 평균이에요.";
  if (!isCrop(item)) {
    const { basis, outlook } = LIVE_TEXT[item];
    const compare = market.future.some((p) => yearOf(p.month) === outlook.year) ? ` ${outlook.text}` : "";
    return `${yearOf(latest)}년 ${monthOf(latest)}월 가격까지 넣은 예측이에요. 도매가는 ${basis}. 색칠한 폭은 도매가가 열 번 중 여덟 번 들어가는 범위예요.${compare}`;
  }
  const carried = market.past.filter((p) => p.carried).map((p) => p.month.slice(2).replace("-", "."));
  const gap = carried.length ? `조사가 없던 달(${carried.join(", ")})의 통마늘 값은 앞달 값을 이었어요. ` : "";
  return `${item === "garlic" ? `도매가는 ${yearOf(latest)}년 ${monthOf(latest)}월 가격까지, 소매가는 최근 가격까지 넣은 예측이에요.` : "매주 최근 가격을 넣어 다시 계산하는 예측이에요."} ${item === "garlic" ? "도매가는 껍질을 까지 않은 통마늘(난지형) 값이고, 소매가는 깐마늘 값이에요. 한지형 마늘은 아직 넣지 않았어요. " + gap : ""}도매가는 5대 도시 중도매인이 파는 값이라 농가가 받는 경매 낙찰가보다 높을 수 있어요. 색칠한 폭은 도매가가 열 번 중 여덟 번 들어가는 범위예요. 소매가의 범위는 그래프에 마우스를 올리거나 손으로 누르거나 달별 예측표에서 볼 수 있어요.`;
}

export function PeriodButtons({
  long,
  from,
  onChange,
}: {
  long: boolean;
  from: number;
  onChange: (long: boolean) => void;
}) {
  return (
    <div role="group" aria-label="지난 기간" className="flex gap-1.5">
      <Button variant="choice" size="sm" aria-pressed={!long} onClick={() => onChange(false)}>
        최근 1년
      </Button>
      <Button variant="choice" size="sm" aria-pressed={long} onClick={() => onChange(true)}>
        {from}년부터
      </Button>
    </div>
  );
}

type TooltipBoxProps = { row: ChartRow; nextName: string; lines: [name: string, value: string][] };

export function TooltipBox({ row, nextName, lines }: TooltipBoxProps) {
  return (
    <div className="min-w-[170px] rounded-md bg-foreground/95 px-3 py-2.5 text-[15px] leading-[1.6] whitespace-nowrap text-white">
      <div className="font-bold">
        {yearOf(row.month)}년 {monthOf(row.month)}월{row.isFuture ? ` ${nextName}` : ""}
      </div>
      {lines.map(([name, value]) => (
        <div key={name + value} className="flex justify-between gap-4">
          <span className="text-border">{name}</span>
          <strong>{value}</strong>
        </div>
      ))}
    </div>
  );
}

export function Legend({ mark, children }: { mark: string; children: React.ReactNode }) {
  return (
    <span className="inline-flex items-center gap-1.5">
      <span aria-hidden className={mark} />
      {children}
    </span>
  );
}

export function Panel({ rows, split, series, height, title, emptyText, labels, dots, nextName, tooltip }: PanelProps) {
  const values = rows.flatMap((row) =>
    series.flatMap((s) => [
      ...[row[s], row[NEXT[s]]].filter((v) => v !== undefined),
      ...(s === "wholesale" ? (row[BAND[s]] ?? []) : []),
    ]),
  );
  const ticks = niceTicks(values);
  const end = rows.length - 0.5;
  return (
    // 위아래 그래프가 함께 움직일 때 풍선말은 마우스가 있는 쪽에만, 손으로 누르는 기기에서는 위쪽에만 보인다.
    <div
      className={cn(
        "[@media(hover:hover)]:[&:not(:hover)_.recharts-tooltip-wrapper]:hidden",
        title && labels && "[@media(hover:none)]:[&_.recharts-tooltip-wrapper]:hidden",
      )}
    >
      {title && <div className="mt-1 mb-2.5 ml-[60px] text-[15px] font-semibold text-mid">{title}</div>}
      <ResponsiveContainer width="100%" height={height + (labels ? 60 : 20)}>
        <ComposedChart
          data={rows}
          syncId="price"
          accessibilityLayer={false}
          margin={{ top: 8, right: 0, bottom: labels ? 0 : 12, left: 0 }}
        >
          <CartesianGrid vertical={false} stroke="var(--border)" />
          <ReferenceArea
            x1={split}
            x2={end}
            fill="var(--foreground)"
            fillOpacity={0.04}
            label={{
              value: `${nextName} 구간`,
              position: "insideTopLeft",
              fill: "var(--foreground)",
              fontSize: 14,
              fontWeight: 700,
            }}
          />
          {emptyText && (
            <ReferenceArea
              x1={split}
              x2={end}
              fill="none"
              label={{ value: emptyText, position: "center", fill: "var(--muted-foreground)", fontSize: 15 }}
            />
          )}
          <ReferenceLine x={split} stroke="var(--foreground)" strokeOpacity={0.45} strokeDasharray="3 3" />
          <XAxis
            dataKey="x"
            type="number"
            domain={[-0.5, end]}
            ticks={rows.map((r) => r.x)}
            interval={0}
            axisLine={false}
            tickLine={false}
            hide={!labels}
            height={56}
            tick={<MonthTick labels={labels ?? []} />}
          />
          <YAxis
            width={AXIS_WIDTH}
            domain={[ticks[0], ticks[ticks.length - 1]]}
            ticks={ticks}
            interval={0}
            axisLine={false}
            tickLine={false}
            tickMargin={8}
            tickFormatter={fmt}
            tick={{ fontSize: 14, fill: "var(--muted-foreground)" }}
          />
          <Tooltip
            isAnimationActive={false}
            cursor={{ stroke: "var(--foreground)", strokeOpacity: 0.5 }}
            wrapperStyle={{ zIndex: 10 }}
            content={({ active, payload }) =>
              active && payload?.length ? tooltip(payload[0].payload as ChartRow) : null
            }
          />
          {/* 두 범위가 겹치면 읽기 어려워 도매가의 범위만 칠한다. */}
          {series
            .filter((s) => s === "wholesale")
            .map((s) => (
              <Area
                key={`${s}-band`}
                dataKey={BAND[s]}
                type="linear"
                stroke="none"
                fill={COLOR[s]}
                fillOpacity={0.13}
                activeDot={false}
                isAnimationActive={false}
              />
            ))}
          {series.flatMap((s) => {
            const line = {
              type: "linear" as const,
              stroke: COLOR[s],
              strokeWidth: 2.5,
              activeDot: false,
              isAnimationActive: false,
            };
            const dot = dots && s === "wholesale" && { r: 3, strokeWidth: 2, strokeDasharray: "none", fill: "#ffffff" };
            return [
              <Line key={`${s}-next`} {...line} dataKey={NEXT[s]} strokeDasharray="5 4" dot={dot} />,
              <Line key={s} {...line} dataKey={s} dot={dot} />,
            ];
          })}
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  );
}

function MonthTick({
  x = 0,
  y = 0,
  payload,
  labels,
}: {
  x?: number;
  y?: number;
  payload?: { value: number };
  labels: ReturnType<typeof monthLabels>;
}) {
  const label = labels.find((l) => l.x === payload?.value);
  if (!label) return null;
  const pill = (label.feast?.length ?? 0) * 13 + 12;
  return (
    <g transform={`translate(${x},${y})`} textAnchor="middle" fontSize={14}>
      {label.feast && (
        <>
          <rect
            x={-pill / 2}
            y={0}
            width={pill}
            height={20}
            rx={3}
            fill="var(--background)"
            stroke="var(--foreground)"
          />
          <text y={15} fontWeight={700} fill="var(--foreground)">
            {label.feast}
          </text>
        </>
      )}
      <text
        y={38}
        className={cn(label.minor && "max-sm:hidden")}
        fontWeight={label.now ? 700 : 400}
        fill={label.now ? "var(--foreground)" : "var(--muted-foreground)"}
      >
        {label.text}
      </text>
    </g>
  );
}
