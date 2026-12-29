import type { MonthRow } from "@/lib/calc/crop";
import type { Overview } from "@/lib/calc/view";
import { CUTS, CUTS_AS_OF, FEASTS, INFO, isOldNews, LIVE_TEXT, PRICE_NAME, type News } from "@/lib/content";
import { fmt, pct, won } from "@/lib/format";
import { isCrop, latestOf, monthOf, yearOf, type LiveItem, type Market, type Reason } from "@/lib/types";
import { useToday } from "@/lib/today";
import { cn } from "@/lib/utils";
import { Card, CardDescription, CardTitle } from "./ui/card";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow, TableRowName } from "./ui/table";

const changeColor = (change: number) => (change > 0 ? "text-up" : change < 0 ? "text-down" : "text-[#555555]");

type Kpi = { label: string; value: string; unit: string; note: string; change: number; next?: boolean };

/** 제목 옆 큰 숫자 세 개 */
export function Kpis({ market }: { market: Market }) {
  const { item, past, hold } = market;
  const crop = isCrop(item);
  const now = latestOf(market);
  const before = past[past.length - 13];
  const month = `${monthOf(now.month)}월`;
  const yearAgo = (a: number, b: number) => ({ note: `작년보다 ${pct(a / b - 1)}`, change: a - b });

  const name = PRICE_NAME[item];
  const items: Kpi[] = [
    {
      label: `${month} ${name.wholesale}`,
      value: fmt(now.wholesale),
      unit: "원/kg",
      ...yearAgo(now.wholesale, before.wholesale),
    },
    ...(now.peeled && before.peeled
      ? [
          {
            label: `${month} 깐마늘 도매가`,
            value: fmt(now.peeled),
            unit: "원/kg",
            ...yearAgo(now.peeled, before.peeled),
          },
        ]
      : []),
    {
      label: `${month} ${name.retail}${crop ? "" : ` (${LIVE_TEXT[item].cut})`}`,
      value: fmt(now.retail),
      unit: crop ? "원/kg" : "원/100g",
      ...yearAgo(now.retail, before.retail),
    },
  ];
  if (hold) {
    items.push({
      label: "앞으로 12달 평균 예측",
      value: "예측 보류",
      unit: "",
      note: "소식을 먼저 확인해 주세요",
      change: 0,
      next: true,
    });
  } else if (crop) {
    items.push(highestMonth(market));
  } else {
    items.push(nextAverage(market));
  }
  return <KpiList items={items} />;
}

export function KpiList({ items }: { items: Kpi[] }) {
  return (
    <dl className="flex flex-wrap gap-x-7 gap-y-4 sm:gap-x-9">
      {items.map((k) => (
        <div key={k.label} className="flex flex-col gap-[3px] sm:items-end">
          <dt className="text-[15px] font-medium text-muted-foreground">{k.label}</dt>
          <dd className="flex flex-col gap-[3px] sm:items-end">
            <span className="flex items-baseline gap-1.5">
              <strong className={cn("text-[26px] leading-8 tracking-[-0.6px]", k.next && "text-primary")}>
                {k.value}
              </strong>
              <span className="text-[15px] text-muted-foreground">{k.unit}</span>
            </span>
            <span className={cn("text-[15px] leading-[22px] font-semibold", changeColor(k.change))}>{k.note}</span>
          </dd>
        </div>
      ))}
    </dl>
  );
}

/** 앞으로 열두 달의 평균 도매가. 지난 열두 달 평균과 견준다. */
function nextAverage(market: Market) {
  const mean = (values: number[]) => values.reduce((sum, v) => sum + v, 0) / values.length;
  const next = market.future.slice(0, 12).map((p) => p.wholesale.mid);
  const change = mean(next) / mean(market.past.slice(-12).map((p) => p.wholesale)) - 1;
  return {
    label: `앞으로 ${next.length}달 평균 예측`,
    value: fmt(mean(next)),
    unit: "원/kg",
    note: `지난 12달보다 ${pct(change)}`,
    change: Math.abs(change) < 0.0005 ? 0 : change,
    next: true,
  };
}

/** 도매가가 가장 높은 달. 같은 값이 이어지면 "1~5월"로 묶고, 해를 넘기면 나중 해만 적는다. */
function highestMonth(market: Market) {
  const top = Math.max(...market.future.map((p) => p.wholesale.mid));
  const year = yearOf(market.future.findLast((p) => p.wholesale.mid === top)!.month);
  const months = market.future.filter((p) => yearOf(p.month) === year);
  const same = months.filter((p) => p.wholesale.mid === top).map((p) => monthOf(p.month));
  const name = same.length > 1 ? `${same[0]}~${same[same.length - 1]}월` : `${same[0]}월`;
  const { lo, hi } = market.future.find((p) => p.wholesale.mid === top && yearOf(p.month) === year)!.wholesale;
  return {
    label: `가장 비쌀 때 예측 ${PRICE_NAME[market.item].wholesale} (${year}년 ${name})`,
    value: `${fmt(lo)}~${fmt(hi)}`,
    unit: "원/kg",
    note: `가운데 값 ${won(top)} · 과거 평균 오차 ${market.errorPct}%`,
    change: 0,
    next: true,
  };
}

export function Report({ market }: { market: Market }) {
  const { item, hold, future } = market;
  const range = (r: { lo: number; hi: number }) => `${fmt(r.lo)}~${fmt(r.hi)}`;
  const peeled = future.some((p) => p.peeled);
  const lastOld = future.filter((p) => p.season === "old").at(-1);
  const note = isCrop(item)
    ? [
        `${item === "garlic" ? `도매가는 ${yearOf(latestOf(market).month)}년 ${monthOf(latestOf(market).month)}월 가격까지, 소매가는 최근 가격까지 넣어 직접 만든 예측이에요.` : "매주 최근 가격을 넣어 다시 계산하는 예측이에요."} 과거에 같은 방법으로 예측해 보니 ${item === "garlic" ? "통마늘" : INFO[item].name} 도매가는 평균 ${market.errorPct}% 빗나갔어요.`,
        lastOld && `${monthOf(lastOld.month)}월까지는 달마다의 차이를 알기 어려워 같은 값으로 뒀어요.`,
        "단위는 원/kg이에요.",
      ]
        .filter(Boolean)
        .join(" ")
    : `${yearOf(latestOf(market).month)}년 ${monthOf(latestOf(market).month)}월 ${LIVE_TEXT[item].method} 과거에 같은 방법으로 예측해 보니 ${INFO[item].name} 도매가는 평균 ${market.errorPct}% 빗나갔어요. 도매가는 원/kg, 소매가(${LIVE_TEXT[item].cut})는 원/100g이에요.`;
  return (
    <Card className="mb-6">
      <CardTitle>{INFO[item].name} 달별 예측표</CardTitle>
      <CardDescription className="mt-1 mb-2">{note}</CardDescription>
      <Table>
        <TableHeader>
          <TableRow>
            {[
              "달",
              ...(isCrop(item) ? [PRICE_NAME[item].wholesale] : ["도매가"]),
              "범위",
              ...(peeled ? ["깐마늘 도매가", "범위"] : []),
              PRICE_NAME[item].retail,
              "범위",
            ].map((name, i) => (
              <TableHead key={i}>{name}</TableHead>
            ))}
          </TableRow>
        </TableHeader>
        <TableBody>
          {future.map((p) => (
            <TableRow key={p.month}>
              <TableRowName>
                {yearOf(p.month)}년 {monthOf(p.month)}월
              </TableRowName>
              <TableCell className="font-bold">{hold ? "보류" : fmt(p.wholesale.mid)}</TableCell>
              <TableCell className="text-muted-foreground">{hold ? "보류" : range(p.wholesale)}</TableCell>
              {p.peeled && (
                <>
                  <TableCell className="font-bold">{fmt(p.peeled.mid)}</TableCell>
                  <TableCell className="text-muted-foreground">{range(p.peeled)}</TableCell>
                </>
              )}
              <TableCell className="font-bold">{p.retail ? fmt(p.retail.mid) : "준비 중"}</TableCell>
              <TableCell className="text-muted-foreground">{p.retail ? range(p.retail) : "준비 중"}</TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
    </Card>
  );
}

type MonthsProps = { title: string; note: string; rows: MonthRow[]; onPick: (key: number) => void };
const TONE = { base: "text-[#555555]", plain: "text-[#555555]", up: "text-primary", down: "text-[#555555]" };

export function Months({ title, note, rows, onPick }: MonthsProps) {
  return (
    <Card>
      <CardTitle>{title}</CardTitle>
      <CardDescription className="mt-1 mb-3">{note}</CardDescription>
      <div className="flex flex-col gap-0.5">
        {rows.map((m) => (
          <button
            key={m.key}
            type="button"
            aria-pressed={m.on}
            onClick={() => onPick(m.key)}
            className="group flex min-h-12 w-full flex-wrap items-center gap-x-3.5 rounded border border-transparent px-2 py-1.5 text-left sm:h-12 sm:flex-nowrap sm:px-3 sm:py-0 text-base tabular-nums hover:bg-muted aria-pressed:border-primary aria-pressed:bg-muted"
          >
            <span className="w-12 flex-none font-bold">{m.name}</span>
            <span aria-hidden className="hidden h-4 min-w-0 flex-1 sm:block">
              <span
                className="block h-4 rounded-r bg-[#c9dfc0] group-aria-pressed:bg-brand"
                style={{ width: `${m.width.toFixed(2)}%` }}
              />
            </span>
            <span className="flex-1 text-right font-bold sm:w-[104px] sm:flex-none">{m.value}</span>
            <span className={cn("w-[104px] flex-none text-right font-semibold", TONE[m.tone])}>{m.diff}</span>
            <span className="w-full text-right text-[15px] text-[#555555] sm:w-[124px] sm:flex-none">{m.spread}</span>
          </button>
        ))}
      </div>
    </Card>
  );
}

export function FarmOverview({ choices, onPick }: { choices: Overview[]; onPick: (id: string) => void }) {
  const ready = choices.filter((c) => c.ready);
  const rest = choices.filter((c) => !c.ready);
  const row = (c: Overview) => (
    <button
      key={c.id}
      type="button"
      aria-pressed={c.on}
      onClick={() => onPick(c.id)}
      className="flex min-h-[64px] w-full flex-col items-start justify-center gap-x-4 gap-y-0.5 rounded-lg border px-4 py-2 text-left hover:bg-muted aria-pressed:border-primary aria-pressed:bg-accent/60 sm:flex-row sm:items-center sm:justify-start"
    >
      <span className="flex-none text-base sm:w-[210px] font-semibold text-[#444444]">{c.t}</span>
      <span className="flex min-w-0 flex-col sm:flex-1">
        <strong className={cn("text-base leading-6", !c.ready && "font-medium text-[#555555]")}>{c.head}</strong>
        {c.ready && <span className="text-[15px] leading-[22px] text-muted-foreground">{c.label}</span>}
      </span>
    </button>
  );
  return (
    <Card>
      <CardTitle>{ready.length ? "바로 계산한 결과 보기" : "계산할 수 있는 것"}</CardTitle>
      {ready.length > 0 && (
        <>
          <CardDescription className="mt-1 mb-3.5">
            지금 적힌 값으로 계산한 결과예요. 누르면 계산기에서 바꿔 볼 수 있어요.
          </CardDescription>
          <div className="flex flex-col gap-2">{ready.map(row)}</div>
        </>
      )}
      {rest.length > 0 && (
        <>
          <h3 className={cn("mb-1 text-base font-bold", ready.length > 0 && "mt-6")}>내 값을 적으면 계산돼요</h3>
          <CardDescription className="mb-3">
            믿을 만한 평균값을 찾지 못해 비워 뒀어요. 누르면 적을 칸으로 가요.
          </CardDescription>
          <div className="flex flex-col gap-2">{rest.map(row)}</div>
        </>
      )}
    </Card>
  );
}

export function CutPrices({ item }: { item: LiveItem }) {
  return (
    <Card>
      <CardTitle>부위별 소매가, 국산과 수입</CardTitle>
      <CardDescription className="mt-1 mb-2">{CUTS_AS_OF} 전국 평균이에요. 단위는 100g당이에요.</CardDescription>
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead>부위</TableHead>
            <TableHead>국산</TableHead>
            <TableHead>1년 전보다</TableHead>
            <TableHead>수입산</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {CUTS[item].map((c) => (
            <TableRow key={c.name}>
              <TableRowName>{c.name}</TableRowName>
              <TableCell className="font-bold">{won(c.price)}</TableCell>
              <TableCell className={cn("font-semibold", changeColor(c.price - c.lastYear))}>
                {pct(c.price / c.lastYear - 1)}
              </TableCell>
              <TableCell className={cn(!c.imported && "text-muted-foreground")}>
                {c.imported ?? "조사값 없음"}
              </TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
    </Card>
  );
}

export function FeastPrices({ item, market }: { item: LiveItem; market: Market }) {
  const points = [
    ...market.past.map((p) => ({ month: p.month, wholesale: p.wholesale, retail: p.retail as number | null })),
    ...market.future.map((p) => ({ month: p.month, wholesale: p.wholesale.mid, retail: p.retail?.mid ?? null })),
  ];
  const rows = FEASTS.flatMap((feast) => {
    const i = points.findIndex((p) => p.month === feast.month);
    const next = points[i + 1];
    const isFuture = i >= market.past.length;
    if (i < 1 || !next || (isFuture && market.hold)) return [];
    const change = points[i].wholesale - points[i - 1].wholesale;
    return [
      {
        label: feast.label + (isFuture ? " 예측" : ""),
        before: fmt(points[i - 1].wholesale),
        during: fmt(points[i].wholesale),
        change,
        changeText: pct(points[i].wholesale / points[i - 1].wholesale - 1),
        after: fmt(next.wholesale),
        retail: points[i].retail === null ? "준비 중" : won(points[i].retail!),
      },
    ];
  });
  return (
    <Card>
      <CardTitle>설·추석 전후 가격 흐름</CardTitle>
      <CardDescription className="mt-1 mb-2">{LIVE_TEXT[item].feastNote} 도매가 단위는 원/kg이에요.</CardDescription>
      <Table>
        <TableHeader>
          <TableRow>
            {["명절", "전 달", "명절 달", "변화", "다음 달", "명절 달 소매가"].map((name) => (
              <TableHead key={name}>{name}</TableHead>
            ))}
          </TableRow>
        </TableHeader>
        <TableBody>
          {rows.map((r) => (
            <TableRow key={r.label}>
              <TableRowName>{r.label}</TableRowName>
              <TableCell>{r.before}</TableCell>
              <TableCell className="font-bold">{r.during}</TableCell>
              <TableCell className={cn("font-semibold", changeColor(r.change))}>{r.changeText}</TableCell>
              <TableCell>{r.after}</TableCell>
              <TableCell>{r.retail}</TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
    </Card>
  );
}

const REASON_COLOR: Record<Reason["kind"], string> = {
  "오를 이유": "bg-[#fbeceb] text-up",
  "내릴 이유": "bg-[#eaf1f9] text-[#235aa3]",
  비슷: "bg-[#f2f2f2] text-[#555555]",
};

export function ReasonList({ reasons }: { reasons: Reason[] }) {
  return (
    <ul>
      {reasons.map((r) => (
        <li key={r.text} className="flex items-start gap-2.5 border-t py-3.5">
          <span
            className={cn(
              "mt-px flex-none rounded px-[7px] py-0.5 text-sm leading-[22px] font-bold",
              REASON_COLOR[r.kind],
            )}
          >
            {r.kind}
          </span>
          <span className="flex flex-col gap-0.5">
            <strong className="text-base leading-6 font-semibold">{r.text}</strong>
            <span className="text-[15px] leading-[22px] text-muted-foreground">{r.detail}</span>
          </span>
        </li>
      ))}
    </ul>
  );
}

export function ReasonsAndNews({ market }: { market: Market }) {
  const info = INFO[market.item];
  const today = useToday() ?? latestOf(market).month;
  const recent = info.news.filter((n) => !isOldNews(n.date, today));
  const old = info.news.filter((n) => isOldNews(n.date, today));
  const note = isCrop(market.item)
    ? "재고와 수입량은 과거 자료로 시험했을 때 예측에 도움이 되지 않아, 이유로만 보여 드려요."
    : market.hold
      ? ""
      : "과거 자료로 시험했을 때 예측에 도움이 되지 않아, 이유로만 보여 드려요.";
  return (
    <div className="grid gap-6 md:grid-cols-2">
      <Card>
        <CardTitle className="mb-3">가격 변동 이유</CardTitle>
        <ReasonList reasons={market.reasons} />
        <CardDescription className="pt-1">
          자료: {info.reasonSource}
          <br />
          {note}
        </CardDescription>
      </Card>
      <Card>
        <CardTitle className="mb-3">시세 영향 소식</CardTitle>
        {recent.length > 0 ? (
          <NewsList list={recent} />
        ) : (
          <CardDescription className="border-t py-3.5">최근 여섯 달 안에 넣은 소식이 없어요.</CardDescription>
        )}
        {old.length > 0 && (
          <>
            <h3 className="mt-4 mb-2 text-[15px] font-bold text-muted-foreground">지난 소식</h3>
            <NewsList list={old} old />
          </>
        )}
      </Card>
    </div>
  );
}

function NewsList({ list, old = false }: { list: News[]; old?: boolean }) {
  return (
    <ul>
      {list.map((n) => (
        <li key={n.title} className="border-t">
          <a
            href={n.url}
            target="_blank"
            rel="noopener noreferrer"
            className="flex items-start justify-between gap-2.5 py-3.5 hover:text-primary"
          >
            <span className={cn("text-base leading-6", old ? "text-[#555555]" : "font-semibold")}>{n.title}</span>
            <span className="flex-none text-[15px] leading-6 text-muted-foreground">{n.date}</span>
          </a>
        </li>
      ))}
    </ul>
  );
}
