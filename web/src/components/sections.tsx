import type { MonthList } from "@/lib/calc/crop";
import type { Overview } from "@/lib/calc/view";
import { CUTS, CUTS_AS_OF, FEASTS, INFO, isOldNews, LIVE_TEXT, PRICE_NAME, type News } from "@/lib/content";
import { fmt, pct, won } from "@/lib/format";
import { isCrop, latestOf, monthOf, yearOf, type LiveItem, type Market, type Reason } from "@/lib/types";
import { useToday } from "@/lib/today";
import { cn } from "@/lib/utils";
import { Card, CardDescription, CardTitle } from "./ui/card";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow, TableRowName } from "./ui/table";

const changeColor = (change: number) => (change > 0 ? "text-up" : change < 0 ? "text-down" : "text-muted-foreground");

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
    <Card>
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

type MonthsProps = MonthList & { onPick: (key: number) => void };
const TONE = {
  base: "text-muted-foreground",
  plain: "text-muted-foreground",
  up: "text-primary",
  down: "text-loss",
};

/** 파는 때마다의 금액을 막대로 견준다. 누르면 계산기의 때가 바뀐다. */
export function Months({ title, note, rows, onPick }: MonthsProps) {
  return (
    <Card>
      <CardTitle>{title}</CardTitle>
      <CardDescription className="mt-1 mb-3.5">{note}</CardDescription>
      <div className="flex flex-col gap-0.5">
        {rows.map((m) => (
          <button
            key={m.key}
            type="button"
            aria-pressed={m.fixed ? undefined : m.on}
            disabled={m.fixed}
            onClick={() => onPick(m.key)}
            className="group flex min-h-[52px] w-full flex-wrap items-center gap-x-2.5 rounded-md px-2.5 py-[7px] text-left text-base tabular-nums enabled:hover:bg-muted aria-pressed:bg-accent sm:h-11 sm:min-h-0 sm:flex-nowrap sm:gap-x-3 sm:px-3 sm:py-0"
          >
            <span className="w-14 flex-none font-bold whitespace-nowrap">{m.name}</span>
            <span aria-hidden className="hidden h-3.5 min-w-0 flex-1 sm:block">
              <span
                className="block h-3.5 rounded-r-[3px] bg-line group-aria-pressed:bg-primary"
                style={{ width: `${m.width.toFixed(2)}%` }}
              />
            </span>
            <span className="flex-1 text-right font-bold sm:w-[106px] sm:flex-none">{m.value}</span>
            <span className={cn("w-[96px] flex-none text-right font-semibold", TONE[m.tone])}>{m.diff}</span>
            <span className="w-full text-right text-[15px] text-muted-foreground empty:hidden sm:w-[118px] sm:flex-none sm:empty:block">
              {m.spread}
            </span>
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
      className="flex min-h-[64px] w-full flex-col items-start justify-center gap-x-4 gap-y-0.5 rounded-lg border px-4 py-2 text-left hover:bg-muted aria-pressed:border-transparent aria-pressed:bg-accent sm:flex-row sm:items-center sm:justify-start"
    >
      <span className="flex-none text-base sm:w-[190px] font-semibold text-mid">{c.t}</span>
      <span className="flex min-w-0 flex-col sm:flex-1">
        <strong className={cn("text-base leading-6", !c.ready && "font-medium text-muted-foreground")}>{c.head}</strong>
        {c.ready && <span className="text-[15px] leading-[22px] text-muted-foreground">{c.label}</span>}
      </span>
    </button>
  );
  return (
    <Card>
      <CardTitle>
        {rest.length ? (ready.length ? "바로 계산한 결과 보기" : "계산할 수 있는 것") : "다섯 가지 선택 한눈에 보기"}
      </CardTitle>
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

const REASON_MARK: Record<Reason["kind"], [mark: string, color: string]> = {
  "오를 이유": ["▲", "text-up"],
  "내릴 이유": ["▼", "text-down"],
  비슷: ["–", "text-muted-foreground"],
};

export function ReasonList({ reasons }: { reasons: Reason[] }) {
  return (
    <ul>
      {reasons.map((r) => (
        <li key={r.text} className="flex items-start gap-2.5 border-t py-3.5">
          <span className={cn("w-[86px] flex-none text-[15px] leading-6 font-bold", REASON_MARK[r.kind][1])}>
            <span aria-hidden>{REASON_MARK[r.kind][0]}</span> {r.kind}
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
    <>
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
    </>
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
            <span className={cn("text-base leading-6", old ? "text-muted-foreground" : "font-semibold")}>
              {n.title}
            </span>
            <span className="flex-none text-[15px] leading-6 text-muted-foreground">{n.date}</span>
          </a>
        </li>
      ))}
    </ul>
  );
}
