import Link from "next/link";
import { fmt, pct } from "@/lib/format";
import { CATEGORIES, type Summary } from "@/lib/summary";
import { monthOf } from "@/lib/types";
import { cn } from "@/lib/utils";
import { ScreenFrame } from "./screen";
import { Card, CardDescription, CardTitle } from "./ui/card";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow, TableRowName } from "./ui/table";

const color = (change: number) => (change >= 0 ? "text-up" : "text-down");

export function AllPrices({ summaries }: { summaries: Summary[] }) {
  const latest = summaries.reduce((a, b) => (b.month > a.month ? b : a)).month;
  const month = monthOf(latest);
  return (
    <ScreenFrame item={null} role="farm" summaries={summaries}>
      <div className="flex flex-col gap-1.5">
        <h1 className="text-[26px] leading-9 font-bold tracking-[-0.6px] sm:text-[30px] sm:leading-[38px]">
          분류별 전체 시세
        </h1>
        <CardDescription>{month}월 평균 가격이에요. 품목 이름을 누르면 그 품목 화면으로 가요.</CardDescription>
      </div>
      {CATEGORIES.map((c) => (
        <Card key={c.name}>
          <CardTitle>
            {c.name} <span className="ml-1 text-[15px] font-normal text-muted-foreground">품목 {c.items.length}개</span>
          </CardTitle>
          {/* 휴대폰에서는 표가 옆으로 잘려 품목마다 세로로 적는다. */}
          <ul className="mt-2 divide-y md:hidden">
            {c.items.map((id) => {
              const s = summaries.find((x) => x.id === id)!;
              return (
                <li key={id} className="py-3 last:pb-0">
                  <Link href={`/farm/${id}`} className="flex min-h-11 flex-col justify-center">
                    <span className="font-bold underline underline-offset-[3px]">{s.name}</span>
                    <span className="text-sm text-muted-foreground">{s.unit}</span>
                  </Link>
                  <dl className="mt-1 flex flex-col gap-1.5 text-[15px]">
                    <PhoneRow name={s.month === latest ? "도매가" : `도매가 (${monthOf(s.month)}월 평균)`}>
                      <strong>{fmt(s.wholesale)}원</strong>{" "}
                      <span className={cn("font-semibold", color(s.change))}>작년보다 {pct(s.change)}</span>
                    </PhoneRow>
                    <PhoneRow name="소매가">
                      {s.retail ? (
                        <>
                          <strong>{fmt(s.retail.value)}</strong>{" "}
                          <span className={cn("font-semibold", color(s.retail.change))}>{pct(s.retail.change)}</span>
                          <Small>{s.retail.per}</Small>
                        </>
                      ) : (
                        <span className="text-muted-foreground">준비 중</span>
                      )}
                    </PhoneRow>
                    <PhoneRow name="앞날 예측">
                      <strong>{s.next ? `${fmt(s.next.mid)}원` : "예측 보류"}</strong>
                      {s.next && (
                        <Small>
                          {s.next.label}
                          {s.next.range && `, ${fmt(s.next.range.lo)}~${fmt(s.next.range.hi)}`}
                        </Small>
                      )}
                    </PhoneRow>
                  </dl>
                </li>
              );
            })}
          </ul>
          <div className="hidden md:block">
            <Table className="mt-2 min-w-[640px] table-fixed">
              <TableHeader>
                <TableRow>
                  <TableHead className="w-[24%]">품목</TableHead>
                  <TableHead className="w-[17%]">도매가 (원/kg)</TableHead>
                  <TableHead className="w-[12%]">작년보다</TableHead>
                  <TableHead className="w-[20%]">소매가</TableHead>
                  <TableHead className="w-[27%]">앞날 예측 (원/kg)</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {c.items.map((id) => {
                  const s = summaries.find((x) => x.id === id)!;
                  return (
                    <TableRow key={id}>
                      <TableRowName className="whitespace-normal">
                        <Link href={`/farm/${id}`} className="flex min-h-11 flex-col justify-center">
                          <span className="font-bold underline underline-offset-[3px]">{s.name}</span>
                          <span className="text-sm font-normal text-muted-foreground">{s.unit}</span>
                        </Link>
                      </TableRowName>
                      <TableCell className="font-bold">
                        {fmt(s.wholesale)}
                        {s.month !== latest && <Small>{monthOf(s.month)}월 평균</Small>}
                      </TableCell>
                      <TableCell className={cn("font-semibold", color(s.change))}>{pct(s.change)}</TableCell>
                      <TableCell className="whitespace-normal">
                        {s.retail ? (
                          <>
                            <strong>{fmt(s.retail.value)}</strong>{" "}
                            <span className={cn("font-semibold", color(s.retail.change))}>{pct(s.retail.change)}</span>
                            <Small>{s.retail.per}</Small>
                          </>
                        ) : (
                          <span className="text-muted-foreground">준비 중</span>
                        )}
                      </TableCell>
                      <TableCell className="whitespace-normal">
                        <strong>{s.next ? fmt(s.next.mid) : "예측 보류"}</strong>
                        {s.next && (
                          <Small>
                            {s.next.label}
                            {s.next.range && `, ${fmt(s.next.range.lo)}~${fmt(s.next.range.hi)}`}
                          </Small>
                        )}
                      </TableCell>
                    </TableRow>
                  );
                })}
              </TableBody>
            </Table>
          </div>
        </Card>
      ))}
    </ScreenFrame>
  );
}

function PhoneRow({ name, children }: { name: string; children: React.ReactNode }) {
  return (
    <div className="flex items-start justify-between gap-4">
      <dt className="shrink-0 text-muted-foreground">{name}</dt>
      <dd className="text-right">{children}</dd>
    </div>
  );
}

function Small({ children }: { children: React.ReactNode }) {
  return <span className="block text-sm leading-5 font-normal text-muted-foreground">{children}</span>;
}
