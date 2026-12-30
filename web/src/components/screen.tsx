"use client";

import type { ReactNode } from "react";
import { pct } from "@/lib/format";
import type { AnyItem, Summary } from "@/lib/summary";
import type { Role } from "@/lib/types";
import { cn } from "@/lib/utils";
import { ItemChips, ItemNav } from "./item-nav";
import { NoticeBar, SiteHeader, type Notice } from "./site-header";

type FrameProps = {
  item: AnyItem | null;
  role: Role;
  summaries: Summary[];
  notice?: Notice | null;
  /** 오른쪽 칸. 없으면 가운데가 넓어진다. */
  side?: ReactNode;
  /** 세 칸 아래에 넓게 놓는 것 */
  bottom?: ReactNode;
  children: ReactNode;
};

/** 모든 시세 화면의 틀: 위쪽 줄, 소식, 왼쪽 품목 목록, 가운데 내용, 오른쪽 계산기 */
export function ScreenFrame({ item, role, summaries, notice, side, bottom, children }: FrameProps) {
  return (
    <div className="min-h-screen">
      <SiteHeader item={item} role={role} />
      {notice && <NoticeBar notice={notice} />}
      <div className="mx-auto max-w-[1440px] px-4 pt-4 pb-14 sm:px-8 sm:pt-6">
        <ItemChips item={item} role={role} summaries={summaries} />
        <div
          className={cn(
            "grid grid-cols-[minmax(0,1fr)] items-start gap-6 xl:grid-cols-[248px_minmax(0,1fr)]",
            side && "lg:grid-cols-[minmax(0,1fr)_400px] xl:grid-cols-[248px_minmax(0,1fr)_400px]",
          )}
        >
          <ItemNav item={item} role={role} summaries={summaries} />
          <main className="flex min-w-0 flex-col gap-5">{children}</main>
          {side && (
            <div id="calc" className="min-w-0 scroll-mt-4">
              {side}
            </div>
          )}
        </div>
        {bottom}
      </div>
    </div>
  );
}

export function ScreenTitle({ title, facts }: { title: string; facts: string[] }) {
  return (
    <div className="flex flex-col gap-1.5">
      <h1 className="text-[26px] leading-9 font-bold tracking-[-0.6px] sm:text-[30px] sm:leading-[38px]">{title}</h1>
      {/* 줄 맨 앞의 구분선은 왼쪽으로 밀어 가린다. 줄이 바뀌어도 선이 홀로 남지 않는다. */}
      <div className="overflow-hidden">
        <ul className="-ml-[11px] flex flex-wrap items-center gap-x-2.5 gap-y-1 text-[15px] leading-[22px] text-muted-foreground">
          {facts.map((fact, i) => (
            <li
              key={fact}
              className={cn(
                "border-l border-line pl-2.5 leading-4",
                i === facts.length - 1 && "font-semibold text-foreground",
              )}
            >
              {fact}
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}

export type Kpi = {
  label: string;
  value: string;
  unit: string;
  /** 작년보다 얼마나 달라졌는지. 있으면 색을 입힌다. */
  change?: { from: string; by: number };
  note?: string;
  sub?: string;
  next?: boolean;
};

const changeColor = (by: number) => (by > 0 ? "text-up" : by < 0 ? "text-down" : "text-muted-foreground");

/** 제목 아래 큰 숫자 */
export function KpiCards({ items }: { items: Kpi[] }) {
  return (
    <dl className="grid grid-cols-[repeat(auto-fit,minmax(min(200px,100%),1fr))] gap-3 sm:gap-4">
      {items.map((k) => (
        <div
          key={k.label}
          className="flex min-w-0 flex-col gap-1 rounded-[10px] border px-4 py-3.5 sm:px-5 sm:py-[18px]"
        >
          <dt className="text-[15px] leading-[22px] font-medium text-muted-foreground">{k.label}</dt>
          <dd className="flex flex-col gap-1">
            <span className="flex flex-wrap items-baseline gap-x-1.5">
              <strong className={cn("text-[30px] leading-[38px] tracking-[-0.6px]", k.next && "text-primary")}>
                {k.value}
              </strong>
              <span className="text-[15px] text-muted-foreground">{k.unit}</span>
            </span>
            {k.change && (
              <span className={cn("text-[15px] leading-[22px] font-semibold", changeColor(k.change.by))}>
                {k.change.from} {pct(k.change.by)}
              </span>
            )}
            {k.note && <span className="text-[15px] leading-[22px] font-semibold">{k.note}</span>}
            {k.sub && <span className="text-sm leading-5 text-muted-foreground">{k.sub}</span>}
          </dd>
        </div>
      ))}
    </dl>
  );
}

type TabsProps<T extends string> = { tabs: readonly (readonly [T, string])[]; value: T; onPick: (id: T) => void };

export function Tabs<T extends string>({ tabs, value, onPick }: TabsProps<T>) {
  return (
    <div role="group" aria-label="보기" className="flex flex-wrap gap-x-[18px] border-b border-line sm:gap-x-7">
      {tabs.map(([id, name]) => (
        <button
          key={id}
          type="button"
          aria-pressed={id === value}
          onClick={() => onPick(id)}
          className="-mb-px h-[46px] border-b-[3px] border-transparent px-0.5 text-base font-medium text-muted-foreground hover:text-foreground aria-pressed:border-foreground aria-pressed:font-bold aria-pressed:text-foreground"
        >
          {name}
        </button>
      ))}
    </div>
  );
}
