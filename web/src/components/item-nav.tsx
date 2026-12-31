"use client";

import Link from "next/link";
import { useState } from "react";
import { fmt, pct } from "@/lib/format";
import { CATEGORIES, type AnyItem, type Summary } from "@/lib/summary";
import { monthOf, type Role } from "@/lib/types";
import { cn } from "@/lib/utils";

type Props = { item: AnyItem | null; role: Role; summaries: Summary[] };

/** 정육점용은 한우와 돼지만 있다. */
const groupsFor = (role: Role, summaries: Summary[]) =>
  CATEGORIES.filter((c) => role === "farm" || c.name === "축산물").map((c) => ({
    name: c.name,
    rows: c.items.flatMap((id) => summaries.find((s) => s.id === id) ?? []),
  }));

/** 넓은 화면 왼쪽의 품목 목록 */
export function ItemNav({ item, role, summaries }: Props) {
  const [query, setQuery] = useState("");
  const word = query.trim();
  const groups = groupsFor(role, summaries)
    .map((g) => ({ ...g, rows: g.rows.filter((r) => r.name.includes(word) || r.priced.includes(word)) }))
    .filter((g) => g.rows.length);
  // 품목마다 자료가 나온 달이 다를 수 있다. 가장 최근 달을 제목에 적고, 다른 줄에는 그 달을 따로 적는다.
  const latest = summaries.reduce((a, b) => (b.month > a.month ? b : a)).month;
  return (
    <nav aria-label="품목" className="hidden flex-col gap-2 rounded-[10px] border p-3 xl:flex">
      <div className="px-2 pt-1">
        <p className="font-bold">품목</p>
        <p className="text-sm leading-5 text-muted-foreground">{monthOf(latest)}월 평균 도매가 (원/kg)</p>
      </div>
      <label className="flex h-11 items-center gap-2 rounded-md border border-line px-2.5 focus-within:ring-2 focus-within:ring-ring">
        <svg
          aria-hidden
          width="16"
          height="16"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="2"
          strokeLinecap="round"
          className="flex-none text-muted-foreground"
        >
          <path d="M11 4a7 7 0 1 0 0 14 7 7 0 1 0 0-14M20 20l-4-4" />
        </svg>
        <input
          type="search"
          aria-label="품목 검색"
          autoComplete="off"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="품목 검색"
          className="h-full w-full min-w-0 bg-transparent text-base outline-none placeholder:text-[#757575]"
        />
      </label>
      <Link
        href="/prices"
        aria-current={item === null ? "page" : undefined}
        className="flex h-11 items-center justify-center rounded-md bg-muted font-medium text-mid hover:bg-accent aria-[current=page]:bg-accent aria-[current=page]:font-bold aria-[current=page]:text-foreground"
      >
        분류별 전체 시세
      </Link>
      {groups.map((g) => (
        <details key={g.name} open className="group">
          <summary className="flex h-9 cursor-pointer list-none items-center justify-between rounded-md px-2 text-sm font-bold text-muted-foreground hover:bg-muted [&::-webkit-details-marker]:hidden">
            <span>
              {g.name} <span className="ml-0.5 font-medium">{g.rows.length}개</span>
            </span>
            <svg
              aria-hidden
              width="14"
              height="14"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2.2"
              strokeLinecap="round"
              strokeLinejoin="round"
              className="group-open:rotate-180"
            >
              <path d="M6 9l6 6 6-6" />
            </svg>
          </summary>
          <ul className="flex flex-col gap-0.5">
            {g.rows.map((r) => (
              <li key={r.id}>
                <Link
                  href={`/${role}/${r.id}`}
                  aria-current={r.id === item ? "page" : undefined}
                  className="flex min-h-12 items-center justify-between gap-2 rounded-md px-2.5 py-[5px] hover:bg-muted aria-[current=page]:bg-accent"
                >
                  <span className="font-bold">{r.priced}</span>
                  <span className="flex flex-col items-end tabular-nums">
                    <span className="leading-5 font-semibold">{fmt(r.wholesale)}원</span>
                    <span
                      className={cn(
                        "text-[13px] leading-[18px] font-semibold whitespace-nowrap",
                        r.change >= 0 ? "text-up" : "text-down",
                      )}
                    >
                      {r.month !== latest && `${monthOf(r.month)}월, `}작년보다 {pct(r.change)}
                    </span>
                  </span>
                </Link>
              </li>
            ))}
          </ul>
        </details>
      ))}
      {!groups.length && <p className="px-2 pb-2 text-[15px] text-muted-foreground">찾는 품목이 없어요</p>}
    </nav>
  );
}

/** 왼쪽 목록을 둘 자리가 없는 화면에서 품목을 고르는 단추 */
export function ItemChips({ item, role, summaries }: Props) {
  const chip = (href: string, name: string, on: boolean) => (
    <li key={href}>
      <Link
        href={href}
        aria-current={on ? "page" : undefined}
        className="flex h-11 items-center rounded-full bg-muted px-3.5 text-base font-medium text-mid aria-[current=page]:bg-accent aria-[current=page]:font-bold aria-[current=page]:text-foreground"
      >
        {name}
      </Link>
    </li>
  );
  return (
    <nav aria-label="품목 고르기" className="mb-5 xl:hidden">
      <ul className="flex flex-wrap gap-2">
        {groupsFor(role, summaries).flatMap((g) => g.rows.map((r) => chip(`/${role}/${r.id}`, r.name, r.id === item)))}
        {chip("/prices", "전체 시세", item === null)}
      </ul>
    </nav>
  );
}
