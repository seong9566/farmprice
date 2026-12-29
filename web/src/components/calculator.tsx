"use client";

import { useId, useState } from "react";
import type { CalcView, FieldView } from "@/lib/calc/view";
import { INFO } from "@/lib/content";
import { scopeOf } from "@/lib/farm-inputs";
import type { Item, Role } from "@/lib/types";
import { cn } from "@/lib/utils";
import { useAppState } from "./app-state";
import { FarmSave } from "./farm-save";
import { Button } from "./ui/button";
import { CardDescription, CardTitle } from "./ui/card";

type Props = {
  item: Item;
  role: Role;
  view: CalcView;
  onChoose: (id: string) => void;
  onEdit: (key: string, text: string) => void;
};

export function Calculator({ item, role, view, onChoose, onEdit }: Props) {
  const { results, addResult, removeResult } = useAppState();
  const [more, setMore] = useState(false);
  const [added, setAdded] = useState("");

  return (
    <aside
      aria-label="계산기"
      className="flex min-w-0 flex-col gap-[18px] rounded-xl bg-card px-4 py-5 sm:px-[26px] sm:py-6 shadow-card"
    >
      <CardTitle>{view.title}</CardTitle>
      <div role="status" className="rounded-lg bg-accent px-[18px] py-4">
        <div className="mb-[3px] text-[15px] leading-[22px] font-semibold text-accent-foreground">{view.label}</div>
        <strong className="block text-xl leading-7 font-bold tracking-[-0.5px] text-balance text-[#111111]">
          {view.head}
        </strong>
        {view.range && <p className="mt-1 text-base font-semibold">{view.range}</p>}
        {(view.example || view.caution) && (
          <ul className="mt-3 flex flex-col gap-1.5 border-t border-[#cfe3c6] pt-3 text-[15px] leading-[22px] text-[#333333]">
            {view.example && (
              <li>
                <Badge>예시</Badge>
                {view.example}
              </li>
            )}
            {view.caution && (
              <li>
                <Badge>주의</Badge>
                {view.caution}
              </li>
            )}
          </ul>
        )}
      </div>

      <div className="flex flex-col gap-2">
        <span className="text-base leading-6 font-semibold text-[#444444]">{view.question}</span>
        <div role="group" aria-label={view.question} className="flex flex-wrap gap-2">
          {view.choices.map((c) => (
            <Button
              key={c.id}
              variant="choice"
              className="min-h-11 flex-auto px-3"
              aria-pressed={c.on}
              onClick={() => onChoose(c.id)}
            >
              {c.t}
            </Button>
          ))}
        </div>
      </div>

      <Fields fields={view.fields} onEdit={onEdit} />
      {view.moreFields.length > 0 && (
        <>
          <Button
            variant="link"
            size="inline"
            className="self-start"
            aria-expanded={more}
            onClick={() => setMore(!more)}
          >
            {more ? "덜 보기" : view.moreLabel}
          </Button>
          {more && <Fields fields={view.moreFields} onEdit={onEdit} />}
        </>
      )}

      {view.ready && (
        <>
          <dl className="flex flex-col gap-[11px] border-t pt-[18px] text-base leading-6">
            {view.rows.map(([name, value]) => (
              <div key={name} className="flex justify-between gap-3">
                <dt className="text-[#666666]">{name}</dt>
                <dd className="text-right font-bold tabular-nums">{value}</dd>
              </div>
            ))}
            <div className="flex items-baseline justify-between gap-3">
              <dt className="font-semibold text-[#111111]">{view.last.name}</dt>
              <dd
                className={cn(
                  "text-xl leading-7 font-bold whitespace-nowrap",
                  view.last.negative ? "text-foreground" : "text-primary",
                )}
              >
                {view.last.value}
              </dd>
            </div>
          </dl>
          <Button
            size="lg"
            className="w-full"
            onClick={() => {
              addResult(`${INFO[item].name} · ${view.choiceName}`, view.head);
              setAdded(view.head);
            }}
          >
            {added === view.head ? "담아 뒀어요 ✓" : "이 계산 결과 담아 두기"}
          </Button>
          <p role="status" className="-mt-2 text-[15px] text-[#444444] empty:hidden">
            {added === view.head && "아래 '담아 둔 계산'에서 볼 수 있어요."}
          </p>
        </>
      )}
      <CardDescription>{view.note}</CardDescription>

      <FarmSave scope={scopeOf(item, role)} role={role} />

      {results.length > 0 && (
        <div className="border-t pt-3.5">
          <h3 className="mb-1 text-base font-bold">담아 둔 계산</h3>
          <CardDescription>이 브라우저에만 남아요. 최근 다섯 개까지 보여요.</CardDescription>
          <ul>
            {results.map((r) => (
              <li key={r.id} className="flex items-center justify-between gap-2.5 py-2">
                <span className="min-w-0">
                  <span className="block text-[15px] text-muted-foreground">{r.title}</span>
                  <strong className="text-base">{r.head}</strong>
                </span>
                <Button variant="outline" size="sm" aria-label={`${r.head} 지우기`} onClick={() => removeResult(r.id)}>
                  지우기
                </Button>
              </li>
            ))}
          </ul>
        </div>
      )}
    </aside>
  );
}

function Fields({ fields, onEdit }: { fields: FieldView[]; onEdit: Props["onEdit"] }) {
  return (
    <div className="grid grid-cols-2 gap-x-3 gap-y-3.5">
      {fields.map((field) => (
        <Field key={field.key} field={field} onEdit={(text) => onEdit(field.key, text)} />
      ))}
    </div>
  );
}

function Badge({ children }: { children: React.ReactNode }) {
  return (
    <span className="mr-1.5 inline-block rounded-[3px] bg-notice px-1.5 text-sm leading-[22px] font-bold text-notice-foreground">
      {children}
    </span>
  );
}

const BOX = "h-12 w-full min-w-0 rounded bg-muted text-base font-semibold";

export function Field({ field, onEdit }: { field: FieldView; onEdit: (text: string) => void }) {
  const id = useId();
  const noteId = `${id}-note`;
  const missing = field.missing || undefined;
  const hasNote = Boolean(field.source || field.hint);
  return (
    <div data-missing={missing} className={cn("flex min-w-0 flex-col gap-1.5", field.wide && "col-span-2")}>
      <label htmlFor={id} className="text-base leading-6 font-semibold text-[#444444]">
        {field.label}
        {missing && <span className="ml-1.5 text-[15px] text-loss">적어 주세요</span>}
      </label>
      {field.options ? (
        <select
          id={id}
          value={field.value}
          onChange={(e) => onEdit(e.target.value)}
          aria-describedby={hasNote ? noteId : undefined}
          className={cn(BOX, "px-2.5")}
        >
          {field.options.map(([value, text]) => (
            <option key={value} value={value}>
              {text}
            </option>
          ))}
        </select>
      ) : (
        <div
          className={cn(
            BOX,
            "flex items-center px-3 focus-within:bg-background focus-within:ring-2 focus-within:ring-ring",
            missing && "bg-[#fff8dc] ring-2 ring-[#d9a900]",
          )}
        >
          <input
            id={id}
            inputMode="decimal"
            autoComplete="off"
            maxLength={20}
            value={field.value}
            placeholder={field.placeholder}
            readOnly={field.readOnly}
            onChange={(e) => onEdit(e.target.value)}
            aria-describedby={hasNote ? noteId : undefined}
            className="h-full w-full min-w-0 flex-1 bg-transparent outline-none placeholder:text-[#757575]"
          />
          <span className="ml-1.5 flex-none text-[15px] font-normal text-muted-foreground">{field.unit}</span>
        </div>
      )}
      {hasNote && (
        <div id={noteId} className="flex flex-col gap-1.5 text-[15px] leading-[22px] text-muted-foreground">
          {field.source && (
            <span>
              {field.source.weak && (
                <span className="mr-[5px] inline-block rounded-[3px] bg-notice px-[5px] text-sm leading-5 font-bold text-notice-foreground">
                  근거 약함
                </span>
              )}
              <a
                href={field.source.url}
                target="_blank"
                rel="noopener noreferrer"
                className="text-[#555555] underline underline-offset-[3px]"
              >
                {field.source.label}
              </a>
            </span>
          )}
          {field.hint && <span className={cn(field.warn && "text-loss")}>{field.hint}</span>}
        </div>
      )}
    </div>
  );
}
