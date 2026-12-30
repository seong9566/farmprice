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
  const [message, setMessage] = useState("");
  const [asking, setAsking] = useState<number | null>(null);

  return (
    <aside
      aria-label="계산기"
      className="flex min-w-0 flex-col gap-[18px] rounded-[10px] border bg-card px-4 py-[18px] sm:p-6"
    >
      <CardTitle>{view.title}</CardTitle>
      <div role="status" className="rounded-[10px] border-2 border-primary px-[18px] py-4">
        <div className="mb-1 text-[15px] leading-[22px] font-medium text-mid">
          {view.example && "예시 · "}
          {view.label}
        </div>
        <strong className="block text-[22px] leading-[30px] font-bold tracking-[-0.4px] text-balance">
          {view.head}
        </strong>
        {view.range && <p className="mt-1 text-[15px] leading-[22px] font-semibold">{view.range}</p>}
        {view.example && <p className="mt-1.5 text-sm leading-5 text-muted-foreground">{view.example}</p>}
      </div>

      <div className="flex flex-col gap-2">
        <span className="text-[15px] leading-[22px] font-semibold text-mid">{view.question}</span>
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
                <dt className="text-muted-foreground">{name}</dt>
                <dd className="text-right font-bold tabular-nums">{value}</dd>
              </div>
            ))}
            <div className="border-t pt-3">
              <div className="flex items-baseline justify-between gap-3">
                <dt className="font-semibold">{view.last.name}</dt>
                <dd
                  className={cn(
                    "text-[22px] leading-[30px] font-bold whitespace-nowrap",
                    view.last.negative ? "text-loss" : "text-primary",
                  )}
                >
                  {view.last.value}
                </dd>
              </div>
              {view.last.sub && <p className="text-right text-[15px] text-muted-foreground">{view.last.sub}</p>}
            </div>
          </dl>
          <CardDescription>{view.note}</CardDescription>
          <Button
            size="lg"
            className="w-full"
            onClick={() => {
              addResult(`${INFO[item].name}, ${view.choiceName}`, view.head);
              setMessage("계산 결과를 저장했어요");
              setAsking(null);
            }}
          >
            계산 결과 저장
          </Button>
        </>
      )}
      {!view.ready && <CardDescription>{view.note}</CardDescription>}
      <div role="status" className="empty:hidden">
        {message && <Toast onClose={() => setMessage("")}>{message}</Toast>}
      </div>

      {results.length > 0 && (
        <div className="border-t pt-3.5">
          <h3 className="mb-1 text-base font-bold">저장한 계산</h3>
          <CardDescription>이 브라우저에만 남아요. 최근 다섯 개까지 보여요.</CardDescription>
          <ul>
            {results.map((r) => (
              <li key={r.id}>
                <div className="flex items-center justify-between gap-2.5 py-2">
                  <span className="min-w-0">
                    <span className="block text-[15px] text-muted-foreground">{r.title}</span>
                    <strong className="text-base">{r.head}</strong>
                  </span>
                  <Button
                    variant="outline"
                    size="sm"
                    className="text-loss"
                    aria-label={`${r.head} 삭제`}
                    aria-expanded={asking === r.id}
                    onClick={() => {
                      setAsking(asking === r.id ? null : r.id);
                      setMessage("");
                    }}
                  >
                    삭제
                  </Button>
                </div>
                {asking === r.id && (
                  <div
                    role="group"
                    aria-label="삭제 확인"
                    className="mt-1 mb-2 flex flex-col gap-1.5 rounded-[14px] p-5 shadow-[0_0_0_1px_rgba(22,24,26,.07),0_10px_28px_rgba(22,24,26,.12)]"
                  >
                    <strong className="text-lg leading-[26px]">저장한 결과를 삭제할까요?</strong>
                    <span className="text-[15px] text-mid">삭제하면 다시 볼 수 없어요.</span>
                    <div className="mt-2.5 grid grid-cols-2 gap-2">
                      <Button variant="outline" onClick={() => setAsking(null)}>
                        취소
                      </Button>
                      <Button
                        variant="danger"
                        onClick={() => {
                          removeResult(r.id);
                          setAsking(null);
                          setMessage("저장한 결과를 삭제했어요");
                        }}
                      >
                        삭제
                      </Button>
                    </div>
                  </div>
                )}
              </li>
            ))}
          </ul>
        </div>
      )}

      <FarmSave scope={scopeOf(item, role)} role={role} />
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

function Toast({ children, onClose }: { children: React.ReactNode; onClose: () => void }) {
  return (
    <div className="flex min-h-[46px] items-center gap-3 rounded-lg bg-[#24302a] py-1 pr-1 pl-3.5 text-[15px] text-white">
      <svg aria-hidden width="22" height="22" viewBox="0 0 24 24" className="flex-none">
        <circle cx="12" cy="12" r="11" fill="#7ed3a0" />
        <path
          d="M7.5 12.4l3 3 6-6.4"
          fill="none"
          stroke="#16181a"
          strokeWidth="2.4"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      </svg>
      <span className="min-w-0 flex-1">
        <strong className="font-semibold">성공</strong> {children}
      </span>
      <button
        type="button"
        aria-label="알림 닫기"
        onClick={onClose}
        className="flex size-11 items-center justify-center"
      >
        <svg
          aria-hidden
          width="16"
          height="16"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="2.2"
          strokeLinecap="round"
        >
          <path d="M6 6l12 12M18 6L6 18" />
        </svg>
      </button>
    </div>
  );
}

const BOX = "h-12 w-full min-w-0 rounded-md border border-line bg-background text-base font-semibold";

export function Field({ field, onEdit }: { field: FieldView; onEdit: (text: string) => void }) {
  const id = useId();
  const noteId = `${id}-note`;
  const missing = field.missing || undefined;
  const hasNote = Boolean(field.source || field.hint);
  return (
    <div data-missing={missing} className={cn("flex min-w-0 flex-col gap-1.5", field.wide && "col-span-2")}>
      <label htmlFor={id} className="text-[15px] leading-[22px] font-semibold text-mid">
        {field.label}
        {missing && <span className="ml-1.5 text-[15px] text-loss">적어 주세요</span>}
      </label>
      {field.options ? (
        <div className="relative">
          <select
            id={id}
            value={field.value}
            onChange={(e) => onEdit(e.target.value)}
            aria-describedby={hasNote ? noteId : undefined}
            className={cn(BOX, "appearance-none pr-8 pl-3")}
          >
            {field.options.map(([value, text]) => (
              <option key={value} value={value}>
                {text}
              </option>
            ))}
          </select>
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
            className="pointer-events-none absolute top-[17px] right-3 text-mid"
          >
            <path d="M6 9l6 6 6-6" />
          </svg>
        </div>
      ) : (
        <div
          className={cn(
            BOX,
            "flex items-center px-3 focus-within:ring-2 focus-within:ring-ring",
            missing && "border-loss ring-1 ring-loss",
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
        <div id={noteId} className="flex flex-col gap-1 text-sm leading-5 text-muted-foreground">
          {field.source && (
            <span>
              {field.source.weak && <span className="mr-1.5 font-bold text-weak">⚠ 근거 약함</span>}
              <a
                href={field.source.url}
                target="_blank"
                rel="noopener noreferrer"
                className="text-muted-foreground underline underline-offset-[3px]"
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
