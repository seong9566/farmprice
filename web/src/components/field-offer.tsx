import type { CropInput } from "@/lib/calc/crop";
import { offerView } from "@/lib/calc/field-offer";
import type { CropItem, Market } from "@/lib/types";
import { Field } from "./calculator";
import { Card, CardDescription, CardTitle } from "./ui/card";

type Props = { item: CropItem; market: Market; input: CropInput; onEdit: (key: string, text: string) => void };

/** 밭떼기 제안가 비교. 넓이, 수확 달, 수확량, 받는 값은 수익 계산기와 같은 칸을 쓴다. */
export function FieldOffer({ item, market, input, onEdit }: Props) {
  const view = offerView(item, market, input);
  if (!view) return null;
  return (
    <Card>
      <CardTitle>밭떼기로 부른 값, 괜찮을까?</CardTitle>
      <CardDescription className="mt-1 mb-4">
        상인이 부른 평당 값을 직접 캐서 팔 때와 비교해요. 넓이와 수확량은 계산기와 함께 바뀌어요.
      </CardDescription>
      <div className="grid grid-cols-2 items-start gap-x-3 gap-y-3.5">
        {view.fields.map((field) => (
          <Field key={field.key} field={field} onEdit={(text) => onEdit(field.key, text)} />
        ))}
      </div>
      <div role="status" className="mt-5 rounded-lg bg-accent px-[18px] py-4">
        <div className="mb-[3px] text-[15px] leading-[22px] font-semibold text-accent-foreground">{view.label}</div>
        <strong className="block text-xl leading-7 font-bold tracking-[-0.5px] text-balance text-[#111111]">
          {view.head}
        </strong>
      </div>
      {view.rows.length > 0 && (
        <dl className="mt-4 flex flex-col gap-[11px] text-base leading-6">
          {view.rows.map(([name, value]) => (
            <div key={name} className="flex justify-between gap-3">
              <dt className="text-[#666666]">{name}</dt>
              <dd className="text-right font-bold tabular-nums">{value}</dd>
            </div>
          ))}
        </dl>
      )}
      <CardDescription className="mt-4">{view.note}</CardDescription>
    </Card>
  );
}
