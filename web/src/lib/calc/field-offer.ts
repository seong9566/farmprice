import { fmt, man, num, won } from "../format";
import { monthOf, yearOf, type CropItem, type Market } from "../types";
import { CROP_QUESTION, cropModes, FACTS, PYEONG_PER_10A, type CropInput } from "./crop";
import type { CalcView, FieldView } from "./view";

export type OfferView = {
  label: string;
  head: string;
  fields: FieldView[];
  rows: [name: string, value: string][];
  note: string;
};

/** 밭떼기(평당) 값과 직접 캐서 바로 팔 때를 비교한다. 다음 수확 달의 예측이 없으면 null */
export function offerView(item: CropItem, market: Market, input: CropInput): OfferView | null {
  const onion = item === "onion";
  const facts = FACTS[item];
  const harvestYear = yearOf((market.future.findLast((p) => p.season !== "next") ?? market.future[0]).month);
  const harvests = market.future.filter(
    (p) => yearOf(p.month) === harvestYear && facts.harvestMonths.includes(monthOf(p.month)),
  );
  if (!harvests.length) return null;
  const harvest = harvests.find((p) => String(monthOf(p.month)) === input.harvest) ?? harvests[harvests.length - 1];

  const area = num(input.area);
  const average = (area / PYEONG_PER_10A) * facts.yield;
  const quantity = num(input.yield) || average;
  const offer = num(input.offer);
  const cost = num(input.offerCost);
  const mine = num(input.price);
  // 받는 값은 도매가가 움직이는 비율만큼 움직인다고 본다(수익 계산기와 같다).
  const ratio = mine ? mine / market.future[0].wholesale.mid : 1;
  const price = {
    mid: harvest.wholesale.mid * ratio,
    lo: harvest.wholesale.lo * ratio,
    hi: harvest.wholesale.hi * ratio,
  };
  const month = `${monthOf(harvest.month)}월`;

  const fields: FieldView[] = [
    { key: "offer", label: "밭떼기로 부른 값", unit: "원/평", value: input.offer, placeholder: "직접 입력" },
    {
      key: "offerCost",
      label: "직접 팔 때 드는 돈",
      unit: "원/kg",
      value: input.offerCost,
      placeholder: "몰라도 돼요",
      hint: "캐는 품삯, 망값, 운임, 시장 수수료를 더한 값",
    },
    { key: "area", label: "심은 땅 넓이", unit: "평", value: input.area },
    {
      key: "harvest",
      label: "수확할 때",
      value: String(monthOf(harvest.month)),
      options: harvests.map((p) => [String(monthOf(p.month)), `${harvestYear}년 ${monthOf(p.month)}월`]),
    },
    {
      key: "yield",
      label: "예상 수확량",
      unit: "kg",
      value: input.yield,
      placeholder: average ? fmt(average) : undefined,
      hint: "비우면 전국 평균",
    },
    {
      key: "price",
      label: onion ? "요즘 내가 받는 값" : "요즘 내가 받는 통마늘 값",
      unit: "원/kg",
      value: input.price,
      placeholder: onion ? "비우면 도매가" : "직접 입력",
      hint: onion ? "적으면 내 값에 맞춰 계산해요." : "처음 값은 2026년산이 창고에 들어간 평균 값이에요.",
    },
  ];
  const note = [
    `${month}에 캐서 바로 팔 때와 비교했어요.`,
    onion && !mine && "도매가는 중도매인이 파는 값이라 농가가 받는 값은 이보다 낮을 수 있어요.",
    !onion && "통마늘 도매가가 움직이는 비율만큼 받는 값도 움직인다고 봤어요.",
    "밭떼기 잔금을 늦게 받거나 못 받을 위험은 계산에 없어요.",
  ]
    .filter(Boolean)
    .join(" ");
  const blank = !offer
    ? "부른 값을 평당으로 적어 주세요"
    : !area
      ? "땅 넓이를 적어 주세요"
      : !onion && !mine
        ? "요즘 내가 받는 통마늘 값을 적어 주세요"
        : "";
  if (blank) return { label: "부른 값이 괜찮은지 비교해 드려요", head: blank, fields, rows: [], note };

  const total = offer * area;
  const offerPerKg = total / quantity;
  const rows: OfferView["rows"] = [
    ["밭떼기로 받는 돈", man(total)],
    [`${month} 예상 ${mine ? "받는 값" : "도매가"}`, `kg당 ${won(price.mid)} (${fmt(price.lo)}~${won(price.hi)})`],
  ];
  const label = `부른 값은 kg당 ${won(offerPerKg)}이에요`;

  // 드는 돈을 모르면 얼마까지 들어도 되는지를 알려 준다.
  if (!cost) {
    const room = (p: number) => p - offerPerKg;
    const head =
      room(price.mid) <= 0
        ? "부른 값이 예상 값보다 높아요"
        : `직접 팔 때 드는 돈이 kg당 ${won(room(price.mid))}을 넘으면 밭떼기가 나아요`;
    rows.push([
      "값이 낮게 나오면",
      room(price.lo) <= 0
        ? "드는 돈과 상관없이 밭떼기가 나아요"
        : `kg당 ${won(room(price.lo))}만 넘어도 밭떼기가 나아요`,
    ]);
    return { label, head, fields, rows, note };
  }

  const net = (p: number) => (p - cost) * quantity;
  const diff = net(price.mid) - total;
  const better = `${diff >= 0 ? "직접 파는" : "밭떼기"} 쪽이 ${man(Math.abs(diff))} 더 남아요`;
  const head =
    net(price.hi) <= total
      ? "값이 높게 나와도 밭떼기가 나아요"
      : net(price.lo) >= total
        ? "값이 낮게 나와도 직접 파는 쪽이 나아요"
        : `어느 쪽이 나을지 확실하지 않아요. 예상대로면 ${better}`;
  rows.push(
    ["직접 팔 때 (드는 돈을 뺀 금액)", man(net(price.mid))],
    ["값이 낮거나 높을 때", `${man(net(price.lo))} ~ ${man(net(price.hi))}`],
  );
  return { label, head, fields, rows, note };
}

/** 계산기 카드에 그리는 모양. 견줄 수확 달이 없으면 null */
export function offerCalc(item: CropItem, market: Market, input: CropInput): CalcView | null {
  const offer = offerView(item, market, input);
  if (!offer) return null;
  const [received, ...rows] = offer.rows;
  const byWholesale = item === "onion" && !num(input.price);
  return {
    title: "밭떼기로 부른 값, 괜찮을까?",
    question: CROP_QUESTION,
    choices: cropModes("offer", true),
    choiceName: "밭떼기 제안을 받음",
    label: offer.label,
    head: received && byWholesale ? `도매가로 치면, ${offer.head}` : offer.head,
    fields: offer.fields,
    moreFields: [],
    moreLabel: "",
    ready: Boolean(received),
    rows,
    last: { name: received?.[0] ?? "", value: received?.[1] ?? "", negative: false },
    note: offer.note,
  };
}
