import { clamp, cleanNumber, fmt, man, num, sign, won } from "../format";
import { monthOf, yearOf, type CropItem, type FuturePoint, type Market, type Range } from "../types";
import type { CalcView, FieldView } from "./view";

/** 양파·마늘 계산기에 적힌 글자. sel은 고른 판매 달(null이면 처음 값) */
export type CropInput = {
  /** 키우는 중, 보관 중, 밭떼기 제안을 받음 */
  mode: "grow" | "stored" | "offer";
  area: string;
  seed: string;
  unit: "plant" | "seed";
  harvest: string;
  yield: string;
  qty: string;
  price: string;
  costMode: "kg" | "rent";
  cost: string;
  rent: string;
  rentArea: string;
  loss: string;
  /** 밭떼기로 부른 값(평당)과, 직접 캐서 팔 때 드는 돈(kg당) */
  offer: string;
  offerCost: string;
  sel: number | null;
};

export const CROP_START: Record<CropItem, CropInput> = {
  onion: {
    mode: "grow",
    area: "1,000",
    seed: "",
    unit: "plant",
    harvest: "6",
    yield: "",
    qty: "10,000",
    price: "",
    costMode: "kg",
    cost: "10",
    rent: "",
    rentArea: "",
    loss: "",
    offer: "",
    offerCost: "",
    sel: null,
  },
  garlic: {
    mode: "grow",
    area: "1,000",
    seed: "",
    unit: "plant",
    harvest: "6",
    yield: "",
    qty: "5,000",
    price: "4,700",
    costMode: "kg",
    cost: "10",
    rent: "",
    rentArea: "",
    loss: "",
    offer: "",
    offerCost: "",
    sel: null,
  },
};

/** 10a당 생산량은 2023~2025년 전국 평균(kg), 손실은 한 달에 줄어드는 비율(%) */
export const FACTS: Record<CropItem, { yield: number; loss: number; harvestMonths: number[] }> = {
  onion: { yield: 6594.9, loss: 2.8, harvestMonths: [4, 5, 6, 7] },
  garlic: { yield: 1287.6, loss: 1.7, harvestMonths: [6, 7] },
};
/** 10a = 302.5평 */
export const PYEONG_PER_10A = 302.5;
/** 10a에 보통 심는 양 [적게, 많이] */
const SEED_PER_10A = {
  plant: { range: [33000, 33000], unit: "주" },
  seed: { range: [6, 8], unit: "dL" },
  garlic: { range: [210, 260], unit: "kg" },
};

export type MonthRow = {
  key: number;
  name: string;
  /** 견주는 기준일 뿐 고를 수 없는 줄 */
  fixed?: boolean;
  on: boolean;
  value: string;
  diff: string;
  tone: "base" | "plain" | "up" | "down";
  spread: string;
  /** 막대 길이 0~100 */
  width: number;
};
export type MonthList = { title: string; note: string; rows: MonthRow[] };
export type CropView = { view: CalcView; months: MonthList | null };

/** 계산기 맨 위에서 고르는 상황. 수확할 달의 예측이 없으면 보관 중인 것만 계산한다. */
export function cropModes(mode: CropInput["mode"], canGrow: boolean) {
  const list: [CropInput["mode"], string][] = [
    ...((canGrow ? [["grow", "심어서 키우는 중"]] : []) as [CropInput["mode"], string][]),
    ["stored", "수확해서 보관 중"],
    ...((canGrow ? [["offer", "밭떼기 제안을 받음"]] : []) as [CropInput["mode"], string][]),
  ];
  return list.map(([id, t]) => ({ id: id as string, t, on: id === mode }));
}
export const CROP_QUESTION = "지금 어떤 상황이세요?";

type Step = { n: number; key: number; name: string; price: Range };

/** 수확 뒤 팔 수 있는 달. 조생종은 저장이 짧아 6월까지만 본다. */
function growSteps(future: FuturePoint[], harvest: FuturePoint) {
  const year = yearOf(harvest.month);
  const from = monthOf(harvest.month);
  const early = harvest.season === "early" && from < 6;
  const steps = future
    .filter((p) => yearOf(p.month) === year && monthOf(p.month) >= from && monthOf(p.month) <= (early ? 6 : 12))
    .map((p): Step => ({
      n: monthOf(p.month) - from,
      key: monthOf(p.month),
      name: `${monthOf(p.month)}월`,
      price: p.wholesale,
    }));
  return { steps, early };
}

/** 창고에 있는 것을 팔 수 있는 달. 햇작물이 나오기 전에는 묵은 저장분, 나온 뒤에는 햇작물을 본다. */
function storedSteps(future: FuturePoint[], now: number): Step[] {
  const kind = future[0].season;
  const cut = kind === "old" || kind === "early" ? future.findIndex((p) => p.season !== kind) : -1;
  return [
    { n: 0, key: 0, name: "지금", price: { mid: now, lo: now, hi: now } },
    ...future
      .slice(1, cut < 0 ? undefined : Math.max(cut, 1))
      .map((p, i): Step => ({ n: i + 1, key: i + 1, name: `${monthOf(p.month)}월`, price: p.wholesale })),
  ];
}

export function cropView(item: CropItem, market: Market, input: CropInput): CropView {
  const onion = item === "onion";
  const facts = FACTS[item];
  // 지금 값은 지난달 평균이 아니라 이번 달 값이다.
  const now = market.future[0].wholesale.mid;
  const harvestYear = yearOf((market.future.findLast((p) => p.season !== "next") ?? market.future[0]).month);
  const harvests = facts.harvestMonths.flatMap((m) => {
    const point = market.future.find((p) => yearOf(p.month) === harvestYear && monthOf(p.month) === m);
    return point ? [{ m, point }] : [];
  });
  // 올해 수확이 끝나면 다음 해 예측이 나올 때까지 보관 중인 것만 계산한다.
  const grow = input.mode !== "stored" && harvests.length > 0;
  const harvest = harvests.find(({ m }) => String(m) === input.harvest) ?? harvests[harvests.length - 1];

  // 심은 양과 수확량
  const area10 = num(input.area) / PYEONG_PER_10A;
  const averageYield = area10 * facts.yield;
  const quantity = grow ? num(input.yield) || averageYield : num(input.qty);
  const planting = SEED_PER_10A[onion ? input.unit : "garlic"];
  const [low, high] = planting.range.map((per) => per * area10);
  const seed = num(input.seed);
  const usualAmount = low === high ? `약 ${fmt(Math.round(low / 1000) * 1000)}` : `${fmt(low)}~${fmt(high)}`;
  const usual = area10 ? `이 넓이면 보통 ${usualAmount}${planting.unit}를 심어요.` : "땅 넓이를 먼저 적어 주세요.";
  const seedOff = Boolean(area10 && seed && (seed < low * 0.9 || seed > high * 1.1));

  // 파는 달마다 받는 돈. 받는 값은 도매가가 움직이는 비율만큼 움직인다고 본다.
  const mine = num(input.price);
  /** 받는 값을 몰라 도매가 그대로 계산하는 때 */
  const bare = onion && !mine;
  const ratio = mine ? mine / now : 1;
  const needPrice = !onion && !mine;
  const { steps, early } =
    grow && harvest
      ? growSteps(market.future, harvest.point)
      : { steps: storedSteps(market.future, now), early: false };
  const loss = input.loss === "" ? facts.loss : clamp(parseFloat(input.loss) || 0, 0, 100);
  const perKg = input.costMode === "kg";
  const rent = num(input.rent) * num(input.rentArea);
  const monthCost = perKg ? num(input.cost) * quantity : rent;
  const all = steps.map((step) => {
    const q = quantity * Math.pow(1 - loss / 100, step.n);
    const cost = monthCost * step.n;
    const net = (price: number) => price * ratio * q - cost;
    return {
      ...step,
      q,
      cost,
      unitPrice: step.price.mid * ratio,
      net: net(step.price.mid),
      low: net(step.price.lo),
      high: net(step.price.hi),
    };
  });
  const base = all[0];
  const current = all.find((c) => c.key === input.sel) ?? (grow ? base : (all[1] ?? base));
  const breakEven = (c: (typeof all)[number]) => (c.q ? (base.net + c.cost) / c.q : 0);
  const diff = current.net - base.net;
  const isBase = current === base;
  const baseName = grow ? `${base.key}월 수확 때` : "지금";

  let head: string;
  if (needPrice) head = "요즘 받는 값을 적어 주세요";
  else if (!quantity) head = grow ? "땅 넓이를 적어 주세요" : "보관 중인 양을 적어 주세요";
  else if (grow)
    head = `${isBase ? baseName : `${current.name}에`} 팔면 ${bare ? "도매가로 쳐서 " : ""}${man(current.net)} 예상이에요`;
  else if (isBase) head = bare ? `지금 팔면 도매가로 쳐서 ${man(base.net)}이에요` : `지금 팔면 ${man(base.net)} 받아요`;
  else head = `${current.name}에 kg당 ${won(breakEven(current))} 넘어야 이득이에요`;

  // 입력칸
  const priceField: FieldView = {
    key: "price",
    label: onion ? "요즘 내가 받는 값" : "요즘 내가 받는 통마늘 값",
    unit: "원/kg",
    value: input.price,
    placeholder: onion ? "비우면 도매가" : undefined,
    hint: onion
      ? "도매가는 중도매인이 파는 값이라, 농가가 받는 값은 더 낮을 수 있어요. 받는 값을 적으면 더 정확해요."
      : "처음 값은 2026년산이 창고에 들어간 평균 값이에요.",
    wide: true,
  };
  const growFields: FieldView[] = [
    {
      key: "area",
      label: "심은 땅 넓이",
      unit: "평",
      value: input.area,
      hint: area10 ? `약 ${fmt(area10 * 1000)}㎡` : undefined,
    },
    {
      key: "harvest",
      label: "수확할 때",
      value: String(harvest?.m ?? ""),
      options: harvests.map(({ m }) => [String(m), `${harvestYear}년 ${m}월`]),
    },
    {
      key: "seed",
      label: "심은 양 (확인용)",
      unit: planting.unit,
      value: input.seed,
      hint: seedOff ? `${usual} 넓이가 맞는지 확인해 주세요.` : `${usual} 금액 계산에는 쓰지 않아요.`,
      warn: seedOff,
      wide: !onion,
    },
    ...(onion
      ? [
          {
            key: "unit",
            label: "심은 것",
            value: input.unit,
            options: [
              ["plant", "모종"],
              ["seed", "씨앗"],
            ] as [string, string][],
          },
        ]
      : []),
  ];
  const stepText = (c: (typeof all)[number]) =>
    c === base ? (grow ? `${c.name} (바로)` : "지금") : `${c.name} (${c.n}개월 보관)`;
  const fields: FieldView[] = [
    priceField,
    ...(grow
      ? growFields
      : [{ key: "qty", label: "보관 중인 양", unit: "kg", value: input.qty, wide: true } satisfies FieldView]),
    {
      key: "sel",
      label: "언제 팔까",
      value: String(current.key),
      options: all.map((c) => [String(c.key), stepText(c)]),
    },
    perKg
      ? {
          key: "cost",
          label: "한 달 창고비",
          unit: "원/kg",
          value: input.cost,
          placeholder: "0",
          hint: "빌린 창고는 보통 6~13원",
        }
      : {
          key: "rentTotal",
          label: "한 달 창고비",
          unit: "원",
          value: rent ? fmt(rent) : "",
          placeholder: "아래에 적어 주세요",
          hint: rent && quantity ? `kg당 ${(rent / quantity).toFixed(1)}원` : undefined,
          readOnly: true,
        },
  ];
  const moreFields: FieldView[] = [
    {
      key: "costMode",
      label: "창고비 적는 방법",
      value: input.costMode,
      options: [
        ["kg", "kg당으로"],
        ["rent", "평당 임대료로"],
      ],
      wide: !perKg,
    },
    ...(perKg
      ? []
      : [
          { key: "rent", label: "평당 한 달 임대료", unit: "원", value: input.rent, placeholder: "예: 30,000" },
          { key: "rentArea", label: "빌린 창고 넓이", unit: "평", value: input.rentArea },
        ]),
    { key: "loss", label: "한 달에 줄어드는 양", unit: "%", value: input.loss, placeholder: String(facts.loss) },
    ...(grow
      ? [
          {
            key: "yield",
            label: "예상 수확량",
            unit: "kg",
            value: input.yield,
            placeholder: averageYield ? fmt(averageYield) : undefined,
            hint: "비우면 전국 평균",
          },
        ]
      : []),
  ];

  const start = CROP_START[item];
  const untouched = grow ? input.area === start.area && !input.yield : input.qty === start.qty;
  const example = !untouched
    ? undefined
    : grow
      ? `땅 ${start.area}평을 넣어 본 결과예요. 내 땅 넓이로 바꿔 주세요.`
      : `${start.qty}kg을 넣어 본 결과예요. 내가 보관한 양으로 바꿔 주세요.`;

  const noCost = !monthCost;
  const spreadNote = isBase
    ? ""
    : `${grow ? `${base.key}월 값은 그대로이고 ${current.name} 값만 ` : "값이 "}낮게 나오면 ${sign(current.low - base.net)}, 높게 나오면 ${sign(current.high - base.net)}이에요.`;
  const adviceNote = grow
    ? "수확 전 미리 보기라 언제 팔지는 권하지 않아요. 수확한 뒤 그때 가격으로 다시 계산해 보세요."
    : market.future[0].season === "old"
      ? `${all[all.length - 1].name}까지는 어느 달에 오를지 예측하기 어려워 판매 시점을 권하지 않아요.`
      : "언제 팔지는 아직 권하지 않아요.";
  const ready = !needPrice && quantity > 0;

  const view: CalcView = {
    title: "출하와 보관 수익 계산기",
    question: CROP_QUESTION,
    choices: cropModes(grow ? "grow" : "stored", harvests.length > 0),
    choiceName: grow ? "심어서 키우는 중" : "수확해서 보관 중",
    label: quantity
      ? `${grow ? "예상 수확량" : "보관 중인 양"} ${fmt(quantity)}kg 기준${grow ? ", 수확 전 미리 보기" : ""}${noCost ? ", 창고비 미포함" : ""}`
      : "아직 계산할 수 없어요",
    head,
    fields,
    moreFields,
    moreLabel: grow ? "수확량, 손실, 창고 임대료도 직접 적기" : "손실, 창고 임대료도 직접 적기",
    ready,
    example,
    range: grow && ready ? `값이 낮으면 ${man(current.low)}, 높으면 ${man(current.high)}이에요.` : undefined,
    rows: isBase
      ? [
          ["kg당 가격", won(base.unitPrice)],
          ["팔 수 있는 양", `${fmt(base.q)}kg`],
        ]
      : [
          [`${baseName} 팔면`, man(base.net)],
          ["줄어든 뒤 팔 양", `${fmt(current.q)}kg`],
          ["창고비", noCost ? "미포함" : man(current.cost)],
          ["이 값을 넘어야 이득", `${won(breakEven(current))}/kg`],
        ],
    last: {
      name: isBase
        ? `${baseName} ${bare ? "도매가로 친 금액" : "팔아 받는 돈"}`
        : `${current.name}에 팔면 (${sign(diff)})`,
      value: man(current.net),
      negative: diff < 0,
      sub: "운임, 수수료, 포장비를 빼기 전 금액이에요",
    },
    note: [
      spreadNote,
      adviceNote,
      early && "일찍 캐는 조생종은 6월까지만 비교했어요.",
      !onion && "통마늘 도매가가 움직이는 비율만큼 받는 값도 움직인다고 봤어요.",
      "운임, 수수료, 포장비는 빠져 있어요.",
    ]
      .filter(Boolean)
      .join(" "),
  };
  if (!ready) return { view, months: null };

  const top = Math.max(1, ...all.map((c) => (grow ? c.net : breakEven(c))));
  return {
    view,
    months: {
      title: grow ? `파는 달마다 ${bare ? "도매가로 친" : "예상"} 금액 (미리 보기)` : "보관이 이득이 되는 kg당 가격",
      note: grow
        ? "창고비와 줄어드는 양을 뺀 금액이에요. 맨 오른쪽은 값이 낮거나 높을 때의 폭이에요. 달을 누르면 계산기가 바뀌어요."
        : "그 달의 실제 값이 이보다 비싸면 보관한 쪽이 이득이에요.",
      rows: all.map((c) => {
        const change = c.net - base.net;
        return {
          key: c.key,
          name: c.name,
          on: c === current,
          value: grow ? man(c.net) : won(breakEven(c)),
          diff: c === base ? "기준" : grow ? sign(change) : `+${won(breakEven(c) - base.unitPrice)}`,
          tone: c === base ? "base" : !grow ? "plain" : change >= 0 ? "up" : "down",
          spread: grow ? `${fmt(c.low / 1e4)}~${fmt(c.high / 1e4)}만` : "",
          width: clamp(((grow ? c.net : breakEven(c)) / top) * 100, 0, 100),
        };
      }),
    },
  };
}

const NUMBER_KEYS = [
  "area",
  "seed",
  "yield",
  "qty",
  "price",
  "cost",
  "rent",
  "rentArea",
  "offer",
  "offerCost",
] as const;

export function editCrop(input: CropInput, key: string, text: string): CropInput {
  if ((NUMBER_KEYS as readonly string[]).includes(key)) return { ...input, [key]: cleanNumber(text) };
  switch (key) {
    case "mode":
      return text === "grow" || text === "stored" || text === "offer" ? { ...input, mode: text, sel: null } : input;
    case "harvest":
      return { ...input, harvest: text, sel: null };
    case "unit":
      return text === "plant" || text === "seed" ? { ...input, unit: text, seed: "" } : input;
    case "costMode":
      return text === "kg" || text === "rent" ? { ...input, costMode: text } : input;
    case "loss":
      return { ...input, loss: text.replace(/[^0-9.]/g, "") };
    case "sel":
      return { ...input, sel: Number(text) };
    default:
      return input;
  }
}
