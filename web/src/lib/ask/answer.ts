import type { CropInput } from "../calc/crop";
import { cropView } from "../calc/crop";
import { liveView } from "../calc/view";
import { CUTS, CUTS_AS_OF, INFO, PRICE_NAME } from "../content";
import type { Inputs, Scope } from "../farm-inputs";
import { fmt, num, pct, won } from "../format";
import {
  isCrop,
  latestOf,
  monthOf,
  yearOf,
  type CropItem,
  type FuturePoint,
  type Item,
  type LiveItem,
  type Market,
  type Reason,
  type Role,
} from "../types";
import { applyToCrop, applyToLive, findChoice, type Ask, type Markets } from "./types";

export type AnswerRow = { name: string; value: string; note?: string };
export type Answer = {
  /** 어떻게 알아들었는지. 잘못 알아들으면 이용자가 바로 알 수 있게 답 위에 보인다. */
  heard: string;
  head: string;
  lines: string[];
  rows: AnswerRow[];
  note: string;
  follow: string[];
  /** "계산기에서 보기"를 누르면 채울 값 */
  apply: { item: Item; role: Role; scope: Scope; input: Inputs[Scope] } | null;
};

const plain = (answer: Partial<Answer> & Pick<Answer, "head">): Answer => ({
  heard: "",
  lines: [],
  rows: [],
  note: "",
  follow: [],
  apply: null,
  ...answer,
});
const monthName = (month: string) => `${yearOf(month)}년 ${monthOf(month)}월`;
const HOLD = "큰 가축 질병으로 예측을 잠시 멈췄어요. 예측이 다시 나오면 답할게요.";
const mean = (values: number[]) => values.reduce((sum, v) => sum + v, 0) / values.length;
const priceName = (item: Item) => PRICE_NAME[item].wholesale;
const errorNote = (market: Market) => `과거에 같은 방법으로 예측해 보니 도매가가 평균 ${market.errorPct}% 빗나갔어요.`;

export function answerAsk(ask: Ask, markets: Markets, inputs: Inputs): Answer {
  const market = markets[ask.item];
  switch (ask.topic) {
    case "price":
      return answerPrice(ask, market);
    case "why":
      return answerWhy(market);
    case "accuracy":
      return answerAccuracy(market);
    case "calc":
      return isCrop(ask.item) ? answerCrop(ask, ask.item, market, inputs) : answerLive(ask, ask.item, markets, inputs);
    case "unsupported":
      return plain({
        head: "양파, 마늘, 한우, 돼지만 답할 수 있어요",
        lines: ["다른 품목과 시세가 아닌 질문은 자료가 없어서 답하지 못해요."],
        follow: startersFor(ask.item, ask.role, market),
      });
    default:
      return plain({
        head: "질문을 알아듣지 못했어요",
        lines: ["품목과 알고 싶은 것을 함께 적어 주세요. 이렇게 물어보면 돼요."],
        follow: startersFor(ask.item, ask.role, market),
      });
  }
}

/** 예측이 있는 달 가운데 하나를 골라 묻는 말. 해가 바뀌어도 답할 수 있는 달만 권한다. */
function priceQuestion(market: Market) {
  const { month } = market.future[Math.min(8, market.future.length - 1)];
  return `${monthName(month)} ${INFO[market.item].name} 가격은?`;
}

export function startersFor(item: Item, role: Role, market: Market): string[] {
  const why = `${INFO[item].name} 가격은 왜 움직여요?`;
  if (role === "shop") {
    const cut = item === "pork" ? "삼겹살" : "등심";
    return [`${cut} 얼마에 팔까요?`, `${cut} 지금 살까 기다릴까?`, why];
  }
  const sell = { onion: "양파 5톤 언제 팔까요?", garlic: "마늘 3톤 언제 팔까요?" };
  return [isCrop(item) ? sell[item] : `${INFO[item].name} 언제 출하할까요?`, priceQuestion(market), why];
}

/** 값이 같은 달을 "12~3월"처럼 묶는다. */
function groupMonths(points: FuturePoint[]): AnswerRow[] {
  const groups: FuturePoint[][] = [];
  for (const p of points) {
    const last = groups.at(-1);
    const { mid, lo, hi } = p.wholesale;
    const same = last && last[0].wholesale;
    if (same && same.mid === mid && same.lo === lo && same.hi === hi) last.push(p);
    else groups.push([p]);
  }
  return groups.map((group) => {
    const from = group[0].month;
    const to = group[group.length - 1].month;
    const { mid, lo, hi } = group[0].wholesale;
    return {
      name:
        from === to
          ? monthName(from)
          : `${monthName(from)}~${yearOf(from) === yearOf(to) ? `${monthOf(to)}월` : monthName(to)}`,
      value: won(mid),
      note: `${fmt(lo)}~${fmt(hi)}원`,
    };
  });
}

function answerPrice(ask: Ask, market: Market): Answer {
  const { item } = market;
  const { name } = INFO[item];
  const now = latestOf(market);
  const follow = [`${name} 가격은 왜 움직여요?`, `${name} 예측은 얼마나 맞아요?`];
  const heard = `${name} ${priceName(item)}${ask.month ? ` · ${monthName(ask.month)}` : ""}`;
  const nowLine = `${monthName(now.month)}에는 ${won(now.wholesale)}이었어요.`;

  const cut = !isCrop(item) && ask.edits.i ? CUTS[item][Number(ask.edits.i)] : undefined;
  if (cut && (!ask.month || ask.month === now.month))
    return plain({
      heard: `${name} ${cut.name} · 소매가`,
      head: `요즘 ${cut.name} 소매가는 100g에 ${won(cut.price)}이에요`,
      lines: [
        `${CUTS_AS_OF} 전국 평균 소매가예요. 1년 전보다 ${pct(cut.price / cut.lastYear - 1)}예요.`,
        "소매가 예측은 아직 없어요.",
      ],
      follow,
    });

  if (ask.month) {
    const past = market.past.find((p) => p.month === ask.month);
    if (past)
      return plain({
        heard,
        head: `${monthName(past.month)} ${priceName(item)}는 kg당 ${won(past.wholesale)}이었어요`,
        lines: [
          ...(past === now ? [] : [`가장 최근인 ${nowLine}`]),
          ...(past.peeled ? [`깐마늘 도매가는 kg당 ${won(past.peeled)}이었어요.`] : []),
        ],
        follow,
      });
    const point = market.future.find((p) => p.month === ask.month);
    if (point && market.hold) return plain({ heard, head: "지금은 예측을 보류하고 있어요", lines: [HOLD, nowLine] });
    if (point) {
      const { mid, lo, hi } = point.wholesale;
      return plain({
        heard,
        head: `${monthName(point.month)} ${priceName(item)}는 kg당 ${won(mid)}으로 예상해요`,
        lines: [
          `낮으면 ${won(lo)}, 높으면 ${won(hi)}까지 볼 수 있어요.`,
          `${nowLine} 그때보다 ${pct(mid / now.wholesale - 1)}예요.`,
          ...(point.peeled ? [`깐마늘 도매가는 kg당 ${won(point.peeled.mid)}으로 예상해요.`] : []),
          ...(point.retail
            ? [
                `${PRICE_NAME[item].retail}는 ${isCrop(item) ? "kg당" : "100g당"} ${won(point.retail.mid)}으로 예상해요.`,
              ]
            : []),
        ],
        note: errorNote(market),
        follow,
      });
    }
    return plain({
      heard,
      head: `${monthName(ask.month)} 가격 자료는 없어요`,
      lines: [
        `${monthName(market.past[0].month)}부터 ${monthName(market.future[market.future.length - 1].month)}까지 답할 수 있어요.`,
      ],
      follow,
    });
  }

  if (market.hold) return plain({ heard, head: "지금은 예측을 보류하고 있어요", lines: [HOLD, nowLine] });
  const points = market.future;
  const low = points.reduce((a, b) => (b.wholesale.mid < a.wholesale.mid ? b : a));
  const high = points.reduce((a, b) => (b.wholesale.mid > a.wholesale.mid ? b : a));
  return plain({
    heard,
    head:
      low.wholesale.mid === high.wholesale.mid
        ? `${priceName(item)}는 kg당 ${won(low.wholesale.mid)}으로 예상해요`
        : `${priceName(item)}는 ${won(low.wholesale.mid)}(${monthName(low.month)})에서 ${won(high.wholesale.mid)}(${monthName(high.month)}) 사이로 예상해요`,
    lines: [nowLine, ...(now.peeled ? [`같은 달 깐마늘 도매가는 ${won(now.peeled)}이었어요.`] : [])],
    rows: groupMonths(points),
    note: `오른쪽은 낮거나 높을 때의 폭이에요. 단위는 kg당이에요. ${errorNote(market)}`,
    follow,
  });
}

/** 이유가 가격에 어떻게 이어지는지. [오를 때, 내릴 때] */
const WHY: [RegExp, string, string][] = [
  [
    /재고|쌓여/,
    "창고에 남은 물건이 적으면 시장에 나올 양도 줄어요.",
    "창고에 쌓인 물건이 많으면 언제든 시장에 풀릴 수 있어요.",
  ],
  [/수입/, "들어오는 수입산이 적으면 국산을 찾는 사람이 늘어요.", "수입산이 많이 들어오면 국산과 손님을 나눠 가져요."],
  [
    /생산량|키우는|농장|잡는/,
    "시장에 나오는 양이 줄면 사려는 사람끼리 값을 올리게 돼요.",
    "시장에 나오는 양이 늘면 팔리게 하려고 값을 내리게 돼요.",
  ],
];

function explain(reason: Reason) {
  if (reason.kind === "비슷") return "평소와 비슷해서 값을 크게 움직일 이유는 아니에요.";
  const found = WHY.find(([pattern]) => pattern.test(reason.text));
  return found ? found[reason.kind === "오를 이유" ? 1 : 2] : "";
}

function answerWhy(market: Market): Answer {
  const { item, reasons } = market;
  const { name, reasonSource } = INFO[item];
  const up = reasons.filter((r) => r.kind === "오를 이유").length;
  const down = reasons.filter((r) => r.kind === "내릴 이유").length;
  const next = mean(market.future.map((p) => p.wholesale.mid));
  const before = mean(market.past.slice(-12).map((p) => p.wholesale));
  return plain({
    heard: `${name} 가격이 오르내리는 이유`,
    head:
      up === down
        ? "오를 이유와 내릴 이유가 비슷하게 있어요"
        : up > down
          ? `오를 이유가 더 많아요 (오를 이유 ${up}개, 내릴 이유 ${down}개)`
          : `내릴 이유가 더 많아요 (내릴 이유 ${down}개, 오를 이유 ${up}개)`,
    lines: [
      market.hold
        ? HOLD
        : `앞으로 ${market.future.length}달의 예상 도매가는 평균 ${won(next)}으로, 지난 12달 평균 ${won(before)}보다 ${pct(next / before - 1)}예요.`,
    ],
    rows: reasons.map((r) => ({ name: r.kind, value: r.text, note: [explain(r), r.detail].filter(Boolean).join(" ") })),
    note: `이유가 많다고 꼭 그쪽으로 움직이는 것은 아니에요. 날씨나 정부 정책으로 달라질 수 있어요. 자료: ${reasonSource}`,
    follow: [priceQuestion(market), `${name} 예측은 얼마나 맞아요?`],
  });
}

function answerAccuracy(market: Market): Answer {
  const { name } = INFO[market.item];
  const heard = `${name} 예측이 얼마나 맞는지`;
  const follow = [`${name} 가격은 왜 움직여요?`];
  const example = market.future[market.future.length - 1].wholesale;
  return plain({
    heard,
    head: `도매가 예측은 평균 ${market.errorPct}% 빗나갔어요`,
    lines: [
      `과거 여러 해를 같은 방법으로 예측해 실제 값과 비교한 결과예요. 1,000원으로 예측했다면 ${fmt(market.errorPct * 10)}원쯤 다를 수 있다는 뜻이에요.`,
      `그래서 가격 하나보다 ${fmt(example.lo)}~${fmt(example.hi)}원 같은 폭을 함께 봐 주세요.`,
    ],
    follow,
  });
}

function heardCrop(name: string, input: CropInput, grow: boolean) {
  return [
    name,
    grow ? "심어서 키우는 중" : "수확해서 보관 중",
    grow && !input.yield && input.area ? `${input.area}평` : `${fmt(num(grow ? input.yield : input.qty))}kg`,
    grow && `${input.harvest}월 수확`,
    input.price && `받는 값 kg당 ${input.price}원`,
  ]
    .filter(Boolean)
    .join(" · ");
}

function answerCrop(ask: Ask, item: CropItem, market: Market, inputs: Inputs): Answer {
  const scope: Scope = `${item}-farm`;
  const { name } = INFO[item];
  const wanted = applyToCrop(inputs[scope], ask.edits);
  // 보관 중일 때 계산기는 달을 순서로 센다. "2월"을 그 순서로 바꾼다.
  const { months } = cropView(item, market, { ...wanted, sel: null });
  const asked = wanted.sel;
  const row = months?.rows.find((r) => r.name === `${asked}월`);
  const input: CropInput = { ...wanted, sel: row?.key ?? (wanted.mode === "stored" ? 0 : null) };
  const { view } = cropView(item, market, input);
  // 수확이 끝난 뒤에는 계산기가 "키우는 중"을 받지 않는다. 계산기가 실제로 고른 쪽을 따른다.
  const grow = view.choices.some((c) => c.id === "grow" && c.on);
  const heard = heardCrop(name, input, grow);
  const apply = { item, role: "farm" as const, scope, input };
  if (!view.ready || !months) return plain({ heard, head: view.head, apply });

  const last = months.rows[months.rows.length - 1].name;
  const [thisMonth] = market.future;
  const priceLine = input.price
    ? ""
    : `받는 값을 몰라서 ${grow ? "그 달의 도매가 예측값으로" : `${monthOf(thisMonth.month)}월 도매가 ${won(thisMonth.wholesale.mid)}으로`} 계산했어요. 농가가 받는 값은 이보다 낮을 수 있어요. "양파 5톤 kg당 900원"처럼 적으면 더 맞아요.`;
  const missing = asked && !row ? `${asked}월은 비교할 수 있는 달이 아니에요.` : "";
  const guessed =
    ask.edits.qty && !ask.edits.mode
      ? "이미 수확해서 보관 중이라고 봤어요. 아직 키우는 중이면 그렇게 적어 주세요."
      : "";
  return plain({
    heard,
    head: row || grow || months.rows.length < 2 ? view.head : `${view.head}. 언제가 나을지는 권하지 못해요`,
    lines: [
      missing,
      grow
        ? "아직 수확 전이라 언제 팔라고 권하지 않아요. 아래는 달마다 받을 돈을 미리 본 것이에요."
        : months.rows.length > 1
          ? `${market.future[0].season === "old" ? `${last}까지는 어느 달에 오를지 예측하기 어려워요.` : "언제 파는 게 나을지는 아직 시험하고 있어요."} 그래서 보관이 이득이 되는 값을 알려 드려요. 그 달에 이보다 비싸게 팔 수 있으면 보관한 쪽이 이득이에요.`
          : "",
      wanted.mode === "grow" && !grow ? "올해 수확이 끝나서 보관 중인 양으로 계산했어요." : guessed,
      priceLine,
    ].filter(Boolean),
    rows: months.rows
      .filter((r) => grow || r.key !== 0)
      .map((r) =>
        grow
          ? { name: r.name, value: r.value, note: r.spread }
          : { name: `${r.name}까지 보관하면`, value: `kg당 ${r.value} 넘어야 이득` },
      ),
    note: [
      `한 달 창고비와 줄어드는 양을 뺐어요. 운임, 수수료, 포장비는 빠져 있어요.`,
      grow && "오른쪽은 값이 낮거나 높을 때의 폭이에요.",
      item === "garlic" && "통마늘 도매가가 움직이는 비율만큼 받는 값도 움직인다고 봤어요.",
    ]
      .filter(Boolean)
      .join(" "),
    follow: [priceQuestion(market), `${name} 가격은 왜 움직여요?`],
    apply,
  });
}

function answerLive(ask: Ask, item: LiveItem, markets: Markets, inputs: Inputs): Answer {
  const { role } = ask;
  const choice = findChoice(item, role, markets, ask.choice);
  if (!choice) return answerAsk({ ...ask, topic: "unknown" }, markets, inputs);
  const scope: Scope = `${item}-${role}`;
  const input = applyToLive(inputs[scope], choice, ask.edits);
  const { view } = liveView(item, role, markets[item], input);
  const told = choice.fields.filter((f) => ask.edits[f.k]);
  const { name } = INFO[item];
  const valueOf = (key: string) => {
    const field = view.fields.find((f) => f.key === key);
    return field?.options?.find(([value]) => value === field.value)?.[1] ?? `${field?.value}${field?.unit ?? ""}`;
  };
  return plain({
    heard: [name, choice.t, ...told.map((f) => `${f.label} ${valueOf(f.k)}`)].join(" · "),
    head: view.head,
    lines: view.ready
      ? [
          ...(choice.id === "ship" ? [`${view.label}.`] : []),
          "말씀하지 않은 칸은 계산기에 적힌 값이나 전국 평균으로 계산했어요. 내 값으로 바꾸면 결과가 달라질 수 있어요.",
        ]
      : ["계산기에서 빈칸을 채우면 바로 계산해 드려요."],
    rows: view.ready ? [...view.rows, [view.last.name, view.last.value]].map(([n, value]) => ({ name: n, value })) : [],
    note: view.ready ? view.note : "",
    follow: [`${name} 가격은 왜 움직여요?`, priceQuestion(markets[item])],
    apply: { item, role, scope, input },
  });
}
