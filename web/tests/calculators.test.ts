import { describe, expect, it } from "vitest";
import { CROP_START, cropView, editCrop } from "@/lib/calc/crop";
import { editCurrent, editLive, EMPTY_LIVE, liveChoices, liveView } from "@/lib/calc/view";
import { restoreInput, START_INPUTS } from "@/lib/farm-inputs";
import { parseCrop, parseLive } from "@/lib/parse-crop";
import type { LiveItem, Market, Role } from "@/lib/types";

// 실제 예측이 바뀌어도 깨지지 않도록 시험용 가격을 따로 만든다.
const month = (i: number) => `${2025 + Math.floor(i / 12)}-${String((i % 12) + 1).padStart(2, "0")}`;
const cropFiles = (() => {
  const history = Array.from({ length: 23 }, (_, i) => `${month(i)},onion,1000,2000`);
  const forecast = Array.from({ length: 13 }, (_, i) => {
    const m = i === 0 ? 12 : i;
    const [season, mid] = i < 4 ? ["old", 1000] : m < 7 && i > 0 ? ["early", 1200] : ["main", 1500];
    return ["wholesale", "retail"].map(
      (market) => `onion,${market},${month(23 + i)},${season},${mid},${Number(mid) * 0.8},${Number(mid) * 1.2}`,
    );
  }).flat();
  return {
    history: ["month,item,wholesale,retail", ...history].join("\n"),
    forecast: ["item,market,month,season,mid,low,high", ...forecast].join("\n"),
    reasons: "item,reason,change_pct,direction,in_price\nonion,예상 생산량(최근 5년 평균 대비),-10.9,오를 이유,True",
    accuracy: "item,market,season,model\nonion,wholesale,all,21.3",
    backtest: "item,target_year,month,h,actual,model\nonion,2026,2026-01,2,1000,900",
  };
})();
const onion = parseCrop("onion", cropFiles);

const live = (item: LiveItem, price: number): Market => ({
  item,
  past: Array.from({ length: 23 }, (_, i) => ({ month: month(i), wholesale: price, retail: 100 })),
  future: Array.from({ length: 13 }, (_, i) => ({
    month: month(23 + i),
    wholesale: { mid: price, lo: price * 0.9, hi: price * 1.1 },
    retail: null,
    season: null,
  })),
  hold: false,
  reasons: [],
  errorPct: 8,
  scorecard: null,
});

function answer(market: Market, role: Role, pick: string, edits: Record<string, string>) {
  const item = market.item as LiveItem;
  const choice = liveChoices(item, role, market).find((c) => c.id === pick)!;
  const input = Object.entries(edits).reduce((old, [key, text]) => editLive(old, choice, key, text), {
    ...EMPTY_LIVE,
    pick,
  });
  return { input, ...liveView(item, role, market, input) };
}

describe("예측 파일 읽기", () => {
  it("한우·돼지 파일은 철 구분 없이 읽는다", () => {
    const files = {
      history: [
        "month,item,wholesale,retail",
        ...Array.from({ length: 23 }, (_, i) => `${month(i)},beef,24000,11900`),
      ].join("\n"),
      forecast:
        "item,market,month,mid,low,high\nbeef,wholesale,2026-12,24000,22800,25200\nbeef,retail,2026-12,11800,11300,12400",
      accuracy: "item,market,lead,model\nbeef,wholesale,1-3,3.2\nbeef,wholesale,all,6.3",
    };
    const market = parseLive("beef", files, false, []);
    expect(market.errorPct).toBe(6.3);
    expect(market.future[0]).toEqual({
      month: "2026-12",
      wholesale: { mid: 24000, lo: 22800, hi: 25200 },
      retail: { mid: 11800, lo: 11300, hi: 12400 },
      season: null,
    });
  });

  it("마늘은 통마늘 도매가를 앞에 두고 깐마늘은 따로 둔다", () => {
    const swap = (text: string) => text.replaceAll("onion", "garlic").replaceAll("early", "main");
    const past = Array.from({ length: 23 }, (_, i) => `${month(i)},garlic,9000,11000,5900`);
    const files = {
      ...cropFiles,
      reasons: swap(cropFiles.reasons),
      history: ["month,item,wholesale,retail,bulb", ...past].join("\n"),
      forecast: [
        ...swap(cropFiles.forecast).split("\n"),
        ...Array.from({ length: 13 }, (_, i) => `garlic,bulb,${month(23 + i)},main,5900,5000,7000`),
      ].join("\n"),
      accuracy: "item,market,season,model\ngarlic,wholesale,all,8.3\ngarlic,bulb,all,10.1",
      backtest: "item,target_year,month,h,actual,model\ngarlic,2026,2026-01,2,1000,900",
    };
    const market = parseCrop("garlic", files);
    expect(market.past[0]).toMatchObject({ wholesale: 5900, peeled: 9000, retail: 11000 });
    expect(market.future[0]).toMatchObject({ wholesale: { mid: 5900 }, peeled: { mid: 1000 } });
    expect(market.errorPct).toBe(10.1);
    const noBulb = files.forecast.replaceAll(/\ngarlic,bulb.*/g, "");
    expect(() => parseCrop("garlic", { ...files, forecast: noBulb })).toThrow();
  });

  it("이유와 오차를 화면 글로 바꾼다", () => {
    expect(onion.reasons[0]).toEqual({
      kind: "오를 이유",
      text: "예상 생산량이 최근 5년 평균보다 10.9% 적어요",
      detail: "예측 가격에 넣었어요",
    });
    expect(onion.errorPct).toBe(21.3);
  });

  it.each([
    ["빠진 달", { forecast: cropFiles.forecast.replaceAll(/onion,\w+,2027-03.*\n/g, "") }, /다음 달/],
    ["뒤집힌 범위", { forecast: cropFiles.forecast.replace("1000,800,1200", "1000,1100,1200") }, /범위/],
    ["빈 가격", { history: cropFiles.history.replace("1000,2000", ",2000") }, /가격이 잘못/],
    ["없는 칸", { accuracy: "item,market\nonion,wholesale" }, /칸이 없어요/],
  ])("%s이 있으면 멈춘다", (_, broken, message) => {
    expect(() => parseCrop("onion", { ...cropFiles, ...broken })).toThrow(message);
  });
});

describe("양파 계산기", () => {
  const input = { ...CROP_START.onion, area: "302.5", yield: "1,000", loss: "10", cost: "10" };

  it("창고비와 줄어드는 양을 빼고 파는 달을 비교한다", () => {
    const { view, months } = cropView("onion", onion, { ...input, harvest: "7", sel: 9 });
    // 7월 1,000kg × 1,500원. 9월은 810kg × 1,500원 − 10원 × 1,000kg × 2달
    expect(view.rows[0]).toEqual(["7월 수확 때 팔면", "150만 원"]);
    expect(view.last).toMatchObject({ name: "9월에 팔면 (-31만 원)", value: "120만 원", negative: true });
    expect(months?.rows.map((r) => r.name)).toEqual(["7월", "8월", "9월", "10월", "11월", "12월"]);
  });

  it("조생종은 6월까지만 비교한다", () => {
    const { months } = cropView("onion", onion, { ...input, harvest: "4" });
    expect(months?.rows.map((r) => r.name)).toEqual(["4월", "5월", "6월"]);
  });

  it("보관 중이면 묵은 저장분 달의 손익분기를 보여 준다", () => {
    const { view, months } = cropView("onion", onion, { ...input, mode: "stored", qty: "1,000" });
    expect(months?.rows.map((r) => r.name)).toEqual(["지금", "1월", "2월", "3월"]);
    // (1,000kg × 1,000원 + 10,000원) ÷ 900kg
    expect(view.head).toBe("1월에 kg당 1,122원 넘어야 이득이에요");
  });

  it("수확이 끝나면 이듬해까지 보관 중인 것만 계산한다", () => {
    const season = (p: { month: string }) => (p.month > "2027-12" ? ("next" as const) : ("main" as const));
    const future = Array.from({ length: 8 }, (_, i) => ({ ...onion.future[0], month: month(31 + i) }));
    const market = { ...onion, future: future.map((p) => ({ ...p, season: season(p) })) };
    const { view, months } = cropView("onion", market, { ...input, mode: "grow", qty: "1,000" });
    expect(view.choices.map((c) => c.id)).toEqual(["stored"]);
    expect(months?.rows.map((r) => r.name)).toEqual(["지금", "9월", "10월", "11월", "12월", "1월", "2월", "3월"]);
  });

  it("예시 값인지, 도매가로 계산했는지 알린다", () => {
    const first = cropView("onion", onion, CROP_START.onion).view;
    expect(first.example).toContain("1,000평");
    expect(first.head).toContain("도매가로 쳐서");
    expect(first.range).toMatch(/낮으면 .+, 높으면 .+/);
    const mine = cropView("onion", onion, { ...CROP_START.onion, area: "500", price: "900" }).view;
    expect(mine.example).toBeUndefined();
    expect(mine.head).not.toContain("도매가로");
  });

  it("지금 값은 지난달 평균이 아니라 이번 달 값으로 계산한다", () => {
    const [first, ...rest] = onion.future;
    const market = { ...onion, future: [{ ...first, wholesale: { mid: 1100, lo: 900, hi: 1300 } }, ...rest] };
    const { view } = cropView("onion", market, { ...input, mode: "stored", qty: "1,000", sel: 0 });
    expect(view.last.value).toBe("110만 원");
  });

  it("넓이가 비면 계산하지 않는다", () => {
    const { view, months } = cropView("onion", onion, { ...input, area: "", yield: "" });
    expect(view.ready).toBe(false);
    expect(months).toBeNull();
  });

  it("수확 달을 바꾸면 고른 판매 달을 처음으로 돌린다", () => {
    expect(editCrop({ ...input, sel: 12 }, "harvest", "4").sel).toBeNull();
    expect(editCrop(input, "area", "12a34").area).toBe("1,234");
  });
});

describe("한우·돼지와 정육점 계산기", () => {
  it("더 키울 때의 차이를 계산한다", () => {
    const { view } = answer(live("beef", 20000), "farm", "ship", { n: "1", m: "1", w: "400", g: "10", c: "150,000" });
    // 10kg × 20,000원 − 150,000원
    expect(view.last).toEqual({ name: "더 키웠을 때 차이", value: "+5만 원", negative: false });
  });

  describe("출하 시기 견주기", () => {
    /** 앞으로의 값을 달마다 정한 시세. 나머지 달은 마지막 값과 같다. */
    const priced = (item: LiveItem, now: number, mids: number[], spread = 0.01): Market => {
      const market = live(item, now);
      const future = market.future.map((f, i) => {
        const mid = mids[Math.min(i, mids.length - 1)];
        return { ...f, wholesale: { mid, lo: mid * (1 - spread), hi: mid * (1 + spread) } };
      });
      return { ...market, future };
    };
    const beef = { n: "1", w: "400", g: "0", c: "0" };

    it("고른 때와 상관없이 가장 나은 때를 말하고, 모두 견준 목록을 보여 준다", () => {
      // 12월, 1월, 2월, 3월부터
      const market = priced("beef", 20000, [20000, 20500, 24000, 21000]);
      const { view, months } = answer(market, "farm", "ship", { ...beef, m: "1" });
      expect(view.head).toBe("2월 출하가 가장 나아요");
      expect(months?.rows.map((r) => r.name)).toEqual(["지금", "1월", "2월", "3월", "4월", "5월"].concat("6월"));
      expect(months?.rows.find((r) => r.on)?.name).toBe("1월");
      expect(months?.rows[2].diff).toBe("+160만 원");
    });

    it("차이가 작고 범위 안에서 갈리면 비슷하다고 말한다", () => {
      const { view } = answer(priced("beef", 20000, [20100], 0.05), "farm", "ship", beef);
      expect(view.head).toBe("지금과 1월 출하가 비슷해요");
    });

    it("돼지는 1+등급 무게를 넘는 때를 추천하지 않는다", () => {
      // 값이 크게 올라도 2주 뒤부터는 도체가 93kg을 넘는다.
      const market = priced("pork", 5000, [5000, 9000]);
      const { view, months } = answer(market, "farm", "ship", {});
      expect(view.head).toMatch(/지금|1주 뒤/);
      expect(months?.rows.filter((r) => r.spread === "등급 하락 위험").map((r) => r.name)).toEqual([
        "2주 뒤",
        "3주 뒤",
        "4주 뒤",
        "6주 뒤",
        "8주 뒤",
      ]);
    });

    it("팔 때 값은 지금 값과 같은 비율로 따라가다가, 직접 적으면 그 값을 쓴다", () => {
      const market = priced("beef", 20000, [22000]);
      const field = (edits: Record<string, string>) =>
        answer(market, "farm", "ship", edits).view.fields.find((f) => f.key === "f")!.value;
      expect(field({ s: "10,000" })).toBe("11,000");
      expect(field({ s: "10,000", f: "12,000" })).toBe("12,000");
      // 더 키울 기간을 바꾸면 그달의 예측으로 돌아간다.
      expect(field({ f: "12,000", m: "3" })).toBe("22,000");
      expect(answer(market, "farm", "ship", { ...beef, f: "21,000" }).view.last.value).toBe("+40만 원");
    });

    it("범위가 손해에서 이득까지 걸치면 부호를 그대로 둔다", () => {
      const { view } = answer(priced("beef", 20000, [20100], 0.05), "farm", "ship", beef);
      expect(view.rows.find(([name]) => name === "값이 낮거나 높을 때")?.[1]).toMatch(/^-.+ ~ \+.+만 원$/);
    });

    it("오늘 날짜를 알면 몇 주 뒤가 어느 달인지 맞게 센다", () => {
      const label = (today?: string) =>
        answer({ ...priced("pork", 5000, [5000]), today }, "farm", "ship", {}).view.fields.find((f) => f.key === "m")!
          .options![0][1];
      expect(label("2026-12-10")).toBe("1주 더 (12월 출하)");
      expect(label("2026-12-30")).toBe("1주 더 (1월 출하)");
    });
  });

  it("자료가 없는 필수 칸이 비면 계산하지 않는다", () => {
    const { view } = answer(live("pork", 5000), "farm", "buy", {});
    expect(view.ready).toBe(false);
    expect(view.head).toBe("출하까지 한 마리 비용 칸을 채워 주세요");
  });

  it("손실과 마진율로 판매가를 정한다", () => {
    const { view } = answer(live("beef", 20000), "shop", "price", { p: "50,000", l: "20", g: "50" });
    // 50,000 ÷ 0.8 ÷ 0.5 = 125,000원/kg
    expect(view.last.value).toBe("12,500원");
  });

  it("손해는 부호 대신 말로 알린다", () => {
    const { view } = answer(live("beef", 20000), "farm", "ship", { n: "1", m: "1", w: "400", g: "10", c: "250,000" });
    expect(view.last).toEqual({ name: "더 키웠을 때 차이", value: "5만 원 손해", negative: true });
  });

  it("고르지 않았으면 바로 계산되는 질문부터 보여 주고, 값을 고쳐도 다른 질문으로 넘어가지 않는다", () => {
    // 예측 보류면 앞의 세 질문은 멈추고, 암소 질문은 빈칸이 있어 다섯째 질문이 먼저 나온다.
    const market = { ...live("beef", 20000), hold: true };
    const { view } = liveView("beef", "farm", market, EMPTY_LIVE);
    expect(view.choices.find((c) => c.on)?.id).toBe("herd");
    expect(view.example).toContain("5마리를");
    const input = editCurrent("beef", "farm", market, EMPTY_LIVE, "n", "");
    expect(liveView("beef", "farm", market, input).view.choices.find((c) => c.on)?.id).toBe("herd");
  });

  describe("지금 살까 기다릴까", () => {
    // 낙찰가가 앞으로 20% 오른다고 예측한 때
    const rising = (item: LiveItem): Market => {
      const market = live(item, 5000);
      return { ...market, future: market.future.map((f) => ({ ...f, wholesale: { mid: 6000, lo: 5500, hi: 6500 } })) };
    };
    const wait = (item: LiveItem, i: string, m = "1") =>
      answer(rising(item), "shop", "wait", { i, m, p: "10,000", q: "100" }).view;

    it("돼지는 부위마다 다른 비율로 움직인다", () => {
      // 100만 원 × 1.2^0.63, 1.2^0.034, 1.2^0.756
      expect(wait("pork", "0").rows[1]).toEqual(["1월에 사면", "112만 원"]);
      expect(wait("pork", "3").rows[1]).toEqual(["1월에 사면", "101만 원"]);
      expect(wait("pork", "0", "3").rows[1]).toEqual(["3월에 사면", "115만 원"]);
    });

    it("낙찰가를 거의 안 따르는 부위도 과거 오차만큼 범위를 보여 준다", () => {
      // 100.6만 원 × e^±0.107
      expect(wait("pork", "3").rows[2][1]).toBe("90만 원~112만 원");
    });

    it("한우는 낙찰가와 같은 비율로 움직인다", () => {
      expect(
        wait("beef", "0")
          .rows.slice(1)
          .map((r) => r[1]),
      ).toEqual(["120만 원", "110만 원~130만 원"]);
    });
  });

  it("비어 있는 필수 칸을 모두 표시한다", () => {
    const { view, overview } = answer(live("pork", 5000), "farm", "cow", {});
    expect(view.fields.filter((f) => f.missing).map((f) => f.key)).toEqual(["b", "p", "c"]);
    expect(overview.filter((c) => c.ready).map((c) => c.id)).toEqual(["ship"]);
  });

  it("이용 허락을 확인하지 못한 값은 빈칸으로 두고 직접 적게 한다", () => {
    const { view } = answer(live("pork", 5000), "shop", "wait", {});
    expect(view.head).toBe("지금 매입가 칸을 채워 주세요");
    expect(view.fields.find((f) => f.key === "p")).toMatchObject({
      value: "",
      placeholder: "직접 입력",
      missing: true,
    });
  });

  it("부위를 바꾸면 직접 적은 매입가를 지운다", () => {
    const { input } = answer(live("beef", 20000), "shop", "price", { p: "1", i: "2" });
    expect(input.vals.price).toEqual({ i: "2" });
  });

  it("예측 보류면 앞날 가격이 필요한 계산을 멈춘다", () => {
    const { view, overview } = answer({ ...live("beef", 20000), hold: true }, "farm", "ship", {});
    expect(view.label).toBe("예측 보류");
    expect(overview.find((c) => c.id === "herd")?.label).not.toBe("예측 보류");
  });
});

describe("저장한 농장 정보 되살리기", () => {
  it("저장한 그대로 돌아온다", () => {
    const crop = { ...CROP_START.onion, area: "500", sel: 9 };
    expect(restoreInput("onion-farm", JSON.parse(JSON.stringify(crop)))).toEqual(crop);
    const beef = { pick: "ship", vals: { ship: { n: "7" } } };
    expect(restoreInput("beef-farm", beef)).toEqual(beef);
  });

  it("모양이 다르면 처음 값을 쓴다", () => {
    expect(restoreInput("onion-farm", { mode: "x", area: 3, extra: "y", sel: "1" })).toEqual(
      START_INPUTS["onion-farm"],
    );
    expect(restoreInput("beef-farm", { pick: 1, vals: { ship: { n: 7 }, buy: "x" } })).toEqual({
      pick: "",
      vals: { ship: {} },
    });
    expect(restoreInput("beef-farm", null)).toBeNull();
  });
});
