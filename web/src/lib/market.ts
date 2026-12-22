import "server-only";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import livestock from "../../data/livestock.json";
import { LIVE_REASONS } from "./content";
import { parseCrop, type CropFiles } from "./parse-crop";
import { isCrop, ITEMS, type Item, type Market } from "./types";

const read = (name: string) => readFileSync(join(process.cwd(), "data", "crops", name), "utf8");
let files: CropFiles | undefined;

/** 빌드할 때 한 번 읽는다. 파일이 잘못되면 빌드가 멈춰서 틀린 화면이 나가지 않는다. */
export function getMarket(item: Item): Market {
  if (isCrop(item)) {
    files ??= {
      history: read("history.csv"),
      forecast: read("forecast.csv"),
      reasons: read("reasons.csv"),
      accuracy: read("accuracy.csv"),
      backtest: read("backtest.csv"),
    };
    return parseCrop(item, files);
  }
  const data = livestock[item];
  return {
    item,
    past: data.history.map(([month, wholesale, retail]) => ({
      month: String(month),
      wholesale: Number(wholesale),
      retail: Number(retail),
    })),
    future: data.forecast.map(([month, mid, lo, hi]) => ({
      month: String(month),
      wholesale: { mid: Number(mid), lo: Number(lo), hi: Number(hi) },
      retail: null,
      season: null,
    })),
    hold: data.hold,
    reasons: LIVE_REASONS[item],
    errorPct: null,
    scorecard: null,
    nextYearAverage: data.nextYearAverage,
  };
}

export const getMarkets = () =>
  Object.fromEntries(ITEMS.map((item) => [item, getMarket(item)])) as Record<Item, Market>;
