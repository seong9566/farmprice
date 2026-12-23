import "server-only";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { HOLD, LIVE_REASONS } from "./content";
import type { Fruit, FruitMarket } from "./fruit";
import { parseFruit } from "./parse-fruit";
import { parseCrop, parseLive, type CropFiles, type LiveFiles } from "./parse-crop";
import { isCrop, ITEMS, type Item, type Market } from "./types";

const read = (folder: string, name: string) => readFileSync(join(process.cwd(), "data", folder, name), "utf8");
const readPrices = (folder: string) => ({
  history: read(folder, "history.csv"),
  forecast: read(folder, "forecast.csv"),
  accuracy: read(folder, "accuracy.csv"),
});
let crops: CropFiles | undefined;
let live: LiveFiles | undefined;

/** 빌드할 때 한 번 읽는다. 파일이 잘못되면 빌드가 멈춰서 틀린 화면이 나가지 않는다. */
export function getMarket(item: Item): Market {
  if (isCrop(item)) {
    crops ??= {
      ...readPrices("crops"),
      reasons: read("crops", "reasons.csv"),
      backtest: read("crops", "backtest.csv"),
    };
    return parseCrop(item, crops);
  }
  live ??= readPrices("livestock");
  return parseLive(item, live, HOLD[item], LIVE_REASONS[item]);
}

export const getFruitMarket = (item: Fruit): FruitMarket =>
  parseFruit(item, {
    history: read("fruit", "history.csv"),
    forecast: read("fruit", "forecast.csv"),
    backtest: read("fruit", "backtest.csv"),
    supply: read("fruit", "supply.csv"),
  });

export const getMarkets = () =>
  Object.fromEntries(ITEMS.map((item) => [item, getMarket(item)])) as Record<Item, Market>;
