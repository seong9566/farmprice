// `farmprice forecast`가 만든 결과를 웹이 읽는 data/crops/로 옮긴다.
// 사용법: npm run data:sync -- <결과 폴더> [연도]
import { mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const [source, yearArg] = process.argv.slice(2);
if (!source) {
  console.error("사용법: npm run data:sync -- <결과 폴더> [연도]");
  process.exit(1);
}

const years = readdirSync(source)
  .map((name) => name.match(/^forecast_(\d{4})\.csv$/)?.[1])
  .filter(Boolean)
  .sort();
const year = yearArg ?? years.at(-1);
if (!year) {
  console.error(`${source}에 forecast_YYYY.csv가 없어요.`);
  process.exit(1);
}

const read = (name) => readFileSync(join(source, name), "utf8").replace(/^\uFEFF/, "");
const files = {
  "forecast.csv": read(`forecast_${year}.csv`),
  "reasons.csv": read(`reasons_${year}.csv`),
  "accuracy.csv": read(`accuracy_${year}.csv`),
};

// 저장소가 공개라 화면에 쓰는 칸만 옮긴다.
const [header, ...rows] = read("monthly_panel.csv").trim().split(/\r?\n/);
const columns = header.split(",");
const keep = ["month", "item", "wholesale", "retail"].map((name) => {
  const index = columns.indexOf(name);
  if (index < 0) throw new Error(`monthly_panel.csv에 ${name} 칸이 없어요.`);
  return index;
});
const firstForecastMonth = files["forecast.csv"]
  .trim()
  .split(/\r?\n/)
  .slice(1)
  .map((row) => row.split(",")[2])
  .sort()[0];
const history = rows
  .map((row) => keep.map((index) => row.split(",")[index]))
  .filter(([month, , wholesale, retail]) => month >= "2024-01" && month < firstForecastMonth && wholesale && retail);
files["history.csv"] =
  [["month", "item", "wholesale", "retail"], ...history].map((row) => row.join(",")).join("\n") + "\n";

// 예측 성적표: 도매가를 해마다 같은 철에 예측했다고 치고 실제 값과 비교한 것
const [testHead, ...tests] = read(`backtest_${year}.csv`).trim().split(/\r?\n/);
const testColumns = testHead.split(",");
const scoreKeep = ["item", "target_year", "month", "h", "actual", "model"];
const scoreIndex = [...scoreKeep, "market"].map((name) => {
  const index = testColumns.indexOf(name);
  if (index < 0) throw new Error(`backtest_${year}.csv에 ${name} 칸이 없어요.`);
  return index;
});
const scores = tests
  .map((row) => scoreIndex.map((index) => row.split(",")[index]))
  .filter((cells) => cells.at(-1) === "wholesale")
  .map((cells) => cells.slice(0, -1).join(","));
files["backtest.csv"] = [scoreKeep.join(","), ...scores].join("\n") + "\n";

const target = join(import.meta.dirname, "..", "data", "crops");
mkdirSync(target, { recursive: true });
for (const [name, text] of Object.entries(files)) writeFileSync(join(target, name), text);
console.log(`${year}년 예측을 옮겼어요. 지난 가격 ${history.length}행, 첫 예측 달 ${firstForecastMonth}`);
