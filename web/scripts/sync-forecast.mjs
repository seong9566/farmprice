// `farmprice forecast`, `farmprice livestock`, `farmprice refresh-fruit`이 만든 결과를 웹이 읽는
// data/crops/, data/livestock/, data/fruit/으로 옮긴다. 있는 것만 옮긴다.
// 사용법: npm run data:sync -- <결과 폴더> [연도]
import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const [source, yearArg] = process.argv.slice(2);
if (!source) {
  console.error("사용법: npm run data:sync -- <결과 폴더> [연도]");
  process.exit(1);
}

const latest = (prefix) =>
  readdirSync(source)
    .map((name) => name.match(new RegExp(`^${prefix}_(\\d{4})\\.csv$`))?.[1])
    .filter((year) => year && (!yearArg || year === yearArg))
    .sort()
    .at(-1);
const read = (name) => readFileSync(join(source, name), "utf8").replace(/^\uFEFF/, "");

// 저장소가 공개라 화면에 쓰는 칸만 옮긴다.
const firstMonth = (forecast) => {
  const [head, ...rows] = forecast.trim().split(/\r?\n/);
  const index = head.split(",").indexOf("month");
  return rows.map((row) => row.split(",")[index]).sort()[0];
};
function pastPrices(name, forecast) {
  const [header, ...rows] = read(name).trim().split(/\r?\n/);
  const columns = header.split(",");
  // bulb는 통마늘 도매가로 마늘에만 값이 있다.
  const names = [
    "month",
    "item",
    "wholesale",
    "retail",
    ...["bulb", "bulb_carried"].filter((column) => columns.includes(column)),
  ];
  const keep = names.map((column) => {
    const index = columns.indexOf(column);
    if (index < 0) throw new Error(`${name}에 ${column} 칸이 없어요.`);
    return index;
  });
  const first = firstMonth(forecast);
  const past = rows
    .map((row) => keep.map((index) => row.split(",")[index]))
    .filter(([month, , wholesale, retail]) => month >= "2024-01" && month < first && wholesale && retail);
  return [names, ...past].map((row) => row.join(",")).join("\n") + "\n";
}
function save(folder, files) {
  const target = join(import.meta.dirname, "..", "data", folder);
  mkdirSync(target, { recursive: true });
  for (const [name, text] of Object.entries(files)) writeFileSync(join(target, name), text);
}

const year = latest("forecast");
if (year) {
  const files = {
    "forecast.csv": read(`forecast_${year}.csv`),
    "reasons.csv": read(`reasons_${year}.csv`),
    "accuracy.csv": read(`accuracy_${year}.csv`),
  };

  // 예측 성적표: 도매가(마늘은 통마늘 도매가)를 해마다 같은 철에 예측했다고 치고 실제 값과 비교한 것
  const [testHead, ...tests] = read(`backtest_${year}.csv`).trim().split(/\r?\n/);
  const testColumns = testHead.split(",");
  const scoreKeep = ["item", "market", "target_year", "month", "h", "actual", "model"];
  const scoreIndex = scoreKeep.map((name) => {
    const index = testColumns.indexOf(name);
    if (index < 0) throw new Error(`backtest_${year}.csv에 ${name} 칸이 없어요.`);
    return index;
  });
  const scores = tests
    .map((row) => scoreIndex.map((index) => row.split(",")[index]))
    .filter(([item, market]) => market === (item === "garlic" ? "bulb" : "wholesale"))
    .map((cells) => cells.join(","));
  files["backtest.csv"] = [scoreKeep.join(","), ...scores].join("\n") + "\n";

  files["history.csv"] = pastPrices("monthly_panel.csv", files["forecast.csv"]);
  save("crops", files);
  console.log(`${year}년 양파·마늘 예측을 옮겼어요. 첫 예측 달 ${firstMonth(files["forecast.csv"])}`);
}

const liveYear = latest("livestock_forecast");
if (liveYear) {
  const forecast = read(`livestock_forecast_${liveYear}.csv`);
  save("livestock", {
    "forecast.csv": forecast,
    "accuracy.csv": read(`livestock_accuracy_${liveYear}.csv`),
    "history.csv": pastPrices("livestock_panel.csv", forecast),
  });
  console.log(`한우·돼지 예측을 옮겼어요. 첫 예측 달 ${firstMonth(forecast)}`);
}

const fruit = existsSync(join(source, "fruit_forecast.csv"));
if (fruit) {
  const names = ["history", "forecast", "backtest", "supply"];
  save("fruit", Object.fromEntries(names.map((name) => [`${name}.csv`, read(`fruit_${name}.csv`)])));
  console.log(`사과·배 예측을 옮겼어요. 첫 예측 달 ${firstMonth(read("fruit_forecast.csv"))}`);
}

if (!year && !liveYear && !fruit) {
  console.error(`${source}에 forecast_YYYY.csv, livestock_forecast_YYYY.csv, fruit_forecast.csv가 모두 없어요.`);
  process.exit(1);
}
