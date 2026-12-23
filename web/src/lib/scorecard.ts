import { monthOf, yearOf, type Scorecard } from "./types";

type Row = { year: number; month: string; ahead: number; actual: number; model: number };

const mean = (values: number[]) => values.reduce((a, b) => a + b, 0) / values.length;

/** 해마다 묶는다. 예측 오차(accuracy.csv)와 같게, 예측한 해의 1월부터만 센다. */
export function toScorecard(rows: Row[]): Scorecard | null {
  const counted = rows.filter((row) => yearOf(row.month) >= row.year);
  if (!counted.length) return null;
  const years = [...new Set(counted.map((row) => row.year))].sort((a, b) => b - a);
  const { month, ahead } = counted[0];
  return {
    // ahead달 앞선 달의 가격까지 알고, 그 다음 달 초에 예측했다.
    madeIn: ((monthOf(month) - ahead + 12) % 12) + 1,
    years: years.map((year) => {
      const mine = counted.filter((row) => row.year === year).sort((a, b) => a.month.localeCompare(b.month));
      return {
        year,
        months: mine.length,
        lastMonth: monthOf(mine[mine.length - 1].month),
        actual: mean(mine.map((row) => row.actual)),
        predicted: mean(mine.map((row) => row.model)),
        errorPct: mean(mine.map((row) => Math.abs(row.model / row.actual - 1) * 100)),
      };
    }),
  };
}
