import { INFO } from "@/lib/content";
import { fmt } from "@/lib/format";
import type { Market } from "@/lib/types";
import { Card, CardDescription, CardTitle } from "./ui/card";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow, TableRowName } from "./ui/table";

/** 예측 성적표: 지난 해들을 같은 방법으로 예측했다면 얼마나 맞았는지 */
export function ScorecardCard({ market }: { market: Market }) {
  const { scorecard, errorPct, item } = market;
  if (!scorecard) return null;
  const { madeIn, years } = scorecard;
  const worst = Math.max(...years.map((y) => y.errorPct));
  const when = madeIn === 12 ? "전해 12월 초" : `그해 ${madeIn}월 초`;
  return (
    <Card>
      <CardTitle>예측 성적표</CardTitle>
      <CardDescription className="mt-1 mb-2">
        지금 방법으로 {when}에 예측했다면 {item === "garlic" ? "통마늘" : INFO[item].name} 도매가가 얼마나 맞았을지 지난
        가격으로 시험한 결과예요. 평균 {errorPct}% 빗나갔어요.
      </CardDescription>
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead>해</TableHead>
            <TableHead>예측 평균</TableHead>
            <TableHead>실제 평균</TableHead>
            <TableHead className="w-[42%]">달마다 빗나간 정도</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {years.map((y) => (
            <TableRow key={y.year}>
              <TableRowName>
                {y.year}년{y.lastMonth < 12 && ` (${y.lastMonth}월까지)`}
              </TableRowName>
              <TableCell>{fmt(y.predicted)}</TableCell>
              <TableCell className="font-bold">{fmt(y.actual)}</TableCell>
              <TableCell>
                <span className="flex items-center justify-end gap-3">
                  <span aria-hidden className="h-3 min-w-0 flex-1">
                    <span
                      className="block h-3 rounded-r bg-[#c9c9c9]"
                      style={{ width: `${((y.errorPct / worst) * 100).toFixed(1)}%` }}
                    />
                  </span>
                  <span className="w-12 flex-none font-semibold">{y.errorPct.toFixed(1)}%</span>
                </span>
              </TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
      <CardDescription className="mt-3">
        오른 달과 내린 달이 섞이면 한 해 평균은 비슷해도 달마다는 많이 빗나가요. 그때 실제로 공개했던 예측은 아니에요.
        여러 방법을 같은 기간으로 견주어 골랐기 때문에 앞으로는 더 빗나갈 수 있어요. 가격 단위는 원/kg이에요.
      </CardDescription>
    </Card>
  );
}
