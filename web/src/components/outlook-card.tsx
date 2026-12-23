import { fmt } from "@/lib/format";
import { outlookRows, PORK_OUTLOOK } from "@/lib/outlook";
import { monthOf, yearOf, type Market } from "@/lib/types";
import { Card, CardDescription, CardTitle } from "./ui/card";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow, TableRowName } from "./ui/table";

const range = (r: { lo: number; hi: number }) => `${fmt(r.lo)}~${fmt(r.hi)}`;

/** 우리 예측과 농업관측센터 전망을 나란히 보여 준다. 견줄 달이 남아 있지 않으면 숨긴다. */
export function OutlookCard({ market }: { market: Market }) {
  const rows = outlookRows(market);
  if (!rows.length) return null;
  return (
    <Card>
      <CardTitle>농업관측센터 전망과 나란히 보기</CardTitle>
      <CardDescription className="mt-1 mb-2">
        돼지 도매가를 따로 내다본 두 값이에요. 단위는 원/kg이고, 둘 다 제주는 뺐어요.
      </CardDescription>
      <Table>
        <TableHeader>
          <TableRow>
            {["달", "팜프라이스 예측", "범위", "농업관측센터 전망"].map((name) => (
              <TableHead key={name}>{name}</TableHead>
            ))}
          </TableRow>
        </TableHeader>
        <TableBody>
          {rows.map(({ month, ours, theirs }) => (
            <TableRow key={month}>
              <TableRowName>
                {yearOf(month)}년 {monthOf(month)}월
              </TableRowName>
              <TableCell className="font-bold">{fmt(ours.mid)}</TableCell>
              <TableCell className="text-muted-foreground">{range(ours)}</TableCell>
              <TableCell className="font-bold">{range(theirs)}</TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
      <CardDescription className="border-t pt-3">
        농업관측센터 전망은 참고로만 보여 드리고, 팜프라이스 예측에는 넣지 않았어요.
        <br />
        자료:{" "}
        <a
          href={PORK_OUTLOOK.url}
          target="_blank"
          rel="noopener noreferrer"
          className="underline underline-offset-2 hover:text-primary"
        >
          {PORK_OUTLOOK.source}
        </a>
      </CardDescription>
    </Card>
  );
}
