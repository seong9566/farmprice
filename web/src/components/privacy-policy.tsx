import Link from "next/link";
import { PlainPage } from "@/components/plain-page";
import { KEEP_FROM } from "@/lib/keep";
import { LISTEN_FROM } from "@/lib/listen";
import { AI, OPERATOR } from "@/lib/site";

const inKorean = (date: string) => {
  const [year, month, day] = date.split("-").map(Number);
  return `${year}년 ${month}월 ${day}일`;
};
const KEEP_DATE = inKorean(KEEP_FROM);
const LISTEN_DATE = inKorean(LISTEN_FROM);

type Props = {
  /** true면 AI 상담을 켠 뒤의 처리방침, false면 그 전의 처리방침 */
  ai: boolean;
  /** 계산기 값을 브라우저에 남기기 전의 처리방침이면 그 시행일 */
  past?: string;
  /** 방문 수를 세고 의견을 받기 전의 처리방침 */
  beforeListen?: boolean;
};

export function PrivacyPolicy({ ai, past, beforeListen = false }: Props) {
  const listen = !past && !beforeListen;
  const oldDate = past ?? (beforeListen ? KEEP_DATE : undefined);
  // 회사 이름은 법에서 요구하는 4번 표의 "받는 회사와 연락처" 줄에만 적는다. 이전 처리방침은 그때 쓴 말 그대로 둔다.
  const host = past ? "Vercel" : "이 회사";
  return (
    <PlainPage title={oldDate ? `이전 개인정보 처리방침 (${oldDate} 시행)` : "개인정보 처리방침"}>
      <div className="flex flex-col gap-9 text-base leading-7 text-[#333333]">
        <p>
          팜프라이스(운영자 <Fill value={OPERATOR.name} label="운영자 이름" />
          )는 농산물·축산물 시세 예측과 계산기를 보여 주는 웹사이트예요. 시세와 계산기는 로그인하지 않아도 쓸 수 있어요.
          「개인정보 보호법」 제30조에 따라 어떤 정보를 왜 다루는지 알려 드려요.
        </p>
        {!ai && listen && <Upcoming />}

        <Section title="1. 다루는 정보와 목적, 보관 기간">
          <Table
            head={["언제", "정보", "목적", "보관 기간"]}
            rows={[
              [
                "카카오로 로그인할 때",
                "카카오 회원번호, 닉네임, 프로필 사진, 이메일(동의한 경우)",
                "본인 확인과 로그인 유지. 이메일과 프로필 사진은 로그인 도구가 함께 받아 보관하며, 연락이나 광고에 쓰지 않아요.",
                "회원 탈퇴할 때까지",
              ],
              [
                "“내 농장(가게) 정보 저장”을 누를 때",
                "계산기에 적은 값(면적, 마릿수, 비용, 받는 값 등)",
                "다음에 다시 불러오기",
                "직접 지우거나 회원 탈퇴할 때까지",
              ],
              [
                "로그인해서 쓰는 동안 자동으로",
                "접속 IP 주소, 브라우저 종류, 로그인·이용 시각",
                "로그인 유지, 오류 확인, 부정 이용 막기",
                "로그인 기록은 로그아웃하거나 탈퇴할 때까지, 서버 기록은 1일",
              ],
              ...(ai
                ? [
                    [
                      "AI 시세 상담에 질문할 때",
                      "질문 글, 보고 있는 품목, 바로 앞 질문에서 알아들은 내용(품목, 양, 달 등), 접속 IP 주소",
                      "질문 알아듣기. IP 주소는 짧은 시간에 너무 많이 묻는 것을 막는 데만 써요.",
                      `팜프라이스는 저장하지 않아요. IP 주소는 서버 메모리에 잠시만 두고, ${past ? "Anthropic" : "AI 회사"}의 보관 기간은 4번에 있어요.`,
                    ],
                  ]
                : []),
              [
                "사이트를 열 때 자동으로",
                "접속 IP 주소, 브라우저 종류, 접속 시각",
                "화면 전송, 오류 확인, 공격 막기",
                `화면을 전송하는 ${past ? "Vercel" : "회사"}의 보관 기준에 따름`,
              ],
              ...(listen
                ? [
                    [
                      `화면을 볼 때 자동으로 (${LISTEN_DATE}부터)`,
                      "본 화면의 주소와 시각, 들어오기 전 사이트, 나라와 도시, 기기·브라우저 종류. 쿠키를 쓰지 않고 IP 주소도 남기지 않아요.",
                      "방문 수 세기. 어떤 화면이 필요한지 알아보는 데만 써요.",
                      "같은 사람을 두 번 세지 않으려고 만든 구분값은 24시간 뒤 지워져요. 누구인지 알 수 없는 방문 기록은 화면을 전송하는 회사의 보관 기준에 따름",
                    ],
                    [
                      `“의견 보내기”를 누를 때 (${LISTEN_DATE}부터)`,
                      "고른 답, 적은 글, 보고 있던 화면. 누가 보냈는지는 저장하지 않아요.",
                      "무엇을 고치고 더할지 정하기",
                      "받은 날부터 1년. 보낼 때 생기는 서버 기록(접속 IP 주소)은 1일",
                    ],
                  ]
                : []),
            ]}
          />
          <p>
            로그인과 저장{ai && ", AI 상담"}에 필요한 정보는 이용자가 요청한 서비스를 제공하려고 다뤄요(「개인정보
            보호법」 제15조 제1항 제4호). 접속 기록은 사이트를 안전하게 운영하려고 다뤄요(같은 항 제6호). 주민등록번호나
            건강 정보 같은 민감한 정보는 받지 않아요.
          </p>
          <p>
            저장을 누르지 않은 계산 값은 서버로 보내지 않아요.{" "}
            {ai &&
              "다만 상담 질문에 직접 적은 값은 질문과 함께 보내요. 질문에는 이름이나 전화번호를 적지 말아 주세요. "}{" "}
            {listen &&
              "방문 기록과 의견은 누구의 것인지 알 수 없어서, 하나를 골라 보여 드리거나 지워 드릴 수 없어요. 의견에도 이름이나 전화번호를 적지 말아 주세요. "}
            만 14세 미만은 로그인하지 말아 주세요. 만 14세 미만의 계정인 것을 알게 되면 바로 지워요.
          </p>
        </Section>

        <Section title="2. 정보를 지우는 방법">
          <p>
            보관 기간이 끝나면 바로 지워요. <Go href="/account">내 계정</Go>에서 회원 탈퇴를 하면 계정과 저장한
            농장·가게 정보가 데이터베이스에서 되살릴 수 없게 지워져요. 종이 문서는 만들지 않아요.
          </p>
        </Section>

        <Section title="3. 다른 곳에 주는지">
          <p>개인정보를 다른 회사나 사람에게 팔거나 주지 않아요. 법에 따라 제출해야 할 때만 예외예요.</p>
        </Section>

        <Section title="4. 일을 맡긴 회사와 국외 이전">
          <p>
            사이트를 운영하려고 아래 회사의 서비스를 써요. 데이터베이스는{" "}
            <Fill value={OPERATOR.databaseRegion} label="데이터베이스 위치" />에 있지만, 회사가 외국에 있어 정보가
            국외로 옮겨질 수 있어요. 「개인정보 보호법」 제28조의8 제1항 제3호에 따라 알려 드려요.
          </p>
          <Table
            head={
              past
                ? ["", "Supabase", "Vercel", ...(ai ? ["Anthropic"] : [])]
                : ["", "로그인과 저장", "화면 전송", ...(ai ? ["AI 상담"] : [])]
            }
            rows={[
              [
                "받는 회사와 연락처",
                "Supabase Pte. Ltd. (privacy@supabase.com)",
                "Vercel Inc. (privacy@vercel.com)",
                ...(ai ? ["Anthropic, PBC (privacy@anthropic.com)"] : []),
              ],
              [
                "맡긴 일",
                `로그인 처리, 회원·농장 정보${listen ? "와 의견" : ""} 보관`,
                `웹사이트 화면 전송${listen ? ", 방문 수 세기" : ""}`,
                ...(ai ? ["AI 상담 질문 알아듣기"] : []),
              ],
              [
                "옮겨지는 정보",
                `1번 표의 로그인 정보, 저장한 값, 로그인 이용 기록${listen ? ", 보낸 의견" : ""}`,
                `사이트를 열 때 생기는 접속 기록${listen ? "과 1번 표의 방문 기록" : ""}`,
                ...(ai
                  ? ["질문 글, 보고 있는 품목, 바로 앞 질문에서 알아들은 내용. IP 주소와 회원 정보는 보내지 않아요."]
                  : []),
              ],
              [
                "나라",
                "싱가포르, 미국(지원과 운영에 필요할 때), 유럽연합(서버 기록 보관)",
                `미국과 ${past ? "Vercel이" : "이 회사가"} 서버를 두는 나라`,
                ...(ai ? ["미국"] : []),
              ],
              [
                "때와 방법",
                `로그인하거나 저장할 때${listen ? ", 의견을 보낼 때" : ""} 암호화된 통신으로 전송`,
                "사이트를 열 때 암호화된 통신으로 전송",
                ...(ai ? ["질문을 보낼 때 암호화된 통신으로 전송"] : []),
              ],
              [
                "보관 기간",
                "1번 표와 같음",
                `${host}의 보관 기준에 따름`,
                ...(ai
                  ? [
                      "받은 날부터 30일 안에 지워요. 이용 정책을 어긴 것으로 표시된 글은 최대 2년까지 보관할 수 있어요. AI 학습에는 쓰지 않아요.",
                    ]
                  : []),
              ],
              [
                "원하지 않을 때",
                `로그인하지 않으면 돼요. 저장 기능만 쓸 수 없어요.${listen ? " 의견은 보내지 않으면 돼요." : ""}`,
                `화면을 보내는 데 꼭 필요해서, 원하지 않으면 사이트를 쓸 수 없어요.${listen ? " 방문 수는 브라우저 설정에서 ‘추적 안 함’을 켜면 세지 않아요." : ""}`,
                ...(ai ? ["질문을 보내지 않으면 돼요. 시세와 계산기는 그대로 쓸 수 있어요."] : []),
              ],
            ]}
          />
        </Section>

        <Section title="5. 이용자의 권리">
          <p>
            내 정보를 보고, 고치고, 지우고, 처리를 멈춰 달라고 할 수 있어요. 농장·가게 정보는 계산기 화면에서 직접
            고치거나 지울 수 있고, 계정은 <Go href="/account">내 계정</Go>에서 지울 수 있어요. 다른 요청은 아래 연락처로
            보내 주시면 10일 안에 답해 드려요. 대리인이 요청할 수도 있고, 이때는 위임장을 확인해요.
          </p>
        </Section>

        <Section title="6. 브라우저에 남기는 정보">
          <p>
            광고나 방문 분석용 쿠키는 쓰지 않아요. 로그인 상태와 담아 둔 계산 결과(최대 5개)는 이용자의 브라우저
            저장소에만 두고, 로그인하러 카카오에 다녀오는 동안 적던 값을 잠시 맡아 둬요. 로그아웃하면 지워지고, 브라우저
            설정에서 사이트 데이터를 지우거나 저장을 막을 수도 있어요. 막으면 로그인과 계산 결과 담기를 쓸 수 없어요.
          </p>
          {!past && (
            <p>
              {KEEP_DATE}부터는 계산기에 적은 값과 마지막에 본 화면도 이용자의 브라우저 저장소에 남겨, 다시 열었을 때
              보여 드려요. 이 값은 서버로 보내지 않고, 로그아웃하면 지워져요. 로그인하지 않았다면 브라우저 설정에서
              사이트 데이터를 지우면 돼요. 여럿이 쓰는 컴퓨터에서는 쓰고 난 뒤 지워 주세요.
            </p>
          )}
        </Section>

        <Section title="7. 안전하게 지키는 방법">
          <p>
            사이트와 데이터베이스 사이의 통신을 암호화하고, 저장한 정보는 데이터베이스의 접근 규칙으로 다른 이용자가 볼
            수 없게 막아요. 관리 화면에는 운영자만 들어갈 수 있어요.
          </p>
        </Section>

        <Section title="8. 개인정보 보호책임자와 문의">
          <p>
            보호책임자: <Fill value={OPERATOR.name} label="운영자 이름" />
            <br />
            연락처: <Fill value={OPERATOR.contact} label="연락처" />
          </p>
          <p>개인정보 침해 상담이나 신고는 아래 기관에도 할 수 있어요.</p>
          <ul className="list-disc pl-5">
            <li>개인정보 침해신고센터: 국번 없이 118, privacy.kisa.or.kr</li>
            <li>개인정보 분쟁조정위원회: 1833-6972, www.kopico.go.kr</li>
            <li>경찰청 사이버범죄 신고시스템: 국번 없이 182, ecrm.police.go.kr</li>
          </ul>
        </Section>

        <Section title="9. 바뀔 때">
          <p>
            내용이 바뀌면 시행하기 전에 이 화면에 알리고, 이전 처리방침도 함께 볼 수 있게 둘게요.
            <br />
            시행일: <Fill value={ai ? AI.startDate : OPERATOR.effectiveDate} label="시행일" />
            {listen && (
              <>
                <br />
                바뀌는 점: {LISTEN_DATE}부터 쿠키 없이 방문 수를 세고 이름 없는 의견을 받는 내용을 1번과 4번에 더했어요.{" "}
                <Go href="/privacy/before-listen">바뀌기 전 처리방침 보기</Go>
              </>
            )}
            {!past && (
              <>
                <br />
                바뀌는 점: {KEEP_DATE}부터 계산기에 적은 값과 마지막에 본 화면을 브라우저에 남기는 내용을 6번에
                더했어요. <Go href="/privacy/before-keep">바뀌기 전 처리방침 보기</Go>
              </>
            )}
            {ai && (
              <>
                <br />
                바뀐 점: AI 시세 상담을 시작하면서 질문 글을 {past ? "Anthropic" : "외국 AI 회사"}에 맡기는 내용을 1번과
                4번에 더했어요. <Go href="/privacy/2026-12-22">이전 처리방침 보기</Go>
              </>
            )}
          </p>
        </Section>
      </div>
    </PlainPage>
  );
}

function Upcoming() {
  return (
    <aside className="rounded-lg bg-accent px-5 py-4">
      <h2 className="text-base font-bold text-foreground">곧 바뀌는 내용</h2>
      <p>
        AI 시세 상담을 시작하면, 상담에 적은 질문 글을 미국 회사 Anthropic, PBC에 보내 질문을 알아듣는 데 써요.
        팜프라이스는 질문을 저장하지 않고, Anthropic은 30일 안에 지워요(이용 정책을 어긴 것으로 표시된 글은 최대 2년).
        원하지 않으면 질문을 보내지 않으면 되고, 시세와 계산기는 그대로 쓸 수 있어요. 시작하는 날부터 이 처리방침에
        적을게요.
      </p>
    </aside>
  );
}

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section className="flex flex-col gap-3">
      <h2 className="text-lg font-bold text-foreground">{title}</h2>
      {children}
    </section>
  );
}

function Go({ href, children }: { href: string; children: React.ReactNode }) {
  return (
    <Link href={href} className="font-semibold text-primary underline underline-offset-4">
      {children}
    </Link>
  );
}

function Fill({ value, label }: { value: string; label: string }) {
  return value ? <>{value}</> : <mark className="bg-notice px-1">[{label}: 공개 전에 적을 칸]</mark>;
}

function Table({ head, rows }: { head: string[]; rows: string[][] }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[720px] table-fixed border-collapse text-left text-[15px] leading-[1.6]">
        <thead>
          <tr>
            {head.map((text) => (
              <th key={text} scope="col" className="border bg-muted px-3 py-2 font-bold">
                {text}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map(([first, ...rest]) => (
            <tr key={first}>
              <th scope="row" className="border px-3 py-2 align-top font-semibold">
                {first}
              </th>
              {rest.map((text) => (
                <td key={text} className="border px-3 py-2 align-top">
                  {text}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
