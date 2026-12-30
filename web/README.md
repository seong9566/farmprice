# 팜프라이스 웹

양파·마늘·한우·돼지의 시세 예측과 농가·정육점 계산기를 보여 주는 웹사이트입니다. PC와 휴대폰에서 모두 쓸 수 있습니다.

Next.js 16, TypeScript, Tailwind CSS, Recharts, Supabase(로그인과 농장 정보)를 씁니다. `components/ui/`는 shadcn/ui 부품을 Juice 디자인에 맞게 고친 것입니다.

## 실행

```bash
cd web
npm install
npm run dev        # http://localhost:3000
npm test           # 계산기, 예측 파일 읽기, 접근 규칙
npm run typecheck
npm run lint
```

키가 없어도 시세와 계산기는 모두 동작합니다. 로그인 버튼은 아래 키를 넣으면 나타납니다.

## 예측 파일 바꾸기

웹은 `data/crops/`의 CSV를 빌드할 때 읽습니다. 별도 예측 서버는 없습니다.

```bash
farmprice forecast --year 2027                 # 예측 만들기
cd web && npm run data:sync -- <결과 폴더>       # 웹이 읽는 곳으로 옮기기
npm test                                       # 빠진 달이나 뒤집힌 범위가 있으면 실패
```

양파·마늘은 GitHub Actions가 매일 새 가격을 확인해 자동으로 바꿉니다([docs/forecast.md](../docs/forecast.md#자동-갱신)). 위 순서는 손으로 바꿀 때만 씁니다.

옮긴 파일을 커밋해 배포하면 화면이 바뀝니다. 저장소가 공개라 지난 가격은 화면에 쓰는 칸만 옮깁니다.

사람이 직접 고치는 것:

- 한우·돼지: `farmprice livestock` 결과가 `data/livestock/`로 함께 옮겨집니다. 양파·마늘처럼 매일 자동으로 바뀝니다. 큰 가축 질병으로 예측을 멈출 때는 `src/lib/content.ts`의 `HOLD`를 `true`로 바꿉니다.
- `src/lib/content.ts`: 위쪽 알림, 소식, 한우·돼지 이유, 부위별 소매가, 명절. 알림은 `noticeMonth`의 다음 달까지만 보이고, 여섯 달이 지난 소식은 "지난 소식"으로 내려갑니다. 알림을 바꿀 때 `noticeMonth`도 함께 바꿉니다.
- `src/lib/outlook.ts`: 돼지 화면에 나란히 보여 주는 농업관측센터 월보 전망. 새 월보(3·6·9·12월 초)가 나오면 범위를 그대로 옮기고 호수와 링크(`content.ts`의 `KREI_PIG`)를 고칩니다. 전망한 달이 다 지나면 저절로 숨습니다.
- `src/lib/outbreaks.ts`: 한우·돼지 전염병 안내와 과거 사례. 새 발생이 나오면 `OUTBREAKS`를 고친다
- `src/lib/calc/`: 계산기 처음 값과 출처. `crop.ts`의 `FACTS`는 평균 수확량과 손실률입니다.

수확 뒤의 보관 권고(더 남은 해 70% 이상)는 아직 넣지 않았습니다. 양파 7월 초, 마늘 8월 초 예측부터 넣을 예정입니다.

## 화면 구성

- 품목 화면(`src/components/price-screen.tsx`, 사과·배는 `fruit-screen.tsx`): 왼쪽 품목 목록, 가운데 가격과 탭, 오른쪽 계산기. 좁은 화면에서는 품목 목록이 위쪽 단추로, 계산기가 아래로 갑니다. 틀은 `screen.tsx`, 목록은 `item-nav.tsx`에 있습니다.
- 분류별 전체 시세(`/prices`, `all-prices.tsx`): 품목을 더하면 `src/lib/summary.ts`의 `CATEGORIES`에도 넣습니다.
- 맨 위 안내줄은 `outbreaks.ts`의 진행 중인 가축 질병을 먼저, 없으면 `content.ts`의 품목별 알림을 보여 줍니다.

## 밭떼기 비교와 예측 성적표

- 밭떼기 비교(`src/lib/calc/field-offer.ts`): 양파·마늘 계산기의 "밭떼기 제안을 받음"입니다. 평당 제안가를 kg당으로 바꿔 수확 달 예상 값과 비교합니다. 직접 팔 때 드는 돈은 믿을 만한 평균을 못 찾아 처음 값을 두지 않았고, 비우면 얼마부터 밭떼기가 나은지를 보여 줍니다.
- 예측 성적표(`src/lib/scorecard.ts`): `data/crops/backtest.csv`를 해마다 묶어 보여 줍니다.

## 시세 상담

"양파 5톤 언제 팔까요?" 같은 질문을 `src/lib/ask/`가 두 단계로 답합니다.

1. 질문을 정해진 칸(품목, 달, 양 등)으로 옮깁니다. AI를 켜면 서버(`/api/ask`)가 Claude Haiku 5.5에 맡기고, 꺼져 있거나 실패하면 `rules.ts`의 규칙으로 옮깁니다.
2. `answer.ts`가 예측 파일과 계산기로 답을 만듭니다. AI는 가격이나 금액을 만들지 않습니다. 수확 전과 묵은 저장분에는 판매 시점을 권하지 않습니다.

AI 켜는 순서:

1. AI를 켜기 전에 이 코드를 먼저 배포해 처리방침의 "곧 바뀌는 내용"이 보이게 합니다.
2. [Claude Console](https://platform.claude.com)에서 크레딧을 조금만 충전하고 자동 충전(auto-reload)은 켜지 않습니다. 크레딧이 떨어지면 AI만 멈추고 규칙으로 답하므로, 누가 질문을 쏟아부어도 충전한 금액까지만 나갑니다.
3. API 키를 만들어 Vercel의 Environment Variables에 `ANTHROPIC_API_KEY`(Sensitive로 표시)와 `AI_START_DATE`(처리방침 시행일)를 Production에만 넣고 다시 배포합니다.
4. 상담 카드 제목이 "AI 시세 상담"으로 바뀌고, 처리방침 4번 표에 "AI 상담" 칸이 생겼는지 확인합니다.

키는 코드, 저장소, 채팅에 남기지 않습니다. 끄려면 `ANTHROPIC_API_KEY`를 지우고 다시 배포합니다.

## 브라우저에 남기는 값

- 계산 결과는 "이 계산 결과 담아 두기"를 눌렀을 때 브라우저에 최대 5개까지 남습니다.
- 계산기에 적은 값과 마지막에 본 화면은 `src/lib/keep.ts`의 `KEEP_FROM`(2026-12-30)부터 남습니다. 처리방침에서 바뀌기 전에 알리겠다고 약속했기 때문입니다. **이 날짜보다 늦게 배포하면 `KEEP_FROM`을 배포일보다 뒤로 미룹니다.** 처리방침에 적힌 날짜도 이 값을 따라 바뀝니다.
- 로그아웃하면 모두 지워집니다.

## 수요 확인 (방문 수와 의견)

이 사이트를 쓸 사람이 있는지 보려고 두 가지를 모읍니다. 둘 다 `src/lib/listen.ts`의 `LISTEN_FROM`(2027-01-06, 한국 시간 0시)부터 저절로 켜집니다. 처리방침에서 바뀌기 전에 알리겠다고 약속했기 때문입니다. **이 날짜보다 늦게 배포하면 `LISTEN_FROM`을 배포일보다 뒤로 미룹니다.**

- 방문 수: Vercel Web Analytics. 쿠키를 쓰지 않고, 주소 뒤에 붙는 값(로그인 코드 등)은 떼고 보냅니다. 무료 요금제는 한 달 5만 건, 최근 1달만 보이고 단추를 누른 횟수는 셀 수 없습니다. Vercel 프로젝트의 Analytics에서 Enable을 누른 뒤 배포해야 셉니다.
- 의견: 화면 아래 카드. `supabase/migrations/20270106000000_feedback.sql`을 SQL Editor에서 실행해야 저장됩니다. Supabase의 Table Editor > `feedback`에서 봅니다. 누가 보냈는지는 저장하지 않습니다. 1년이 지난 의견은 새 의견이 들어올 때 지워지므로, 의견 받기를 끝내면 표를 직접 비웁니다.

무료 Vercel 요금제는 비상업적 용도만 되므로, 이 화면에서 가격이나 낼 돈을 묻지 않습니다.

## 로그인과 농장 정보 (Supabase + 카카오)

로그인은 농장 정보를 저장할 때만 필요합니다. 계산은 브라우저에서 하고, "내 농장 정보 저장"을 눌렀을 때만 적은 값이 서버로 갑니다.

1. Supabase 프로젝트를 만듭니다. 지역은 "Need a specific region?"을 눌러 서울을 고릅니다. `Enable Data API`는 켜고, `Grant API access to new tables automatically`는 끄고, `Enable RLS on new tables automatically`는 켭니다. GitHub 연결은 필요 없습니다.
   그다음 SQL Editor에서 `supabase/migrations/`의 파일을 이름 순서대로 한 번씩 실행합니다. 로그인한 사용자에게 필요한 권한(GRANT)과 본인 정보만 보고 고칠 수 있는 접근 규칙(RLS)이 함께 들어 있습니다.
   표를 새로 더할 때도 GRANT와 RLS 정책을 마이그레이션에 같이 적어야 합니다. GRANT가 없으면 `42501` 오류가 납니다.
2. 카카오디벨로퍼스에서 앱을 만들고 비즈 앱으로 바꿉니다(사업자가 아니면 "개인 개발자 비즈 앱").
   Supabase가 카카오에 이메일 동의를 항상 요청해서, 비즈 앱이 아니면 `KOE205` 오류가 납니다
   ([supabase/auth#2574](https://github.com/supabase/auth/issues/2574)).
3. 카카오 로그인을 켜고 동의항목에서 닉네임, 프로필 사진, 카카오계정(이메일)을 설정합니다.
   Redirect URI에는 Supabase의 Kakao 설정 화면에 나오는 주소를 넣습니다.
4. Supabase의 Authentication > Sign In / Providers > Kakao에 REST API 키와 Client Secret을 넣습니다.
   Authentication > Audit Logs에서 "Write audit logs to the database"는 끕니다. 켜 두면 탈퇴한 회원의 기록이 데이터베이스에 남아 처리방침과 어긋납니다.
5. Supabase의 Authentication > URL Configuration에 사이트 주소를 넣습니다. 개발할 때는 `http://localhost:3000/**`도 더합니다.
6. `.env.example`을 `.env.local`로 복사해 주소와 publishable 키를 넣습니다. Vercel에서는 환경 변수로 넣습니다.

카카오 Client Secret과 Supabase secret 키는 코드, 저장소, 채팅에 남기지 않습니다.

## 배포

저장소를 연결해 Deploy를 누르면 바로 인터넷에 공개됩니다. 그 뒤로는 `main`에 병합할 때마다 공개 화면이 바뀝니다.

1. `src/lib/site.ts`의 운영자 이름, 데이터베이스 위치, 처리방침 시행일이 맞는지 봅니다. 연락처는 저장소에 적지 않고 5번의 `PRIVACY_CONTACT`로 넣습니다. 비어 있으면 공개 배포의 빌드가 멈춥니다.
2. Supabase SQL Editor에서 `supabase/migrations/20261222010000_delete_my_account.sql`(회원 탈퇴)까지 실행했는지 확인합니다.
3. [vercel.com](https://vercel.com)에 GitHub 계정으로 가입하고 Hobby(무료)를 고릅니다. 무료 요금제는 [개인적·비상업적 용도](https://vercel.com/legal/terms)에만 쓸 수 있어서, 유료화하기 전에 Pro로 바꿔야 합니다.
4. New Project에서 `farmprice` 저장소를 Import하고, Root Directory를 `web`으로 바꿉니다.
5. Environment Variables에 `.env.local`과 같은 두 값(`NEXT_PUBLIC_SUPABASE_URL`, `NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY`)과 처리방침에 보일 연락처(`PRIVACY_CONTACT`)를 넣고 Deploy를 누릅니다. 나중에 값을 바꾸면 다시 배포해야 화면에 반영됩니다.
6. 나온 주소를 Supabase의 Authentication > URL Configuration에 넣습니다. Site URL에는 `https://주소`, Redirect URLs에는 `https://주소/**`를 넣습니다. 이 단계를 빼면 로그인 뒤 사이트로 돌아오지 못합니다.
7. 공개 주소에서 로그인, 저장, 새로 고침, 회원 탈퇴를 확인합니다.

다루는 개인정보나 맡긴 회사가 바뀌면 `src/app/privacy/page.tsx`도 함께 고칩니다.
