# 팜프라이스 웹

양파·마늘·한우·돼지의 시세 예측과 농가·정육점 계산기를 보여 주는 웹사이트입니다. 첫 버전은 PC 화면만 있습니다.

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

옮긴 파일을 커밋해 배포하면 화면이 바뀝니다. 저장소가 공개라 지난 가격은 화면에 쓰는 칸만 옮깁니다.

사람이 직접 고치는 것:

- `data/livestock.json`: 한우·돼지 지난 가격과 KREI 전망. 큰 가축 질병으로 예측을 멈출 때는 `hold`를 `true`로 바꿉니다.
- `src/lib/content.ts`: 위쪽 알림, 소식, 한우·돼지 이유, 부위별 소매가, 명절
- `src/lib/calc/`: 계산기 처음 값과 출처. `crop.ts`의 `FACTS`는 평균 수확량과 손실률입니다.

수확 뒤의 보관 권고(더 남은 해 70% 이상)는 아직 넣지 않았습니다. 양파 7월 초, 마늘 8월 초 예측부터 넣을 예정입니다.

## 로그인과 농장 정보 (Supabase + 카카오)

로그인은 농장 정보를 저장할 때만 필요합니다. 계산은 브라우저에서 하고, "내 농장 정보 저장"을 눌렀을 때만 적은 값이 서버로 갑니다.

1. Supabase 프로젝트를 만듭니다. 지역은 "Need a specific region?"을 눌러 서울을 고릅니다. `Enable Data API`는 켜고, `Grant API access to new tables automatically`는 끄고, `Enable RLS on new tables automatically`는 켭니다. GitHub 연결은 필요 없습니다.
   그다음 SQL Editor에서 `supabase/migrations/`의 파일을 실행합니다. 로그인한 사용자에게 필요한 권한(GRANT)과 본인 정보만 보고 고칠 수 있는 접근 규칙(RLS)이 함께 들어 있습니다.
   표를 새로 더할 때도 GRANT와 RLS 정책을 마이그레이션에 같이 적어야 합니다. GRANT가 없으면 `42501` 오류가 납니다.
2. 카카오디벨로퍼스에서 앱을 만들고 비즈 앱으로 바꿉니다(사업자가 아니면 "개인 개발자 비즈 앱").
   Supabase가 카카오에 이메일 동의를 항상 요청해서, 비즈 앱이 아니면 `KOE205` 오류가 납니다
   ([supabase/auth#2574](https://github.com/supabase/auth/issues/2574)).
3. 카카오 로그인을 켜고 동의항목에서 닉네임, 프로필 사진, 카카오계정(이메일)을 설정합니다.
   Redirect URI에는 Supabase의 Kakao 설정 화면에 나오는 주소를 넣습니다.
4. Supabase의 Authentication > Sign In / Providers > Kakao에 REST API 키와 Client Secret을 넣습니다.
5. Supabase의 Authentication > URL Configuration에 사이트 주소를 넣습니다. 개발할 때는 `http://localhost:3000/**`도 더합니다.
6. `.env.example`을 `.env.local`로 복사해 주소와 publishable 키를 넣습니다. Vercel에서는 환경 변수로 넣습니다.

카카오 Client Secret과 Supabase secret 키는 코드, 저장소, 채팅에 남기지 않습니다.

## 배포

Vercel에서 저장소를 연결하고 Root Directory를 `web`으로 정합니다.
