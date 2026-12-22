/** 개인정보 처리방침에 들어가는 운영자 정보 */
export const OPERATOR = {
  /** 운영자이자 개인정보 보호책임자 이름 */
  name: "이현성",
  /** 문의를 받을 연락처. 공개 저장소에 남지 않게 환경 변수로 받고, 처리방침 화면에만 보인다. */
  contact: process.env.PRIVACY_CONTACT ?? "",
  /** Supabase 데이터베이스가 있는 곳 */
  databaseRegion: "대한민국(서울)",
  /** 처리방침 시행일 */
  effectiveDate: "2026년 12월 22일",
};

/** 빈칸이 있는 처리방침이 인터넷에 공개되지 않게 공개 배포의 빌드를 멈춘다. */
export function assertReadyToPublish(operator: Record<string, string>, vercelEnv: string | undefined) {
  if (vercelEnv !== "production") return;
  const empty = Object.keys(operator).filter((key) => !operator[key].trim());
  if (empty.length > 0)
    throw new Error(`처리방침에 빈칸이 있어요(${empty.join(", ")}). contact는 환경 변수 PRIVACY_CONTACT로 넣어요.`);
}
