/**
 * 개인정보 처리방침에 들어가는 운영자 정보. 공개 화면과 공개 저장소에 그대로 보인다.
 * 비어 있으면 화면에 "공개 전에 적을 칸"으로 나오고, Vercel 공개 배포는 멈춘다.
 */
export const OPERATOR = {
  /** 운영자이자 개인정보 보호책임자 이름 */
  name: "",
  /** 문의를 받을 이메일이나 전화번호 */
  contact: "",
  /** Supabase 데이터베이스가 있는 곳. 예: "대한민국(서울)" */
  databaseRegion: "",
  /** 처리방침 시행일. 예: "2026년 12월 25일" */
  effectiveDate: "",
};

export function assertReadyToPublish(operator: Record<string, string>, vercelEnv: string | undefined) {
  if (vercelEnv !== "production") return;
  const empty = Object.keys(operator).filter((key) => !operator[key].trim());
  if (empty.length > 0) throw new Error(`공개하기 전에 src/lib/site.ts의 빈칸을 채워 주세요: ${empty.join(", ")}`);
}
