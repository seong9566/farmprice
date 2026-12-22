/** 입력칸의 글자를 0 이상의 수로 바꾼다. 숫자가 아니면 0 */
export const num = (text: string | undefined) => {
  const n = parseFloat(String(text ?? "").replace(/,/g, ""));
  return Number.isFinite(n) && n > 0 ? n : 0;
};
export const fmt = (n: number) => Math.round(n).toLocaleString("ko-KR");
export const won = (n: number) => `${fmt(n)}원`;

/** 1억 이상은 억 원, 그 아래는 만 원으로 줄여 쓴다. */
export const man = (n: number) => {
  if (Math.abs(n) >= 1e8) return `${(Math.round(n / 1e6) / 100).toLocaleString("ko-KR")}억 원`;
  const thousands = Math.round(n / 1000);
  if (Math.abs(n) < 1e5 && thousands % 10) return `${(thousands / 10).toLocaleString("ko-KR")}만 원`;
  return `${fmt(n / 10000)}만 원`;
};
export const sign = (n: number) => (Math.abs(n) < 500 ? "0원" : (n < 0 ? "-" : "+") + man(Math.abs(n)));
export const pct = (n: number) => `${n >= 0 ? "+" : ""}${(Math.round(n * 1000) / 10).toFixed(1)}%`;
export const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));

/** 숫자칸에 적은 글자를 천 단위 쉼표가 있는 숫자로 다듬는다. */
export const cleanNumber = (text: string) => {
  const digits = text.replace(/[^0-9.]/g, "");
  if (!digits) return "";
  const [whole, ...rest] = digits.split(".");
  return (whole ? Number(whole).toLocaleString("ko-KR") : "0") + (rest.length ? `.${rest.join("")}` : "");
};
