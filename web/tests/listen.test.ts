import { expect, it } from "vitest";
import { listening, pageOnly } from "@/lib/listen";

it("처리방침에 알린 날 한국 시간 0시부터 켜진다", () => {
  expect(listening(Date.parse("2027-01-05T23:59:59+09:00"))).toBe(false);
  expect(listening(Date.parse("2027-01-06T00:00:00+09:00"))).toBe(true);
});

it("방문 수를 셀 때 주소에 붙은 로그인 코드는 보내지 않는다", () => {
  expect(pageOnly("https://a.kr/farm/onion?code=secret#access_token=x")).toBe("https://a.kr/farm/onion");
});
