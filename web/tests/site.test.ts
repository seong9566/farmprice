import { expect, it } from "vitest";
import { assertReadyToPublish } from "@/lib/site";

it("운영자 정보가 비어 있으면 공개 배포만 멈춘다", () => {
  expect(() => assertReadyToPublish({ name: "가", contact: " " }, "production")).toThrow(/contact/);
  expect(() => assertReadyToPublish({ name: "" }, "preview")).not.toThrow();
  expect(() => assertReadyToPublish({ name: "가" }, "production")).not.toThrow();
});
