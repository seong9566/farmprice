"use client";

import { Analytics } from "@vercel/analytics/next";
import { useSyncExternalStore } from "react";
import { listening, pageOnly } from "@/lib/listen";

const never = () => () => {};
const wanted = () => listening() && navigator.doNotTrack !== "1";

/** 쿠키 없이 방문 수만 센다. 브라우저에서 "추적 안 함"을 켠 사람은 세지 않는다. */
export function VisitCount() {
  const on = useSyncExternalStore(never, wanted, () => false);
  return on && <Analytics beforeSend={(event) => ({ ...event, url: pageOnly(event.url) })} />;
}
