import { useSyncExternalStore } from "react";

const never = () => () => {};
const koreaToday = () => new Date().toLocaleDateString("sv-SE", { timeZone: "Asia/Seoul" });

/** 오늘("2026-12-22"). 화면은 미리 만들어 두므로 날짜는 브라우저에서 읽고, 그 전에는 null이다. */
export const useToday = () => useSyncExternalStore(never, koreaToday, () => null);
