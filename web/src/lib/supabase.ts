import type { SupabaseClient } from "@supabase/supabase-js";

const url = process.env.NEXT_PUBLIC_SUPABASE_URL;
const key = process.env.NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY;

/** 키를 넣기 전에는 로그인 버튼을 숨기고 나머지 화면만 보여 준다. */
export const loginEnabled = Boolean(url && key);

let client: Promise<SupabaseClient> | undefined;

/**
 * 브라우저에서만 쓴다. 농장 정보는 데이터베이스의 접근 규칙(RLS)이 본인 것만 내주므로
 * 중간 서버를 두지 않는다.
 */
export function getSupabase(): Promise<SupabaseClient> {
  if (!url || !key) throw new Error("Supabase 주소와 키가 없어요");
  client ??= import("@supabase/supabase-js").then(({ createClient }) =>
    createClient(url, key, { auth: { flowType: "pkce" } }),
  );
  return client;
}
