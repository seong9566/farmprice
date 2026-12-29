import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { PGlite } from "@electric-sql/pglite";
import { beforeAll, expect, it } from "vitest";

// 진짜 Postgres 엔진에서 접근 규칙을 확인한다. auth 부분은 Supabase와 같은 이름으로 흉내 낸다.
const A = "00000000-0000-0000-0000-00000000000a";
const B = "00000000-0000-0000-0000-00000000000b";
const db = new PGlite();

async function as(user: string | null, sql: string) {
  return db.transaction(async (tx) => {
    await tx.exec(`set local role ${user ? "authenticated" : "anon"}`);
    await tx.query("select set_config('request.jwt.claim.sub', $1, true)", [user ?? ""]);
    return tx.query<{ scope: string; user_id: string; inputs: { area: string } }>(sql);
  });
}
const save = (area: string) => `
  insert into public.farm_profiles (scope, inputs) values ('onion-farm', '{"area":"${area}"}')
  on conflict (user_id, scope) do update set inputs = excluded.inputs`;

beforeAll(async () => {
  await db.exec(`
    create role anon; create role authenticated;
    create schema auth; grant usage on schema auth, public to anon, authenticated;
    create table auth.users (id uuid primary key);
    create function auth.uid() returns uuid language sql stable
      as $$ select nullif(current_setting('request.jwt.claim.sub', true), '')::uuid $$;
    -- Supabase처럼 새 표를 모두에게 열어 두고, 마이그레이션이 닫는지 본다.
    alter default privileges in schema public grant all on tables to anon, authenticated;
    alter default privileges in schema public grant execute on functions to anon, authenticated;
    insert into auth.users values ('${A}'), ('${B}');
  `);
  const folder = join(import.meta.dirname, "..", "supabase", "migrations");
  for (const file of readdirSync(folder).sort()) await db.exec(readFileSync(join(folder, file), "utf8"));
  await as(A, save("100"));
  await as(B, save("200"));
});

it("본인 정보만 보인다", async () => {
  const { rows } = await as(A, "select * from public.farm_profiles");
  expect(rows).toHaveLength(1);
  expect(rows[0]).toMatchObject({ user_id: A, inputs: { area: "100" } });
});

it("다시 저장하면 본인 값만 바뀐다", async () => {
  await as(A, save("150"));
  expect((await as(A, "select * from public.farm_profiles")).rows[0].inputs.area).toBe("150");
  expect((await as(B, "select * from public.farm_profiles")).rows[0].inputs.area).toBe("200");
});

it("남의 정보는 고치거나 지울 수 없다", async () => {
  expect((await as(A, `update public.farm_profiles set inputs = '{}' where user_id = '${B}'`)).affectedRows).toBe(0);
  expect((await as(A, `delete from public.farm_profiles where user_id = '${B}'`)).affectedRows).toBe(0);
  await expect(as(A, `update public.farm_profiles set user_id = '${B}', scope = 'beef-farm'`)).rejects.toThrow(
    /row-level security/,
  );
  await expect(
    as(A, `insert into public.farm_profiles (user_id, scope, inputs) values ('${B}', 'beef-farm', '{}')`),
  ).rejects.toThrow(/row-level security/);
});

it("로그인하지 않으면 볼 수도 넣을 수도 없다", async () => {
  await expect(as(null, "select * from public.farm_profiles")).rejects.toThrow(/permission denied/);
  await expect(as(null, save("1"))).rejects.toThrow(/permission denied/);
});

it("모르는 화면 이름과 너무 큰 값은 받지 않는다", async () => {
  await expect(as(A, "insert into public.farm_profiles (scope, inputs) values ('x', '{}')")).rejects.toThrow(/check/);
  await expect(
    as(A, `insert into public.farm_profiles (scope, inputs) values ('beef-farm', '{"a":"${"x".repeat(9000)}"}')`),
  ).rejects.toThrow(/check/);
});

it("로그인하지 않으면 탈퇴 함수를 부를 수 없다", async () => {
  await expect(as(null, "select public.delete_my_account()")).rejects.toThrow(/permission denied/);
});

it("탈퇴하면 본인 계정과 농장 정보만 지워진다", async () => {
  await as(A, "select public.delete_my_account()");
  expect((await db.query("select id from auth.users")).rows).toEqual([{ id: B }]);
  expect((await db.query("select user_id from public.farm_profiles")).rows).toEqual([{ user_id: B }]);
  // 지운 뒤에도 잠시 살아 있는 로그인 표시로는 다시 저장할 수 없다.
  await expect(as(A, save("1"))).rejects.toThrow(/foreign key/);
});

it("회원을 지우면 농장 정보도 지워진다", async () => {
  await db.exec(`delete from auth.users where id = '${B}'`);
  const { rows } = await db.query("select * from public.farm_profiles where user_id = $1", [B]);
  expect(rows).toHaveLength(0);
});

const send = (plan: string, message = "") =>
  `select public.send_feedback('farm/onion', 'crop', '${plan}', '${message}')`;

it("의견은 로그인하지 않아도 보낼 수 있지만 아무도 읽을 수 없다", async () => {
  await as(null, send("yes", "좋아요"));
  await as(B, send("no"));
  expect((await db.query("select plan, message from public.feedback order by id")).rows).toEqual([
    { plan: "yes", message: "좋아요" },
    { plan: "no", message: "" },
  ]);
  for (const user of [null, B]) {
    await expect(as(user, "select * from public.feedback")).rejects.toThrow(/permission denied/);
    await expect(as(user, "delete from public.feedback")).rejects.toThrow(/permission denied/);
    await expect(
      as(user, "insert into public.feedback (screen, who, plan) values ('farm/onion', 'crop', 'yes')"),
    ).rejects.toThrow(/permission denied/);
  }
});

it("정해진 답이 아니거나 너무 긴 의견은 받지 않는다", async () => {
  await expect(as(null, send("maybe"))).rejects.toThrow(/check/);
  await expect(as(null, send("yes", "x".repeat(501)))).rejects.toThrow(/check/);
});

it("1년이 지난 의견은 지우고, 하루에 300개까지만 받는다", async () => {
  await db.exec("update public.feedback set created_at = now() - interval '366 days'");
  await as(null, send("yes"));
  expect((await db.query("select * from public.feedback")).rows).toHaveLength(1);
  await db.exec(`insert into public.feedback (screen, who, plan)
    select 'farm/onion', 'crop', 'yes' from generate_series(1, 299)`);
  await expect(as(null, send("yes"))).rejects.toThrow(/too many/);
});
