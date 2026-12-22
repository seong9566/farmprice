-- 로그인한 사람의 농장·가게 정보. 화면(scope)마다 한 줄이고, inputs는 계산기에 적은 값이다.
create table public.farm_profiles (
  user_id uuid not null default auth.uid() references auth.users (id) on delete cascade,
  scope text not null check (
    scope in ('onion-farm', 'garlic-farm', 'beef-farm', 'pork-farm', 'beef-shop', 'pork-shop')
  ),
  inputs jsonb not null check (jsonb_typeof(inputs) = 'object' and octet_length(inputs::text) <= 8000),
  updated_at timestamptz not null default now(),
  primary key (user_id, scope)
);

create function public.touch_updated_at() returns trigger
language plpgsql
set search_path = ''
as $$
begin
  new.updated_at := now();
  return new;
end;
$$;

create trigger farm_profiles_touch
before update on public.farm_profiles
for each row execute function public.touch_updated_at();

-- 접근 규칙: 본인 줄만 보고, 넣고, 고치고, 지울 수 있다. 로그인하지 않으면 아무것도 못 한다.
alter table public.farm_profiles enable row level security;
alter table public.farm_profiles force row level security;

revoke all on public.farm_profiles from anon, authenticated, public;
grant select, insert, update, delete on public.farm_profiles to authenticated;

create policy "본인 정보만 보기" on public.farm_profiles
for select to authenticated using ((select auth.uid()) = user_id);

create policy "본인 정보만 넣기" on public.farm_profiles
for insert to authenticated with check ((select auth.uid()) = user_id);

create policy "본인 정보만 고치기" on public.farm_profiles
for update to authenticated using ((select auth.uid()) = user_id) with check ((select auth.uid()) = user_id);

create policy "본인 정보만 지우기" on public.farm_profiles
for delete to authenticated using ((select auth.uid()) = user_id);
