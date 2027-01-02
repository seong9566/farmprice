-- 화면 아래에서 받는 의견. 누가 보냈는지는 저장하지 않고, 운영자만 Supabase 화면에서 본다.
create table public.feedback (
  id bigint generated always as identity primary key,
  created_at timestamptz not null default now(),
  screen text not null check (
    screen in (
      'farm/onion', 'farm/garlic', 'farm/apple', 'farm/pear', 'farm/beef', 'farm/pork', 'shop/beef', 'shop/pork'
    )
  ),
  who text not null check (who in ('crop', 'fruit', 'livestock', 'shop', 'other')),
  plan text not null check (plan in ('yes', 'unsure', 'no')),
  message text not null default '' check (char_length(message) <= 500)
);

-- 표를 직접 읽거나 쓸 수는 없고, 아래 함수로 넣기만 할 수 있다.
alter table public.feedback enable row level security;
revoke all on public.feedback from anon, authenticated, public;

create function public.send_feedback(p_screen text, p_who text, p_plan text, p_message text) returns void
language plpgsql
security definer
set search_path = ''
as $$
begin
  -- 처리방침에서 약속한 보관 기간(1년)이 지난 의견을 지운다.
  delete from public.feedback where created_at < now() - interval '1 year';
  -- 누가 쏟아부어도 하루 300개까지만 쌓인다.
  if (select count(*) from public.feedback where created_at > now() - interval '1 day') >= 300 then
    raise exception 'too many feedback';
  end if;
  insert into public.feedback (screen, who, plan, message) values (p_screen, p_who, p_plan, coalesce(p_message, ''));
end;
$$;

revoke all on function public.send_feedback(text, text, text, text) from public, anon, authenticated;
grant execute on function public.send_feedback(text, text, text, text) to anon, authenticated;
