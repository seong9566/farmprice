-- 회원 탈퇴. 부른 사람 본인의 계정만 지우고, 농장 정보와 로그인 기록은 계정을 따라 함께 지워진다.
-- 남의 계정을 지정할 수 없도록 인자를 받지 않는다.
create function public.delete_my_account() returns void
language sql
security definer
set search_path = ''
as $$
  delete from auth.users where id = (select auth.uid());
$$;

revoke all on function public.delete_my_account() from public, anon, authenticated;
grant execute on function public.delete_my_account() to authenticated;
