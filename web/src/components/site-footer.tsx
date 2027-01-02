import Link from "next/link";

export function SiteFooter() {
  return (
    <footer className="border-t px-4 sm:px-8 py-6 text-[15px] text-muted-foreground">
      <div className="mx-auto flex max-w-[1280px] flex-wrap items-center justify-between gap-x-6 gap-y-2">
        <span>팜프라이스 · 자료: 한국농수산식품유통공사(aT), 한국농촌경제연구원(KREI), 축산물품질평가원</span>
        <Link href="/privacy" className="font-bold text-[#444444] underline-offset-4 hover:underline">
          개인정보 처리방침
        </Link>
      </div>
    </footer>
  );
}
