import Link from "next/link";

export function SiteFooter() {
  return (
    <footer className="min-w-[1200px] border-t px-8 py-6 text-[13px] text-muted-foreground">
      <div className="mx-auto flex max-w-[1280px] items-center justify-between">
        <span>팜프라이스</span>
        <Link href="/privacy" className="font-bold text-[#444444] underline-offset-4 hover:underline">
          개인정보 처리방침
        </Link>
      </div>
    </footer>
  );
}
