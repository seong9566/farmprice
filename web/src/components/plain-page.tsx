import Link from "next/link";

/** 시세 화면이 아닌 글 위주의 화면 틀 */
export function PlainPage({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="min-h-screen">
      <header className="flex h-[74px] items-center border-b px-4 sm:px-8">
        <div className="mx-auto w-full max-w-[1280px]">
          <Link href="/" className="text-2xl leading-7 font-bold tracking-[-0.6px] text-brand">
            팜프라이스
          </Link>
        </div>
      </header>
      <main className="mx-auto max-w-[820px] px-4 pt-7 sm:px-8 sm:pt-10 pb-16">
        <h1 className="mb-6 text-[28px] leading-9 font-bold tracking-[-0.6px]">{title}</h1>
        {children}
      </main>
    </div>
  );
}
