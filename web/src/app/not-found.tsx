import Link from "next/link";

export default function NotFound() {
  return (
    <main className="mx-auto max-w-xl px-8 py-24">
      <h1 className="text-2xl font-bold">찾는 화면이 없어요</h1>
      <Link href="/" className="mt-4 inline-block font-semibold text-primary underline underline-offset-4">
        처음 화면으로 가기
      </Link>
    </main>
  );
}
