import type { Metadata, Viewport } from "next";
import { Noto_Sans_KR } from "next/font/google";
import { AppState } from "@/components/app-state";
import { SiteFooter } from "@/components/site-footer";
import "./globals.css";

const noto = Noto_Sans_KR({ variable: "--font-noto", weight: ["400", "500", "600", "700"], preload: false });

export const metadata: Metadata = {
  title: { default: "팜프라이스", template: "%s | 팜프라이스" },
  description: "양파, 마늘, 사과, 배, 한우, 돼지의 내년 시세 예측과 농가·정육점 계산기",
};

// 첫 버전은 PC 화면만 있어서, 휴대폰에서는 PC 화면을 줄여서 보여 준다.
export const viewport: Viewport = { width: 1280, initialScale: undefined };

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="ko" className={noto.variable}>
      <body>
        <AppState>{children}</AppState>
        <SiteFooter />
      </body>
    </html>
  );
}
