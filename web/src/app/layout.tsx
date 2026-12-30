import type { Metadata, Viewport } from "next";
import { IBM_Plex_Sans_KR } from "next/font/google";
import { AppState } from "@/components/app-state";
import { SiteFooter } from "@/components/site-footer";
import { VisitCount } from "@/components/visit-count";
import "./globals.css";

const plex = IBM_Plex_Sans_KR({ variable: "--font-plex", weight: ["400", "500", "600", "700"], preload: false });

const DESCRIPTION = "양파, 마늘, 사과, 배, 한우, 돼지의 내년 시세 예측과 농가·정육점 계산기";

export const metadata: Metadata = {
  title: { default: "팜프라이스", template: "%s | 팜프라이스" },
  description: DESCRIPTION,
  // 카카오톡 같은 곳에 주소를 보냈을 때 보이는 미리보기
  openGraph: { siteName: "팜프라이스", type: "website", locale: "ko_KR", description: DESCRIPTION },
};

export const viewport: Viewport = { width: "device-width", initialScale: 1 };

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="ko" className={plex.variable}>
      <body>
        <AppState>{children}</AppState>
        <SiteFooter />
        <VisitCount />
      </body>
    </html>
  );
}
