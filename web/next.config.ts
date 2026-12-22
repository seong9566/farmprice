import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // 상담 서버가 실행 중에 읽는 가격 파일. 적어 두지 않으면 배포본에서 빠질 수 있다.
  outputFileTracingIncludes: { "/api/ask": ["./data/crops/*.csv"] },
  turbopack: {
    rules: {
      "*.css": { loaders: ["@tailwindcss/turbopack"], as: "*.css" },
    },
  },
  async headers() {
    return [
      {
        source: "/:path*",
        headers: [
          { key: "X-Content-Type-Options", value: "nosniff" },
          { key: "X-Frame-Options", value: "DENY" },
          { key: "Referrer-Policy", value: "strict-origin-when-cross-origin" },
        ],
      },
    ];
  },
};

export default nextConfig;
