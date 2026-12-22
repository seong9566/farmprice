/**
 * 한 곳에서 질문을 쏟아붓는 것을 늦춘다. 서버 메모리에만 세어 서버가 여러 대면 정확하지 않다.
 * 요금을 확실히 막는 것은 Claude Console의 충전 금액이다.
 */
export function createLimiter(max: number, windowMs: number) {
  const seen = new Map<string, number[]>();
  return (key: string, now = Date.now()) => {
    for (const [other, times] of seen) if (now - times[times.length - 1] >= windowMs) seen.delete(other);
    const recent = (seen.get(key) ?? []).filter((time) => now - time < windowMs);
    if (recent.length >= max) return false;
    seen.set(key, [...recent, now]);
    return true;
  };
}
