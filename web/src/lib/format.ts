export function formatPercent(probability: number): string {
  return `${Math.round(probability * 100)}%`;
}

export function formatAccuracy(probability: number): string {
  return `${(probability * 100).toFixed(1)}%`;
}

export function formatParams(count: number): string {
  if (count >= 10_000) {
    const man = count / 10_000;
    const text = man >= 10 ? man.toFixed(0) : man.toFixed(1);
    return `${text}만 개`;
  }
  return `${new Intl.NumberFormat("ko-KR").format(count)}개`;
}

export function formatSeconds(ms: number): string {
  return (Math.max(0, ms) / 1000).toFixed(1);
}

export function formatScore(score: number): string {
  return new Intl.NumberFormat("ko-KR").format(score);
}
