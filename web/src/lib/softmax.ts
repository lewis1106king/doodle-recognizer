export interface Ranked {
  index: number;
  prob: number;
}

export function softmax(logits: readonly number[]): number[] {
  let max = Number.NEGATIVE_INFINITY;
  for (const value of logits) if (value > max) max = value;
  const exps = logits.map((value) => Math.exp(value - max));
  const sum = exps.reduce((total, value) => total + value, 0) || 1;
  return exps.map((value) => value / sum);
}

export function topK(probs: readonly number[], k: number): Ranked[] {
  return probs
    .map((prob, index) => ({ index, prob }))
    .sort((left, right) => right.prob - left.prob)
    .slice(0, k);
}
