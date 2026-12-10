export const ROUND_MS = 20_000;
export const RECOGNITION_THRESHOLD = 0.42;
export const STABLE_HITS = 2;

export function pointsFor(msRemaining: number, confidence: number): number {
  const timePart = Math.round((Math.max(0, Math.min(ROUND_MS, msRemaining)) / ROUND_MS) * 200);
  const confidencePart = Math.round(Math.max(0, Math.min(1, confidence)) * 100);
  return 100 + timePart + confidencePart;
}

export function argmax(values: readonly number[]): number {
  let best = 0;
  for (let index = 1; index < values.length; index += 1) {
    if ((values[index] ?? 0) > (values[best] ?? 0)) best = index;
  }
  return best;
}

export function isHit(probs: readonly number[], target: number, threshold: number): boolean {
  if (target < 0 || target >= probs.length) return false;
  return argmax(probs) === target && (probs[target] ?? 0) >= threshold;
}

export function shuffledBag(size: number, random: () => number): number[] {
  const bag = Array.from({ length: size }, (_, index) => index);
  for (let index = size - 1; index > 0; index -= 1) {
    const swap = Math.floor(random() * (index + 1));
    const current = bag[index] ?? 0;
    bag[index] = bag[swap] ?? 0;
    bag[swap] = current;
  }
  return bag;
}

export function drawFromBag(
  bag: readonly number[],
  classCount: number,
  previous: number | null,
  random: () => number = Math.random,
): { bag: number[]; index: number } {
  let next = bag.length > 0 ? [...bag] : shuffledBag(classCount, random);
  if (previous !== null && next[0] === previous) {
    if (next.length > 1) {
      const first = next[0] ?? 0;
      const second = next[1] ?? 0;
      next = [second, first, ...next.slice(2)];
    } else {
      const fresh = shuffledBag(classCount, random).filter((index) => index !== previous);
      next = [...fresh, next[0] ?? 0];
    }
  }
  const index = next[0] ?? 0;
  return { bag: next.slice(1), index };
}
