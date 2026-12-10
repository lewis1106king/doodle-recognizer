import { describe, expect, it } from "vitest";
import { drawFromBag, isHit, pointsFor, shuffledBag } from "./game";

function mulberry32(seed: number): () => number {
  let state = seed;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let value = Math.imul(state ^ (state >>> 15), 1 | state);
    value = (value + Math.imul(value ^ (value >>> 7), 61 | value)) ^ value;
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

describe("game scoring", () => {
  it("gives the full bonus for a fast confident hit", () => {
    expect(pointsFor(20_000, 1)).toBe(400);
    expect(pointsFor(10_000, 0.5)).toBe(250);
    expect(pointsFor(0, 0)).toBe(100);
  });

  it("accepts only a stable top-1 above the threshold", () => {
    expect(isHit([0.1, 0.7, 0.2], 1, 0.42)).toBe(true);
    expect(isHit([0.8, 0.2], 1, 0.42)).toBe(false);
    expect(isHit([0.3, 0.3], 1, 0.2)).toBe(false);
    expect(isHit([0.5, 0.4], 0, 0.42)).toBe(true);
  });

  it("deals every class once before repeating", () => {
    const bag = shuffledBag(40, mulberry32(7));
    expect(bag).toHaveLength(40);
    expect(new Set(bag).size).toBe(40);
    const dealt = drawFromBag(bag, 40, null, mulberry32(1));
    expect(dealt.index).toBe(bag[0]);
    expect(dealt.bag).toHaveLength(39);
  });

  it("does not ask for the same prompt twice in a row", () => {
    const dealt = drawFromBag([3], 4, 3, () => 0);
    expect(dealt.index).not.toBe(3);
  });
});
