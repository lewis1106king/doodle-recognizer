import { describe, expect, it } from "vitest";
import { softmax, topK } from "./softmax";

describe("softmax", () => {
  it("sums to one and keeps the largest logit on top", () => {
    const probs = softmax([1, 3, 2]);
    expect(probs.reduce((sum, value) => sum + value, 0)).toBeCloseTo(1);
    expect(topK(probs, 2)[0]?.index).toBe(1);
    expect(topK(probs, 2)).toHaveLength(2);
  });
});
