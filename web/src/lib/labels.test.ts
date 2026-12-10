import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { parseLabels, parseMetrics } from "./labels";

const hangul = /^[\uac00-\ud7a3]+(?: [\uac00-\ud7a3]+)*$/;
const root = join(import.meta.dirname, "../..");

describe("labels", () => {
  it("ships 40 Korean class names in model order", () => {
    const payload: unknown = JSON.parse(readFileSync(join(root, "public/labels.json"), "utf8"));
    const classes = parseLabels(payload);
    expect(classes).toHaveLength(40);
    expect(new Set(classes.map((item) => item.slug)).size).toBe(40);
    expect(classes.map((item) => item.index)).toEqual(classes.map((_, index) => index));
    for (const item of classes) {
      expect(item.ko).toMatch(hangul);
      expect(item.slug).toMatch(/^[a-z0-9]+(?:-[a-z0-9]+)*$/);
    }
    expect(classes.find((item) => item.slug === "star")?.ko).toBe("별");
    expect(classes.find((item) => item.slug === "smiley-face")?.ko).toBe("웃는 얼굴");
  });

  it("rejects a label file without classes", () => {
    expect(() => parseLabels({})).toThrow();
  });

  it("reads shipped metrics when the trained model is present", () => {
    const path = join(root, "public/metrics.json");
    if (!existsSync(path)) return;
    const metrics = parseMetrics(JSON.parse(readFileSync(path, "utf8")));
    expect(metrics).not.toBeNull();
    expect(metrics?.test_accuracy).toBeGreaterThan(0.7);
    expect(metrics?.test_accuracy).toBeLessThanOrEqual(1);
    expect(metrics?.parameters).toBeGreaterThan(10_000);
  });
});
