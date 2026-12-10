import { describe, expect, it } from "vitest";
import { prepareInput, type Raster } from "./preprocess";

function raster(width: number, height: number, paint: (x: number, y: number) => boolean): Raster {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const offset = (y * width + x) * 4;
      const ink = paint(x, y);
      const value = ink ? 0 : 255;
      data[offset] = value;
      data[offset + 1] = value;
      data[offset + 2] = value;
      data[offset + 3] = 255;
    }
  }
  return { data, width, height };
}

function centroid(data: Float32Array): { x: number; y: number } {
  let mass = 0;
  let sx = 0;
  let sy = 0;
  for (let y = 0; y < 28; y += 1) {
    for (let x = 0; x < 28; x += 1) {
      const value = data[y * 28 + x] ?? 0;
      mass += value;
      sx += value * x;
      sy += value * y;
    }
  }
  return { x: sx / mass, y: sy / mass };
}

describe("prepareInput", () => {
  it("returns an empty model input for a blank page", () => {
    const prepared = prepareInput(raster(48, 48, () => false));
    expect(prepared.hasInk).toBe(false);
    expect(prepared.data.every((value) => value === 0)).toBe(true);
    expect(prepared.data).toHaveLength(784);
  });

  it("centers a corner stroke inside the 28×28 frame", () => {
    const prepared = prepareInput(raster(80, 80, (x, y) => x < 18 && y < 18));
    expect(prepared.hasInk).toBe(true);
    expect(prepared.data.every((value) => value >= 0 && value <= 1)).toBe(true);
    const center = centroid(prepared.data);
    expect(center.x).toBeGreaterThan(10);
    expect(center.x).toBeLessThan(17);
    expect(center.y).toBeGreaterThan(10);
    expect(center.y).toBeLessThan(17);
  });

  it("keeps a horizontal stroke wider than it is tall", () => {
    const prepared = prepareInput(raster(90, 90, (x, y) => y > 40 && y < 48 && x > 8 && x < 82));
    let rowMass = 0;
    let colMass = 0;
    for (let y = 0; y < 28; y += 1) {
      for (let x = 0; x < 28; x += 1) {
        const value = prepared.data[y * 28 + x] ?? 0;
        rowMass = Math.max(rowMass, value);
        colMass += x > 4 && x < 23 ? value : 0;
      }
    }
    const midRow = prepared.data.slice(13 * 28, 14 * 28).reduce((sum, value) => sum + value, 0);
    const topRow = prepared.data.slice(0, 28).reduce((sum, value) => sum + value, 0);
    expect(midRow).toBeGreaterThan(topRow);
    expect(colMass).toBeGreaterThan(0);
    expect(rowMass).toBeGreaterThan(0.4);
  });

  it("does not throw when ink touches the border", () => {
    const prepared = prepareInput(raster(40, 30, (x, y) => x === 0 || y === 29));
    expect(prepared.data).toHaveLength(784);
    expect(prepared.hasInk).toBe(true);
  });
});
