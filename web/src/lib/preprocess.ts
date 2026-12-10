export interface Raster {
  data: Uint8ClampedArray;
  width: number;
  height: number;
}

export interface PreparedInput {
  data: Float32Array;
  width: 28;
  height: 28;
  ink: number;
  hasInk: boolean;
}

const SIZE = 28;

function darkness(raster: Raster): Float32Array {
  const { data, width, height } = raster;
  const map = new Float32Array(width * height);
  for (let index = 0, pixel = 0; index < map.length; index += 1, pixel += 4) {
    const red = data[pixel] ?? 0;
    const green = data[pixel + 1] ?? 0;
    const blue = data[pixel + 2] ?? 0;
    const alpha = data[pixel + 3] ?? 255;
    const luma = 0.299 * red + 0.587 * green + 0.114 * blue;
    map[index] = (255 - luma) * (alpha / 255);
  }
  return map;
}

function downsample(map: Float32Array, width: number, height: number, maxSide: number): {
  map: Float32Array;
  width: number;
  height: number;
} {
  const scale = Math.min(1, maxSide / Math.max(width, height));
  if (scale === 1) return { map, width, height };
  const nextWidth = Math.max(1, Math.round(width * scale));
  const nextHeight = Math.max(1, Math.round(height * scale));
  const out = new Float32Array(nextWidth * nextHeight);
  for (let y = 0; y < nextHeight; y += 1) {
    const y0 = (y / nextHeight) * height;
    const y1 = ((y + 1) / nextHeight) * height;
    for (let x = 0; x < nextWidth; x += 1) {
      const x0 = (x / nextWidth) * width;
      const x1 = ((x + 1) / nextWidth) * width;
      out[y * nextWidth + x] = areaMean(map, width, height, x0, y0, x1, y1);
    }
  }
  return { map: out, width: nextWidth, height: nextHeight };
}

function areaMean(
  map: Float32Array,
  width: number,
  height: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
): number {
  const requested = (x1 - x0) * (y1 - y0);
  if (requested <= 0) return 0;
  const left = Math.max(0, x0);
  const top = Math.max(0, y0);
  const right = Math.min(width, x1);
  const bottom = Math.min(height, y1);
  if (right <= left || bottom <= top) return 0;
  let sum = 0;
  const yStart = Math.floor(top);
  const yEnd = Math.min(height - 1, Math.floor(bottom - 1e-6));
  const xStart = Math.floor(left);
  const xEnd = Math.min(width - 1, Math.floor(right - 1e-6));
  for (let y = yStart; y <= yEnd; y += 1) {
    const coverY = Math.min(bottom, y + 1) - Math.max(top, y);
    if (coverY <= 0) continue;
    for (let x = xStart; x <= xEnd; x += 1) {
      const coverX = Math.min(right, x + 1) - Math.max(left, x);
      if (coverX <= 0) continue;
      sum += (map[y * width + x] ?? 0) * coverX * coverY;
    }
  }
  return sum / requested;
}

export function prepareInput(raster: Raster): PreparedInput {
  const blank = new Float32Array(SIZE * SIZE);
  if (raster.width <= 0 || raster.height <= 0) {
    return { data: blank, width: SIZE, height: SIZE, ink: 0, hasInk: false };
  }
  const source = darkness(raster);
  const scaled = downsample(source, raster.width, raster.height, 280);
  let maxInk = 0;
  for (const value of scaled.map) if (value > maxInk) maxInk = value;
  if (maxInk < 12) {
    return { data: blank, width: SIZE, height: SIZE, ink: 0, hasInk: false };
  }

  const cut = Math.max(12, maxInk * 0.08);
  let minX = scaled.width;
  let minY = scaled.height;
  let maxX = -1;
  let maxY = -1;
  for (let y = 0; y < scaled.height; y += 1) {
    for (let x = 0; x < scaled.width; x += 1) {
      if ((scaled.map[y * scaled.width + x] ?? 0) <= cut) continue;
      if (x < minX) minX = x;
      if (y < minY) minY = y;
      if (x > maxX) maxX = x;
      if (y > maxY) maxY = y;
    }
  }
  if (maxX < minX || maxY < minY) {
    return { data: blank, width: SIZE, height: SIZE, ink: 0, hasInk: false };
  }

  const side = Math.max(maxX - minX + 1, maxY - minY + 1);
  const margin = Math.max(2, Math.round(side * 0.12));
  const box = side + margin * 2;
  const centerX = (minX + maxX) / 2;
  const centerY = (minY + maxY) / 2;
  const left = centerX - box / 2;
  const top = centerY - box / 2;
  const out = new Float32Array(SIZE * SIZE);
  let ink = 0;
  for (let y = 0; y < SIZE; y += 1) {
    const y0 = top + (y / SIZE) * box;
    const y1 = top + ((y + 1) / SIZE) * box;
    for (let x = 0; x < SIZE; x += 1) {
      const sample = areaMean(
        scaled.map,
        scaled.width,
        scaled.height,
        left + (x / SIZE) * box,
        y0,
        left + ((x + 1) / SIZE) * box,
        y1,
      );
      const value = Math.min(1, Math.max(0, sample / 255));
      out[y * SIZE + x] = value;
      if (value > 0.15) ink += 1;
    }
  }
  return { data: out, width: SIZE, height: SIZE, ink, hasInk: ink >= 6 };
}
