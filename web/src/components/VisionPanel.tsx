import { useEffect, useRef } from "react";
import type { Prediction } from "../lib/labels";

function paintInput(canvas: HTMLCanvasElement, input: Float32Array): void {
  const context = canvas.getContext("2d");
  if (!context) return;
  canvas.width = 28;
  canvas.height = 28;
  const image = context.createImageData(28, 28);
  for (let index = 0; index < 28 * 28; index += 1) {
    const ink = Math.max(0, Math.min(1, input[index] ?? 0));
    const shade = Math.round(255 - ink * 230);
    const offset = index * 4;
    image.data[offset] = shade;
    image.data[offset + 1] = shade;
    image.data[offset + 2] = Math.round(shade * 0.98);
    image.data[offset + 3] = 255;
  }
  context.putImageData(image, 0, 0);
}

function paintMaps(canvas: HTMLCanvasElement, maps: Float32Array, channels: number, size: number): void {
  const context = canvas.getContext("2d");
  if (!context || channels <= 0 || size <= 0) return;
  const columns = Math.min(8, channels);
  const rows = Math.ceil(channels / columns);
  const gap = 2;
  canvas.width = columns * size + (columns - 1) * gap;
  canvas.height = rows * size + (rows - 1) * gap;
  context.fillStyle = "#f4efe8";
  context.fillRect(0, 0, canvas.width, canvas.height);
  let max = 1e-6;
  for (const value of maps) if (value > max) max = value;
  const tile = context.createImageData(size, size);
  for (let channel = 0; channel < channels; channel += 1) {
    const offset = channel * size * size;
    for (let index = 0; index < size * size; index += 1) {
      const tone = Math.max(0, Math.min(1, (maps[offset + index] ?? 0) / max));
      const pixel = index * 4;
      tile.data[pixel] = 244 + (196 - 244) * tone;
      tile.data[pixel + 1] = 239 + (71 - 239) * tone;
      tile.data[pixel + 2] = 232 + (44 - 232) * tone;
      tile.data[pixel + 3] = 255;
    }
    const column = channel % columns;
    const row = Math.floor(channel / columns);
    context.putImageData(tile, column * (size + gap), row * (size + gap));
  }
}

export function VisionPanel({ prediction }: { prediction: Prediction | null }) {
  const inputRef = useRef<HTMLCanvasElement>(null);
  const mapsRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const input = inputRef.current;
    const maps = mapsRef.current;
    if (!prediction || !input || !maps || !prediction.conv1) return;
    paintInput(input, prediction.input);
    paintMaps(maps, prediction.conv1, prediction.conv1Channels, prediction.conv1Size);
  }, [prediction]);

  return (
    <section className="card p-5 sm:p-6" aria-labelledby="vision-title" data-testid="vision-panel">
      <h2 id="vision-title" className="text-lg font-semibold tracking-tight">
        모델이 보는 그림
      </h2>
      <p className="mt-1 max-w-3xl text-[15px] text-muted">
        신경망은 그림을 28×28로 줄여서 봐요. 왼쪽이 그 입력이고, 오른쪽은 첫 번째 층이 반응한 특징
        지도예요.
      </p>
      {!prediction || !prediction.conv1 ? (
        <p className="mt-5 text-[15px] text-muted">그림을 그리면 여기에 나타나요.</p>
      ) : (
        <div className="mt-5 flex flex-col gap-5 sm:flex-row sm:items-start">
          <figure className="shrink-0">
            <canvas
              ref={inputRef}
              className="h-28 w-28 rounded-xl bg-white [image-rendering:pixelated]"
              aria-label="28×28 모델 입력"
            />
            <figcaption className="mt-2 text-sm text-muted">28×28 입력</figcaption>
          </figure>
          <figure className="min-w-0 flex-1">
            <canvas
              ref={mapsRef}
              data-testid="feature-maps"
              className="h-auto w-full max-w-[560px] [image-rendering:pixelated]"
              aria-label="첫 번째 층의 특징 지도"
            />
            <figcaption className="mt-2 text-sm text-muted">
              첫 번째 층의 특징 지도 · 연한 색은 약한 반응
            </figcaption>
          </figure>
        </div>
      )}
    </section>
  );
}
