import { forwardRef, useEffect, useImperativeHandle, useRef } from "react";
import { STROKE_RATIO, type ExampleStroke } from "../data/examples";
import type { Raster } from "../lib/preprocess";

export interface DrawCanvasHandle {
  clear: () => void;
  undo: () => void;
  getRaster: () => Raster | null;
  isEmpty: () => boolean;
  replay: (strokes: ExampleStroke[], animate: boolean) => Promise<void>;
}

interface Props {
  disabled?: boolean;
  onChange: () => void;
}

type Point = [number, number];

function wait(ms: number): Promise<void> {
  return new Promise((resolve) => {
    window.setTimeout(resolve, ms);
  });
}

function drawStroke(
  context: CanvasRenderingContext2D,
  stroke: ExampleStroke,
  width: number,
  height: number,
): void {
  const points = stroke.points;
  const first = points[0];
  if (!first) return;
  const xOf = (point: Point) => point[0] * width;
  const yOf = (point: Point) => point[1] * height;
  if (points.length === 1) {
    context.beginPath();
    context.arc(xOf(first), yOf(first), context.lineWidth / 2, 0, Math.PI * 2);
    context.fill();
    return;
  }
  context.beginPath();
  context.moveTo(xOf(first), yOf(first));
  if (stroke.sharp || points.length < 3) {
    for (let index = 1; index < points.length; index += 1) {
      const point = points[index];
      if (point) context.lineTo(xOf(point), yOf(point));
    }
  } else {
    for (let index = 1; index < points.length - 1; index += 1) {
      const current = points[index];
      const next = points[index + 1];
      if (!current || !next) continue;
      context.quadraticCurveTo(xOf(current), yOf(current), (xOf(current) + xOf(next)) / 2, (yOf(current) + yOf(next)) / 2);
    }
    const last = points[points.length - 1];
    if (last) context.lineTo(xOf(last), yOf(last));
  }
  context.stroke();
}

export const DrawCanvas = forwardRef<DrawCanvasHandle, Props>(function DrawCanvas({ disabled, onChange }, ref) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const strokesRef = useRef<ExampleStroke[]>([]);
  const drawingRef = useRef<Point[] | null>(null);
  const onChangeRef = useRef(onChange);
  const disabledRef = useRef(disabled);
  const replayToken = useRef(0);
  onChangeRef.current = onChange;
  disabledRef.current = disabled;

  const redraw = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const context = canvas.getContext("2d", { willReadFrequently: true });
    if (!context) return;
    const cssWidth = canvas.clientWidth || 1;
    const cssHeight = canvas.clientHeight || 1;
    const scaleX = canvas.width / cssWidth;
    const scaleY = canvas.height / cssHeight;
    context.setTransform(scaleX, 0, 0, scaleY, 0, 0);
    context.fillStyle = "#fffefb";
    context.fillRect(0, 0, cssWidth, cssHeight);
    context.lineCap = "round";
    context.lineJoin = "round";
    context.strokeStyle = "#1c1917";
    context.fillStyle = "#1c1917";
    context.lineWidth = Math.max(8, cssWidth * STROKE_RATIO);
    const active = drawingRef.current;
    const strokes = active ? [...strokesRef.current, { sharp: false, points: active }] : strokesRef.current;
    for (const stroke of strokes) drawStroke(context, stroke, cssWidth, cssHeight);
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const resize = () => {
      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const width = Math.max(1, Math.round(rect.width * dpr));
      const height = Math.max(1, Math.round(rect.height * dpr));
      if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
      }
      redraw();
    };
    resize();
    const observer = new ResizeObserver(resize);
    observer.observe(canvas);
    return () => observer.disconnect();
  }, []);

  const notify = () => onChangeRef.current();

  const clear = () => {
    replayToken.current += 1;
    strokesRef.current = [];
    drawingRef.current = null;
    redraw();
    notify();
  };

  const undo = () => {
    replayToken.current += 1;
    strokesRef.current = strokesRef.current.slice(0, -1);
    drawingRef.current = null;
    redraw();
    notify();
  };

  const replay = async (strokes: ExampleStroke[], animate: boolean) => {
    const token = (replayToken.current += 1);
    strokesRef.current = [];
    drawingRef.current = null;
    redraw();
    if (!animate) {
      strokesRef.current = strokes;
      redraw();
      notify();
      return;
    }
    for (const stroke of strokes) {
      const built: Point[] = [];
      strokesRef.current = [...strokesRef.current, { sharp: stroke.sharp, points: built }];
      for (const point of stroke.points) {
        if (replayToken.current !== token) return;
        built.push(point);
        redraw();
        notify();
        await wait(stroke.sharp ? 26 : 12);
      }
    }
    if (replayToken.current === token) notify();
  };

  useImperativeHandle(ref, () => ({
    clear,
    undo,
    replay,
    isEmpty: () => strokesRef.current.length === 0 && drawingRef.current === null,
    getRaster: () => {
      const canvas = canvasRef.current;
      if (!canvas) return null;
      const context = canvas.getContext("2d", { willReadFrequently: true });
      if (!context) return null;
      const image = context.getImageData(0, 0, canvas.width, canvas.height);
      return { data: image.data, width: image.width, height: image.height };
    },
  }));

  const pointFrom = (clientX: number, clientY: number, rect: DOMRect): Point => [
    Math.min(1, Math.max(0, (clientX - rect.left) / rect.width)),
    Math.min(1, Math.max(0, (clientY - rect.top) / rect.height)),
  ];

  return (
    <canvas
      ref={canvasRef}
      data-testid="draw-canvas"
      aria-label="낙서를 그리는 칸"
      className={`block h-full w-full touch-none rounded-[22px] bg-[#fffefb] ${disabled ? "pointer-events-none" : "cursor-crosshair"}`}
      onPointerDown={(event) => {
        if (disabledRef.current || event.button !== 0) return;
        replayToken.current += 1;
        event.currentTarget.setPointerCapture(event.pointerId);
        const rect = event.currentTarget.getBoundingClientRect();
        drawingRef.current = [pointFrom(event.clientX, event.clientY, rect)];
        redraw();
        notify();
      }}
      onPointerMove={(event) => {
        if (!drawingRef.current) return;
        const rect = event.currentTarget.getBoundingClientRect();
        const events = event.nativeEvent.getCoalescedEvents?.() ?? [event.nativeEvent];
        for (const item of events) drawingRef.current.push(pointFrom(item.clientX, item.clientY, rect));
        redraw();
        notify();
      }}
      onPointerUp={() => {
        if (!drawingRef.current) return;
        const stroke = drawingRef.current;
        drawingRef.current = null;
        if (stroke.length > 0) strokesRef.current = [...strokesRef.current, { sharp: false, points: stroke }];
        redraw();
        notify();
      }}
      onPointerCancel={() => {
        drawingRef.current = null;
        redraw();
      }}
    />
  );
});
