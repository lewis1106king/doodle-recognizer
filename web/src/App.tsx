import { useCallback, useEffect, useRef, useState } from "react";
import { DrawCanvas, type DrawCanvasHandle } from "./components/DrawCanvas";
import { PredictionList } from "./components/PredictionList";
import { VisionPanel } from "./components/VisionPanel";
import { EXAMPLES } from "./data/examples";
import { useGame } from "./hooks/useGame";
import { usePrefersReducedMotion } from "./hooks/usePrefersReducedMotion";
import { formatParams, formatScore, formatSeconds } from "./lib/format";
import { missMessage } from "./lib/korean";
import type { ClassInfo, Metrics, Prediction } from "./lib/labels";
import { infer, loadModel } from "./lib/model";
import { prepareInput } from "./lib/preprocess";

type Status = "loading" | "ready" | "error";

function Mark() {
  return (
    <svg viewBox="0 0 32 32" className="h-10 w-10 shrink-0" aria-hidden="true">
      <rect width="32" height="32" rx="10" fill="#f6e4dc" />
      <path fill="#c4472c" d="M16 5.2 18.5 12h7.1l-5.7 4.2 2.2 6.8L16 18.8l-6.1 4.2 2.2-6.8L6.4 12h7.1z" />
    </svg>
  );
}

export default function App() {
  const canvasRef = useRef<DrawCanvasHandle>(null);
  const sessionRef = useRef<Awaited<ReturnType<typeof loadModel>>["session"] | null>(null);
  const tokenRef = useRef(0);
  const timerRef = useRef<number | null>(null);
  const lastInferRef = useRef(0);
  const [status, setStatus] = useState<Status>("loading");
  const [loadError, setLoadError] = useState("");
  const [classes, setClasses] = useState<ClassInfo[]>([]);
  const [metrics, setMetrics] = useState<Metrics | null>(null);
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [empty, setEmpty] = useState(true);
  const [mode, setMode] = useState<"draw" | "game">("draw");
  const reduced = usePrefersReducedMotion();

  const clearPrediction = useCallback(() => {
    tokenRef.current += 1;
    setPrediction(null);
    setEmpty(true);
  }, []);

  const game = useGame({
    enabled: mode === "game" && status === "ready",
    classCount: classes.length,
    prediction,
    onRoundStart: () => {
      canvasRef.current?.clear();
      clearPrediction();
    },
  });

  const runInference = useCallback(async () => {
    const handle = canvasRef.current;
    const session = sessionRef.current;
    if (!handle || !session) return;
    if (handle.isEmpty()) {
      setEmpty(true);
      setPrediction(null);
      return;
    }
    setEmpty(false);
    const raster = handle.getRaster();
    if (!raster) return;
    const prepared = prepareInput(raster);
    if (!prepared.hasInk) {
      setPrediction(null);
      return;
    }
    const token = (tokenRef.current += 1);
    try {
      const result = await infer(session, prepared.data);
      if (token !== tokenRef.current) return;
      setPrediction({ ...result, input: prepared.data });
    } catch (error) {
      if (token !== tokenRef.current) return;
      setStatus("error");
      setLoadError(error instanceof Error ? error.message : "추론에 실패했어요");
    }
  }, []);

  const scheduleInference = useCallback(() => {
    const handle = canvasRef.current;
    if (!handle || handle.isEmpty()) {
      if (timerRef.current !== null) window.clearTimeout(timerRef.current);
      timerRef.current = null;
      setEmpty(true);
      setPrediction(null);
      return;
    }
    setEmpty(false);
    const now = performance.now();
    const elapsed = now - lastInferRef.current;
    const invoke = () => {
      lastInferRef.current = performance.now();
      timerRef.current = null;
      void runInference();
    };
    if (elapsed >= 90) {
      if (timerRef.current !== null) window.clearTimeout(timerRef.current);
      invoke();
      return;
    }
    if (timerRef.current !== null) return;
    timerRef.current = window.setTimeout(invoke, 90 - elapsed);
  }, [runInference]);

  useEffect(() => {
    let alive = true;
    loadModel()
      .then((loaded) => {
        if (!alive) return;
        sessionRef.current = loaded.session;
        setClasses(loaded.classes);
        setMetrics(loaded.metrics);
        setStatus("ready");
      })
      .catch((error: unknown) => {
        if (!alive) return;
        setStatus("error");
        setLoadError(error instanceof Error ? error.message : "모델을 불러오지 못했어요");
      });
    return () => {
      alive = false;
      if (timerRef.current !== null) window.clearTimeout(timerRef.current);
    };
  }, []);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "z" && !event.shiftKey) {
        event.preventDefault();
        canvasRef.current?.undo();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const target = classes[game.target];
  const guess = game.guess === null ? null : classes[game.guess];
  const locked = game.active && game.phase !== "draw";

  return (
    <div className="mx-auto min-h-screen max-w-6xl px-4 py-5 sm:px-6 sm:py-8">
      <a
        href="#draw-panel"
        className="sr-only focus:not-sr-only focus:absolute focus:top-3 focus:left-3 focus:z-10 focus:rounded-full focus:bg-ink focus:px-4 focus:py-3 focus:text-white"
      >
        캔버스로 이동
      </a>
      <p data-testid="model-status" data-status={status} className="sr-only">
        {status === "ready" ? "준비됨" : status === "error" ? loadError : "불러오는 중"}
      </p>

      <header className="mb-5 flex flex-col gap-4 sm:mb-6 sm:flex-row sm:items-end sm:justify-between">
        <div className="flex items-start gap-3">
          <Mark />
          <div>
            <h1 className="text-[1.7rem] leading-tight font-semibold tracking-tight sm:text-3xl">낙서 인식기</h1>
            <p className="mt-1 max-w-xl text-[15px] text-muted">
              직접 학습시킨 작은 신경망이 브라우저에서 낙서를 읽습니다. 그림은 서버로 나가지 않아요.
            </p>
            {metrics ? (
              <p className="mt-2 text-sm text-muted tabular-nums">
                {metrics.num_classes}종류 · 테스트 정확도 {(metrics.test_accuracy * 100).toFixed(1)}% · 파라미터{" "}
                {formatParams(metrics.parameters)}
              </p>
            ) : null}
          </div>
        </div>
        <div className="grid grid-cols-2 rounded-full bg-white p-1 shadow-[inset_0_0_0_1px_#e4dcd2]" role="tablist" aria-label="모드">
          <button
            type="button"
            role="tab"
            aria-selected={mode === "draw"}
            className={`min-h-11 rounded-full px-3 text-[15px] font-semibold transition-colors duration-150 ${mode === "draw" ? "bg-ink text-white" : "text-muted"}`}
            onClick={() => setMode("draw")}
          >
            자유롭게 그리기
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={mode === "game"}
            className={`min-h-11 rounded-full px-3 text-[15px] font-semibold transition-colors duration-150 ${mode === "game" ? "bg-ink text-white" : "text-muted"}`}
            onClick={() => setMode("game")}
            disabled={status !== "ready"}
          >
            20초 안에 그려라
          </button>
        </div>
      </header>

      <div className="grid items-start gap-4 lg:grid-cols-[minmax(0,1.15fr)_minmax(280px,0.85fr)]">
        <section id="draw-panel" className="card p-3 sm:p-4" aria-labelledby="canvas-title">
          <h2 id="canvas-title" className="sr-only">
            캔버스
          </h2>
          {game.active && target ? (
            <div className="px-2 pt-2 pb-3">
              <p className="text-sm text-muted">20초 안에 그려라</p>
              <div className="mt-1 flex items-end justify-between gap-3">
                <p className="text-3xl font-semibold tracking-tight break-keep sm:text-4xl" data-testid="game-prompt">
                  {target.ko}
                </p>
                <p className="text-2xl font-semibold text-accent tabular-nums" data-testid="game-timer">
                  {formatSeconds(game.msLeft)}
                  <span className="ml-1 text-base font-medium text-muted">초</span>
                </p>
              </div>
              <div className="mt-3 h-1.5 overflow-hidden rounded-full bg-accent-soft" aria-hidden="true">
                <div
                  className="h-full rounded-full bg-accent"
                  style={{
                    width: `${(game.msLeft / 20000) * 100}%`,
                    transition: "width 120ms linear",
                  }}
                />
              </div>
              <p className="mt-3 text-sm text-muted tabular-nums">
                점수 {formatScore(game.score)} · 연속 {game.streak}
                {game.best > 0 ? ` · 최고 ${formatScore(game.best)}` : ""}
              </p>
            </div>
          ) : null}

          <div className="relative mx-auto aspect-square w-[min(100%,50dvh)] lg:w-[min(100%,460px)]">
            <DrawCanvas ref={canvasRef} disabled={locked} onChange={scheduleInference} />
            {empty && mode === "draw" ? (
              <p className="pointer-events-none absolute inset-0 grid place-items-center text-[15px] text-muted">
                여기에 그려 보세요
              </p>
            ) : null}
            {game.active && game.phase === "success" ? (
              <div className="pointer-events-none absolute inset-0 grid place-items-center">
                <div className="rounded-full bg-good-soft px-5 py-3 text-center text-good shadow-sm">
                  <p className="text-lg font-semibold">맞았어요</p>
                  <p className="text-sm tabular-nums">+{formatScore(game.gained)}점</p>
                </div>
              </div>
            ) : null}
            {game.active && game.phase === "fail" && target ? (
              <div className="pointer-events-none absolute inset-x-4 bottom-4 rounded-2xl bg-white/95 px-4 py-3 text-[15px] shadow-sm">
                <p>{missMessage(target.ko, guess?.ko ?? null)}</p>
              </div>
            ) : null}
          </div>

          <div className="mt-3 flex flex-wrap gap-2 px-1 pb-1">
            <button type="button" className="btn btn-quiet" onClick={() => canvasRef.current?.undo()} disabled={empty}>
              되돌리기
            </button>
            <button type="button" className="btn btn-quiet" onClick={() => canvasRef.current?.clear()}>
              지우기
            </button>
            {mode === "draw"
              ? EXAMPLES.map((example) => (
                  <button
                    key={example.slug}
                    type="button"
                    className="btn btn-quiet"
                    disabled={status !== "ready"}
                    onClick={() => {
                      void canvasRef.current?.replay(example.strokes, !reduced);
                    }}
                  >
                    {example.ko}
                  </button>
                ))
              : null}
            {game.active ? (
              <button type="button" className="btn btn-quiet" onClick={game.skip}>
                건너뛰기
              </button>
            ) : null}
          </div>
        </section>

        <PredictionList classes={classes} prediction={prediction} status={status} error={loadError} />
      </div>

      <div className="mt-4">
        <VisionPanel prediction={prediction} />
      </div>

      <footer className="mt-8 flex flex-col gap-2 pb-6 text-sm text-muted sm:flex-row sm:items-center sm:justify-between">
        <p>
          학습 데이터는 Google Quick, Draw! (CC BY 4.0)의 일부입니다.
        </p>
        <a
          className="inline-flex min-h-11 items-center font-semibold text-accent-ink underline decoration-accent-soft underline-offset-4"
          href="https://github.com/lewis1106king/doodle-recognizer"
        >
          소스 코드
        </a>
      </footer>
    </div>
  );
}
