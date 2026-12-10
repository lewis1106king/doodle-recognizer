import { formatPercent } from "../lib/format";
import type { ClassInfo, Prediction } from "../lib/labels";

interface Props {
  classes: ClassInfo[];
  prediction: Prediction | null;
  status: "loading" | "ready" | "error";
  error: string;
}

export function PredictionList({ classes, prediction, status, error }: Props) {
  return (
    <section className="card p-5 sm:p-6" aria-labelledby="prediction-title">
      <h2 id="prediction-title" className="text-lg font-semibold tracking-tight">
        상위 예측
      </h2>
      {status === "error" ? (
        <p role="alert" className="mt-4 text-[15px] text-accent-ink">
          {error || "모델을 불러오지 못했어요. 페이지를 새로고침해 주세요."}
        </p>
      ) : status === "loading" ? (
        <p className="mt-4 text-[15px] text-muted">신경망을 불러오고 있어요.</p>
      ) : !prediction ? (
        <p data-testid="predictions-empty" className="mt-4 text-[15px] text-muted">
          선을 그으면 여기에 후보가 나타나요.
        </p>
      ) : (
        <ol className="mt-4 space-y-3" data-testid="predictions">
          {prediction.top.map((item, rank) => {
            const info = classes[item.index];
            if (!info) return null;
            return (
              <li key={info.slug}>
                <div className="mb-1 flex items-baseline justify-between gap-3">
                  <span
                    className="text-[15px] font-semibold"
                    data-testid={rank === 0 ? "top-prediction" : undefined}
                  >
                    {info.ko}
                  </span>
                  <span className="text-sm text-muted tabular-nums">{formatPercent(item.prob)}</span>
                </div>
                <div className="h-2 overflow-hidden rounded-full bg-accent-soft" aria-hidden="true">
                  <div
                    className="h-full rounded-full bg-accent"
                    style={{
                      width: `${item.prob < 0.005 ? 0 : item.prob * 100}%`,
                      transition: "width 200ms cubic-bezier(0.22, 1, 0.36, 1)",
                    }}
                  />
                </div>
              </li>
            );
          })}
        </ol>
      )}
    </section>
  );
}
