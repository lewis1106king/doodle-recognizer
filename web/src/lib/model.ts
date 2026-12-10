import * as ort from "onnxruntime-web/wasm";
import { parseLabels, parseMetrics, type ClassInfo, type Metrics } from "./labels";
import { softmax, topK, type Ranked } from "./softmax";

export interface Inference {
  probs: number[];
  top: Ranked[];
  conv1: Float32Array | null;
  conv1Channels: number;
  conv1Size: number;
}

export interface LoadedModel {
  session: ort.InferenceSession;
  classes: ClassInfo[];
  metrics: Metrics | null;
}

let loading: Promise<LoadedModel> | null = null;

function asset(path: string): string {
  return `${import.meta.env.BASE_URL}${path}`;
}

function asFloat32(data: ort.Tensor["data"]): Float32Array {
  if (data instanceof Float32Array) return data;
  return Float32Array.from(data as ArrayLike<number>);
}

export function loadModel(): Promise<LoadedModel> {
  loading ??= actuallyLoad();
  return loading;
}

async function actuallyLoad(): Promise<LoadedModel> {
  ort.env.wasm.wasmPaths = asset("ort/");
  ort.env.wasm.numThreads = 1;
  const [session, labelResponse, metricResponse] = await Promise.all([
    ort.InferenceSession.create(asset("model.onnx"), {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    }),
    fetch(asset("labels.json")),
    fetch(asset("metrics.json")),
  ]);
  if (!labelResponse.ok) throw new Error("라벨을 불러오지 못했어요");
  const classes = parseLabels(await labelResponse.json());
  const metrics = metricResponse.ok ? parseMetrics(await metricResponse.json()) : null;
  return { session, classes, metrics };
}

export async function infer(session: ort.InferenceSession, input: Float32Array): Promise<Inference> {
  const tensor = new ort.Tensor("float32", input, [1, 1, 28, 28]);
  const output = await session.run({ input: tensor });
  const names = session.outputNames;
  const logitsTensor = output.logits ?? output[names[0] ?? ""];
  if (!logitsTensor) throw new Error("모델 출력이 비어 있어요");
  const probs = softmax(Array.from(asFloat32(logitsTensor.data)));
  const convTensor = output.conv1 ?? (names[1] ? output[names[1]] : undefined);
  let conv1: Float32Array | null = null;
  let conv1Channels = 0;
  let conv1Size = 28;
  if (convTensor) {
    conv1 = asFloat32(convTensor.data).slice();
    conv1Channels = convTensor.dims[1] ?? 0;
    conv1Size = convTensor.dims[2] ?? 28;
  }
  return { probs, top: topK(probs, 5), conv1, conv1Channels, conv1Size };
}
