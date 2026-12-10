export interface ClassInfo {
  index: number;
  slug: string;
  en: string;
  ko: string;
}

export interface Metrics {
  parameters: number;
  test_accuracy: number;
  top5_accuracy: number;
  num_classes: number;
  quantization: string;
}

export interface Prediction {
  probs: number[];
  top: { index: number; prob: number }[];
  input: Float32Array;
  conv1: Float32Array | null;
  conv1Channels: number;
  conv1Size: number;
}

export function parseLabels(value: unknown): ClassInfo[] {
  if (!value || typeof value !== "object" || !("classes" in value)) {
    throw new Error("라벨 파일을 읽지 못했어요");
  }
  const classes = (value as { classes?: unknown }).classes;
  if (!Array.isArray(classes) || classes.length === 0) {
    throw new Error("라벨 파일을 읽지 못했어요");
  }
  return classes.map((item, index) => {
    if (!item || typeof item !== "object") throw new Error("라벨 파일을 읽지 못했어요");
    const record = item as Record<string, unknown>;
    if (typeof record.slug !== "string" || typeof record.en !== "string" || typeof record.ko !== "string") {
      throw new Error("라벨 파일을 읽지 못했어요");
    }
    return { index, slug: record.slug, en: record.en, ko: record.ko };
  });
}

export function parseMetrics(value: unknown): Metrics | null {
  if (!value || typeof value !== "object") return null;
  const record = value as Record<string, unknown>;
  if (typeof record.test_accuracy !== "number" || typeof record.parameters !== "number") return null;
  return {
    parameters: record.parameters,
    test_accuracy: record.test_accuracy,
    top5_accuracy: typeof record.top5_accuracy === "number" ? record.top5_accuracy : 0,
    num_classes: typeof record.num_classes === "number" ? record.num_classes : 0,
    quantization: typeof record.quantization === "string" ? record.quantization : "onnx",
  };
}
