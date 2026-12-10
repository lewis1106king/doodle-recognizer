import { copyFileSync, existsSync, mkdirSync, readdirSync, statSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const source = join(root, "node_modules/onnxruntime-web/dist");
const destination = join(root, "public/ort");

if (!existsSync(source)) {
  console.warn("onnxruntime-web is not installed; skipping wasm copy");
  process.exit(0);
}

mkdirSync(destination, { recursive: true });
let copied = 0;
for (const name of readdirSync(source)) {
  if (name !== "ort-wasm-simd-threaded.wasm" && name !== "ort-wasm-simd-threaded.mjs") continue;
  const from = join(source, name);
  const to = join(destination, name);
  if (existsSync(to) && statSync(to).size === statSync(from).size) continue;
  copyFileSync(from, to);
  copied += 1;
}
console.log(`onnx runtime assets ready (${copied} updated)`);
