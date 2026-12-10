import { readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";

const banned = /[\u3040-\u30ff\u3400-\u9fff]/;

function filesIn(directory: string): string[] {
  const found: string[] = [];
  for (const name of readdirSync(directory)) {
    const path = join(directory, name);
    if (statSync(path).isDirectory()) found.push(...filesIn(path));
    else if (/\.(ts|tsx|css|html)$/.test(name)) found.push(path);
  }
  return found;
}

describe("copy", () => {
  it("does not use Chinese or Japanese characters in the interface", () => {
    const root = join(import.meta.dirname, "../..");
    const files = [...filesIn(join(root, "src")), join(root, "index.html")];
    const hits = files.flatMap((path) => {
      const text = readFileSync(path, "utf8");
      return banned.test(text) ? [path] : [];
    });
    expect(hits).toEqual([]);
  });
});
