import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import type { Value } from "./autodiff.ts";
import { checkExpression, EXPRESSIONS } from "./autodiff-check.ts";

const MUTATIONS = [
  { name: "기울기를 더하지 않고 덮어씀", from: /this\.#pending \+= grad/g, to: "this.#pending = grad" },
  { name: "위상 정렬을 뒤집지 않음", from: /\.topologicalOrder\(\)\.reverse\(\)/, to: ".topologicalOrder()" },
  { name: "tanh 미분에 출력 대신 입력을 사용", from: /1 - out \* out/, to: "1 - this.data * this.data" },
];

/** Breaks the engine on purpose, one line at a time, and lists the expressions the gradient check rejects. */
export async function runMutations() {
  const source = readFileSync(resolve(import.meta.dirname, "autodiff.ts"), "utf8");
  const directory = mkdtempSync(join(tmpdir(), "autodiff-"));
  try {
    const results = [];
    for (const [i, { name, from, to }] of MUTATIONS.entries()) {
      const mutated = source.replace(from, to);
      if (mutated === source) throw new Error(`mutation did not apply: ${name}`);
      const file = join(directory, `mutant-${i}.ts`);
      writeFileSync(file, mutated);
      const module = (await import(pathToFileURL(file).href)) as { Value: typeof Value };
      const failures = Object.entries(EXPRESSIONS)
        .map(([expression, spec]) => ({ expression, ...checkExpression(module.Value, spec) }))
        .filter((r) => !(r.relativeError < 1e-6));
      results.push({ name, failures });
    }
    return results;
  } finally {
    rmSync(directory, { recursive: true });
  }
}
