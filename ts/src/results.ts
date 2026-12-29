import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { cpus, loadavg } from "node:os";
import { dirname, resolve } from "node:path";

export const REPO = resolve(import.meta.dirname, "../..");

export function writeResult(path: string, value: unknown): void {
  const file = resolve(REPO, "results", path);
  mkdirSync(dirname(file), { recursive: true });
  writeFileSync(file, typeof value === "string" ? value : JSON.stringify(value, null, 1) + "\n");
  console.log(`wrote results/${path}`);
}

export function readResult<T>(path: string): T {
  return JSON.parse(readFileSync(resolve(REPO, "results", path), "utf8")) as T;
}

export function environment() {
  return { cpu: cpus()[0].model, node: process.version, loadAverage: loadavg().map((x) => Number(x.toFixed(2))) };
}
