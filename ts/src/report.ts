import { existsSync } from "node:fs";
import { resolve } from "node:path";
import { stage1 } from "./report/stage1.ts";
import { stage2 } from "./report/stage2.ts";
import { stage3 } from "./report/stage3.ts";
import { stage4 } from "./report/stage4.ts";
import { stage5 } from "./report/stage5.ts";
import { stage8 } from "./report/stage8.ts";
import { stage6, stage7, VARIANTS } from "./report/training.ts";
import { REPO } from "./results.ts";

const REPORTS = [
  { needs: ["stage1/results.json"], report: stage1 },
  { needs: ["stage2/results.json"], report: stage2 },
  { needs: ["stage3/results.json"], report: stage3 },
  { needs: ["stage4/results.json"], report: stage4 },
  { needs: ["stage5/results.json"], report: stage5 },
  { needs: ["stage6/main.json", "stage6/sizing.json", "stage6/reload.json"], report: stage6 },
  { needs: [...VARIANTS.map((v) => v.file), "stage7/checkpoints.json"], report: stage7 },
  { needs: ["stage8/results.json"], report: stage8 },
];

for (const { needs, report } of REPORTS) {
  const missing = needs.filter((file) => !existsSync(resolve(REPO, "results", file)));
  if (missing.length === 0) report();
  else console.log(`skipped: missing results/${missing.join(", results/")}`);
}
