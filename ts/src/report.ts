import { existsSync } from "node:fs";
import { resolve } from "node:path";
import { stage1 } from "./report/stage1.ts";
import { stage2 } from "./report/stage2.ts";
import { stage3 } from "./report/stage3.ts";
import { stage4 } from "./report/stage4.ts";
import { stage5 } from "./report/stage5.ts";
import { REPO } from "./results.ts";

const REPORTS = [
  { needs: ["stage1/results.json"], report: stage1 },
  { needs: ["stage2/results.json"], report: stage2 },
  { needs: ["stage3/results.json"], report: stage3 },
  { needs: ["stage4/results.json"], report: stage4 },
  { needs: ["stage5/results.json"], report: stage5 },
];

for (const { needs, report } of REPORTS) {
  const missing = needs.filter((file) => !existsSync(resolve(REPO, "results", file)));
  if (missing.length === 0) report();
  else console.log(`skipped: missing results/${missing.join(", results/")}`);
}
