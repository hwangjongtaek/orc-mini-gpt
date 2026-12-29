import { existsSync } from "node:fs";
import { resolve } from "node:path";
import { REPO } from "./results.ts";
import { stage1 } from "./report/stage1.ts";

const reports = { stage1 };

for (const [name, report] of Object.entries(reports))
  if (existsSync(resolve(REPO, "results", name))) report();
