import { attentionHeatmap, lineChart, literalCell, table } from "../chart.ts";
import { readResult, writeResult } from "../results.ts";
import { tokenMatchHeading, tokenMatchShare, type TokenMatch } from "./token-match.ts";

interface Point { step: number; train: number; validation: number; batchMean?: number }
interface Segment { fromStep: number; toStep: number; stepSeconds: number; evaluationSeconds: number; totalSeconds: number; startLoad: number; endLoad: number }
interface Training {
  modelConfig: { layers: number; heads: number; width: number; context: number; dropout: number };
  trainConfig: { steps: number; batch: number; learning_rate: number; data_share: number; seed: number };
  parameters: number; segments: Segment[]; history: Point[]; samples: { step: number; prompt: string; text: string }[];
}
interface Sizing { rows: { threads: number; layers: number; heads: number; width: number; context: number; parameters: number; medianMilliseconds: number; minMilliseconds: number; maxMilliseconds: number }[] }
interface Reload {
  texts: string[]; seeds: number[];
  wrongHeads: { heads: number; validationLoss: number }[];
  attention: { tokens: string[]; weights: number[][][][] };
}
interface Checkpoints {
  prompts: string[];
  tokenMatchLength?: number;
  rows: (TokenMatch & { name: string; step: number; samples: string[] })[];
}

const count = (n: number) => n.toLocaleString("en-US");
const minutes = (seconds: number) => (seconds / 60).toFixed(1);
const total = (run: Training, key: "stepSeconds" | "evaluationSeconds" | "totalSeconds") => run.segments.reduce((sum, s) => sum + s[key], 0);
const best = (run: Training) => run.history.reduce((low, p) => (p.validation < low.validation ? p : low));

export function stage6(): void {
  const main = readResult<Training>("stage6/main.json");
  const sizing = readResult<Sizing>("stage6/sizing.json");
  writeResult("stage6/sizing.md", table(["스레드", "층", "헤드", "차원", "컨텍스트", "파라미터", "스텝당 중앙값(ms)", "범위(ms)", "20분에 가능한 스텝"],
    sizing.rows.map((r) => [r.threads, r.layers, r.heads, r.width, r.context, count(r.parameters), r.medianMilliseconds.toFixed(0),
      `${r.minMilliseconds.toFixed(0)}~${r.maxMilliseconds.toFixed(0)}`, count(Math.round(1_200_000 / r.medianMilliseconds / 100) * 100)])));
  const picked = main.history.filter((p) => [0, 250, 500, 1000, 2000, 4000, 6000, 8000, main.trainConfig.steps].includes(p.step));
  writeResult("stage6/loss.md", table(["스텝", "학습 손실", "검증 손실"], picked.map((p) => [count(p.step), p.train.toFixed(3), p.validation.toFixed(3)])));
  writeResult("stage6/loss.svg", lineChart({
    title: "학습 손실", xLabel: "스텝", yLabel: "손실",
    description: `학습 손실이 ${main.history[0].train.toFixed(2)}에서 시작해 ${count(main.trainConfig.steps)}스텝에서 ${main.history.at(-1)!.train.toFixed(2)}로 내려가는 곡선.`,
    series: [{ name: "학습 손실 (고정된 창)", points: main.history.map((p) => [p.step, p.train]) }],
  }));
  writeResult("stage6/time.md", table(["구간", "학습(분)", "평가와 샘플(분)", "전체(분)", "스텝당(ms)", "부하(1분 평균) 시작 → 끝"], [
    ...main.segments.map((s) => [`${count(s.fromStep)} → ${count(s.toStep)}`, minutes(s.stepSeconds), minutes(s.evaluationSeconds), minutes(s.totalSeconds),
      ((s.stepSeconds / (s.toStep - s.fromStep)) * 1000).toFixed(0), `${s.startLoad.toFixed(1)} → ${s.endLoad.toFixed(1)}`]),
    ...(main.segments.length > 1 ? [["합계", minutes(total(main, "stepSeconds")), minutes(total(main, "evaluationSeconds")), minutes(total(main, "totalSeconds")),
      ((total(main, "stepSeconds") / main.trainConfig.steps) * 1000).toFixed(0), "-"]] : []),
  ]));
  writeResult("stage6/samples.md", table(["스텝", "이어 쓴 글"], main.samples.map((s) => [count(s.step), literalCell(s.text)])));
  const reload = readResult<Reload>("stage6/reload.json");
  writeResult("stage6/reload.md", table(["시드", "이어 쓴 글"], reload.texts.map((t, i) => [reload.seeds[i], literalCell(t)])));
  writeResult("stage6/heads.md", table(["불러올 때 헤드 수", "검증 손실"], reload.wrongHeads.map((h, i) => [i === 0 ? `${h.heads} (저장할 때와 같음)` : h.heads, h.validationLoss.toFixed(3)])));
  reload.attention.weights[0].forEach((weights, head) => writeResult(`stage6/attention-head-${head + 1}.svg`, attentionHeatmap(
    `학습 후 어텐션 (1층, ${head + 1}번 헤드)`, "행은 보는 토큰, 열은 보이는 토큰이다. 학습 뒤에는 특정 토큰에 가중치가 몰린다.", reload.attention.tokens, weights)));
}

export const VARIANTS = [
  { file: "stage6/main.json", name: "기준" },
  { file: "stage7/dropout.json", name: "드롭아웃 0.2" },
  { file: "stage7/quarter.json", name: "학습 데이터 25%" },
  { file: "stage7/small.json", name: "작은 모델" },
];

export function stage7(): void {
  const runs = VARIANTS.map(({ file, name }) => ({ name, run: readResult<Training>(file) }));
  const main = runs[0].run;
  const low = best(main);
  writeResult("stage7/main.svg", lineChart({
    title: "기준 설정의 학습 손실과 검증 손실", xLabel: "스텝", yLabel: "손실",
    description: `학습 손실은 ${main.history.at(-1)!.train.toFixed(2)}까지 계속 내려가고, 검증 손실은 ${count(low.step)}스텝에서 ${low.validation.toFixed(2)}로 가장 낮은 뒤 ${main.history.at(-1)!.validation.toFixed(2)}가 된다.`,
    series: [{ name: "학습", points: main.history.map((p) => [p.step, p.train]) }, { name: "검증", points: main.history.map((p) => [p.step, p.validation]) }],
    markers: [{ x: low.step, label: `검증 최저 ${low.validation.toFixed(3)} (스텝 ${count(low.step)})` }],
  }));
  const [quarter, others] = [runs.find((r) => r.name.includes("25%"))!.run, runs.filter((r) => !r.name.includes("25%"))];
  writeResult("stage7/validation.svg", lineChart({
    title: "설정별 검증 손실 (500스텝부터)", xLabel: "스텝", yLabel: "손실",
    description: `${others.map(({ name, run }) => `${name}은 ${count(best(run).step)}스텝에서 ${best(run).validation.toFixed(2)}로 가장 낮다`).join(", ")}.`,
    series: others.map(({ name, run }) => ({ name, points: run.history.filter((p) => p.step >= 500).map((p) => [p.step, p.validation]) })),
  }));
  writeResult("stage7/quarter.svg", lineChart({
    title: "학습 데이터 25%의 학습 손실과 검증 손실", xLabel: "스텝", yLabel: "손실",
    description: `검증 손실은 ${count(best(quarter).step)}스텝에서 ${best(quarter).validation.toFixed(2)}로 가장 낮고 ${quarter.history.at(-1)!.validation.toFixed(2)}까지 오른다. 학습 손실은 ${quarter.history.at(-1)!.train.toFixed(2)}까지 내려간다.`,
    series: [{ name: "학습", points: quarter.history.map((p) => [p.step, p.train]) }, { name: "검증", points: quarter.history.map((p) => [p.step, p.validation]) }],
    markers: [{ x: best(quarter).step, label: `검증 최저 ${best(quarter).validation.toFixed(3)} (스텝 ${count(best(quarter).step)})` }],
  }));
  writeResult("stage7/comparison.md", table(
    ["설정", "파라미터", "최저 검증 손실", "그 스텝", "마지막 학습 손실", "마지막 검증 손실", "마지막 차이"],
    runs.map(({ name, run }) => {
      const [b, last] = [best(run), run.history.at(-1)!];
      return [name, count(run.parameters), b.validation.toFixed(3), count(b.step), last.train.toFixed(3), last.validation.toFixed(3), (last.validation - last.train).toFixed(3)];
    }),
  ));
  writeResult("stage7/history.md", table(["스텝", "학습 손실", "검증 손실", "차이"],
    main.history.filter((p, i) => i % 4 === 0 || p.step === low.step).map((p) => [count(p.step), p.train.toFixed(3), p.validation.toFixed(3), (p.validation - p.train).toFixed(3)])));
  const { prompts, rows, tokenMatchLength } = readResult<Checkpoints>("stage7/checkpoints.json");
  writeResult("stage7/checkpoints.md", table(["체크포인트", "스텝", "프롬프트", "이어 쓴 글 (시드 1)"], prompts.slice(0, 3).flatMap((prompt, i) =>
    rows.map((row) => [row.name === "best" ? "검증 손실 최저" : "마지막", count(row.step), prompt, literalCell(row.samples[i], 170)]))));
  writeResult("stage7/copied.md", table(["체크포인트", "스텝", tokenMatchHeading(tokenMatchLength)],
    rows.map((row) => [row.name === "best" ? "검증 손실 최저" : "마지막", count(row.step), `${(tokenMatchShare(row) * 100).toFixed(2)}%`])));
}
