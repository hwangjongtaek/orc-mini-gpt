import { lineChart, table } from "../chart.ts";
import { readResult, writeResult } from "../results.ts";

interface Check { analytic: number[]; numeric: number[]; relativeError: number }
interface Stage3 {
  operations: (Check & { name: string; inputs: number[] })[];
  mutations: { name: string; failures: (Check & { expression: string })[] }[];
  mlp: { runs: { seed: number; parameters: number; graphNodes: number; seconds: number; curve: [number, number][]; unseenLoss: number; trainingAccuracy: number; unseenAccuracy: number }[] };
  word2vec: { microsecondsPerExample: { hand: number[]; engine: number[] } };
  extreme: { score: number; handLoss: number; handGradient: number; engineLoss: string; engineGradient: string }[];
}

const numbers = (xs: number[]) => xs.map((x) => String(Number(x.toFixed(6)))).join(", ");
const percent = (x: number) => `${(x * 100).toFixed(1)}%`;
const short = (x: string) => (Number.isFinite(Number(x)) ? Number(x).toFixed(4) : x);

export function stage3(): void {
  const r = readResult<Stage3>("stage3/results.json");
  writeResult("stage3/operations.md", table(["식", "입력", "역전파 기울기", "수치 미분", "상대 오차"],
    r.operations.map((o) => [`\`${o.name}\``, o.inputs.join(", "), numbers(o.analytic), numbers(o.numeric), o.relativeError.toExponential(1)])));
  writeResult("stage3/mutations.md", table(["일부러 넣은 오류", "검사에 걸린 식", "`x*x + x` (x=3, 정답 7)"],
    r.mutations.map((m) => [m.name, m.failures.map((f) => `\`${f.expression}\``).join(", "), numbers(m.failures.find((f) => f.expression === "x*x + x")?.analytic ?? [7])])));
  writeResult("stage3/mlp.md", table(["시드", "처음 손실", "마지막 손실", "학습 정확도", "새 점 정확도", "새 점 손실", "시간(초)"],
    r.mlp.runs.map((m) => [m.seed, m.curve[0][1].toFixed(3), m.curve.at(-1)![1].toFixed(4), percent(m.trainingAccuracy), percent(m.unseenAccuracy), m.unseenLoss.toFixed(3), m.seconds.toFixed(2)])));
  writeResult("stage3/mlp.svg", lineChart({
    title: "직접 만든 엔진으로 학습한 MLP의 손실", xLabel: "스텝", yLabel: "손실",
    description: `두 초승달 분류에서 시드 세 개 모두 손실이 약 0.7~0.8에서 0.01 아래로 내려가는 곡선.`,
    series: r.mlp.runs.map((m) => ({ name: `시드 ${m.seed}`, points: m.curve })),
  }));
  const speed = (name: string, xs: number[]) => {
    const sorted = [...xs].sort((a, b) => a - b);
    return [name, sorted[Math.floor(sorted.length / 2)].toFixed(1), `${sorted[0].toFixed(1)}~${sorted.at(-1)!.toFixed(1)}`, xs.length];
  };
  writeResult("stage3/speed.md", table(["방법", "예제 하나당 중앙값(µs)", "범위(µs)", "반복"],
    [speed("손으로 유도한 기울기", r.word2vec.microsecondsPerExample.hand), speed("자동 미분 엔진", r.word2vec.microsecondsPerExample.engine)]));
  writeResult("stage3/extreme.md", table(["점수", "2단계 손실", "2단계 기울기", "엔진 손실", "엔진 기울기"],
    r.extreme.map((e) => [e.score, e.handLoss.toFixed(4), e.handGradient.toFixed(4), short(e.engineLoss), short(e.engineGradient)])));
}
