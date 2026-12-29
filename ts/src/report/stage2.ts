import { lineChart, table, type Series } from "../chart.ts";
import { readResult, writeResult } from "../results.ts";

interface Neighbor { word: string; similarity: number }
interface Quality { relatedCosine: number; randomCosine: number; medianRank: number; inTop10: number; sameStemInTop10: number }
interface Run {
  name: string; segmenter: string; vocabulary: number; tokens: number; pairs: number; seconds: number; firstLoss: number; lastLoss: number;
  curve: { pairs: number; epoch: number; loss: number }[];
  before: Quality; after: Quality;
  neighborsBefore: Record<string, Neighbor[] | null>; neighborsAfter: Record<string, Neighbor[] | null>;
}
interface CorpusStats { tokens: number; distinct: number; vocabulary: number; coverage: number }
interface Stage2 {
  corpus: { whitespace: CorpusStats; "strip-josa": CorpusStats; forms: Record<string, string[]> };
  gradientCheck: { checks: { seed: number; loss: number; checked: number; maxRelativeError: number }[] };
  related: { shared: string[][] };
  indistinguishableLoss: number;
  runs: Run[];
}

const count = (n: number) => n.toLocaleString("en-US");
const list = (neighbors: Neighbor[] | null) => neighbors?.slice(0, 5).map((n) => `${n.word} ${n.similarity.toFixed(2)}`).join(", ") ?? "(어휘에 없음)";

export function stage2(): void {
  const r = readResult<Stage2>("stage2/results.json");
  const run = (name: string) => r.runs.find((x) => x.name === name)!;
  const curve = (name: string, label = name): Series => ({ name: label, points: run(name).curve.map((p) => [p.epoch, p.loss]) });
  const chart = (title: string, description: string, series: Series[]) =>
    lineChart({ title, description, xLabel: "에폭", yLabel: "손실", series });
  const base = run("기준");
  const whitespace = run("공백 분리");

  writeResult("stage2/loss.svg", chart("기준 설정의 학습 손실", `기준 설정의 손실이 처음 구간 평균 ${base.firstLoss.toFixed(3)}에서 마지막 구간 평균 ${base.lastLoss.toFixed(3)}로 내려가는 곡선. 시드 세 개의 곡선이 거의 겹친다.`,
    [curve("기준", "시드 1"), curve("기준, 시드 2", "시드 2"), curve("기준, 시드 3", "시드 3")]));
  writeResult("stage2/learning-rate.svg", chart("학습률에 따른 손실", "학습률 0.025, 0.1, 0.2의 손실 곡선 비교.",
    [curve("기준", "0.1 (기준)"), curve("학습률 0.025", "0.025"), curve("학습률 0.2", "0.2")]));
  writeResult("stage2/order.svg", chart("문장을 넣는 순서에 따른 손실", "문서 순서대로 넣으면 손실이 에폭마다 같은 모양으로 오르내리고, 매 에폭 섞으면 작은 톱니가 생기며, 한 번만 섞은 곡선도 함께 비교한다.",
    [curve("기준", "매 에폭 섞기"), curve("한 번만 섞기"), curve("문서 순서대로")]));
  writeResult("stage2/neighbors.md", table(["단어", "학습 전", "학습 후"], Object.keys(base.neighborsAfter).map((w) => [w, list(base.neighborsBefore[w]), list(base.neighborsAfter[w])])));
  writeResult("stage2/segmenter-neighbors.md", table(["단어", "공백 분리", "조사 분리 (기준)"], Object.keys(base.neighborsAfter).map((w) => [w, list(whitespace.neighborsAfter[w]), list(base.neighborsAfter[w])])));
  const qualityRow = (name: string, q: Quality) => [q.relatedCosine.toFixed(3), q.randomCosine.toFixed(3), q.medianRank, `${q.inTop10}/${r.related.shared.length}`];
  writeResult("stage2/comparison.md", table(
    ["설정", "마지막 손실", "관련 쌍 코사인", "무작위 쌍 코사인", "관련 단어 순위 중앙값", "10위 안", "학습 쌍", "시간(초)"],
    [["학습 전", "-", ...qualityRow("", base.before), "-", "-"], ...r.runs.map((x) => [x.name, x.lastLoss.toFixed(3), ...qualityRow(x.name, x.after), count(x.pairs), x.seconds.toFixed(1)])],
  ));
  writeResult("stage2/segmenter.md", table(["항목", "공백 분리", "조사 분리"], [
    ["서로 다른 단어", count(r.corpus.whitespace.distinct), count(r.corpus["strip-josa"].distinct)],
    ["5번 이상 나온 단어(어휘)", count(r.corpus.whitespace.vocabulary), count(r.corpus["strip-josa"].vocabulary)],
    ["어휘가 덮는 본문 비율", `${(r.corpus.whitespace.coverage * 100).toFixed(1)}%`, `${(r.corpus["strip-josa"].coverage * 100).toFixed(1)}%`],
    ["이웃 10개 중 같은 단어의 다른 어형", `${(whitespace.after.sameStemInTop10 * 100).toFixed(1)}%`, `${(base.after.sameStemInTop10 * 100).toFixed(1)}%`],
    ["관련 단어 순위 중앙값", whitespace.after.medianRank, base.after.medianRank],
  ]));
  writeResult("stage2/forms.md", table(["줄기", "공백 분리 어휘에 있는 어형 수", "예"], Object.entries(r.corpus.forms).map(([w, forms]) => [w, forms.length, forms.slice(0, 8).join(", ")])));
  writeResult("stage2/gradient.md", table(["시드", "손실", "비교한 미분값", "최대 상대 오차"], r.gradientCheck.checks.map((c) => [c.seed, c.loss.toFixed(4), c.checked, c.maxRelativeError.toExponential(1)])));
}
