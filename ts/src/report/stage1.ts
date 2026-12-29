import { lineChart, table } from "../chart.ts";
import { readResult, writeResult } from "../results.ts";

interface Measure { cosine: number; distance: number }
interface Neighbor { word: string; similarity: number }
interface Stage1 {
  axes: string[];
  table: Record<string, number[]>;
  comparison: { a: string; b: string; oneHot: Measure; dense: Measure }[];
  neighbors: Record<string, Neighbor[]>;
  byDimension: { dimensions: number; zeroVectors: number; neighbors: Neighbor[] }[];
  random: { dimensions: number; pairs: number; meanAbsCosine: number; maxAbsCosine: number }[];
  storage: { vocabulary: number; oneHotNumbers: number; denseNumbers: number; denseDimensions: number }[];
}

const list = (neighbors: Neighbor[]) => neighbors.map((n) => `${n.word} ${n.similarity.toFixed(3)}`).join(", ");

export function stage1(): void {
  const r = readResult<Stage1>("stage1/results.json");
  writeResult("stage1/table.md", table(["단어", ...r.axes], Object.entries(r.table).map(([word, v]) => [word, ...v])));
  writeResult("stage1/comparison.md", table(
    ["단어 쌍", "원-핫 코사인", "원-핫 거리", "밀집 코사인", "밀집 거리"],
    r.comparison.map((c) => [`${c.a}, ${c.b}`, c.oneHot.cosine.toFixed(3), c.oneHot.distance.toFixed(3), c.dense.cosine.toFixed(3), c.dense.distance.toFixed(3)]),
  ));
  writeResult("stage1/neighbors.md", table(["단어", "가까운 단어 3개 (코사인)"], Object.entries(r.neighbors).map(([word, n]) => [word, list(n)])));
  writeResult("stage1/by-dimension.md", table(
    ["남긴 차원 수", "영벡터가 된 단어", "강아지의 이웃 3개 (코사인)"],
    r.byDimension.map((d) => [d.dimensions, d.zeroVectors, list(d.neighbors)]),
  ));
  writeResult("stage1/random.md", table(
    ["차원", "쌍의 수", "코사인 절댓값 평균", "코사인 절댓값 최대"],
    r.random.map((d) => [d.dimensions, d.pairs.toLocaleString("en-US"), d.meanAbsCosine.toFixed(3), d.maxAbsCosine.toFixed(3)]),
  ));
  writeResult("stage1/storage.md", table(
    ["어휘 수", "원-핫에 필요한 숫자", "밀집 차원", "밀집에 필요한 숫자"],
    r.storage.map((s) => [s.vocabulary, s.oneHotNumbers, s.denseDimensions, s.denseNumbers].map((n) => n.toLocaleString("en-US"))),
  ));
  writeResult("stage1/random.svg", lineChart({
    title: "무작위 벡터 200개의 쌍별 코사인 절댓값",
    description: `차원이 2에서 512로 늘면 무작위 벡터 쌍의 코사인 절댓값 평균이 ${r.random[0].meanAbsCosine.toFixed(3)}에서 ${r.random.at(-1)!.meanAbsCosine.toFixed(3)}로 줄어드는 선 그래프.`,
    xLabel: "차원 (로그 눈금)",
    yLabel: "|코사인|",
    logX: true,
    xTicks: r.random.map((d) => d.dimensions),
    yRange: [0, 1.05],
    series: [
      { name: "평균", points: r.random.map((d) => [d.dimensions, d.meanAbsCosine]) },
      { name: "최대", points: r.random.map((d) => [d.dimensions, d.maxAbsCosine]) },
    ],
  }));
}
