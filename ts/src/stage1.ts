import { EmbeddingTable, oneHot, oneHotTable } from "./embedding.ts";
import { environment, writeResult } from "./results.ts";
import { gaussian, mulberry32 } from "./rng.ts";
import { cosine, euclidean, matVec, transpose } from "./vector.ts";

const AXES = ["동물", "과일", "도시", "언어", "크기", "사람과 가까움"];
const TABLE: Record<string, number[]> = {
  강아지: [0.9, 0, 0, 0, 0.2, 0.9],
  고양이: [0.9, 0, 0, 0, 0.1, 0.8],
  호랑이: [0.9, 0, 0, 0, 0.8, 0.1],
  사과: [0, 0.9, 0, 0, 0.1, 0.5],
  바나나: [0, 0.9, 0, 0, 0.2, 0.4],
  수박: [0, 0.9, 0, 0, 0.6, 0.3],
  서울: [0, 0, 0.9, 0, 0.9, 0.6],
  부산: [0, 0, 0.9, 0, 0.7, 0.5],
  도쿄: [0, 0, 0.9, 0, 1.0, 0.3],
  파이썬: [0.1, 0, 0, 0.9, 0.6, 0.7],
  러스트: [0, 0, 0, 0.9, 0.4, 0.2],
  타입스크립트: [0, 0, 0, 0.9, 0.5, 0.5],
};

const words = Object.keys(TABLE);
const dense = new EmbeddingTable(words, Object.values(TABLE));
const sparse = oneHotTable(words);

const pairs = [["강아지", "고양이"], ["강아지", "호랑이"], ["강아지", "서울"], ["서울", "부산"], ["사과", "파이썬"]];
const measure = (table: EmbeddingTable, a: string, b: string) => ({
  cosine: cosine(table.lookup(a), table.lookup(b)),
  distance: euclidean(table.lookup(a), table.lookup(b)),
});

const sparsePairs = words.flatMap((a, i) => words.slice(i + 1).map((b) => measure(sparse, a, b)));

const lookupMatches = words.every((word, id) => {
  const product = matVec(transpose(dense.vectors), oneHot(words.length, id));
  return product.every((x, i) => x === dense.lookup(word)[i]);
});

const byDimension = [1, 2, 4, 5, 6].map((dimensions) => {
  const cut = words.map((word) => TABLE[word].slice(0, dimensions));
  const usable = words.filter((_, i) => cut[i].some((x) => x !== 0));
  const table = new EmbeddingTable(usable, cut.filter((v) => v.some((x) => x !== 0)));
  return { dimensions, zeroVectors: words.length - usable.length, neighbors: table.nearest("강아지", 3) };
});

const SEED = 42;
const COUNT = 200;
const random = [2, 8, 32, 128, 512].map((dimensions) => {
  const rng = mulberry32(SEED);
  const vectors = Array.from({ length: COUNT }, () => Array.from({ length: dimensions }, () => gaussian(rng)));
  const cosines = vectors.flatMap((a, i) => vectors.slice(i + 1).map((b) => Math.abs(cosine(a, b))));
  return {
    dimensions,
    pairs: cosines.length,
    meanAbsCosine: cosines.reduce((sum, x) => sum + x, 0) / cosines.length,
    maxAbsCosine: cosines.reduce((max, x) => Math.max(max, x), 0),
  };
});

const storage = [words.length, 10_000, 50_000].map((vocabulary) => ({
  vocabulary,
  oneHotNumbers: vocabulary * vocabulary,
  denseNumbers: vocabulary * (vocabulary === words.length ? AXES.length : 128),
  denseDimensions: vocabulary === words.length ? AXES.length : 128,
}));

writeResult("stage1/results.json", {
  environment: environment(),
  seed: SEED,
  axes: AXES,
  table: TABLE,
  comparison: pairs.map(([a, b]) => ({ a, b, oneHot: measure(sparse, a, b), dense: measure(dense, a, b) })),
  oneHotAllPairs: {
    pairs: sparsePairs.length,
    cosines: [...new Set(sparsePairs.map((p) => p.cosine))],
    distances: [...new Set(sparsePairs.map((p) => p.distance))],
  },
  neighbors: Object.fromEntries(words.map((word) => [word, dense.nearest(word, 3)])),
  oneHotTimesTableEqualsLookup: lookupMatches,
  byDimension,
  random,
  storage,
});
