import { readCorpus } from "./corpus.ts";
import type { EmbeddingTable } from "./embedding.ts";
import { gradientCheck, STEP } from "./gradient-check.ts";
import { environment, readResult, writeResult } from "./results.ts";
import { mulberry32 } from "./rng.ts";
import { cosine } from "./vector.ts";
import { buildVocabulary, train, Word2Vec, type Config, type Vocabulary } from "./word2vec.ts";
import { josaStripper, segment, type Segmenter } from "./words.ts";

const BASE: Config = { dimensions: 64, window: 4, negatives: 5, learningRate: 0.1, epochs: 10, minCount: 5, subsample: 1e-4, shuffle: "every-epoch", seed: 1 };

const RELATED: [string, string][] = [
  ["학습", "훈련"], ["서버", "클라이언트"], ["입력", "출력"], ["읽기", "쓰기"], ["스레드", "프로세스"], ["테이블", "컬럼"],
  ["python", "rust"], ["kafka", "flink"], ["airflow", "dbt"], ["인코더", "디코더"], ["장점", "단점"], ["이전", "이후"],
  ["프로듀서", "컨슈머"], ["배치", "스트리밍"], ["클래스", "객체"], ["함수", "메서드"], ["곤도르", "모르도르"], ["간달프", "프로도"],
  ["텍스처", "셰이더"], ["cpu", "gpu"], ["보안", "인증"], ["테스트", "리팩터링"], ["인덱스", "쿼리"], ["토큰", "임베딩"],
];
const SHOWN = ["모델", "스레드", "테이블", "프로도", "rust", "학습"];

const lines = readCorpus().flatMap((d) => d.text.split("\n"));
const corpora = Object.fromEntries((["whitespace", "strip-josa"] as const).map((s) => {
  const sentences = segment(lines, s);
  return [s, { sentences, vocabulary: buildVocabulary(sentences, BASE.minCount) }];
})) as Record<Segmenter, { sentences: string[][]; vocabulary: Vocabulary }>;
const SHARED_PAIRS = RELATED.filter((pair) => pair.every((word) => Object.values(corpora).every(({ vocabulary }) => vocabulary.ids.has(word))));
const stem = josaStripper(corpora.whitespace.sentences.flat());

function mean(values: readonly number[]): number {
  return values.reduce((sum, x) => sum + x, 0) / values.length;
}

function quality(table: EmbeddingTable) {
  const pairs = SHARED_PAIRS;
  const ranks = pairs.map(([a, b]) => table.nearest(a, table.words.length).findIndex((n) => n.word === b) + 1).sort((x, y) => x - y);
  const rng = mulberry32(7);
  const random = () => table.vectors[Math.floor(rng() * table.words.length)];
  const queries = [...new Set(pairs.flat())];
  const inflected = queries.flatMap((word) => table.nearest(word, 10).map((n) => (stem(n.word) === stem(word) ? 1 : 0)));
  return {
    relatedCosine: mean(pairs.map(([a, b]) => cosine(table.lookup(a), table.lookup(b)))),
    randomCosine: mean(Array.from({ length: 10_000 }, () => cosine(random(), random()))),
    medianRank: ranks[Math.floor(ranks.length / 2)],
    inTop10: ranks.filter((r) => r <= 10).length,
    sameStemInTop10: mean(inflected),
  };
}

const neighbors = (table: EmbeddingTable) =>
  Object.fromEntries(SHOWN.map((word) => [word, table.words.includes(word) ? table.nearest(word, 6) : null]));

const variants: { name: string; segmenter?: Segmenter; change?: Partial<Config> }[] = [
  { name: "기준" },
  { name: "기준, 시드 2", change: { seed: 2 } },
  { name: "기준, 시드 3", change: { seed: 3 } },
  { name: "윈도 2", change: { window: 2 } },
  { name: "윈도 8", change: { window: 8 } },
  { name: "차원 16", change: { dimensions: 16 } },
  { name: "차원 128", change: { dimensions: 128 } },
  { name: "학습률 0.025", change: { learningRate: 0.025 } },
  { name: "학습률 0.2", change: { learningRate: 0.2 } },
  { name: "문서 순서대로", change: { shuffle: "never" } },
  { name: "한 번만 섞기", change: { shuffle: "once" } },
  { name: "공백 분리", segmenter: "whitespace" },
];

const only = process.argv.slice(2);
const runs = variants.filter(({ name }) => only.length === 0 || only.includes(name)).map(({ name, segmenter = "strip-josa", change }) => {
  const config = { ...BASE, ...change };
  const { sentences, vocabulary } = corpora[segmenter];
  const started = performance.now();
  const { before, after, curve, pairs, tokens } = train(sentences, vocabulary, config);
  const seconds = (performance.now() - started) / 1000;
  const run = {
    name, segmenter, config, vocabulary: vocabulary.words.length, tokens, pairs, seconds,
    firstLoss: curve[0].loss, lastLoss: curve.at(-1)!.loss, curve,
    before: quality(before), after: quality(after), neighborsBefore: neighbors(before), neighborsAfter: neighbors(after),
  };
  console.log(name, seconds.toFixed(1) + "s", run.firstLoss.toFixed(3), run.lastLoss.toFixed(3), JSON.stringify(run.after));
  return run;
});

const checks = [1, 2, 3].map((seed) => {
  const { loss, maxRelativeError, checked } = gradientCheck(new Word2Vec(20, 8, mulberry32(seed)), 0, [1, 2, 3, 3, 4, 5]);
  return { seed, loss, checked, maxRelativeError };
});

const surface = corpora.whitespace.vocabulary.words;
const forms = Object.fromEntries(["모델", "데이터", "스레드", "python"].map((word) => [word, surface.filter((w) => stem(w) === word)]));

writeResult("stage2/results.json", {
  environment: environment(),
  corpus: {
    lines: lines.length,
    ...Object.fromEntries(Object.entries(corpora).map(([name, { sentences, vocabulary }]) => [name, {
      tokens: sentences.flat().length,
      distinct: new Set(sentences.flat()).size,
      vocabulary: vocabulary.words.length,
      coverage: vocabulary.counts.reduce((a, b) => a + b, 0) / sentences.flat().length,
    }])),
    forms,
  },
  indistinguishableLoss: -Math.log(1 / (1 + BASE.negatives)) - BASE.negatives * Math.log(BASE.negatives / (1 + BASE.negatives)),
  gradientCheck: { step: STEP, checks },
  related: { pairs: RELATED, shared: SHARED_PAIRS },
  runs: only.length === 0 ? runs : [...readResult<{ runs: typeof runs }>("stage2/results.json").runs.filter(({ name }) => !only.includes(name)), ...runs],
});
