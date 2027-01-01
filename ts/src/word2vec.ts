import { EmbeddingTable } from "./embedding.ts";
import { gaussian, mulberry32, shuffle, type Rng } from "./rng.ts";

export interface Config {
  dimensions: number;
  window: number;
  negatives: number;
  learningRate: number;
  epochs: number;
  minCount: number;
  subsample: number;
  shuffle: "every-epoch" | "once" | "never";
  seed: number;
}

export interface Vocabulary {
  words: string[];
  counts: number[];
  ids: Map<string, number>;
}

export function buildVocabulary(sentences: readonly string[][], minCount: number): Vocabulary {
  const counts = new Map<string, number>();
  for (const sentence of sentences) for (const word of sentence) counts.set(word, (counts.get(word) ?? 0) + 1);
  const kept = [...counts].filter(([, count]) => count >= minCount).sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1));
  return { words: kept.map(([word]) => word), counts: kept.map(([, count]) => count), ids: new Map(kept.map(([word], id) => [word, id])) };
}

export function* skipGramPairs(sentence: readonly number[], window: number, rng: Rng): Generator<[center: number, context: number]> {
  for (let i = 0; i < sentence.length; i++) {
    const reach = 1 + Math.floor(rng() * window);
    for (let j = Math.max(0, i - reach); j <= Math.min(sentence.length - 1, i + reach); j++)
      if (j !== i) yield [sentence[i], sentence[j]];
  }
}

/** Draws word ids in proportion to count^0.75. */
export function negativeSampler(counts: readonly number[], rng: Rng): () => number {
  const cumulative = new Float64Array(counts.length);
  let total = 0;
  counts.forEach((count, id) => (cumulative[id] = total += count ** 0.75));
  return () => {
    const target = rng() * total;
    let low = 0;
    let high = counts.length - 1;
    while (low < high) {
      const middle = (low + high) >> 1;
      if (cumulative[middle] > target) high = middle;
      else low = middle + 1;
    }
    return low;
  };
}

export class Word2Vec {
  readonly size: number;
  readonly dimensions: number;
  readonly center: Float64Array;
  readonly context: Float64Array;

  constructor(size: number, dimensions: number, rng: Rng) {
    this.size = size;
    this.dimensions = dimensions;
    this.center = Float64Array.from({ length: size * dimensions }, () => gaussian(rng) / dimensions);
    this.context = Float64Array.from({ length: size * dimensions }, () => gaussian(rng) / dimensions);
  }

  /**
   * Loss of one example: -log σ(u_0·v) - Σ_k log σ(-u_k·v), where targets[0] is the true context.
   * Writes ∂L/∂v into centerGradient and σ(u_i·v) - label_i into errors. ∂L/∂u_i is errors[i] · v.
   */
  gradients(center: number, targets: readonly number[], centerGradient: Float64Array, errors: Float64Array): number {
    const d = this.dimensions;
    const v = center * d;
    let loss = 0;
    centerGradient.fill(0);
    for (let i = 0; i < targets.length; i++) {
      const u = targets[i] * d;
      let score = 0;
      for (let k = 0; k < d; k++) score += this.context[u + k] * this.center[v + k];
      const label = i === 0 ? 1 : 0;
      const signed = label ? score : -score;
      loss += signed > 0 ? Math.log1p(Math.exp(-signed)) : -signed + Math.log1p(Math.exp(signed));
      errors[i] = 1 / (1 + Math.exp(-score)) - label;
      for (let k = 0; k < d; k++) centerGradient[k] += errors[i] * this.context[u + k];
    }
    return loss;
  }

  update(center: number, targets: readonly number[], centerGradient: Float64Array, errors: Float64Array, learningRate: number): void {
    const d = this.dimensions;
    const v = center * d;
    for (let i = 0; i < targets.length; i++) {
      const u = targets[i] * d;
      const step = learningRate * errors[i];
      for (let k = 0; k < d; k++) this.context[u + k] -= step * this.center[v + k];
    }
    for (let k = 0; k < d; k++) this.center[v + k] -= learningRate * centerGradient[k];
  }

  table(words: readonly string[]): EmbeddingTable {
    return new EmbeddingTable(words, words.map((_, id) => Array.from(this.center.subarray(id * this.dimensions, (id + 1) * this.dimensions))));
  }
}

export interface LossPoint {
  pairs: number;
  epoch: number;
  loss: number;
}

export function train(sentences: readonly string[][], vocabulary: Vocabulary, config: Config, logPoints = 100) {
  if (config.negatives > 0 && vocabulary.words.length < 2) {
    throw new RangeError("negative sampling requires at least two vocabulary words");
  }
  const rng = mulberry32(config.seed);
  const model = new Word2Vec(vocabulary.words.length, config.dimensions, rng);
  const before = model.table(vocabulary.words);
  const encoded = sentences.map((s) => s.map((w) => vocabulary.ids.get(w)).filter((id) => id !== undefined));
  const tokens = encoded.reduce((sum, s) => sum + s.length, 0);
  const keep = vocabulary.counts.map((count) => Math.min(1, Math.sqrt((config.subsample * tokens) / count)));
  const sample = negativeSampler(vocabulary.counts, rng);
  const centerGradient = new Float64Array(config.dimensions);
  const errors = new Float64Array(config.negatives + 1);
  const targets = new Array<number>(config.negatives + 1);
  const curve: LossPoint[] = [];
  const total = tokens * config.epochs;
  let [seen, pairs, windowLoss, windowPairs] = [0, 0, 0, 0];

  for (let epoch = 0; epoch < config.epochs; epoch++) {
    if (config.shuffle === "every-epoch" || (config.shuffle === "once" && epoch === 0)) shuffle(encoded, rng);
    for (const sentence of encoded) {
      const learningRate = config.learningRate * Math.max(1e-4, 1 - seen / total);
      const kept = sentence.filter((id) => rng() < keep[id]);
      for (const [center, context] of skipGramPairs(kept, config.window, rng)) {
        targets[0] = context;
        for (let k = 1; k < targets.length; k++) {
          do targets[k] = sample();
          while (targets[k] === context);
        }
        windowLoss += model.gradients(center, targets, centerGradient, errors);
        model.update(center, targets, centerGradient, errors, learningRate);
        pairs++;
        windowPairs++;
      }
      seen += sentence.length;
      if (seen >= (total * (curve.length + 1)) / logPoints && windowPairs > 0) {
        curve.push({ pairs, epoch: seen / tokens, loss: windowLoss / windowPairs });
        windowLoss = windowPairs = 0;
      }
    }
  }
  return { model, before, after: model.table(vocabulary.words), curve, pairs, tokens };
}
