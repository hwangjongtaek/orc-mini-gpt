import { sum, Value } from "./autodiff.ts";
import type { Word2Vec } from "./word2vec.ts";

/** The loss of Word2Vec.gradients, written only as a forward pass. */
export function pairLoss(center: readonly Value[], targets: readonly (readonly Value[])[]): Value {
  return sum(targets.map((u, i) => {
    const score = sum(u.map((x, k) => x.mul(center[k])));
    return (i === 0 ? score : score.neg()).sigmoid().log().neg();
  }));
}

export class AutodiffWord2Vec {
  readonly center: Value[][];
  readonly context: Value[][];

  constructor(source: Word2Vec) {
    const rows = (data: Float64Array) =>
      Array.from({ length: source.size }, (_, id) => Array.from(data.subarray(id * source.dimensions, (id + 1) * source.dimensions), (x) => new Value(x)));
    this.center = rows(source.center);
    this.context = rows(source.context);
  }

  update(center: number, targets: readonly number[], learningRate: number): number {
    const touched = [this.center[center], ...[...new Set(targets)].map((id) => this.context[id])].flat();
    for (const p of touched) p.grad = 0;
    const loss = pairLoss(this.center[center], targets.map((id) => this.context[id]));
    loss.backward();
    for (const p of touched) p.data -= learningRate * p.grad;
    return loss.data;
  }
}
