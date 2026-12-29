import type { Word2Vec } from "./word2vec.ts";

export const STEP = 1e-5;

export function relativeError(a: number, b: number): number {
  return Math.abs(a - b) / Math.max(1e-6, Math.abs(a) + Math.abs(b));
}

/** Compares every hand-derived derivative of one example with a central finite difference. */
export function gradientCheck(model: Word2Vec, center: number, targets: readonly number[]) {
  const d = model.dimensions;
  const centerGradient = new Float64Array(d);
  const errors = new Float64Array(targets.length);
  const loss = model.gradients(center, targets, centerGradient, errors);
  const analytic = { center: new Float64Array(model.center.length), context: new Float64Array(model.context.length) };
  for (let k = 0; k < d; k++) {
    analytic.center[center * d + k] = centerGradient[k];
    targets.forEach((target, i) => (analytic.context[target * d + k] += errors[i] * model.center[center * d + k]));
  }
  const scratch = [new Float64Array(d), new Float64Array(targets.length)] as const;
  const lossNow = () => model.gradients(center, targets, ...scratch);
  let maxRelativeError = 0;
  let checked = 0;
  for (const name of ["center", "context"] as const)
    model[name].forEach((value, i) => {
      model[name][i] = value + STEP;
      const up = lossNow();
      model[name][i] = value - STEP;
      const down = lossNow();
      model[name][i] = value;
      maxRelativeError = Math.max(maxRelativeError, relativeError(analytic[name][i], (up - down) / (2 * STEP)));
      checked++;
    });
  return { loss, maxRelativeError, checked, analytic };
}
