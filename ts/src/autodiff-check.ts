import type { Value } from "./autodiff.ts";
import { relativeError, STEP } from "./gradient-check.ts";

type ValueClass = typeof Value;
type Expression = (...inputs: Value[]) => Value;

/** One expression per operation, plus cases that reuse a node. Inputs avoid the kink of ReLU at 0. */
export const EXPRESSIONS: Record<string, { inputs: number[]; build: Expression }> = {
  add: { inputs: [2, -3], build: (a, b) => a.add(b) },
  mul: { inputs: [2, -3], build: (a, b) => a.mul(b) },
  "pow(3)": { inputs: [1.7], build: (a) => a.pow(3) },
  "pow(-1)": { inputs: [1.7], build: (a) => a.pow(-1) },
  exp: { inputs: [0.8], build: (a) => a.exp() },
  log: { inputs: [2.4], build: (a) => a.log() },
  tanh: { inputs: [0.6], build: (a) => a.tanh() },
  "relu(+)": { inputs: [1.3], build: (a) => a.relu() },
  "relu(-)": { inputs: [-1.3], build: (a) => a.relu() },
  sub: { inputs: [2, 5], build: (a, b) => a.sub(b) },
  div: { inputs: [2, 5], build: (a, b) => a.div(b) },
  sigmoid: { inputs: [0.4], build: (a) => a.sigmoid() },
  "x*x + x": { inputs: [3], build: (x) => x.mul(x).add(x) },
  "t*(t+x), t=tanh(x*y)": { inputs: [0.5, -0.9], build: (x, y) => { const t = x.mul(y).tanh(); return t.mul(t.add(x)); } },
};

export function checkExpression(V: ValueClass, { inputs, build }: { inputs: number[]; build: Expression }) {
  const nodes = inputs.map((x) => new V(x));
  build(...nodes).backward();
  const at = (i: number, delta: number) => build(...inputs.map((x, j) => new V(x + (i === j ? delta : 0)))).data;
  const numeric = inputs.map((_, i) => (at(i, STEP) - at(i, -STEP)) / (2 * STEP));
  const analytic = nodes.map((n) => n.grad);
  return { analytic, numeric, relativeError: Math.max(...analytic.map((a, i) => relativeError(a, numeric[i]))) };
}
