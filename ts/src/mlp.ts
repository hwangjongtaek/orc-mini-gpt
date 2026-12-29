import { sum, Value } from "./autodiff.ts";
import { gaussian, type Rng } from "./rng.ts";

interface Neuron {
  weights: Value[];
  bias: Value;
}

export class Mlp {
  readonly #layers: Neuron[][];

  constructor(sizes: readonly number[], rng: Rng) {
    this.#layers = sizes.slice(1).map((outputs, i) =>
      Array.from({ length: outputs }, () => ({
        weights: Array.from({ length: sizes[i] }, () => new Value(gaussian(rng) / Math.sqrt(sizes[i]))),
        bias: new Value(0),
      })));
  }

  get parameters(): Value[] {
    return this.#layers.flat().flatMap(({ weights, bias }) => [...weights, bias]);
  }

  forward(input: readonly number[]): Value[] {
    let activations: Value[] = input.map((x) => new Value(x));
    this.#layers.forEach((layer, depth) => {
      const sums = layer.map(({ weights, bias }) => sum(weights.map((w, i) => w.mul(activations[i]))).add(bias));
      activations = depth === this.#layers.length - 1 ? sums : sums.map((s) => s.tanh());
    });
    return activations;
  }
}

export interface Sample {
  input: [number, number];
  label: 0 | 1;
}

export function twoMoons(count: number, noise: number, rng: Rng): Sample[] {
  return Array.from({ length: count }, (_, i) => {
    const angle = Math.PI * rng();
    const label = (i % 2) as 0 | 1;
    const [x, y] = label === 0 ? [Math.cos(angle), Math.sin(angle)] : [1 - Math.cos(angle), 0.5 - Math.sin(angle)];
    return { input: [x + noise * gaussian(rng), y + noise * gaussian(rng)], label };
  });
}

export function meanLoss(model: Mlp, samples: readonly Sample[]): Value {
  const losses = samples.map(({ input, label }) => {
    const p = model.forward(input)[0].sigmoid();
    return (label === 1 ? p : p.neg().add(1)).log().neg();
  });
  return sum(losses).div(samples.length);
}

export function accuracy(model: Mlp, samples: readonly Sample[]): number {
  return samples.filter(({ input, label }) => (model.forward(input)[0].data > 0 ? 1 : 0) === label).length / samples.length;
}

export function step(parameters: readonly Value[], loss: Value, learningRate: number): void {
  for (const p of parameters) p.grad = 0;
  loss.backward();
  for (const p of parameters) p.data -= learningRate * p.grad;
}
