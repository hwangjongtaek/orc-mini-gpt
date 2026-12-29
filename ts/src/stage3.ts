import { Value } from "./autodiff.ts";
import { checkExpression, EXPRESSIONS } from "./autodiff-check.ts";
import { relativeError, STEP } from "./gradient-check.ts";
import { accuracy, meanLoss, Mlp, step, twoMoons } from "./mlp.ts";
import { runMutations } from "./mutations.ts";
import { environment, writeResult } from "./results.ts";
import { mulberry32 } from "./rng.ts";
import { AutodiffWord2Vec, pairLoss } from "./word2vec-autodiff.ts";
import { Word2Vec } from "./word2vec.ts";

const operations = Object.entries(EXPRESSIONS).map(([name, spec]) => ({ name, inputs: spec.inputs, ...checkExpression(Value, spec) }));

const STEPS = 300;
const LEARNING_RATE = 1;
const [training, unseen] = [twoMoons(100, 0.15, mulberry32(10)), twoMoons(500, 0.15, mulberry32(11))];

function trainMlp(seed: number, learningRate: number) {
  const model = new Mlp([2, 8, 8, 1], mulberry32(seed));
  const { parameters } = model;
  const curve: [number, number][] = [];
  let graphNodes = 0;
  const started = performance.now();
  for (let i = 0; i <= STEPS; i++) {
    const loss = meanLoss(model, training);
    curve.push([i, loss.data]);
    if (i === 0) graphNodes = loss.topologicalOrder().length;
    if (i < STEPS) step(parameters, loss, learningRate);
  }
  const seconds = (performance.now() - started) / 1000;
  const late = curve.slice(50);
  const highest = late.reduce((top, point) => (point[1] > top[1] ? point : top));
  return {
    seed, learningRate, parameters: parameters.length, graphNodes, seconds, curve,
    highestAfterStep50: { step: highest[0], loss: highest[1], previous: curve[highest[0] - 1][1] },
    unseenLoss: meanLoss(model, unseen).data, trainingAccuracy: accuracy(model, training), unseenAccuracy: accuracy(model, unseen),
  };
}

const mlp = [1, 2, 3].map((seed) => trainMlp(seed, LEARNING_RATE));
const lowerLearningRates = [0.5, 0.25].map((learningRate) => trainMlp(2, learningRate));

const DIMENSIONS = 64;
const EXAMPLES = 2000;
const rng = mulberry32(4);
const initial = () => new Word2Vec(500, DIMENSIONS, mulberry32(5));
const examples = Array.from({ length: EXAMPLES }, () => Array.from({ length: 7 }, () => Math.floor(rng() * 500)));

function trainByHand() {
  const model = initial();
  const [centerGradient, errors] = [new Float64Array(DIMENSIONS), new Float64Array(6)];
  const started = performance.now();
  const losses = examples.map(([center, ...targets]) => {
    const loss = model.gradients(center, targets, centerGradient, errors);
    model.update(center, targets, centerGradient, errors, 0.1);
    return loss;
  });
  return { model, losses, milliseconds: performance.now() - started };
}

function trainByEngine() {
  const model = new AutodiffWord2Vec(initial());
  const started = performance.now();
  const losses = examples.map(([center, ...targets]) => model.update(center, targets, 0.1));
  return { model, losses, milliseconds: performance.now() - started };
}

const maxDifference = (a: ArrayLike<number>, b: ArrayLike<number>) => Array.from(a).reduce((max, x, i) => Math.max(max, Math.abs(x - b[i])), 0);

const rounds = Array.from({ length: 7 }, () => ({ hand: trainByHand(), engine: trainByEngine() })).slice(2);
const [{ hand, engine }] = rounds;
const word2vec = {
  dimensions: DIMENSIONS, examples: EXAMPLES, warmupRounds: 2,
  maxLossDifference: maxDifference(hand.losses, engine.losses),
  maxRelativeLossDifference: hand.losses.reduce((max, x, i) => Math.max(max, relativeError(x, engine.losses[i])), 0),
  maxParameterDifference: Math.max(
    maxDifference(hand.model.center, engine.model.center.flat().map((p) => p.data)),
    maxDifference(hand.model.context, engine.model.context.flat().map((p) => p.data)),
  ),
  graphNodesPerExample: pairLoss(engine.model.center[0], [1, 2, 3, 4, 5, 6].map((id) => engine.model.context[id])).topologicalOrder().length,
  microsecondsPerExample: {
    hand: rounds.map((r) => (r.hand.milliseconds * 1000) / EXAMPLES),
    engine: rounds.map((r) => (r.engine.milliseconds * 1000) / EXAMPLES),
  },
};

const extreme = [-10, -40, -800].map((score) => {
  const stable = new Word2Vec(2, 1, mulberry32(1));
  stable.center[0] = 1;
  stable.context[1] = score;
  const s = new Value(score);
  const loss = s.sigmoid().log().neg();
  loss.backward();
  const errors = new Float64Array(1);
  return {
    score,
    handLoss: stable.gradients(0, [1], new Float64Array(1), errors), handGradient: errors[0],
    engineLoss: String(loss.data), engineGradient: String(s.grad),
  };
});

writeResult("stage3/results.json", {
  environment: environment(),
  step: STEP,
  operations,
  mutations: await runMutations(),
  mlp: { data: { training: training.length, unseen: unseen.length, noise: 0.15 }, sizes: [2, 8, 8, 1], steps: STEPS, runs: mlp, lowerLearningRates },
  word2vec,
  extreme,
});
