import assert from "node:assert/strict";
import { test } from "node:test";
import { Value } from "../src/autodiff.ts";
import { checkExpression, EXPRESSIONS } from "../src/autodiff-check.ts";
import { relativeError, STEP } from "../src/gradient-check.ts";
import { accuracy, meanLoss, Mlp, step, twoMoons } from "../src/mlp.ts";
import { runMutations } from "../src/mutations.ts";
import { mulberry32 } from "../src/rng.ts";
import { AutodiffWord2Vec } from "../src/word2vec-autodiff.ts";
import { Word2Vec } from "../src/word2vec.ts";

for (const [name, spec] of Object.entries(EXPRESSIONS))
  test(`gradient of ${name} matches finite differences`, () => {
    const { relativeError: error } = checkExpression(Value, spec);
    assert.ok(error < 1e-6, `relative error ${error}`);
  });

test("a node used twice receives both gradients", () => {
  const x = new Value(3);
  x.mul(x).add(x).backward();
  assert.equal(x.grad, 7);
});

test("repeated and shared graphs accumulate only the current backward pass", () => {
  const x = new Value(2);
  const shared = x.mul(x);
  const loss = shared.mul(3);
  loss.backward();
  assert.equal(x.grad, 12);
  loss.backward();
  assert.equal(x.grad, 24);
  shared.mul(2).backward();
  assert.equal(x.grad, 32);
  assert.equal(shared.grad, 8);
});

test("a chain of 100,000 operations does not overflow the call stack", () => {
  const x = new Value(1);
  let y = x;
  for (let i = 0; i < 100_000; i++) y = y.add(1);
  y.backward();
  assert.equal(x.grad, 1);
});

test("every parameter gradient of an MLP matches finite differences", () => {
  const model = new Mlp([2, 4, 1], mulberry32(1));
  const samples = twoMoons(6, 0.1, mulberry32(2));
  meanLoss(model, samples).backward();
  for (const p of model.parameters) {
    const value = p.data;
    p.data = value + STEP;
    const up = meanLoss(model, samples).data;
    p.data = value - STEP;
    const down = meanLoss(model, samples).data;
    p.data = value;
    assert.ok(relativeError(p.grad, (up - down) / (2 * STEP)) < 1e-6);
  }
});

test("an MLP learns two moons that it has not seen", () => {
  const model = new Mlp([2, 8, 8, 1], mulberry32(1));
  const [training, unseen] = [twoMoons(80, 0.1, mulberry32(2)), twoMoons(200, 0.1, mulberry32(3))];
  for (let i = 0; i < 150; i++) step(model.parameters, meanLoss(model, training), 1);
  assert.ok(accuracy(model, unseen) > 0.95);
});

test("the engine reproduces the hand-derived Word2Vec updates", () => {
  const rng = mulberry32(4);
  const manual = new Word2Vec(30, 8, rng);
  const automatic = new AutodiffWord2Vec(manual);
  const [centerGradient, errors] = [new Float64Array(8), new Float64Array(4)];
  for (let i = 0; i < 200; i++) {
    const [center, ...targets] = Array.from({ length: 5 }, () => Math.floor(rng() * 30));
    const loss = manual.gradients(center, targets, centerGradient, errors);
    manual.update(center, targets, centerGradient, errors, 0.1);
    assert.ok(Math.abs(automatic.update(center, targets, 0.1) - loss) < 1e-12);
  }
  automatic.center.flat().forEach((p, i) => assert.ok(Math.abs(p.data - manual.center[i]) < 1e-12));
  automatic.context.flat().forEach((p, i) => assert.ok(Math.abs(p.data - manual.context[i]) < 1e-12));
});

test("the gradient check rejects each deliberately broken engine", async () => {
  for (const { name, failures } of await runMutations()) assert.ok(failures.length > 0, name);
});
