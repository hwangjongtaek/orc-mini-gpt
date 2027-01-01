import assert from "node:assert/strict";
import { test } from "node:test";
import { EmbeddingTable, oneHotTable } from "../src/embedding.ts";
import { cosine, dot, euclidean, matVec, norm, transpose } from "../src/vector.ts";

test("vector operations match hand calculations", () => {
  assert.equal(dot([1, 2, 3], [4, 5, 6]), 32);
  assert.equal(norm([3, 4]), 5);
  assert.equal(euclidean([1, 2], [4, 6]), 5);
  assert.deepEqual(matVec([[1, 2], [3, 4], [5, 6]], [10, 1]), [12, 34, 56]);
  assert.deepEqual(transpose([[1, 2, 3], [4, 5, 6]]), [[1, 4], [2, 5], [3, 6]]);
});

test("cosine similarity ignores length and keeps direction", () => {
  assert.ok(Math.abs(cosine([1, 2], [10, 20]) - 1) < 1e-12);
  assert.ok(Math.abs(cosine([1, 0], [1, 1]) - Math.SQRT1_2) < 1e-12);
  assert.equal(cosine([1, 0], [0, 7]), 0);
  assert.ok(Math.abs(cosine([1, 2], [-1, -2]) + 1) < 1e-12);
});

test("invalid input is rejected instead of returning NaN", () => {
  assert.throws(() => dot([1, 2], [1]), RangeError);
  assert.throws(() => euclidean([1, 2], [1]), RangeError);
  assert.throws(() => euclidean([1], [1, 2]), RangeError);
  assert.throws(() => cosine([0, 0], [1, 1]), RangeError);
});

test("every pair of different one-hot words has similarity 0", () => {
  const table = oneHotTable(["a", "b", "c", "d"]);
  for (const a of table.words)
    for (const b of table.words)
      assert.equal(cosine(table.lookup(a), table.lookup(b)), a === b ? 1 : 0);
});

test("nearest returns the closest words in order and leaves out the query", () => {
  const table = new EmbeddingTable(["x", "far", "near", "middle"], [[1, 0], [-1, 0], [5, 0.1], [1, 1]]);
  assert.deepEqual(table.nearest("x", 3).map((n) => n.word), ["near", "middle", "far"]);
  assert.throws(() => table.nearest("missing", 1), /unknown word/);
});
