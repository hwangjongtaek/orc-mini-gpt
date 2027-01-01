import { mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import assert from "node:assert/strict";
import { test } from "node:test";
import { documentsIn, readCorpus, toPlainText } from "../src/corpus.ts";
import { mulberry32 } from "../src/rng.ts";
import { buildVocabulary, negativeSampler, skipGramPairs, train, Word2Vec } from "../src/word2vec.ts";
import { josaStripper, segment, splitWords } from "../src/words.ts";
import { gradientCheck } from "../src/gradient-check.ts";

test("plain text keeps prose and drops markup, code, tables, and link lists", () => {
  const markdown = [
    "---", "title: x", "---", "", '<figure class="post-figure">', "<svg><text>그림</text></svg>", "</figure>", "",
    "## 본문", "", "**임베딩**은 [벡터](/a.html)입니다.", "", "- [x] `dot` 구현", "", "```python", "code = 1", "```", "",
    "| 표 | 값 |", "| --- | --- |", "", "### 다음 학습 (Next Learning)", "", "- [링크](/b.html)", "", "## 결론", "", "> 끝입니다.",
  ].join("\n");
  assert.equal(toPlainText(markdown), "임베딩은 벡터입니다.\ndot 구현\n끝입니다.");
});

test("the corpus ships with the repository", () => {
  assert.equal(readCorpus().length, 434);
});

test("a folder of Markdown files becomes documents ordered by path", () => {
  const folder = join(mkdtempSync(join(tmpdir(), "corpus-")), "notes");
  mkdirSync(join(folder, "b"), { recursive: true });
  writeFileSync(join(folder, "b", "one.md"), "# 제목\n\n**둘째** 글");
  writeFileSync(join(folder, "a.md"), "첫째 글");
  writeFileSync(join(folder, "skip.txt"), "제외");
  assert.deepEqual(documentsIn(folder), [{ path: "notes/a.md", text: "첫째 글" }, { path: "notes/b/one.md", text: "둘째 글" }]);
});

test("words are lower-cased runs of Hangul or Latin letters", () => {
  assert.deepEqual(splitWords("Python의 GIL은, 락(lock) 1개!"), ["python의", "gil은", "락", "lock", "개"]);
});

test("josa is stripped only when the corpus shows the stem with other endings", () => {
  const strip = josaStripper(["모델", "모델은", "모델을", "회의", "회의를", "python", "python의", "python은"]);
  assert.equal(strip("모델은"), "모델");
  assert.equal(strip("python의"), "python");
  assert.equal(strip("회의"), "회의");
  assert.deepEqual(segment(["모델은 모델을 모델"], "whitespace"), [["모델은", "모델을", "모델"]]);
  assert.deepEqual(segment(["모델은 모델을 모델"], "strip-josa"), [["모델", "모델", "모델"]]);
});

test("skip-gram pairs join each word with neighbours inside the window", () => {
  assert.deepEqual([...skipGramPairs([7, 8, 9], 1, () => 0)], [[7, 8], [8, 7], [8, 9], [9, 8]]);
  const reaches = [...skipGramPairs([1, 2, 3, 4, 5, 6, 7, 8], 2, mulberry32(1))].map(([a, b]) => Math.abs(a - b));
  assert.deepEqual([...new Set(reaches)].sort(), [1, 2]);
});

test("negative samples follow count^0.75", () => {
  const sample = negativeSampler([16, 1], mulberry32(3));
  const draws = Array.from({ length: 20_000 }, sample);
  assert.ok(Math.abs(draws.filter((id) => id === 0).length / draws.length - 8 / 9) < 0.01);
});

test("the hand-derived gradient matches finite differences, also when a negative repeats", () => {
  for (const targets of [[1, 2, 3], [1, 2, 2], [0, 4, 4]]) {
    const { maxRelativeError, checked } = gradientCheck(new Word2Vec(5, 6, mulberry32(9)), 0, targets);
    assert.equal(checked, 60);
    assert.ok(maxRelativeError < 1e-6, `relative error ${maxRelativeError}`);
  }
});

test("training with one word requires zero negative samples", () => {
  const sentences = [["word", "word"]];
  const vocabulary = buildVocabulary(sentences, 1);
  const config = { dimensions: 2, window: 1, negatives: 1, learningRate: 0.05, epochs: 1, minCount: 1, subsample: 1, shuffle: "never" as const, seed: 1 };
  assert.throws(() => train(sentences, vocabulary, config), RangeError);
  assert.equal(train(sentences, vocabulary, { ...config, negatives: 0 }).pairs, 2);
});

test("training lowers the loss and puts words that share contexts together", () => {
  const rng = mulberry32(5);
  const pick = (words: string[]) => words[Math.floor(rng() * words.length)];
  const sentences = Array.from({ length: 3000 }, () =>
    rng() < 0.5 ? [pick(["cat", "dog"]), pick(["eats", "sleeps"]), pick(["cat", "dog"])] : [pick(["java", "rust"]), pick(["compiles", "links"]), pick(["java", "rust"])]);
  const config = { dimensions: 8, window: 2, negatives: 3, learningRate: 0.05, epochs: 5, minCount: 1, subsample: 1, shuffle: "every-epoch" as const, seed: 1 };
  const { curve, after } = train(sentences, buildVocabulary(sentences, 1), config, 20);
  assert.ok(curve.at(-1)!.loss < curve[0].loss * 0.9);
  assert.ok(["dog", "eats", "sleeps"].includes(after.nearest("cat", 1)[0].word));
});
