export type Segmenter = "whitespace" | "strip-josa";

const JOSA = [
  "에서는", "으로는", "이라는", "에서도", "으로도", "입니다", "에게는", "까지는", "이라고", "이지만",
  "에서", "으로", "에게", "까지", "부터", "보다", "처럼", "라는", "이며", "이나", "로는", "에는", "에도", "로도", "이다", "이고", "마다", "과의", "와의", "만을", "들을", "들은", "들이", "들의",
  "은", "는", "이", "가", "을", "를", "의", "에", "로", "와", "과", "도", "만",
];

export function splitWords(text: string): string[] {
  return text.toLowerCase().match(/[a-z][a-z0-9+#]*(?:[-_][a-z0-9]+)*[가-힣]*|[가-힣]+/g) ?? [];
}

function strippings(word: string): { stem: string; josa: string }[] {
  const minimumStem = /^[가-힣]/.test(word) ? 2 : 1;
  return JOSA.filter((josa) => word.endsWith(josa) && word.length - josa.length >= minimumStem && word !== josa)
    .map((josa) => ({ stem: word.slice(0, -josa.length), josa }));
}

/**
 * Removes a trailing josa only when the corpus shows the remaining stem with at least `evidence`
 * different endings, the bare form included. This keeps words such as "회의" and "차이" whole.
 */
export function josaStripper(words: Iterable<string>, evidence = 3): (word: string) => string {
  const endings = new Map<string, Set<string>>();
  const add = (stem: string, ending: string) => {
    const seen = endings.get(stem);
    if (seen) seen.add(ending);
    else endings.set(stem, new Set([ending]));
  };
  for (const word of new Set(words)) {
    add(word, "");
    for (const { stem, josa } of strippings(word)) add(stem, josa);
  }
  return (word) => strippings(word).find(({ stem }) => (endings.get(stem)?.size ?? 0) >= evidence)?.stem ?? word;
}

export function segment(lines: readonly string[], segmenter: Segmenter): string[][] {
  const sentences = lines.map(splitWords);
  if (segmenter === "whitespace") return sentences;
  const strip = josaStripper(sentences.flat());
  return sentences.map((sentence) => sentence.map(strip));
}
