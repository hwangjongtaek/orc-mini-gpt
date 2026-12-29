import { cosine, type Matrix, type Vector } from "./vector.ts";

export interface Neighbor {
  word: string;
  similarity: number;
}

export class EmbeddingTable {
  readonly words: readonly string[];
  readonly vectors: Matrix;
  readonly #ids: Map<string, number>;

  constructor(words: readonly string[], vectors: Matrix) {
    if (words.length !== vectors.length) throw new RangeError("one vector per word is required");
    this.words = words;
    this.vectors = vectors;
    this.#ids = new Map(words.map((word, id) => [word, id]));
  }

  id(word: string): number {
    const id = this.#ids.get(word);
    if (id === undefined) throw new Error(`unknown word: ${word}`);
    return id;
  }

  lookup(word: string): Vector {
    return this.vectors[this.id(word)];
  }

  nearest(word: string, count: number): Neighbor[] {
    const query = this.lookup(word);
    return this.words
      .map((other, id) => ({ word: other, similarity: cosine(query, this.vectors[id]) }))
      .filter((neighbor) => neighbor.word !== word)
      .sort((a, b) => b.similarity - a.similarity)
      .slice(0, count);
  }
}

export function oneHot(size: number, id: number): number[] {
  return Array.from({ length: size }, (_, i) => (i === id ? 1 : 0));
}

export function oneHotTable(words: readonly string[]): EmbeddingTable {
  return new EmbeddingTable(words, words.map((_, id) => oneHot(words.length, id)));
}
