export type Vector = readonly number[];
export type Matrix = readonly Vector[];

export function dot(a: Vector, b: Vector): number {
  if (a.length !== b.length) throw new RangeError(`dimension mismatch: ${a.length} vs ${b.length}`);
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i] * b[i];
  return sum;
}

export function norm(a: Vector): number {
  return Math.sqrt(dot(a, a));
}

export function cosine(a: Vector, b: Vector): number {
  const scale = norm(a) * norm(b);
  if (scale === 0) throw new RangeError("cosine similarity is undefined for a zero vector");
  return dot(a, b) / scale;
}

export function euclidean(a: Vector, b: Vector): number {
  return norm(a.map((x, i) => x - b[i]));
}

export function matVec(m: Matrix, v: Vector): number[] {
  return m.map((row) => dot(row, v));
}

export function transpose(m: Matrix): number[][] {
  return m[0].map((_, column) => m.map((row) => row[column]));
}
