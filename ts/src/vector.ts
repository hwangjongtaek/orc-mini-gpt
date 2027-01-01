export type Vector = readonly number[];
export type Matrix = readonly Vector[];

function requireEqualDimensions(a: Vector, b: Vector): void {
  if (a.length !== b.length) throw new RangeError(`dimension mismatch: ${a.length} vs ${b.length}`);
}

export function dot(a: Vector, b: Vector): number {
  requireEqualDimensions(a, b);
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
  requireEqualDimensions(a, b);
  let squared = 0;
  for (let i = 0; i < a.length; i++) {
    const difference = a[i] - b[i];
    squared += difference * difference;
  }
  return Math.sqrt(squared);
}

export function matVec(m: Matrix, v: Vector): number[] {
  return m.map((row) => dot(row, v));
}

export function transpose(m: Matrix): number[][] {
  return m[0].map((_, column) => m.map((row) => row[column]));
}
