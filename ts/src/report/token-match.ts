export type TokenMatch = { copied10: number } | { withinDocumentTokenMatch10: number };

export function tokenMatchHeading(length?: number): string {
  return length === undefined ? "학습 토큰 스트림과 같은 10토큰 (기존 집계)" : `한 학습 문서 안에서 같은 ${length}토큰`;
}

export function tokenMatchShare(row: TokenMatch): number {
  return "withinDocumentTokenMatch10" in row ? row.withinDocumentTokenMatch10 : row.copied10;
}
