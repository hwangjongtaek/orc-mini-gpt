import { lineChart, table } from "../chart.ts";
import { readResult, writeResult } from "../results.ts";

interface Row {
  name: string; vocabulary: number; validationTokens: number; charactersPerToken: number; restored: boolean;
  wholeCharacterShare?: number; lengthShare?: Record<string, number>; unusedInTraining?: number; under50InTraining?: number;
}
interface Stage4 {
  rows: Row[];
  split: {
    counts: Record<"train" | "validation", { documents: number; characters: number; tokens: number }>;
    overlap: { top: { path: string; sequences: number; shared: number; share: number }[] };
  };
  samples: { text: string; byVocabulary: Record<string, string[]> }[];
}

const count = (n: number) => n.toLocaleString("en-US");
const percent = (x?: number) => (x === undefined ? "-" : `${(x * 100).toFixed(1)}%`);

export function stage4(): void {
  const r = readResult<Stage4>("stage4/results.json");
  const bpe = r.rows.filter((row) => row.name.startsWith("BPE"));
  writeResult("stage4/vocabulary.md", table(
    ["방식", "어휘 크기", "검증 토큰 수", "토큰당 글자", "온전한 글자로 된 토큰", "학습에서 50번 미만", "왕복 복원"],
    r.rows.map((row) => [row.name, count(row.vocabulary), count(row.validationTokens), row.charactersPerToken.toFixed(2), percent(row.wholeCharacterShare),
      row.under50InTraining === undefined ? "-" : count(row.under50InTraining), row.restored ? "됨" : "안 됨"]),
  ));
  const lengths = ["0", "1", "2", "3", "4", "5", "6+"];
  writeResult("stage4/lengths.md", table(["방식", "글자 조각", ...lengths.slice(1).map((n) => `${n}글자`)],
    bpe.map((row) => [row.name, ...lengths.map((n) => percent(row.lengthShare![n]))])));
  writeResult("stage4/split.md", table(["세트", "문서", "글자", "토큰"],
    (["train", "validation"] as const).map((name) => [name === "train" ? "학습" : "검증", ...Object.values(r.split.counts[name]).map(count)])));
  writeResult("stage4/overlap.md", table(["검증 문서", "8단어 구절", "학습 문서와 겹침", "비율"],
    r.split.overlap.top.map((o) => [`\`${o.path.split("/").at(-1)}\``, count(o.sequences), o.shared, percent(o.share)])));
  writeResult("stage4/samples.md", table(["문장", "어휘", "토큰 수", "토큰"],
    r.samples.flatMap((s) => Object.entries(s.byVocabulary).map(([v, tokens]) => [s.text, v, tokens.length, tokens.map((t) => `\`${t}\``).join(" ")]))));
  writeResult("stage4/vocabulary.svg", lineChart({
    title: "어휘 크기와 토큰 하나에 담기는 글자 수", xLabel: "어휘 크기 (로그 눈금)", yLabel: "글자/토큰", logX: true,
    description: `어휘가 512에서 8192로 늘면 토큰당 글자 수가 ${bpe[0].charactersPerToken.toFixed(2)}에서 ${bpe.at(-1)!.charactersPerToken.toFixed(2)}로 늘어나는 선 그래프. 어휘를 두 배로 늘릴 때마다 약 0.3글자씩 늘어난다.`,
    xTicks: bpe.map((row) => row.vocabulary),
    series: [{ name: "BPE (검증 문서)", points: bpe.map((row) => [row.vocabulary, row.charactersPerToken]) }],
  }));
}
