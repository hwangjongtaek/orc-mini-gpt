import { lineChart, literalCell, table } from "../chart.ts";
import { readResult, writeResult } from "../results.ts";
import { tokenMatchHeading, tokenMatchShare, type TokenMatch } from "./token-match.ts";

type Metrics = TokenMatch & { repeated4: number; knownWords: number };
type Row = Metrics & {
  name: string; sampling: { temperature: number }; candidatesForFirstToken: Record<string, number>;
  variety: number; loops: number; texts: number; samples: Record<string, string[]>;
};
interface Stage8 {
  prompts: string[]; seeds: number[]; tokenMatchLength?: number;
  validationText: Metrics & { texts: number }; rows: Row[];
}

const percent = (x: number) => `${(x * 100).toFixed(1)}%`;
export function stage8(): void {
  const r = readResult<Stage8>("stage8/results.json");
  const metrics = (m: Metrics) => [percent(m.repeated4), percent(m.knownWords), percent(tokenMatchShare(m))];
  writeResult("stage8/metrics.md", table(["설정", "반복된 4토큰", "학습 글에 있는 어형", tokenMatchHeading(r.tokenMatchLength), "시드 사이 다양성", "반복 루프"], [
    ...r.rows.map((row) => [row.name, ...metrics(row), row.variety.toFixed(3), `${row.loops}/${row.texts}`]),
    ["검증 문서 (사람 글)", ...metrics(r.validationText), "-", "-"],
  ]));
  r.prompts.forEach((prompt, i) => writeResult(`stage8/samples-${i + 1}.md`, table(["설정", "이어 쓴 글 (시드 1)"], r.rows.map((row) => [row.name, literalCell(row.samples[prompt][0], 170)]))));
  writeResult("stage8/candidates.md", table(["설정", ...r.prompts], r.rows.filter((row) => /greedy|1\.0|top/.test(row.name)).map((row) => [row.name, ...r.prompts.map((p) => row.candidatesForFirstToken[p].toLocaleString("en-US"))])));
  const byTemperature = r.rows.filter((row) => /^(greedy|temperature [\d.]+)$/.test(row.name));
  writeResult("stage8/temperature.svg", lineChart({
    title: "temperature에 따른 반복과 단어 품질", xLabel: "temperature (0은 greedy)", yLabel: "비율(%)", yRange: [0, 105],
    description: `temperature가 0에서 1.5로 오르면 반복된 4토큰 비율은 ${percent(byTemperature[0].repeated4)}에서 ${percent(byTemperature.at(-1)!.repeated4)}로, 학습 글에 있는 단어의 비율은 ${percent(byTemperature[0].knownWords)}에서 ${percent(byTemperature.at(-1)!.knownWords)}로 바뀐다.`,
    xTicks: byTemperature.map((row) => row.sampling.temperature),
    series: [
      { name: "반복된 4토큰", points: byTemperature.map((row) => [row.sampling.temperature, row.repeated4 * 100]) },
      { name: "학습 글에 있는 단어", points: byTemperature.map((row) => [row.sampling.temperature, row.knownWords * 100]) },
    ],
  }));
}
