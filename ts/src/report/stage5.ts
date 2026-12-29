import { attentionHeatmap, table } from "../chart.ts";
import { readResult, writeResult } from "../results.ts";

interface Stage5 {
  config: { vocab_size: number; context: number; layers: number; heads: number; width: number; dropout: number };
  parameters: Record<"total" | "token_embedding" | "position_embedding" | "attention" | "feed_forward" | "layer_norm", number>;
  initialLoss: { uniform: number; bySeed: { seed: number; loss: number }[]; pytorchDefaultInit: number };
  scaling: { width: number; scoreStd: number; scaledStd: number; maxWeight: number; scaledMaxWeight: number }[];
  attention: { tokens: string[]; weights: number[][] };
}

export function stage5(): void {
  const r = readResult<Stage5>("stage5/results.json");
  const { config: c, parameters: p } = r;
  writeResult("stage5/config.md", table(["항목", "값"], [
    ["어휘", c.vocab_size.toLocaleString("en-US")], ["컨텍스트 길이", c.context], ["층", c.layers], ["헤드", c.heads],
    ["차원", c.width], ["헤드 하나의 차원", c.width / c.heads], ["피드포워드 차원", 4 * c.width],
  ]));
  const names = { token_embedding: "토큰 임베딩 (출력층과 공유)", position_embedding: "위치 임베딩", attention: "어텐션", feed_forward: "피드포워드", layer_norm: "층 정규화" };
  writeResult("stage5/parameters.md", table(["부분", "파라미터", "비율"], [
    ...Object.entries(names).map(([key, name]) => {
      const n = p[key as keyof typeof names];
      return [name, n.toLocaleString("en-US"), `${((n / p.total) * 100).toFixed(1)}%`];
    }),
    ["합계", p.total.toLocaleString("en-US"), "100%"],
  ]));
  writeResult("stage5/initial-loss.md", table(["초기화", "시드", "초기 손실", "ln(어휘)와의 차이"], [
    ...r.initialLoss.bySeed.map((s) => ["표준편차 0.02", s.seed, s.loss.toFixed(3), `+${(s.loss - r.initialLoss.uniform).toFixed(3)}`]),
    ["PyTorch 기본값", 0, r.initialLoss.pytorchDefaultInit.toFixed(3), `+${(r.initialLoss.pytorchDefaultInit - r.initialLoss.uniform).toFixed(3)}`],
  ]));
  writeResult("stage5/scaling.md", table(["헤드 차원", "내적의 표준편차", "√d로 나눈 뒤", "최대 가중치 평균", "√d로 나눈 뒤"],
    r.scaling.map((s) => [s.width, s.scoreStd.toFixed(2), s.scaledStd.toFixed(2), s.maxWeight.toFixed(2), s.scaledMaxWeight.toFixed(2)])));
  writeResult("stage5/attention.svg", attentionHeatmap(
    "무작위 가중치 모델의 어텐션 (1층, 1번 헤드)",
    "행은 보는 토큰, 열은 보이는 토큰이다. 대각선 위 미래 칸은 모두 비어 있고, 아래 칸은 거의 고르게 나뉜다.",
    r.attention.tokens, r.attention.weights));
}
