export interface Series {
  name: string;
  points: ReadonlyArray<readonly [x: number, y: number]>;
}

export interface LineChart {
  title: string;
  description: string;
  xLabel: string;
  yLabel: string;
  series: readonly Series[];
  logX?: boolean;
  xTicks?: readonly number[];
  yRange?: readonly [number, number];
  markers?: ReadonlyArray<{ x: number; label: string }>;
}

const STROKES = [
  { color: "var(--accent-color)", dash: "" },
  { color: "var(--lore-arcane)", dash: "7 4" },
  { color: "var(--orc-green)", dash: "2 4" },
  { color: "var(--gold)", dash: "10 3 2 3" },
];
const WIDTH = 640;
const HEIGHT = 360;
const PLOT = { left: 58, right: 622, top: 64, bottom: 306 };

const escape = (text: string) => text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/"/g, "&quot;");

function niceTicks(low: number, high: number, count: number): number[] {
  const rough = (high - low) / count;
  const magnitude = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * magnitude).find((s) => s >= rough)!;
  const ticks = [];
  for (let k = Math.ceil(low / step - 1e-9); k * step <= high + step * 1e-9; k++) ticks.push(Number((k * step).toPrecision(12)));
  return ticks;
}

export function lineChart(chart: LineChart): string {
  if (chart.series.length > STROKES.length) throw new RangeError("a chart holds at most four series");
  const xs = chart.series.flatMap((s) => s.points.map((p) => p[0]));
  const ys = chart.series.flatMap((s) => s.points.map((p) => p[1]));
  const [xMin, xMax] = [Math.min(...xs), Math.max(...xs)];
  const pad = (Math.max(...ys) - Math.min(...ys)) * 0.06 || 1;
  const [yMin, yMax] = chart.yRange ?? [Math.min(...ys) - pad, Math.max(...ys) + pad];
  const scaleX = chart.logX ? Math.log2 : (x: number) => x;
  const px = (x: number) => PLOT.left + ((scaleX(x) - scaleX(xMin)) / (scaleX(xMax) - scaleX(xMin))) * (PLOT.right - PLOT.left);
  const py = (y: number) => PLOT.bottom - ((y - yMin) / (yMax - yMin)) * (PLOT.bottom - PLOT.top);
  const text = (x: number, y: number, body: string, extra = "") =>
    `  <text x="${x.toFixed(1)}" y="${y.toFixed(1)}" font-size="13" fill="currentColor" ${extra}>${escape(body)}</text>`;
  const out = [
    `<svg role="img" aria-label="${escape(chart.description)}" viewBox="0 0 ${WIDTH} ${HEIGHT}" width="${WIDTH}" xmlns="http://www.w3.org/2000/svg">`,
    `  <title>${escape(chart.title)}</title>`,
    text(WIDTH / 2, 20, chart.title, 'text-anchor="middle" font-weight="700"'),
  ];

  for (const tick of niceTicks(yMin, yMax, 5)) {
    out.push(`  <line x1="${PLOT.left}" y1="${py(tick).toFixed(1)}" x2="${PLOT.right}" y2="${py(tick).toFixed(1)}" stroke="currentColor" stroke-width="1" opacity="0.15"/>`);
    out.push(text(PLOT.left - 8, py(tick) + 4, String(tick), 'text-anchor="end"'));
  }
  for (const tick of chart.xTicks ?? niceTicks(xMin, xMax, 6))
    out.push(text(px(tick), PLOT.bottom + 20, tick.toLocaleString("en-US"), 'text-anchor="middle"'));
  out.push(`  <line x1="${PLOT.left}" y1="${PLOT.bottom}" x2="${PLOT.right}" y2="${PLOT.bottom}" stroke="currentColor" stroke-width="1.5"/>`);
  out.push(text((PLOT.left + PLOT.right) / 2, HEIGHT - 10, chart.xLabel, 'text-anchor="middle"'));
  out.push(text(8, PLOT.top - 10, chart.yLabel));

  const slot = (PLOT.right - PLOT.left - 90) / chart.series.length;
  chart.series.forEach((series, i) => {
    const { color, dash } = STROKES[i];
    const stroke = `stroke="${color}" stroke-width="2.2"${dash && ` stroke-dasharray="${dash}"`}`;
    const legendX = PLOT.left + 90 + i * slot;
    out.push(`  <line x1="${legendX.toFixed(1)}" y1="40" x2="${(legendX + 26).toFixed(1)}" y2="40" ${stroke}/>`);
    out.push(text(legendX + 32, 44, series.name));
    const points = series.points.map(([x, y]) => `${px(x).toFixed(1)},${py(y).toFixed(1)}`).join(" ");
    out.push(`  <polyline points="${points}" fill="none" ${stroke} stroke-linejoin="round"/>`);
    if (series.points.length <= 12)
      for (const [x, y] of series.points) out.push(`  <circle cx="${px(x).toFixed(1)}" cy="${py(y).toFixed(1)}" r="4" fill="${color}"/>`);
  });

  chart.markers?.forEach((marker, i) => {
    const x = px(marker.x);
    const right = x > (PLOT.left + PLOT.right) / 2;
    out.push(`  <line x1="${x.toFixed(1)}" y1="${PLOT.top}" x2="${x.toFixed(1)}" y2="${PLOT.bottom}" stroke="currentColor" stroke-width="1.2" stroke-dasharray="3 3" opacity="0.6"/>`);
    out.push(text(x + (right ? -6 : 6), PLOT.top + 14 + i * 18, marker.label, `text-anchor="${right ? "end" : "start"}"`));
  });

  return [...out, "</svg>", ""].join("\n");
}

export function table(head: readonly string[], rows: ReadonlyArray<ReadonlyArray<string | number>>): string {
  const line = (cells: ReadonlyArray<string | number>) => `| ${cells.map((c) => String(c).replace(/\|/g, "\\|").replace(/\n/g, "⏎")).join(" | ")} |`;
  return [line(head), line(head.map(() => "---")), ...rows.map(line), ""].join("\n");
}

/** Rows attend to columns. Cell opacity is the weight, and cells of at least 0.2 also print it. */
export function attentionHeatmap(title: string, description: string, tokens: readonly string[], weights: ReadonlyArray<readonly number[]>): string {
  const [cell, left, top] = [40, 96, 84];
  const width = left + tokens.length * cell + 16;
  const height = top + tokens.length * cell + 14;
  const text = (x: number, y: number, body: string, extra: string) => `  <text x="${x}" y="${y}" font-size="12" fill="currentColor" ${extra}>${escape(body)}</text>`;
  const label = (token: string) => token.replace(/^ /, "␣");
  const out = [
    `<svg role="img" aria-label="${escape(description)}" viewBox="0 0 ${width} ${height}" width="${width}" xmlns="http://www.w3.org/2000/svg">`,
    `  <title>${escape(title)}</title>`,
    text(width / 2, 18, title, 'text-anchor="middle" font-weight="700"'),
  ];
  tokens.forEach((token, i) => {
    out.push(text(left + i * cell + cell / 2, i % 2 ? top - 26 : top - 8, label(token), 'text-anchor="middle"'));
    out.push(text(left - 8, top + i * cell + cell / 2 + 4, label(token), 'text-anchor="end"'));
  });
  weights.forEach((row, i) => row.forEach((weight, j) => {
    const [x, y] = [left + j * cell, top + i * cell];
    out.push(j > i
      ? `  <rect x="${x + 1}" y="${y + 1}" width="${cell - 2}" height="${cell - 2}" fill="none" stroke="currentColor" stroke-width="0.8" stroke-dasharray="2 3" opacity="0.35"/>`
      : `  <rect x="${x + 1}" y="${y + 1}" width="${cell - 2}" height="${cell - 2}" fill="var(--accent-color)" fill-opacity="${(weight * 0.55).toFixed(3)}" stroke="currentColor" stroke-width="0.8" stroke-opacity="0.35"/>`);
    if (weight >= 0.2) out.push(text(x + cell / 2, y + cell / 2 + 4, weight.toFixed(2), 'text-anchor="middle"'));
  }));
  return [...out, "</svg>", ""].join("\n");
}

/** Generated text as one table cell: control characters become \ufffd, and Markdown and HTML stay literal. */
export function literalCell(text: string, length = Infinity): string {
  const flat = text.replace(/\s+/g, " ").replace(/\p{Cc}/gu, "\ufffd").trim();
  const cut = flat.length > length ? `${flat.slice(0, length)}…` : flat;
  return cut.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/[\\`*_[\]{}$~#:]/g, "\\$&");
}
