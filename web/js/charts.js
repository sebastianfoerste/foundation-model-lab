/* Accessible inline SVG charts paired with semantic captions and companion tables. */

import { escapeHtml, formatCompactNumber } from "./api.js";

export function renderLineChart({
  title,
  caption,
  series,
  xKey,
  yLabel,
  xLabel,
  yMinOverride = null,
  yMaxOverride = null,
  yTickFormatter = null,
  width = 640,
  height = 260,
}) {
  const padL = 74;
  const padR = 20;
  const padT = 32;
  const padB = 38;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const allPts = series.flatMap((s) => s.points);
  if (!allPts.length) return "";
  const xs = allPts.map((p) => Number(p[xKey]));
  const ys = allPts.map((p) => Number(p.y));
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs) === minX ? minX + 1 : Math.max(...xs);
  const minY = yMinOverride !== null ? yMinOverride : Math.min(0, ...ys);
  const rawMaxY = yMaxOverride !== null ? yMaxOverride : Math.max(...ys) * 1.08;
  const maxY = rawMaxY === minY ? minY + 1 : rawMaxY;

  const sx = (v) => padL + ((v - minX) / (maxX - minX)) * plotW;
  const sy = (v) => padT + plotH - ((v - minY) / (maxY - minY)) * plotH;

  const fmtTick = yTickFormatter || ((val) => val.toFixed(2));
  const yTicks = 4;
  const gridLines = [];
  for (let i = 0; i <= yTicks; i++) {
    const val = minY + ((maxY - minY) * i) / yTicks;
    const py = sy(val);
    gridLines.push(
      `<line x1="${padL}" y1="${py.toFixed(1)}" x2="${width - padR}" y2="${py.toFixed(1)}" stroke="var(--ai-line)" stroke-dasharray="3 3" />`,
      `<text x="${padL - 8}" y="${(py + 4).toFixed(1)}" text-anchor="end" fill="var(--ai-ink-subtle)" font-size="11">${escapeHtml(fmtTick(val))}</text>`,
    );
  }

  const paths = series.map((s) => {
    const d = s.points
      .map((p, idx) => `${idx === 0 ? "M" : "L"}${sx(Number(p[xKey])).toFixed(1)},${sy(Number(p.y)).toFixed(1)}`)
      .join(" ");
    const dots = s.points
      .map(
        (p) =>
          `<circle cx="${sx(Number(p[xKey])).toFixed(1)}" cy="${sy(Number(p.y)).toFixed(1)}" r="3.2" fill="${s.color}" />`,
      )
      .join("");
    return `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2.4" stroke-dasharray="${s.dash || ""}" />${dots}`;
  });

  const legend = series
    .map(
      (s) =>
        `<span class="legend-item"><span class="legend-swatch" style="background:${s.color}"></span>${escapeHtml(s.label)}</span>`,
    )
    .join("");

  return `
    <figure class="chart-figure">
      <div class="legend-row">${legend}</div>
      <svg role="img" viewBox="0 0 ${width} ${height}" aria-label="${escapeHtml(title)}">
        <title>${escapeHtml(title)}</title>
        ${gridLines.join("")}
        <line x1="${padL}" y1="${padT + plotH}" x2="${width - padR}" y2="${padT + plotH}" stroke="var(--ai-line-strong)" />
        <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="var(--ai-line-strong)" />
        ${paths.join("")}
        <text x="${padL}" y="${height - 8}" fill="var(--ai-ink-subtle)" font-size="11">${escapeHtml(xLabel)}: ${minX}</text>
        <text x="${width - padR}" y="${height - 8}" text-anchor="end" fill="var(--ai-ink-subtle)" font-size="11">${escapeHtml(xLabel)}: ${maxX}</text>
        <text x="${padL}" y="16" fill="var(--ai-ink-subtle)" font-size="11">${escapeHtml(yLabel)}</text>
      </svg>
      <figcaption>${escapeHtml(caption)}</figcaption>
    </figure>
  `;
}

export function renderGroupedBarChart({
  title,
  caption,
  categories,
  groups,
  yLabel,
  scale = "linear",
  width = 640,
  height = 260,
}) {
  const padL = 74;
  const padR = 20;
  const padT = 32;
  const padB = 46;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const allVals = groups.flatMap((g) => g.values.map((v) => Number(v ?? 0)));
  const isLog = scale === "log10";
  const transform = (v) => (isLog ? Math.log10(Math.max(1, v)) : v);
  const maxTrans = isLog
    ? Math.max(5, Math.ceil(Math.max(...allVals.map(transform))))
    : Math.max(1, ...allVals) * 1.15;

  const sy = (v) => padT + plotH - (transform(v) / maxTrans) * plotH;

  const gridLines = [];
  if (isLog) {
    const maxExp = Math.round(maxTrans);
    for (let exp = 0; exp <= maxExp; exp++) {
      const val = 10 ** exp;
      const py = padT + plotH - (exp / maxTrans) * plotH;
      gridLines.push(
        `<line x1="${padL}" y1="${py.toFixed(1)}" x2="${width - padR}" y2="${py.toFixed(1)}" stroke="var(--ai-line)" stroke-dasharray="3 3" />`,
        `<text x="${padL - 8}" y="${(py + 4).toFixed(1)}" text-anchor="end" fill="var(--ai-ink-subtle)" font-size="11">${escapeHtml(formatCompactNumber(val))}</text>`,
      );
    }
  } else {
    for (let i = 0; i <= 4; i++) {
      const val = (maxTrans * i) / 4;
      const py = sy(val);
      gridLines.push(
        `<line x1="${padL}" y1="${py.toFixed(1)}" x2="${width - padR}" y2="${py.toFixed(1)}" stroke="var(--ai-line)" stroke-dasharray="3 3" />`,
        `<text x="${padL - 8}" y="${(py + 4).toFixed(1)}" text-anchor="end" fill="var(--ai-ink-subtle)" font-size="11">${val.toFixed(1)}</text>`,
      );
    }
  }

  const slotW = plotW / Math.max(1, categories.length);
  const barW = Math.min(38, (slotW * 0.72) / Math.max(1, groups.length));
  const bars = [];
  const xLabels = [];

  categories.forEach((cat, cIdx) => {
    const cx = padL + slotW * cIdx + slotW / 2;
    const totalGroupW = barW * groups.length + 8 * (groups.length - 1);
    const startX = cx - totalGroupW / 2;
    groups.forEach((g, gIdx) => {
      const val = Number(g.values[cIdx] ?? 0);
      const bx = startX + gIdx * (barW + 8);
      const by = sy(val);
      const bh = Math.max(isLog ? 4 : 1, padT + plotH - by);
      const labelText = isLog ? formatCompactNumber(val) : val.toFixed(1);
      bars.push(
        `<rect x="${bx.toFixed(1)}" y="${(padT + plotH - bh).toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" rx="6" fill="${g.color}" />`,
        `<text x="${(bx + barW / 2).toFixed(1)}" y="${(padT + plotH - bh - 5).toFixed(1)}" text-anchor="middle" fill="var(--ai-ink)" font-size="10.5">${escapeHtml(labelText)}</text>`,
      );
    });
    xLabels.push(
      `<text x="${cx.toFixed(1)}" y="${height - 14}" text-anchor="middle" fill="var(--ai-ink-muted)" font-size="11">${escapeHtml(cat)}</text>`,
    );
  });

  const legend = groups
    .map(
      (g) =>
        `<span class="legend-item"><span class="legend-swatch" style="background:${g.color}"></span>${escapeHtml(g.label)}</span>`,
    )
    .join("");

  return `
    <figure class="chart-figure">
      <div class="legend-row">${legend}</div>
      <svg role="img" viewBox="0 0 ${width} ${height}" aria-label="${escapeHtml(title)}">
        <title>${escapeHtml(title)}</title>
        ${gridLines.join("")}
        <line x1="${padL}" y1="${padT + plotH}" x2="${width - padR}" y2="${padT + plotH}" stroke="var(--ai-line-strong)" />
        ${bars.join("")}
        ${xLabels.join("")}
        <text x="${padL}" y="16" fill="var(--ai-ink-subtle)" font-size="11">${escapeHtml(yLabel)}</text>
      </svg>
      <figcaption>${escapeHtml(caption)}</figcaption>
    </figure>
  `;
}
