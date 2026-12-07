/**
 * Pure SVG 2D Semantic Constellation / Radar Map.
 * Plots the Hidden Word at the center bullseye, with submitted hints and
 * Top-5 semantic neighbors positioned by actual calibrated similarity radius
 * and real 128d embedding angular projection (Gram-Schmidt 2D basis).
 */

function escapeXml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function getUnitVector(engine, word) {
  const idx = engine.wordToIdx.get(engine.sanitize(word));
  if (idx === undefined) return null;
  const dims = engine.dims;
  const offset = idx * dims;
  const inv = engine.invNorms[idx];
  const out = new Float32Array(dims);
  for (let d = 0; d < dims; d++) {
    out[d] = engine.vectors[offset + d] * inv;
  }
  return out;
}

function dot(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

function normalize(v) {
  const n = Math.sqrt(dot(v, v));
  if (n < 1e-8) return null;
  const out = new Float32Array(v.length);
  for (let i = 0; i < v.length; i++) out[i] = v[i] / n;
  return out;
}

/**
 * Compute 2D angles from real 128d difference vectors relative to hiddenWord.
 */
function computeSemanticAngles(engine, hiddenWord, items) {
  const hVec = getUnitVector(engine, hiddenWord);
  if (!hVec || items.length === 0) {
    return items.map((_, i) => (i / Math.max(1, items.length)) * Math.PI * 2);
  }

  const diffs = items.map((it) => {
    const v = getUnitVector(engine, it.word);
    if (!v) return null;
    const d = new Float32Array(hVec.length);
    for (let k = 0; k < hVec.length; k++) d[k] = v[k] - hVec[k];
    return d;
  });

  // Pick first valid diff as axis1, and most orthogonal diff as axis2
  const validDiffs = diffs.filter(Boolean);
  if (validDiffs.length === 0) {
    return items.map((_, i) => (i / Math.max(1, items.length)) * Math.PI * 2);
  }

  const axis1 = normalize(validDiffs[0]);
  let axis2 = null;
  let bestOrthNorm = -1;

  for (let i = 1; i < validDiffs.length; i++) {
    const d = validDiffs[i];
    const proj = dot(d, axis1);
    const orth = new Float32Array(d.length);
    for (let k = 0; k < d.length; k++) orth[k] = d[k] - proj * axis1[k];
    const normSq = dot(orth, orth);
    if (normSq > bestOrthNorm) {
      bestOrthNorm = normSq;
      axis2 = normalize(orth);
    }
  }

  if (!axis2) {
    axis2 = new Float32Array(hVec.length);
    axis2[1] = 1;
  }

  const rawAngles = diffs.map((d, idx) => {
    if (!d) return (idx / items.length) * Math.PI * 2;
    const x = dot(d, axis1);
    const y = dot(d, axis2);
    return Math.atan2(y, x);
  });

  // Light angular separation pass to prevent label collisions
  const indexed = rawAngles.map((angle, idx) => ({ angle, idx })).sort((a, b) => a.angle - b.angle);
  const minGap = (Math.PI * 2) / Math.max(8, indexed.length * 1.15);
  for (let pass = 0; pass < 4; pass++) {
    for (let i = 0; i < indexed.length; i++) {
      const next = indexed[(i + 1) % indexed.length];
      let gap = next.angle - indexed[i].angle;
      if (i === indexed.length - 1) gap += Math.PI * 2;
      if (gap < minGap) {
        const push = (minGap - gap) * 0.5;
        indexed[i].angle -= push;
        next.angle += push;
      }
    }
  }

  const finalAngles = new Array(items.length);
  for (const item of indexed) finalAngles[item.idx] = item.angle;
  return finalAngles;
}

/**
 * Render an interactive SVG 2D Semantic Radar Map.
 * @param {object} engine SimilarityEngine
 * @param {string} hiddenWord
 * @param {Array<{word:string, score:number, autoRevealed?:boolean}>} hints
 * @param {Array<{word:string, score:number}>} topNeighbors
 */
export function renderSemanticRadarSVG(engine, hiddenWord, hints = [], topNeighbors = []) {
  const cx = 260;
  const cy = 200;
  const maxR = 166;
  const minR = 34;

  // Merge submitted hints + top 5 neighbors (marking source type)
  const hintMap = new Map();
  for (const h of hints) {
    hintMap.set(h.word, {
      word: h.word,
      score: h.score,
      kind: h.autoRevealed ? "auto" : "hint",
    });
  }

  const items = [...hintMap.values()];
  let addedNeighbors = 0;
  for (const n of topNeighbors) {
    if (hintMap.has(n.word)) continue;
    items.push({ word: n.word, score: n.score, kind: "neighbor" });
    addedNeighbors++;
    if (addedNeighbors >= 5) break;
  }

  const angles = computeSemanticAngles(engine, hiddenWord, items);

  // Map score [0, 100] -> radius [maxR, minR] with nonlinear zoom near 95%
  const scoreToR = (score) => {
    const s = Math.max(0, Math.min(100, score));
    const norm = Math.pow((100 - s) / 100, 0.72);
    return minR + norm * (maxR - minR);
  };

  const ring95R = scoreToR(95);
  const ring75R = scoreToR(75);
  const ring40R = scoreToR(40);

  const nodesSvg = items
    .map((item, i) => {
      const r = scoreToR(item.score);
      const ang = angles[i];
      const x = cx + r * Math.cos(ang);
      const y = cy + r * Math.sin(ang);

      const isHint = item.kind === "hint" || item.kind === "auto";
      const fill =
        item.score >= 95
          ? "var(--heat-critical)"
          : item.kind === "neighbor"
            ? "var(--accent-gold)"
            : item.score >= 70
              ? "var(--heat-hot)"
              : item.score >= 40
                ? "var(--heat-warm)"
                : "var(--heat-freezing)";

      const radius = isHint ? 6.5 : 4.5;
      const anchor = Math.cos(ang) >= 0 ? "start" : "end";
      const labelDx = Math.cos(ang) >= 0 ? 10 : -10;

      return `
        <line x1="${cx}" y1="${cy}" x2="${x.toFixed(1)}" y2="${y.toFixed(1)}"
              stroke="${fill}" stroke-opacity="${isHint ? "0.35" : "0.18"}"
              stroke-dasharray="${isHint ? "none" : "3 3"}" stroke-width="${isHint ? "1.6" : "1"}" />
        <circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${radius}"
                fill="${fill}" stroke="var(--bg-surface)" stroke-width="2">
          <title>${escapeXml(item.word)} (${item.score.toFixed(1)}%)</title>
        </circle>
        <text x="${(x + labelDx).toFixed(1)}" y="${(y + 4).toFixed(1)}"
              text-anchor="${anchor}"
              font-size="${isHint ? "12" : "10.5"}"
              font-weight="${isHint ? "700" : "500"}"
              fill="${isHint ? "var(--text-primary)" : "var(--text-secondary)"}">
          ${escapeXml(item.word)} ${item.score.toFixed(0)}%
        </text>
      `;
    })
    .join("");

  return `
    <svg viewBox="0 0 520 400" class="radar-svg" role="img" aria-label="${escapeXml(hiddenWord)} 의미 거리 레이더 맵">
      <!-- Concentric similarity rings -->
      <circle cx="${cx}" cy="${cy}" r="${maxR}" fill="none" stroke="var(--border-subtle)" stroke-width="1" />
      <circle cx="${cx}" cy="${cy}" r="${ring40R.toFixed(1)}" fill="none" stroke="var(--border-subtle)" stroke-dasharray="4 4" stroke-width="1" />
      <circle cx="${cx}" cy="${cy}" r="${ring75R.toFixed(1)}" fill="none" stroke="var(--border-strong)" stroke-dasharray="3 3" stroke-width="1" />
      <circle cx="${cx}" cy="${cy}" r="${ring95R.toFixed(1)}" fill="var(--danger-soft)" stroke="var(--danger)" stroke-width="1.4" />

      <!-- Ring labels -->
      <text x="${cx + 4}" y="${cy - ring95R + 12}" font-size="9.5" font-weight="700" fill="var(--danger)">95%</text>
      <text x="${cx + 4}" y="${cy - ring75R + 12}" font-size="9" fill="var(--text-muted)">75%</text>
      <text x="${cx + 4}" y="${cy - ring40R + 12}" font-size="9" fill="var(--text-muted)">40%</text>

      <!-- Plotted words -->
      ${nodesSvg}

      <!-- Center Hidden Word Bullseye -->
      <circle cx="${cx}" cy="${cy}" r="18" fill="var(--accent-gold-soft)" stroke="var(--accent-gold)" stroke-width="2" />
      <circle cx="${cx}" cy="${cy}" r="5" fill="var(--accent-gold)" />
      <text x="${cx}" y="${cy + 31}" text-anchor="middle" font-size="13.5" font-weight="700" fill="var(--accent-gold-text)">
        ${escapeXml(hiddenWord)}
      </text>
    </svg>
  `;
}
