/**
 * Pure browser-native English Semantic Similarity Engine.
 * Powered by ConceptNet Numberbatch 19.08 (PCA-128, Int8 quantized, 20,000 words).
 * Zero external API calls — deterministic, sub-5ms per turn, 100% static.
 */

const SIMPLE_SUFFIXES = new Set([
  "s", "es", "ed", "er", "est", "ing", "ly", "al", "ic", "y", "d", "n", "r",
]);

function commonPrefixLen(a, b) {
  const limit = Math.min(a.length, b.length);
  let i = 0;
  while (i < limit && a.charCodeAt(i) === b.charCodeAt(i)) i++;
  return i;
}

/**
 * Bounded Levenshtein edit distance (returns maxDist + 1 early if exceeded).
 */
export function levenshteinBounded(a, b, maxDist = 2) {
  const m = a.length;
  const n = b.length;
  if (Math.abs(m - n) > maxDist) return maxDist + 1;
  if (m === 0) return n;
  if (n === 0) return m;

  let prev = new Uint8Array(n + 1);
  let curr = new Uint8Array(n + 1);
  for (let j = 0; j <= n; j++) prev[j] = j;

  for (let i = 1; i <= m; i++) {
    curr[0] = i;
    let rowMin = curr[0];
    const ca = a.charCodeAt(i - 1);
    for (let j = 1; j <= n; j++) {
      const cost = ca === b.charCodeAt(j - 1) ? 0 : 1;
      const val = Math.min(
        prev[j] + 1,
        curr[j - 1] + 1,
        prev[j - 1] + cost
      );
      curr[j] = val;
      if (val < rowMin) rowMin = val;
    }
    if (rowMin > maxDist) return maxDist + 1;
    const tmp = prev;
    prev = curr;
    curr = tmp;
  }
  return prev[n];
}

export class SimilarityEngine {
  constructor() {
    this.ready = false;
    this.words = [];
    this.wordToIdx = new Map();
    this.dims = 128;
    this.vectors = null; // Int8Array (N * D)
    this.invNorms = null; // Float32Array (N)
    this.meta = null;
    this.calibration = null;
    this._profileCache = new Map();
  }

  /**
   * Load model files in browser via fetch().
   */
  async loadFromUrls(vocabUrl = "./data/vocab.json", vectorsUrl = "./data/vectors.bin", onProgress = null) {
    if (onProgress) onProgress(10, "어휘 사전 불러오는 중...");
    const [vocabRes, vecRes] = await Promise.all([
      fetch(vocabUrl),
      fetch(vectorsUrl),
    ]);
    if (!vocabRes.ok) throw new Error(`Failed to load ${vocabUrl}: HTTP ${vocabRes.status}`);
    if (!vecRes.ok) throw new Error(`Failed to load ${vectorsUrl}: HTTP ${vecRes.status}`);

    if (onProgress) onProgress(55, "영어 의미 벡터 압축 해제 중...");
    const [vocabData, vecBuf] = await Promise.all([
      vocabRes.json(),
      vecRes.arrayBuffer(),
    ]);

    if (onProgress) onProgress(85, "코사인 유사도 엔진 초기화 중...");
    this.loadFromBuffers(vocabData, new Int8Array(vecBuf));
    if (onProgress) onProgress(100, "준비 완료!");
    return this;
  }

  /**
   * Initialize directly from parsed vocab JSON and Int8Array buffer (works in Browser & Node.js).
   */
  loadFromBuffers(vocabData, int8Vectors) {
    const words = vocabData.words;
    const dims = Number(vocabData.dims);
    const count = words.length;

    if (int8Vectors.length !== count * dims) {
      throw new Error(
        `Vector buffer mismatch: expected ${count * dims} bytes, got ${int8Vectors.length}`
      );
    }

    this.meta = vocabData;
    this.calibration = vocabData.calibration;
    this.words = words;
    this.dims = dims;
    this.vectors = int8Vectors;
    this.wordToIdx = new Map();
    this.invNorms = new Float32Array(count);

    for (let i = 0; i < count; i++) {
      this.wordToIdx.set(words[i], i);
      const offset = i * dims;
      let sumSq = 0;
      for (let d = 0; d < dims; d++) {
        const v = int8Vectors[offset + d];
        sumSq += v * v;
      }
      this.invNorms[i] = sumSq > 0 ? 1.0 / Math.sqrt(sumSq) : 0.0;
    }

    this._profileCache.clear();
    this.ready = true;
    return this;
  }

  /**
   * Clean raw text input into lowercase alphabetic string.
   */
  sanitize(raw) {
    return String(raw || "")
      .trim()
      .toLowerCase()
      .replace(/[^a-z]/g, "");
  }

  /**
   * Check whether candidate is a morphological inflection, shared stem, or compound split of hidden.
   */
  isRootCheat(hidden, candidate) {
    const h = this.sanitize(hidden);
    const c = this.sanitize(candidate);
    if (!h || !c) return false;
    if (h === c) return true;

    const shorter = h.length <= c.length ? h : c;
    const longer = h.length <= c.length ? c : h;

    // 1. Simple inflection / suffix extension
    if (longer.startsWith(shorter) && shorter.length >= 3) {
      const tail = longer.slice(shorter.length);
      if (SIMPLE_SUFFIXES.has(tail)) return true;
    }

    // 2. Compound component match (e.g., raincoat -> rain / coat, airport -> air / port)
    if (shorter.length >= 3) {
      if (longer.startsWith(shorter)) {
        const rem = longer.slice(shorter.length);
        if (rem.length >= 4 && this.wordToIdx.has(rem)) return true;
      }
      if (longer.endsWith(shorter)) {
        const rem = longer.slice(0, longer.length - shorter.length);
        if (rem.length >= 4 && this.wordToIdx.has(rem)) return true;
      }
    }

    // 3. Shared stem prefix (e.g., democracy / democratic, volcano / volcanic)
    const pref = commonPrefixLen(h, c);
    if (pref >= 5 && pref / shorter.length >= 0.68) return true;

    // 4. Longer prefix/suffix substring (>= 4 chars)
    if (shorter.length >= 4 && (longer.startsWith(shorter) || longer.endsWith(shorter))) {
      return true;
    }

    return false;
  }

  /**
   * Generate morphological candidate lemmas for common English plurals & inflections.
   */
  _lemmaCandidates(clean) {
    const cands = [];
    if (clean.length <= 3) return cands;

    if (clean.endsWith("ies") && clean.length > 4) {
      cands.push(clean.slice(0, -3) + "y");
    }
    if (clean.endsWith("ves") && clean.length > 4) {
      cands.push(clean.slice(0, -3) + "f");
      cands.push(clean.slice(0, -3) + "fe");
    }
    if (/(oes|shes|ches|xes|zes)$/.test(clean) && clean.length > 4) {
      cands.push(clean.slice(0, -2));
    }
    if (clean.endsWith("es") && clean.length > 4) {
      cands.push(clean.slice(0, -2));
      cands.push(clean.slice(0, -1));
    }
    if (clean.endsWith("s") && !clean.endsWith("ss") && clean.length > 3) {
      cands.push(clean.slice(0, -1));
    }
    if (clean.endsWith("ing") && clean.length > 5) {
      const stem = clean.slice(0, -3);
      cands.push(stem);
      cands.push(stem + "e");
      if (stem.length >= 3 && stem[stem.length - 1] === stem[stem.length - 2]) {
        cands.push(stem.slice(0, -1));
      }
    }
    if (clean.endsWith("ed") && clean.length > 4) {
      const stem = clean.slice(0, -2);
      cands.push(stem);
      cands.push(stem + "e");
      if (stem.endsWith("i")) cands.push(stem.slice(0, -1) + "y");
    }
    return cands;
  }

  /**
   * Resolve user input to a vocabulary word (with plural/inflection normalization & typo suggestions).
   */
  resolveWord(raw, { preferSingular = false } = {}) {
    const clean = this.sanitize(raw);
    if (!clean) {
      return { found: false, clean: "", suggestions: [] };
    }

    // Optionally normalize regular plurals even when plural exists in vocab (for cleaner gameplay)
    if (preferSingular && clean.endsWith("s") && !clean.endsWith("ss") && clean.length > 3) {
      for (const cand of this._lemmaCandidates(clean)) {
        if (this.wordToIdx.has(cand)) {
          return {
            found: true,
            word: cand,
            original: clean,
            normalizedByLemma: cand !== clean,
          };
        }
      }
    }

    if (this.wordToIdx.has(clean)) {
      return {
        found: true,
        word: clean,
        original: clean,
        normalizedByLemma: false,
      };
    }

    for (const cand of this._lemmaCandidates(clean)) {
      if (this.wordToIdx.has(cand)) {
        return {
          found: true,
          word: cand,
          original: clean,
          normalizedByLemma: true,
        };
      }
    }

    return {
      found: false,
      clean,
      suggestions: this.suggestSpellings(clean, 5),
    };
  }

  /**
   * Suggest closest valid English words by edit distance (prioritizing frequent words).
   */
  suggestSpellings(clean, limit = 5) {
    if (!clean || clean.length < 2) return [];
    const maxDist = clean.length <= 4 ? 1 : 2;
    const matches = [];
    const n = this.words.length;

    for (let i = 0; i < n; i++) {
      const w = this.words[i];
      if (Math.abs(w.length - clean.length) > maxDist) continue;
      const dist = levenshteinBounded(clean, w, maxDist);
      if (dist <= maxDist) {
        // words[] is sorted by descending Zipf frequency, so smaller i = more common word
        matches.push({ word: w, dist, freqRank: i });
      }
    }

    matches.sort((a, b) => a.dist - b.dist || a.freqRank - b.freqRank);
    return matches.slice(0, limit).map((m) => m.word);
  }

  /**
   * Compute full cosine vector and 8-point calibration anchors for a hidden word (~4ms, cached).
   */
  getProfile(hiddenWord) {
    if (!this.ready) throw new Error("SimilarityEngine not loaded yet.");
    const h = this.sanitize(hiddenWord);
    if (this._profileCache.has(h)) {
      return this._profileCache.get(h);
    }

    const hIdx = this.wordToIdx.get(h);
    if (hIdx === undefined) {
      throw new Error(`Hidden word not in vocabulary: "${hiddenWord}"`);
    }

    const count = this.words.length;
    const dims = this.dims;
    const vecs = this.vectors;
    const invNorms = this.invNorms;
    const hOffset = hIdx * dims;
    const hInv = invNorms[hIdx];

    const cosines = new Float32Array(count);
    const validCosList = [];

    for (let i = 0; i < count; i++) {
      const offset = i * dims;
      let dot = 0;
      for (let d = 0; d < dims; d++) {
        dot += vecs[hOffset + d] * vecs[offset + d];
      }
      const c = dot * hInv * invNorms[i];
      cosines[i] = c;
      if (i !== hIdx && !this.isRootCheat(h, this.words[i])) {
        validCosList.push(c);
      }
    }

    // Sort valid cosines descending to extract distribution anchors
    const sortedValid = Float32Array.from(validCosList);
    sortedValid.sort(); // ascending
    const n = sortedValid.length;
    const atDesc = (descIdx) => sortedValid[Math.max(0, n - 1 - descIdx)];

    // Find 5th stem-deduplicated valid neighbor so every word guarantees >=5 distinct >=95% hints
    const cutTop40 = atDesc(Math.min(45, n - 1));
    const topBand = [];
    for (let i = 0; i < count; i++) {
      if (i === hIdx || cosines[i] < cutTop40) continue;
      const w = this.words[i];
      if (this.isRootCheat(h, w)) continue;
      topBand.push({ cos: cosines[i], word: w });
    }
    topBand.sort((a, b) => b.cos - a.cos);

    const seenTop = [];
    let top5DistinctCos = atDesc(Math.min(4, n - 1));
    for (const item of topBand) {
      if (seenTop.some((prev) => this.isRootCheat(prev, item.word))) continue;
      seenTop.push(item.word);
      if (seenTop.length === 5) {
        top5DistinctCos = item.cos;
        break;
      }
    }

    const anchorsX = [
      atDesc(Math.floor(n * 0.90)),     // p10
      atDesc(Math.floor(n * 0.50)),     // p50
      atDesc(Math.floor(n * 0.10)),     // p90
      atDesc(Math.min(599, n - 1)),     // top600
      atDesc(Math.min(179, n - 1)),     // top180
      atDesc(Math.min(29, n - 1)),      // top30
      top5DistinctCos,                  // top5 distinct stems
      atDesc(0),                        // top1
    ];

    for (let k = 1; k < anchorsX.length; k++) {
      if (anchorsX[k] <= anchorsX[k - 1]) {
        anchorsX[k] = anchorsX[k - 1] + 1e-5;
      }
    }

    const profile = {
      hiddenWord: h,
      hiddenIdx: hIdx,
      cosines,
      anchorsX,
    };

    // Keep LRU cache bounded
    if (this._profileCache.size >= 32) {
      const oldestKey = this._profileCache.keys().next().value;
      this._profileCache.delete(oldestKey);
    }
    this._profileCache.set(h, profile);
    return profile;
  }

  /**
   * Calibrate raw cosine similarity to Devil's Plan 0.1% - 99.4% scale.
   */
  calibrateCosine(rawCos, anchorsX) {
    const targetsY = this.calibration.anchorTargets;
    const minScore = this.calibration.minScore;
    const maxDistinct = this.calibration.maxDistinctScore;

    let pct;
    if (rawCos <= anchorsX[0]) {
      const ratio = Math.max(0, (rawCos + 0.3) / (anchorsX[0] + 0.3 + 1e-6));
      pct = minScore + (targetsY[0] - minScore) * ratio;
    } else if (rawCos >= anchorsX[anchorsX.length - 1]) {
      const topX = anchorsX[anchorsX.length - 1];
      const extra = (rawCos - topX) / Math.max(0.05, 1.0 - topX);
      pct = targetsY[targetsY.length - 1] + extra * (maxDistinct - targetsY[targetsY.length - 1]);
    } else {
      // Piecewise linear interpolation between monotonic anchors
      let seg = 0;
      while (seg < anchorsX.length - 2 && rawCos > anchorsX[seg + 1]) {
        seg++;
      }
      const x0 = anchorsX[seg];
      const x1 = anchorsX[seg + 1];
      const y0 = targetsY[seg];
      const y1 = targetsY[seg + 1];
      const t = (rawCos - x0) / Math.max(1e-6, x1 - x0);
      pct = y0 + t * (y1 - y0);
    }

    pct = Math.max(minScore, Math.min(maxDistinct, pct));
    return Math.round(pct * 10) / 10;
  }

  /**
   * Compute raw cosine + calibrated similarity between two valid vocab words.
   */
  scoreWords(hiddenWord, hintWord) {
    const h = this.sanitize(hiddenWord);
    const w = this.sanitize(hintWord);
    if (h === w) {
      return { score: 100.0, rawCosine: 1.0, rank: 0, tier: "exact" };
    }

    const profile = this.getProfile(h);
    const wIdx = this.wordToIdx.get(w);
    if (wIdx === undefined) {
      throw new Error(`Hint word not in vocabulary: "${hintWord}"`);
    }

    const rawCos = profile.cosines[wIdx];
    const score = this.calibrateCosine(rawCos, profile.anchorsX);

    let rank = 0;
    const cosines = profile.cosines;
    for (let i = 0; i < cosines.length; i++) {
      if (cosines[i] > rawCos) rank++;
    }

    return {
      score,
      rawCosine: Math.round(rawCos * 10000) / 10000,
      rank,
      tier: this.getHeatTier(score),
    };
  }

  getHeatTier(score) {
    if (score >= 95.0) return "critical";
    if (score >= 80.0) return "hot";
    if (score >= 50.0) return "warm";
    if (score >= 20.0) return "cool";
    return "freezing";
  }

  /**
   * Full gameplay hint validation & evaluation.
   */
  evaluateHint(hiddenWord, rawHint, { blockRootCheat = true, usedHints = [] } = {}) {
    const resolved = this.resolveWord(rawHint);
    if (!resolved.found) {
      return {
        ok: false,
        code: "NOT_IN_VOCAB",
        message: `"${rawHint}"은(는) 영단어 사전에 없습니다. 철자를 확인해 주세요.`,
        suggestions: resolved.suggestions,
      };
    }

    const h = this.sanitize(hiddenWord);
    const word = resolved.word;

    if (word === h) {
      return {
        ok: false,
        code: "EXACT_HIDDEN_WORD",
        message: "히든 워드 자체는 힌트로 제출할 수 없습니다!",
      };
    }

    const usedSet = new Set(usedHints.map((u) => this.sanitize(u)));
    if (usedSet.has(word)) {
      return {
        ok: false,
        code: "DUPLICATE_HINT",
        message: `"${word}"은(는) 이미 제출한 힌트입니다.`,
      };
    }

    if (blockRootCheat && this.isRootCheat(h, word)) {
      return {
        ok: false,
        code: "ROOT_CHEAT",
        message: `꼼수 차단: "${word}"은(는) 정답 단어의 어근·합성어·변형어를 직접 포함합니다.`,
      };
    }

    const result = this.scoreWords(h, word);
    return {
      ok: true,
      word,
      original: resolved.original,
      normalizedByLemma: resolved.normalizedByLemma,
      score: result.score,
      rawCosine: result.rawCosine,
      rank: result.rank,
      tier: result.tier,
      triggeredThreshold: result.score >= (this.calibration.triggerThreshold || 95.0),
    };
  }

  /**
   * Check whether a submitted guess matches the hidden word (accepting singular/plural equivalence).
   */
  isCorrectGuess(hiddenWord, rawGuess) {
    const h = this.sanitize(hiddenWord);
    const clean = this.sanitize(rawGuess);
    if (!clean) return false;
    if (clean === h) return true;

    const resolved = this.resolveWord(clean, { preferSingular: true });
    if (resolved.found && resolved.word === h) return true;

    for (const cand of this._lemmaCandidates(clean)) {
      if (cand === h) return true;
    }
    return false;
  }

  /**
   * Return top-K stem-deduplicated valid associates for a hidden word.
   */
  getTopNeighbors(hiddenWord, k = 10, excludeSet = null) {
    const profile = this.getProfile(hiddenWord);
    const h = profile.hiddenWord;
    const cosines = profile.cosines;
    const count = this.words.length;

    // Collect top ~200 candidates quickly via threshold scan (much faster than sorting 20,000)
    const minCut = profile.anchorsX[4]; // top180 threshold
    const candidates = [];
    for (let i = 0; i < count; i++) {
      if (i === profile.hiddenIdx) continue;
      if (cosines[i] >= minCut) {
        candidates.push(i);
      }
    }
    candidates.sort((a, b) => cosines[b] - cosines[a]);

    const results = [];
    const seen = [];
    for (const idx of candidates) {
      const w = this.words[idx];
      if (excludeSet && excludeSet.has(w)) continue;
      if (this.isRootCheat(h, w)) continue;
      if (seen.some((prev) => this.isRootCheat(prev, w))) continue;

      const score = this.calibrateCosine(cosines[idx], profile.anchorsX);
      results.push({
        word: w,
        score,
        rawCosine: Math.round(cosines[idx] * 10000) / 10000,
        tier: this.getHeatTier(score),
      });
      seen.push(w);
      if (results.length >= k) break;
    }
    return results;
  }

  /**
   * Return calibrated words inside a target score band [minScore, maxScore] (used by AI Defender).
   */
  getNeighborsInBand(hiddenWord, minScore, maxScore, excludeSet = null, limit = 25) {
    const profile = this.getProfile(hiddenWord);
    const h = profile.hiddenWord;
    const cosines = profile.cosines;
    const count = this.words.length;
    const matches = [];

    // Scan top ~1500 candidates first (covers down to ~20%)
    const cut = minScore >= 30 ? profile.anchorsX[3] : profile.anchorsX[1];
    for (let i = 0; i < count; i++) {
      if (i === profile.hiddenIdx) continue;
      if (cosines[i] < cut) continue;
      const w = this.words[i];
      if (excludeSet && excludeSet.has(w)) continue;
      if (this.isRootCheat(h, w)) continue;

      const score = this.calibrateCosine(cosines[i], profile.anchorsX);
      if (score >= minScore && score <= maxScore) {
        matches.push({ word: w, score, freqRank: i });
      }
    }

    // Prefer common, high-school-recognizable English words inside the band
    matches.sort((a, b) => a.freqRank - b.freqRank);
    return matches.slice(0, limit);
  }
}
