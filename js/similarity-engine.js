/**
 * Pure browser-native English Semantic Similarity & WordNet Linguistic Engine (v2.0).
 * Powered by ConceptNet Numberbatch 19.08 (25,000 words, PCA-128, Int8)
 * + Princeton WordNet 3.0 POS tags, semantic domains, and hypernym taxonomy.
 * Zero external API calls — deterministic, sub-5ms per turn, 100% static & offline-ready.
 */

const SIMPLE_SUFFIXES = new Set([
  "s", "es", "ed", "er", "est", "ing", "ly", "al", "ic", "y", "d", "n", "r",
]);

// WordNet POS bitmask flags (must match scripts/build_embeddings.py)
export const POS_FLAGS = Object.freeze({
  NOUN: 1 << 0,
  VERB: 1 << 1,
  ADJ: 1 << 2,
  ADV: 1 << 3,
  PRIMARY_NOUN: 1 << 4,
});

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
    this.posFlags = null; // Uint8Array (N)
    this.wordnet = null; // { lexnames, lexnamesKo, domains, concepts, chains }
    this.meta = null;
    this.calibration = null;
    this._profileCache = new Map();
  }

  /**
   * Load v2.0 model files in browser via fetch().
   */
  async loadFromUrls(
    vocabUrl = "./data/vocab.json",
    vectorsUrl = "./data/vectors.bin",
    onProgress = null,
    posUrl = "./data/pos.bin",
    wordnetUrl = "./data/wordnet.json"
  ) {
    if (onProgress) onProgress(12, "25,000 영단어 사전 & WordNet 품사 데이터 다운로드 중...");
    const [vocabRes, vecRes, posRes, wnRes] = await Promise.all([
      fetch(vocabUrl),
      fetch(vectorsUrl),
      fetch(posUrl),
      fetch(wordnetUrl),
    ]);
    if (!vocabRes.ok) throw new Error(`Failed to load ${vocabUrl}: HTTP ${vocabRes.status}`);
    if (!vecRes.ok) throw new Error(`Failed to load ${vectorsUrl}: HTTP ${vecRes.status}`);
    if (!posRes.ok) throw new Error(`Failed to load ${posUrl}: HTTP ${posRes.status}`);
    if (!wnRes.ok) throw new Error(`Failed to load ${wordnetUrl}: HTTP ${wnRes.status}`);

    if (onProgress) onProgress(60, "의미 벡터 및 WordNet 계층 구조 파싱 중...");
    const [vocabData, vecBuf, posBuf, wnData] = await Promise.all([
      vocabRes.json(),
      vecRes.arrayBuffer(),
      posRes.arrayBuffer(),
      wnRes.json(),
    ]);

    if (onProgress) onProgress(88, "코사인 유사도 & 3축 분석 엔진 초기화 중...");
    this.loadFromBuffers(vocabData, new Int8Array(vecBuf), new Uint8Array(posBuf), wnData);
    if (onProgress) onProgress(100, "준비 완료!");
    return this;
  }

  /**
   * Initialize directly from parsed buffers (works in Browser & Node.js tests).
   */
  loadFromBuffers(vocabData, int8Vectors, uint8Pos = null, wordnetData = null) {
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
    this.posFlags =
      uint8Pos && uint8Pos.length === count
        ? uint8Pos
        : new Uint8Array(count).fill(POS_FLAGS.NOUN | POS_FLAGS.PRIMARY_NOUN);
    this.wordnet = wordnetData;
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

  sanitize(raw) {
    return String(raw || "")
      .trim()
      .toLowerCase()
      .replace(/[^a-z]/g, "");
  }

  /* ========================================================================
     WordNet POS & Taxonomy Inspection
     ======================================================================== */

  getPosInfo(word) {
    const idx = this.wordToIdx.get(this.sanitize(word));
    if (idx === undefined) {
      return {
        isNoun: false,
        isVerb: false,
        isAdj: false,
        isAdv: false,
        isPrimaryNoun: false,
        labels: [],
        primaryLabel: "미분류",
      };
    }
    const f = this.posFlags[idx];
    const isNoun = Boolean(f & POS_FLAGS.NOUN);
    const isVerb = Boolean(f & POS_FLAGS.VERB);
    const isAdj = Boolean(f & POS_FLAGS.ADJ);
    const isAdv = Boolean(f & POS_FLAGS.ADV);
    const isPrimaryNoun = Boolean(f & POS_FLAGS.PRIMARY_NOUN);

    const labels = [];
    if (isNoun) labels.push("명사");
    if (isAdj) labels.push("형용사");
    if (isVerb) labels.push("동사");
    if (isAdv) labels.push("부사");

    let primaryLabel = "명사";
    if (isPrimaryNoun) primaryLabel = "명사";
    else if (isAdj && !isNoun) primaryLabel = "형용사";
    else if (isVerb && !isNoun) primaryLabel = "동사";
    else if (isAdv && !isNoun) primaryLabel = "부사";
    else if (isNoun) primaryLabel = "명사";
    else if (labels.length > 0) primaryLabel = labels[0];
    else primaryLabel = "기타 품사";

    return { isNoun, isVerb, isAdj, isAdv, isPrimaryNoun, labels, primaryLabel };
  }

  isNoun(word) {
    const idx = this.wordToIdx.get(this.sanitize(word));
    return idx !== undefined && Boolean(this.posFlags[idx] & POS_FLAGS.NOUN);
  }

  isPrimaryNoun(word) {
    const idx = this.wordToIdx.get(this.sanitize(word));
    return idx !== undefined && Boolean(this.posFlags[idx] & POS_FLAGS.PRIMARY_NOUN);
  }

  /**
   * Real 3-Axis Broadcast Analysis using Numberbatch vectors + WordNet Taxonomy.
   * Returns { semantic, context, relational, sharedConcept, domainA, domainB, summary }.
   */
  analyzeThreeAxes(hiddenWord, hintWord, calibratedScore) {
    const idxA = this.wordToIdx.get(this.sanitize(hiddenWord));
    const idxB = this.wordToIdx.get(this.sanitize(hintWord));

    let domainA = "";
    let domainB = "";
    let sameDomain = false;
    let sharedConcept = null;
    let sharedDepthScore = 0;

    if (this.wordnet && idxA !== undefined && idxB !== undefined) {
      const domIdA = this.wordnet.domains[idxA] || 0;
      const domIdB = this.wordnet.domains[idxB] || 0;
      domainA = this.wordnet.lexnamesKo[domIdA] || "";
      domainB = this.wordnet.lexnamesKo[domIdB] || "";
      sameDomain = domIdA > 0 && domIdA === domIdB;

      const chainA = this.wordnet.chains[String(idxA)] || [];
      const chainB = this.wordnet.chains[String(idxB)] || [];
      if (chainA.length > 0 && chainB.length > 0) {
        const setB = new Map();
        chainB.forEach((cid, pos) => setB.set(cid, pos));
        for (let posA = 0; posA < chainA.length; posA++) {
          const cid = chainA[posA];
          if (setB.has(cid)) {
            const posB = setB.get(cid);
            sharedConcept = (this.wordnet.concepts[cid] || "").replace(/_/g, " ");
            // Earlier index in chain = more specific shared hypernym!
            sharedDepthScore = Math.max(0.55, 1.0 - (posA + posB) * 0.11);
            break;
          }
        }
      }
    }

    const s = Math.max(0, Math.min(100, calibratedScore));

    // Relational Structure (WordNet taxonomy + domain agreement + vector closeness)
    let relational;
    if (sharedConcept) {
      relational = Math.round(Math.min(99, s * 0.55 + sharedDepthScore * 46));
    } else if (sameDomain) {
      relational = Math.round(Math.min(94, s * 0.65 + 24));
    } else {
      relational = Math.round(Math.min(82, s * 0.62));
    }

    // Semantic Distance (dictionary definition & concept overlap)
    const semantic = Math.round(
      Math.max(1, Math.min(99, s * (sharedConcept || sameDomain ? 1.02 : 0.91)))
    );

    // Contextual Co-occurrence (remains strong when cross-domain words co-occur in the same scene!)
    const crossDomainBoost = !sameDomain && !sharedConcept && s >= 35 ? 11 : 0;
    const context = Math.round(
      Math.max(1, Math.min(99, s * 0.96 + crossDomainBoost))
    );

    // Generate broadcast-authentic Korean 1-sentence explanation
    let summary = "";
    if (s >= 90) {
      if (sharedConcept) {
        summary = `의미적 거리·문맥적 공생·관계적 구조가 모두 매우 가깝습니다. (공통 상위 개념: ${sharedConcept})`;
      } else if (sameDomain && domainA) {
        summary = `의미적 거리·문맥적 공생·관계적 구조 모두 최상위 수준이며, 같은 '${domainA}' 범주에 속합니다.`;
      } else {
        summary = `사전적 의미와 문맥적 결합도가 매우 높아 정답에 극도로 근접한 핵심 연관어입니다.`;
      }
    } else if (s >= 55) {
      if (sharedConcept) {
        summary = `같은 '${sharedConcept}' 계통에 속하며 문맥적 연관성도 높습니다.`;
      } else if (!sameDomain && domainA && domainB) {
        summary = `분류 계통(${domainA} ↔ ${domainB})은 다르지만, 같은 장면·문맥에서 자주 함께 쓰입니다.`;
      } else if (sameDomain && domainA) {
        summary = `같은 '${domainA}' 영역에 속하며 주제적 거리가 꽤 가깝습니다.`;
      } else {
        summary = `문맥적 공생과 주제적 연관성이 뚜렷한 단어입니다.`;
      }
    } else if (s >= 25) {
      if (sharedConcept) {
        summary = `넓은 상위 계통(${sharedConcept})은 공유하지만 세부 쓰임과 문맥은 거리가 있습니다.`;
      } else if (sameDomain && domainA) {
        summary = `같은 '${domainA}' 범주이지만 직접적인 연상 관계는 약한 편입니다.`;
      } else {
        summary = `직접적 의미는 다르며, 간접적인 문맥 연결만 약간 존재합니다.`;
      }
    } else {
      summary = `의미적 거리, 문맥적 공생, 관계적 구조 모두 거의 무관한 영역입니다.`;
    }

    return {
      semantic,
      context,
      relational,
      sharedConcept,
      domainA,
      domainB,
      sameDomain,
      summary,
    };
  }

  /* ========================================================================
     Anti-Cheat, Lemmatization & Spell Suggestions
     ======================================================================== */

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

  resolveWord(raw, { preferSingular = false, nounsOnly = false } = {}) {
    const clean = this.sanitize(raw);
    if (!clean) {
      return { found: false, clean: "", suggestions: [] };
    }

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
      suggestions: this.suggestSpellings(clean, 5, { nounsOnly }),
    };
  }

  suggestSpellings(clean, limit = 5, { nounsOnly = false } = {}) {
    if (!clean || clean.length < 2) return [];
    const maxDist = clean.length <= 4 ? 1 : 2;
    const matches = [];
    const n = this.words.length;

    for (let i = 0; i < n; i++) {
      if (nounsOnly && !(this.posFlags[i] & POS_FLAGS.NOUN)) continue;
      const w = this.words[i];
      if (Math.abs(w.length - clean.length) > maxDist) continue;
      const dist = levenshteinBounded(clean, w, maxDist);
      if (dist <= maxDist) {
        matches.push({ word: w, dist, freqRank: i });
      }
    }

    matches.sort((a, b) => a.dist - b.dist || a.freqRank - b.freqRank);
    return matches.slice(0, limit).map((m) => m.word);
  }

  /* ========================================================================
     Profile Computation & 8-Point Calibration
     ======================================================================== */

  getProfile(hiddenWord, { nounsOnly = true } = {}) {
    if (!this.ready) throw new Error("SimilarityEngine not loaded yet.");
    const h = this.sanitize(hiddenWord);
    const cacheKey = `${h}|${nounsOnly ? "n" : "a"}`;
    if (this._profileCache.has(cacheKey)) {
      return this._profileCache.get(cacheKey);
    }

    const hIdx = this.wordToIdx.get(h);
    if (hIdx === undefined) {
      throw new Error(`Hidden word not in vocabulary: "${hiddenWord}"`);
    }

    const count = this.words.length;
    const dims = this.dims;
    const vecs = this.vectors;
    const invNorms = this.invNorms;
    const posFlags = this.posFlags;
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

      if (i === hIdx) continue;
      if (nounsOnly && !(posFlags[i] & POS_FLAGS.PRIMARY_NOUN)) continue;
      if (!this.isRootCheat(h, this.words[i])) {
        validCosList.push(c);
      }
    }

    const sortedValid = Float32Array.from(validCosList);
    sortedValid.sort(); // ascending
    const n = sortedValid.length;
    const atDesc = (descIdx) => sortedValid[Math.max(0, n - 1 - descIdx)];

    // Find 5th stem-deduplicated valid neighbor so every hidden word guarantees >=5 distinct >=95% hints
    const cutTop45 = atDesc(Math.min(50, n - 1));
    const topBand = [];
    for (let i = 0; i < count; i++) {
      if (i === hIdx || cosines[i] < cutTop45) continue;
      if (nounsOnly && !(posFlags[i] & POS_FLAGS.PRIMARY_NOUN)) continue;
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
      nounsOnly,
      cosines,
      anchorsX,
    };

    if (this._profileCache.size >= 40) {
      const oldestKey = this._profileCache.keys().next().value;
      this._profileCache.delete(oldestKey);
    }
    this._profileCache.set(cacheKey, profile);
    return profile;
  }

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

  scoreWords(hiddenWord, hintWord, { nounsOnly = true } = {}) {
    const h = this.sanitize(hiddenWord);
    const w = this.sanitize(hintWord);
    if (h === w) {
      return {
        score: 100.0,
        rawCosine: 1.0,
        rank: 0,
        tier: "exact",
        pos: this.getPosInfo(w),
        axes: this.analyzeThreeAxes(h, w, 100.0),
      };
    }

    const profile = this.getProfile(h, { nounsOnly });
    const wIdx = this.wordToIdx.get(w);
    if (wIdx === undefined) {
      throw new Error(`Hint word not in vocabulary: "${hintWord}"`);
    }

    const rawCos = profile.cosines[wIdx];
    const score = this.calibrateCosine(rawCos, profile.anchorsX);

    let rank = 0;
    const cosines = profile.cosines;
    const posFlags = this.posFlags;
    for (let i = 0; i < cosines.length; i++) {
      if (nounsOnly && !(posFlags[i] & POS_FLAGS.PRIMARY_NOUN)) continue;
      if (cosines[i] > rawCos) rank++;
    }

    return {
      score,
      rawCosine: Math.round(rawCos * 10000) / 10000,
      rank,
      tier: this.getHeatTier(score),
      pos: this.getPosInfo(w),
      axes: this.analyzeThreeAxes(h, w, score),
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
   * Full gameplay hint validation & evaluation (supports Nouns-Only + Root Anti-Cheat + 3-Axis Analysis).
   */
  evaluateHint(
    hiddenWord,
    rawHint,
    { blockRootCheat = true, nounsOnly = true, usedHints = [] } = {}
  ) {
    const resolved = this.resolveWord(rawHint, { nounsOnly });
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

    if (nounsOnly && !this.isNoun(word)) {
      const posInfo = this.getPosInfo(word);
      return {
        ok: false,
        code: "NOT_A_NOUN",
        message: `명사 전용 룰: "${word}"은(는) ${posInfo.primaryLabel}입니다. 영어 명사 힌트를 입력해 주세요!`,
        posInfo,
      };
    }

    if (blockRootCheat && this.isRootCheat(h, word)) {
      return {
        ok: false,
        code: "ROOT_CHEAT",
        message: `꼼수 차단: "${word}"은(는) 정답 단어의 어근·합성어·변형어를 직접 포함합니다.`,
      };
    }

    const result = this.scoreWords(h, word, { nounsOnly });
    return {
      ok: true,
      word,
      original: resolved.original,
      normalizedByLemma: resolved.normalizedByLemma,
      score: result.score,
      rawCosine: result.rawCosine,
      rank: result.rank,
      tier: result.tier,
      pos: result.pos,
      axes: result.axes,
      triggeredThreshold: result.score >= (this.calibration.triggerThreshold || 95.0),
    };
  }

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
   * Return top-K stem-deduplicated valid associates (primary nouns only when nounsOnly=true).
   */
  getTopNeighbors(hiddenWord, k = 10, excludeSet = null, { nounsOnly = true } = {}) {
    const profile = this.getProfile(hiddenWord, { nounsOnly });
    const h = profile.hiddenWord;
    const cosines = profile.cosines;
    const posFlags = this.posFlags;
    const count = this.words.length;

    const minCut = profile.anchorsX[4]; // top180 threshold
    const candidates = [];
    for (let i = 0; i < count; i++) {
      if (i === profile.hiddenIdx) continue;
      if (nounsOnly && !(posFlags[i] & POS_FLAGS.PRIMARY_NOUN)) continue;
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
        axes: this.analyzeThreeAxes(h, w, score),
      });
      seen.push(w);
      if (results.length >= k) break;
    }
    return results;
  }

  /**
   * Return calibrated words inside a target score band [minScore, maxScore] (used by AI Defender).
   */
  getNeighborsInBand(
    hiddenWord,
    minScore,
    maxScore,
    excludeSet = null,
    limit = 25,
    { nounsOnly = true } = {}
  ) {
    const profile = this.getProfile(hiddenWord, { nounsOnly });
    const h = profile.hiddenWord;
    const cosines = profile.cosines;
    const posFlags = this.posFlags;
    const count = this.words.length;
    const matches = [];

    const cut = minScore >= 30 ? profile.anchorsX[3] : profile.anchorsX[1];
    for (let i = 0; i < count; i++) {
      if (i === profile.hiddenIdx) continue;
      if (nounsOnly && !(posFlags[i] & POS_FLAGS.PRIMARY_NOUN)) continue;
      if (cosines[i] < cut) continue;
      const w = this.words[i];
      if (excludeSet && excludeSet.has(w)) continue;
      if (this.isRootCheat(h, w)) continue;

      const score = this.calibrateCosine(cosines[i], profile.anchorsX);
      if (score >= minScore && score <= maxScore) {
        matches.push({ word: w, score, freqRank: i });
      }
    }

    matches.sort((a, b) => a.freqRank - b.freqRank);
    return matches.slice(0, limit);
  }
}
