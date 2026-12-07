/**
 * Zero-API Algorithmic AI Opponent for 1-Player Solo Practice Mode (v2.0).
 *
 * 1. AIDefender: Generates pure-noun strategic hints with 3-axis WordNet analysis.
 * 2. AISolver: Performs blind 128d vector trilateration over primary English nouns
 *    without ever peeking at the hidden word!
 */

import { POS_FLAGS } from "./similarity-engine.js";

export class AIDefender {
  constructor(engine, hiddenEntry, rng = Math.random, { nounsOnly = true } = {}) {
    this.engine = engine;
    this.hiddenEntry = hiddenEntry;
    this.rng = rng;
    this.nounsOnly = nounsOnly;
    this.usedHints = new Set();
  }

  _pickFromBand(minScore, maxScore) {
    const candidates = this.engine.getNeighborsInBand(
      this.hiddenEntry.word,
      minScore,
      maxScore,
      this.usedHints,
      20,
      { nounsOnly: this.nounsOnly }
    );
    if (!candidates.length) return null;
    const poolSize = Math.min(8, candidates.length);
    return candidates[Math.floor(this.rng() * poolSize)];
  }

  generateAttemptHints(attempt = 1) {
    const bandPlanByAttempt = {
      1: [
        [10, 32],
        [46, 72],
        [75, 89],
        [95.0, 99.0],
      ],
      2: [
        [62, 82],
        [84, 93],
        [95.0, 99.0],
      ],
      3: [
        [82, 94],
        [95.0, 99.4],
      ],
    };

    const plan = bandPlanByAttempt[attempt] || bandPlanByAttempt[3];
    const generated = [];

    for (const [minS, maxS] of plan) {
      let pick = this._pickFromBand(minS, maxS);
      if (!pick && minS >= 95.0) {
        const top = this.engine.getTopNeighbors(this.hiddenEntry.word, 1, this.usedHints, {
          nounsOnly: this.nounsOnly,
        });
        pick = top[0] || null;
      }
      if (!pick) {
        pick = this._pickFromBand(Math.max(10, minS - 15), Math.min(99.4, maxS + 10));
      }
      if (!pick) continue;

      this.usedHints.add(pick.word);
      const full = this.engine.scoreWords(this.hiddenEntry.word, pick.word, {
        nounsOnly: this.nounsOnly,
      });
      generated.push({
        attempt,
        word: pick.word,
        score: full.score,
        rawCosine: full.rawCosine,
        rank: full.rank,
        tier: full.tier,
        axes: full.axes,
        triggeredThreshold: full.score >= 95.0,
      });

      if (full.score >= 95.0) break;
    }

    return generated;
  }
}

export class AISolver {
  constructor(engine, curriculumWords = []) {
    this.engine = engine;
    // Candidate pool: top 7,500 primary English nouns + all curriculum pack words
    const candIdxSet = new Set();
    const limit = Math.min(12000, engine.words.length);
    for (let i = 0; i < limit; i++) {
      if (engine.posFlags[i] & POS_FLAGS.PRIMARY_NOUN) {
        candIdxSet.add(i);
        if (candIdxSet.size >= 7000) break;
      }
    }
    for (const w of curriculumWords) {
      const idx = engine.wordToIdx.get(engine.sanitize(w));
      if (idx !== undefined) candIdxSet.add(idx);
    }
    this.candidateIndices = Int32Array.from(candIdxSet);
    this.previousGuesses = new Set();
  }

  reset() {
    this.previousGuesses.clear();
  }

  deduce(observedHints, { blockRootCheat = true, nounsOnly = true, topK = 5 } = {}) {
    if (!observedHints || observedHints.length === 0) {
      return { guess: null, topCandidates: [], reasoning: "힌트가 아직 없어 추리할 수 없습니다." };
    }

    const hintProfiles = [];
    const hintWordSet = new Set();

    for (const h of observedHints) {
      const clean = this.engine.sanitize(h.word);
      if (!this.engine.wordToIdx.has(clean)) continue;
      hintWordSet.add(clean);
      const profile = this.engine.getProfile(clean, { nounsOnly });
      const weight = h.score >= 90 ? 3.2 : h.score >= 70 ? 2.0 : h.score >= 40 ? 1.2 : 0.7;
      hintProfiles.push({
        word: clean,
        targetScore: h.score,
        profile,
        weight,
      });
    }

    if (hintProfiles.length === 0) {
      return { guess: null, topCandidates: [], reasoning: "유효한 힌트 벡터가 없습니다." };
    }

    const scored = [];
    const nCands = this.candidateIndices.length;

    for (let c = 0; c < nCands; c++) {
      const idx = this.candidateIndices[c];
      const candWord = this.engine.words[idx];
      if (hintWordSet.has(candWord) || this.previousGuesses.has(candWord)) continue;

      if (blockRootCheat) {
        let violates = false;
        for (const hp of hintProfiles) {
          if (this.engine.isRootCheat(candWord, hp.word)) {
            violates = true;
            break;
          }
        }
        if (violates) continue;
      }

      let weightedError = 0;
      let totalWeight = 0;

      for (const hp of hintProfiles) {
        const rawCos = hp.profile.cosines[idx];
        const predictedPct = this.engine.calibrateCosine(rawCos, hp.profile.anchorsX);
        const diff = Math.abs(predictedPct - hp.targetScore);
        const asymmetricPenalty =
          hp.targetScore >= 85 && predictedPct < hp.targetScore - 20 ? diff * 1.45 : diff;
        weightedError += hp.weight * asymmetricPenalty;
        totalWeight += hp.weight;
      }

      const freqTieBreak = (idx / this.engine.words.length) * 1.5;
      const loss = weightedError / totalWeight + freqTieBreak;
      scored.push({ word: candWord, loss });
    }

    scored.sort((a, b) => a.loss - b.loss);
    const topCandidates = scored.slice(0, topK).map((item) => ({
      word: item.word,
      confidence: Math.max(5, Math.min(99, Math.round(100 - item.loss * 1.8))),
      loss: Math.round(item.loss * 100) / 100,
    }));

    const best = topCandidates[0] || null;
    if (best) {
      this.previousGuesses.add(best.word);
    }

    const highestHint = [...hintProfiles].sort((a, b) => b.targetScore - a.targetScore)[0];
    const lowestHint = [...hintProfiles].sort((a, b) => a.targetScore - b.targetScore)[0];

    let reasoning = "";
    if (best) {
      reasoning = `"${highestHint.word}"(${highestHint.targetScore.toFixed(1)}%)와 가장 밀접한 명사 의미 영역을 탐색`;
      if (hintProfiles.length >= 2 && lowestHint.targetScore < 35) {
        reasoning += `하면서 "${lowestHint.word}"(${lowestHint.targetScore.toFixed(1)}%) 계열을 배제한 결과, "${best.word}"을(를) 최유력 후보로 추론했습니다.`;
      } else {
        reasoning += `하여 "${best.word}"을(를) 최종 후보로 선택했습니다.`;
      }
    }

    return {
      guess: best ? best.word : null,
      topCandidates,
      reasoning,
    };
  }
}
