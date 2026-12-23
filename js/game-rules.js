/**
 * Pure game rules & state machine for Classroom Hidden Word
 * — Faithful to Netflix <The Devil's Plan: Dead Again> Day 5 Main Match <히든 워드>.
 * Decoupled from DOM so it can be unit-tested cleanly in Node.js and serialized for crash recovery.
 */

export const GAME_CONSTANTS = Object.freeze({
  DEFENSE_ATTEMPT_POINTS: [1, 2, 3],
  GUESS_CORRECT_POINTS: 1,
  ROUND2_MULTIPLIER: 2,
  MAX_ATTEMPTS: 3,
  ENVELOPE_SIZE: 5,
  TRIGGER_THRESHOLD: 95.0,
  WINNER_BONUS_PIECES: 4,
});

export const RULE_PRESETS = Object.freeze({
  classroom: Object.freeze({
    id: "classroom",
    label: "데블스 플랜 표준",
    teamCount: 4,
    totalRounds: 2,
    round2Double: true,
    maxHintsPerAttempt: 10,
    hintTimeSec: 180,
    guessTimeSec: 60,
    initialPieces: 2,
    nounsOnly: true,
    blockProperNouns: true,
    blockRootCheat: false,
    hsScopeOnly: true,
    broadcastRankings: true,
  }),
  broadcast: Object.freeze({
    id: "broadcast",
    label: "원작 방송 풀타임",
    teamCount: 6,
    totalRounds: 2,
    round2Double: true,
    maxHintsPerAttempt: 10,
    hintTimeSec: 900,
    guessTimeSec: 300,
    initialPieces: 2,
    nounsOnly: true,
    blockProperNouns: true,
    blockRootCheat: false,
    hsScopeOnly: true,
    broadcastRankings: true,
  }),
});

export const PACK_PRESETS = Object.freeze([
  Object.freeze({
    id: "balanced",
    label: "1안 · 고교 핵심 밸런스",
    desc: "친숙도·유의어·다의어 균형",
    packIds: Object.freeze([
      "everyday_concepts",
      "everyday_extra_fun",
      "culture_hobby",
      "mid_abstract_context",
      "polysemy",
    ]),
  }),
  Object.freeze({
    id: "standard",
    label: "2안 · 고교 표준 풍부",
    desc: "여러 판 돌려도 안 겹치는 표준",
    packIds: Object.freeze([
      "everyday_concepts",
      "everyday_extra_fun",
      "culture_hobby",
      "hs_basic",
      "theme_fantasy_culture",
      "theme_nature_places",
      "mid_abstract_context",
      "polysemy",
    ]),
  }),
  Object.freeze({
    id: "synonym",
    label: "3안 · 유의어·추리 심화",
    desc: "추상·사회·사고 어휘 중심",
    packIds: Object.freeze([
      "hs_thinking_expression",
      "hs_daily_society",
      "mid_abstract_context",
      "theme_fantasy_culture",
      "theme_nature_places",
      "career_society",
      "polysemy",
    ]),
  }),
  Object.freeze({
    id: "warmup",
    label: "4안 · 친숙 입문·워밍업",
    desc: "부담 없이 시작하는 일상 어휘",
    packIds: Object.freeze([
      "easy_life",
      "nature_animals",
      "culture_hobby",
      "everyday_school",
      "hs_basic",
      "everyday_extra_fun",
    ]),
  }),
]);

export const DEFAULT_PACK_IDS = PACK_PRESETS[0].packIds;

export const DURATION_LIMITS_SEC = Object.freeze({
  MIN_FINITE_SEC: 5,
  MAX_FINITE_SEC: 3600,
});

/**
 * Return matching preset ID if selectedIds exactly matches one of PACK_PRESETS, else null.
 */
export function findMatchingPackPresetId(selectedIds) {
  const set = selectedIds instanceof Set ? selectedIds : new Set(selectedIds || []);
  for (const preset of PACK_PRESETS) {
    if (set.size === preset.packIds.length && preset.packIds.every((id) => set.has(id))) {
      return preset.id;
    }
  }
  return null;
}

/**
 * Format seconds into natural Korean duration string (e.g. 0 -> "무제한", 150 -> "2분 30초", 60 -> "1분").
 */
export function formatDurationKo(seconds) {
  const s = Math.round(Number(seconds));
  if (!Number.isFinite(s) || s <= 0) return "무제한";
  const hrs = Math.floor(s / 3600);
  const mins = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  const parts = [];
  if (hrs > 0) parts.push(`${hrs}시간`);
  if (mins > 0) parts.push(`${mins}분`);
  if (rem > 0 || parts.length === 0) parts.push(`${rem}초`);
  return parts.join(" ");
}

/**
 * Parse free-form Korean/English/clock duration text into seconds.
 * Examples: "2분 30초", "1분 반", "반분", "90초", "1.5분", "2:30", "1m 45s", "90", "무제한".
 */
export function parseDurationInput(raw, fallbackSec = 180) {
  const text = String(raw ?? "").trim().toLowerCase();
  if (!text) {
    return {
      ok: false,
      seconds: fallbackSec,
      unlimited: fallbackSec <= 0,
      label: formatDurationKo(fallbackSec),
      error: "시간을 입력해 주세요 (예: 2분 30초, 90초, 2:30, 무제한)",
    };
  }

  if (/^(무제한|제한\s*없음|없음|무|none|unlimited|inf|∞|0\s*(초|분|시간|s|sec|m|min|h)?)$/.test(text)) {
    return { ok: true, seconds: 0, unlimited: true, clamped: false, label: "무제한" };
  }

  let totalSec = null;

  // Clock formats: MM:SS or HH:MM:SS
  const clockHMS = text.match(/^(\d{1,2})\s*:\s*(\d{1,2})\s*:\s*(\d{1,2})$/);
  const clockMS = text.match(/^(\d{1,2})\s*:\s*(\d{1,2})$/);
  if (clockHMS) {
    totalSec = Number(clockHMS[1]) * 3600 + Number(clockHMS[2]) * 60 + Number(clockHMS[3]);
  } else if (clockMS) {
    totalSec = Number(clockMS[1]) * 60 + Number(clockMS[2]);
  } else if (/^\d+(?:\.\d+)?$/.test(text)) {
    // Bare number -> seconds
    totalSec = Math.round(Number(text));
  } else if (/^반\s*분$/.test(text)) {
    totalSec = 30;
  } else {
    // Natural unit expression (Korean & English, supports "2분 반", "1.5분", "2분 30초", "1m 30s")
    let acc = 0;
    let matchedAny = false;
    let rest = text;

    const consume = (regex, factor) => {
      rest = rest.replace(regex, (_, numStr) => {
        matchedAny = true;
        acc += Number(numStr) * factor;
        return " ";
      });
    };

    // "2분 반" / "2분반" -> 2 * 60 + 30
    rest = rest.replace(/(\d+(?:\.\d+)?)\s*분\s*반/g, (_, numStr) => {
      matchedAny = true;
      acc += Number(numStr) * 60 + 30;
      return " ";
    });
    // "1시간 반" -> 5400
    rest = rest.replace(/(\d+(?:\.\d+)?)\s*시간\s*반/g, (_, numStr) => {
      matchedAny = true;
      acc += Number(numStr) * 3600 + 1800;
      return " ";
    });

    consume(/(\d+(?:\.\d+)?)\s*(?:시간|hours?|hrs?|h)(?![a-z])/g, 3600);
    consume(/(\d+(?:\.\d+)?)\s*(?:분|minutes?|mins?|m)(?![a-z])/g, 60);
    consume(/(\d+(?:\.\d+)?)\s*(?:초|seconds?|secs?|s)(?![a-z])/g, 1);

    if (matchedAny && rest.replace(/[\s,]+/g, "") === "") {
      totalSec = Math.round(acc);
    }
  }

  if (totalSec === null || !Number.isFinite(totalSec)) {
    return {
      ok: false,
      seconds: fallbackSec,
      unlimited: fallbackSec <= 0,
      clamped: false,
      label: formatDurationKo(fallbackSec),
      error: "형식 예: 2분 30초, 1분 반, 90초, 2:30, 무제한",
    };
  }

  if (totalSec <= 0) {
    return { ok: true, seconds: 0, unlimited: true, clamped: false, label: "무제한" };
  }

  const clampedSec = Math.max(
    DURATION_LIMITS_SEC.MIN_FINITE_SEC,
    Math.min(DURATION_LIMITS_SEC.MAX_FINITE_SEC, Math.round(totalSec))
  );
  return {
    ok: true,
    seconds: clampedSec,
    unlimited: false,
    clamped: clampedSec !== Math.round(totalSec),
    label: formatDurationKo(clampedSec),
  };
}

export function shuffleArray(items, rng = Math.random) {
  const arr = [...items];
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}

/**
 * Deal distinct 5-word envelopes to each team from a pool of word entries.
 */
export function dealEnvelopes(wordPool, teamCount, envelopeSize = GAME_CONSTANTS.ENVELOPE_SIZE, rng = Math.random) {
  const uniqueMap = new Map();
  for (const item of wordPool) {
    const key = String(item.word || "").trim().toLowerCase();
    if (key && !uniqueMap.has(key)) {
      uniqueMap.set(key, {
        word: key,
        ko: item.ko || "",
        def: item.def || "",
        packName: item.packName || "",
      });
    }
  }
  const pool = shuffleArray([...uniqueMap.values()], rng);
  const needed = teamCount * envelopeSize;
  if (pool.length < needed) {
    throw new Error(
      `단어 수가 부족합니다. ${teamCount}명 진행에는 최소 ${needed}개의 단어가 필요하지만 현재 ${pool.length}개입니다.`
    );
  }
  const envelopes = [];
  for (let t = 0; t < teamCount; t++) {
    envelopes.push(pool.slice(t * envelopeSize, (t + 1) * envelopeSize));
  }
  return envelopes;
}

export class ClassroomGame {
  constructor(engine, config) {
    this.engine = engine;
    this.rng = typeof config.rng === "function" ? config.rng : Math.random;
    this.config = {
      totalRounds: config.totalRounds ?? 2,
      round2Double: config.round2Double ?? true,
      maxHintsPerAttempt: config.maxHintsPerAttempt ?? 10,
      hintTimeSec: config.hintTimeSec ?? 180,
      guessTimeSec: config.guessTimeSec ?? 60,
      blockRootCheat: config.blockRootCheat ?? false,
      nounsOnly: config.nounsOnly ?? true,
      blockProperNouns: config.blockProperNouns ?? true,
      hsScopeOnly: config.hsScopeOnly ?? true,
      broadcastRankings: config.broadcastRankings ?? true,
      initialPieces: config.initialPieces ?? 2,
    };

    if (config._hydrateSnapshot) {
      const snap = config._hydrateSnapshot;
      this.teams = snap.teams;
      this.round = snap.round;
      this.turnIndex = snap.turnIndex;
      this.phase = snap.phase;
      this.currentTurn = snap.currentTurn;
      this.turnHistory = snap.turnHistory || [];
      return;
    }

    const teamNames = config.teamNames && config.teamNames.length >= 2
      ? config.teamNames
      : ["Player 1", "Player 2", "Player 3", "Player 4"];

    const envelopes = dealEnvelopes(
      config.wordPool,
      teamNames.length,
      GAME_CONSTANTS.ENVELOPE_SIZE,
      config.rng
    );

    this.teams = teamNames.map((name, idx) => ({
      id: `team_${idx + 1}`,
      name: String(name).trim() || `Team ${idx + 1}`,
      score: 0,
      pieces: this.config.initialPieces,
      envelope: envelopes[idx],
      usedWords: [],
    }));

    this.round = 1;
    this.turnIndex = 0;
    this.phase = "ENVELOPE_SELECT"; // ENVELOPE_SELECT | HINT_PHASE | GUESS_PHASE | TURN_REVIEW | GAME_OVER
    this.currentTurn = null;
    this.turnHistory = [];
  }

  /**
   * Serialize complete match state to JSON-safe snapshot (for localStorage mid-class recovery).
   */
  toSnapshot() {
    return {
      version: "3.0.0",
      savedAt: Date.now(),
      config: { ...this.config },
      teams: this.teams,
      round: this.round,
      turnIndex: this.turnIndex,
      phase: this.phase,
      currentTurn: this.currentTurn,
      turnHistory: this.turnHistory,
    };
  }

  static fromSnapshot(engine, snap) {
    if (!snap || !Array.isArray(snap.teams) || snap.teams.length < 2) {
      throw new Error("Invalid saved match snapshot");
    }
    return new ClassroomGame(engine, {
      ...(snap.config || {}),
      _hydrateSnapshot: snap,
    });
  }

  getCurrentDefender() {
    return this.teams[this.turnIndex];
  }

  getGuessingTeams() {
    return this.teams.filter((_, idx) => idx !== this.turnIndex);
  }

  getScoreMultiplier() {
    if (this.config.round2Double && this.round >= 2) {
      return GAME_CONSTANTS.ROUND2_MULTIPLIER;
    }
    return 1;
  }

  getAvailableWordsForDefender() {
    const defender = this.getCurrentDefender();
    const usedSet = new Set(defender.usedWords);
    return defender.envelope.filter((entry) => !usedSet.has(entry.word));
  }

  /**
   * Devil's Plan rule: "한 워드에 피스는 1개까지만 사용할 수 있다."
   * A guessing team may use at most 1 Piece across all 1st/2nd/3rd attempts for a single hidden word.
   */
  canTeamUsePieceOnCurrentWord(teamId) {
    if (!this.currentTurn) return false;
    const team = this.teams.find((t) => t.id === teamId);
    if (!team || team.pieces <= 0) return false;
    const usedList = this.currentTurn.pieceUsedTeamIds || [];
    return !usedList.includes(teamId);
  }

  /**
   * Defender picks one hidden word from their remaining envelope words.
   */
  selectHiddenWord(word) {
    if (this.phase !== "ENVELOPE_SELECT") {
      throw new Error(`Cannot select hidden word during phase ${this.phase}`);
    }
    const clean = this.engine.sanitize(word);
    const available = this.getAvailableWordsForDefender();
    const entry = available.find((e) => e.word === clean);
    if (!entry) {
      throw new Error(`Word "${word}" is not available in defender's envelope.`);
    }

    const defender = this.getCurrentDefender();
    defender.usedWords.push(entry.word);

    // Pre-warm 3-axis similarity profile cache (<6ms)
    this.engine.getProfile(entry.word, { nounsOnly: this.config.nounsOnly });

    this.currentTurn = {
      round: this.round,
      multiplier: this.getScoreMultiplier(),
      defenderId: defender.id,
      defenderName: defender.name,
      hiddenEntry: entry,
      attempt: 1,
      hints: [],
      attemptHintCount: 0,
      attemptEndedReason: null, // "THRESHOLD_95" | "MAX_HINTS_AUTO_REVEAL" | "TIMEOUT_AUTO_REVEAL" | "MANUAL_EARLY"
      attemptResults: [],
      pieceUsedTeamIds: [], // Tracks teams that already spent their 1 allowed Piece on this word
      winnerTeamIds: [],
      defenderPointsEarned: 0,
      topNeighbors: [],
    };

    this.phase = "HINT_PHASE";
    return this.currentTurn;
  }

  /**
   * Defender submits an English hint word during HINT_PHASE.
   */
  submitHint(rawHint) {
    if (this.phase !== "HINT_PHASE" || !this.currentTurn) {
      return { ok: false, code: "WRONG_PHASE", message: "현재 힌트 제출 단계가 아닙니다." };
    }
    if (this.currentTurn.attemptEndedReason) {
      return { ok: false, code: "ATTEMPT_HINT_ENDED", message: "이번 차수 힌트 제시가 이미 종료되었습니다." };
    }

    const usedHints = this.currentTurn.hints.map((h) => h.word);
    const evalRes = this.engine.evaluateHint(this.currentTurn.hiddenEntry.word, rawHint, {
      blockRootCheat: this.config.blockRootCheat,
      nounsOnly: this.config.nounsOnly,
      blockProperNouns: this.config.blockProperNouns,
      hsScopeOnly: this.config.hsScopeOnly,
      allowExtendedInput: true,
      usedHints,
    });

    if (!evalRes.ok) {
      return evalRes;
    }

    const hintRecord = {
      attempt: this.currentTurn.attempt,
      indexInTurn: this.currentTurn.hints.length + 1,
      word: evalRes.word,
      original: evalRes.original,
      normalizedByLemma: evalRes.normalizedByLemma,
      score: evalRes.score,
      rawCosine: evalRes.rawCosine,
      rank: evalRes.rank,
      tier: evalRes.tier,
      pos: evalRes.pos,
      axes: evalRes.axes,
      triggeredThreshold: evalRes.triggeredThreshold,
      autoRevealed: false,
    };

    this.currentTurn.hints.push(hintRecord);
    this.currentTurn.attemptHintCount += 1;

    let autoRevealRecord = null;
    if (evalRes.triggeredThreshold) {
      this.currentTurn.attemptEndedReason = "THRESHOLD_95";
    } else if (this.currentTurn.attemptHintCount >= this.config.maxHintsPerAttempt) {
      autoRevealRecord = this._triggerAutoReveal("MAX_HINTS_AUTO_REVEAL");
    }

    return {
      ok: true,
      hint: hintRecord,
      autoReveal: autoRevealRecord,
      hintPhaseComplete: Boolean(this.currentTurn.attemptEndedReason),
      endReason: this.currentTurn.attemptEndedReason,
    };
  }

  /**
   * Teacher safety control: undo the most recently submitted hint in the current attempt
   * (e.g., if a typo was accidentally entered on the projector).
   */
  undoLastHint() {
    if (this.phase !== "HINT_PHASE" || !this.currentTurn) return null;
    const hints = this.currentTurn.hints;
    if (hints.length === 0) return null;
    const last = hints[hints.length - 1];
    if (last.attempt !== this.currentTurn.attempt) return null;

    // If the last entry was an auto-reveal triggered by max hints, pop both auto-reveal and triggering hint
    const popped = [];
    if (last.autoRevealed) {
      popped.push(hints.pop());
      if (
        this.currentTurn.attemptEndedReason === "MAX_HINTS_AUTO_REVEAL" &&
        hints.length > 0 &&
        hints[hints.length - 1].attempt === this.currentTurn.attempt
      ) {
        popped.push(hints.pop());
        this.currentTurn.attemptHintCount = Math.max(0, this.currentTurn.attemptHintCount - 1);
      }
    } else {
      popped.push(hints.pop());
      this.currentTurn.attemptHintCount = Math.max(0, this.currentTurn.attemptHintCount - 1);
    }

    this.currentTurn.attemptEndedReason = null;
    return popped[popped.length - 1] || null;
  }

  /**
   * Broadcast rule: when max hints (10) or timer expires without reaching 95%,
   * automatically reveal a random unused common noun in the 95.0%–99.4% similarity band.
   */
  triggerTimeoutAutoReveal() {
    if (this.phase !== "HINT_PHASE" || !this.currentTurn) return null;
    if (this.currentTurn.attemptEndedReason) return null;
    return this._triggerAutoReveal("TIMEOUT_AUTO_REVEAL");
  }

  /**
   * Early transition to guessing before reaching 95%:
   * Always reveals one random unused common noun in the 95.0%–99.4% similarity band
   * so challengers are guaranteed a high-similarity anchor.
   */
  triggerEarlyGuessAutoReveal() {
    if (this.phase !== "HINT_PHASE" || !this.currentTurn) return null;
    if (this.currentTurn.attemptEndedReason) return null;
    return this._triggerAutoReveal("EARLY_AUTO_REVEAL");
  }

  _triggerAutoReveal(reason) {
    const usedSet = new Set(this.currentTurn.hints.map((h) => h.word));
    const topPool = this.engine.getTopNeighbors(this.currentTurn.hiddenEntry.word, 16, usedSet, {
      nounsOnly: this.config.nounsOnly,
      hsScopeOnly: this.config.hsScopeOnly,
      blockRootCheat: this.config.blockRootCheat,
    });
    const band95 = topPool.filter(
      (n) => n.score >= GAME_CONSTANTS.TRIGGER_THRESHOLD && n.score <= 99.4
    );
    const pool = band95.length > 0 ? band95 : topPool.slice(0, 1);
    const pickedIdx = pool.length > 0 ? Math.floor(this.rng() * pool.length) : 0;
    const picked = pool[pickedIdx] || topPool[0];
    const realRank = picked ? Math.max(1, topPool.indexOf(picked) + 1) : 1;

    let autoRecord = null;
    if (picked) {
      autoRecord = {
        attempt: this.currentTurn.attempt,
        indexInTurn: this.currentTurn.hints.length + 1,
        word: picked.word,
        original: picked.word,
        normalizedByLemma: false,
        score: picked.score,
        rawCosine: picked.rawCosine,
        rank: realRank,
        tier: picked.tier,
        axes: picked.axes,
        triggeredThreshold: picked.score >= GAME_CONSTANTS.TRIGGER_THRESHOLD,
        autoRevealed: true,
      };
      this.currentTurn.hints.push(autoRecord);
    }

    this.currentTurn.attemptEndedReason = reason;
    return autoRecord;
  }

  /**
   * Proceed from HINT_PHASE to GUESS_PHASE.
   */
  startGuessPhase(allowManualEarly = false) {
    if (this.phase !== "HINT_PHASE" || !this.currentTurn) {
      throw new Error("Not in HINT_PHASE");
    }
    if (!this.currentTurn.attemptEndedReason) {
      if (!allowManualEarly) {
        throw new Error("Hint phase is not complete yet.");
      }
      this._triggerAutoReveal("EARLY_AUTO_REVEAL");
    }
    this.phase = "GUESS_PHASE";
    return this.currentTurn;
  }

  /**
   * Evaluate simultaneous guesses from all non-defending teams.
   * Enforces Devil's Plan rule: at most 1 Piece per team per hidden word!
   * submissions: [{ teamId, primaryGuess, extraGuess?, usePiece?: boolean }]
   */
  resolveGuesses(submissions) {
    if (this.phase !== "GUESS_PHASE" || !this.currentTurn) {
      throw new Error("Not in GUESS_PHASE");
    }

    const hiddenWord = this.currentTurn.hiddenEntry.word;
    const mult = this.currentTurn.multiplier;
    const attempt = this.currentTurn.attempt;
    const defender = this.getCurrentDefender();
    if (!Array.isArray(this.currentTurn.pieceUsedTeamIds)) {
      this.currentTurn.pieceUsedTeamIds = [];
    }

    const evaluated = [];
    const winners = [];

    for (const sub of submissions) {
      const team = this.teams.find((t) => t.id === sub.teamId);
      if (!team || team.id === defender.id) continue;

      let usedPiece = false;
      const canUse = this.canTeamUsePieceOnCurrentWord(team.id);
      if (sub.usePiece && canUse && sub.extraGuess && String(sub.extraGuess).trim()) {
        team.pieces -= 1;
        this.currentTurn.pieceUsedTeamIds.push(team.id);
        usedPiece = true;
      }

      const g1 = String(sub.primaryGuess || "").trim();
      const g2 = usedPiece ? String(sub.extraGuess || "").trim() : "";

      const hit1 = this.engine.isCorrectGuess(hiddenWord, g1);
      const hit2 = usedPiece ? this.engine.isCorrectGuess(hiddenWord, g2) : false;
      const isCorrect = hit1 || hit2;

      if (isCorrect) {
        const pts = GAME_CONSTANTS.GUESS_CORRECT_POINTS * mult;
        team.score += pts;
        winners.push({ teamId: team.id, teamName: team.name, points: pts });
      }

      evaluated.push({
        teamId: team.id,
        teamName: team.name,
        primaryGuess: g1,
        extraGuess: g2,
        usedPiece,
        isCorrect,
      });
    }

    const attemptSummary = {
      attempt,
      submissions: evaluated,
      winners,
      defenderAwarded: 0,
    };

    if (winners.length > 0) {
      this.currentTurn.winnerTeamIds = winners.map((w) => w.teamId);
      this.currentTurn.attemptResults.push(attemptSummary);
      this._finishTurn();
      return {
        outcome: "GUESSED",
        attemptSummary,
        turnComplete: true,
      };
    }

    // Nobody guessed correctly -> Defender scores attempt points (1 / 2 / 3 × multiplier)
    const basePts = GAME_CONSTANTS.DEFENSE_ATTEMPT_POINTS[attempt - 1] || 3;
    const earned = basePts * mult;
    defender.score += earned;
    this.currentTurn.defenderPointsEarned += earned;
    attemptSummary.defenderAwarded = earned;
    this.currentTurn.attemptResults.push(attemptSummary);

    if (attempt < GAME_CONSTANTS.MAX_ATTEMPTS) {
      this.currentTurn.attempt += 1;
      this.currentTurn.attemptHintCount = 0;
      this.currentTurn.attemptEndedReason = null;
      this.phase = "HINT_PHASE";
      return {
        outcome: "DEFENDED_CONTINUE",
        attemptSummary,
        turnComplete: false,
        nextAttempt: this.currentTurn.attempt,
      };
    }

    this._finishTurn();
    return {
      outcome: "DEFENDED_SWEEP",
      attemptSummary,
      turnComplete: true,
    };
  }

  _finishTurn() {
    this.currentTurn.topNeighbors = this.engine.getTopNeighbors(
      this.currentTurn.hiddenEntry.word,
      10,
      null,
      {
        nounsOnly: this.config.nounsOnly,
        hsScopeOnly: this.config.hsScopeOnly,
        blockRootCheat: this.config.blockRootCheat,
      }
    );
    this.turnHistory.push(this.currentTurn);
    this.phase = "TURN_REVIEW";
  }

  /**
   * Advance from TURN_REVIEW to the next defending team / next round / GAME_OVER.
   */
  advanceTurn() {
    if (this.phase !== "TURN_REVIEW") {
      throw new Error("Not in TURN_REVIEW");
    }

    this.currentTurn = null;
    if (this.turnIndex + 1 < this.teams.length) {
      this.turnIndex += 1;
      this.phase = "ENVELOPE_SELECT";
    } else if (this.round < this.config.totalRounds) {
      this.round += 1;
      this.turnIndex = 0;
      this.phase = "ENVELOPE_SELECT";
    } else {
      this.phase = "GAME_OVER";
    }
    return this.phase;
  }

  /**
   * Return leaderboard sorted by descending score, then remaining pieces.
   * Annotates Devil's Plan living quarters / prison / elimination tiers when broadcastRankings is enabled.
   */
  getLeaderboard() {
    const sorted = [...this.teams].sort((a, b) => b.score - a.score || b.pieces - a.pieces);
    const total = sorted.length;

    return sorted.map((team, idx) => {
      const rank = idx + 1;
      let broadcastStatus = null;
      if (this.config.broadcastRankings && total >= 4) {
        if (rank === 1) {
          broadcastStatus = { label: `생활동 · 우승 (피스 +${GAME_CONSTANTS.WINNER_BONUS_PIECES})`, tone: "gold" };
        } else if (rank === 2 && total >= 5) {
          broadcastStatus = { label: "생활동 진출", tone: "success" };
        } else if (rank === total) {
          broadcastStatus = { label: "최하위 탈락 후보", tone: "danger" };
        } else {
          broadcastStatus = { label: "감옥동 이동", tone: "muted" };
        }
      }
      return {
        rank,
        broadcastStatus,
        ...team,
      };
    });
  }

  /**
   * Export Markdown vocabulary recap sheet for classroom review / printing.
   */
  exportVocabularyMarkdown() {
    const lines = [
      "# HIDDEN WORD — 라운드 결과 리포트",
      "",
      `총 ${this.turnHistory.length}턴 진행 | 최종 순위: ` +
        this.getLeaderboard()
          .map((t) => `${t.rank}위 ${t.name}(${t.score}점)`)
          .join(", "),
      "",
      "| 라운드 | 출제자 | 히든 워드 | 뜻 | 제시된 힌트 (유사도) | 핵심 유의어 | 문맥·연상어 |",
      "|---|---|---|---|---|---|---|",
    ];

    for (const turn of this.turnHistory) {
      const hintsStr = turn.hints
        .map((h) => `${h.word}(${h.score.toFixed(1)}%${h.autoRevealed ? "*" : ""})`)
        .join(", ");
      const synsStr = turn.topNeighbors
        .filter((n) => n.relationKind === "synonym")
        .slice(0, 5)
        .map((n) => `${n.word}(${n.score.toFixed(1)}%)`)
        .join(", ");
      const assocStr = turn.topNeighbors
        .filter((n) => n.relationKind !== "synonym")
        .slice(0, 5)
        .map((n) => `${n.word}(${n.score.toFixed(1)}%${n.isAntonym ? "·반의어" : ""})`)
        .join(", ");
      lines.push(
        `| R${turn.round} | ${turn.defenderName} | **${turn.hiddenEntry.word}** | ${turn.hiddenEntry.ko || "-"} | ${hintsStr || "-"} | ${synsStr || "-"} | ${assocStr || "-"} |`
      );
    }

    return lines.join("\n");
  }
}

/**
 * Encode defending team's remaining secret envelope into a compact URL hash (#card=...)
 * for zero-server QR scanning on the defender's smartphone.
 */
export function encodeSecretCardHash(teamName, round, entries) {
  const payload = {
    t: String(teamName || "").slice(0, 20),
    r: Number(round || 1),
    w: entries.map((e) => e.word),
  };
  const bytes = new TextEncoder().encode(JSON.stringify(payload));
  let bin = "";
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
  const b64 = btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
  return `#card=${b64}`;
}

export function decodeSecretCardHash(hashStr) {
  if (!hashStr || !hashStr.includes("card=")) return null;
  try {
    const m = hashStr.match(/card=([A-Za-z0-9\-_]+)/);
    if (!m) return null;
    let b64 = m[1].replace(/-/g, "+").replace(/_/g, "/");
    while (b64.length % 4 !== 0) b64 += "=";
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const payload = JSON.parse(new TextDecoder().decode(bytes));
    if (!payload || !Array.isArray(payload.w) || payload.w.length === 0) return null;
    return {
      teamName: String(payload.t || "출제자"),
      round: Number(payload.r || 1),
      words: payload.w.map((w) => String(w).trim().toLowerCase()).filter(Boolean),
    };
  } catch {
    return null;
  }
}
