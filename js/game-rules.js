/**
 * Pure game rules & state machine for Classroom Hidden Word (Devil's Plan 3 rules).
 * Decoupled from DOM so it can be unit-tested cleanly in Node.js.
 */

export const GAME_CONSTANTS = Object.freeze({
  DEFENSE_ATTEMPT_POINTS: [1, 2, 3],
  GUESS_CORRECT_POINTS: 1,
  ROUND2_MULTIPLIER: 2,
  MAX_ATTEMPTS: 3,
  ENVELOPE_SIZE: 5,
  TRIGGER_THRESHOLD: 95.0,
});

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
      `단어 수가 부족합니다. ${teamCount}개 모둠에는 최소 ${needed}개의 단어가 필요하지만 현재 ${pool.length}개입니다.`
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
    this.config = {
      totalRounds: config.totalRounds ?? 2,
      round2Double: config.round2Double ?? true,
      maxHintsPerAttempt: config.maxHintsPerAttempt ?? 6,
      hintTimeSec: config.hintTimeSec ?? 150,
      guessTimeSec: config.guessTimeSec ?? 75,
      blockRootCheat: config.blockRootCheat ?? true,
      nounsOnly: config.nounsOnly ?? true,
      initialPieces: config.initialPieces ?? 2,
    };

    const teamNames = config.teamNames && config.teamNames.length >= 2
      ? config.teamNames
      : ["Team A", "Team B", "Team C", "Team D"];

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
    this.turnIndex = 0; // Index into this.teams for current defending team
    this.phase = "ENVELOPE_SELECT"; // ENVELOPE_SELECT | HINT_PHASE | GUESS_PHASE | TURN_REVIEW | GAME_OVER
    this.currentTurn = null;
    this.turnHistory = [];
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

    // Pre-warm similarity profile cache for instant hint scoring (<5ms)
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
      attemptEndedReason: null, // "THRESHOLD_95" | "AUTO_REVEAL" | "MANUAL"
      attemptResults: [],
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
   * Broadcast rule: when max hints or timer expires without reaching 95%,
   * automatically reveal the #1 closest unused valid word from the vector space.
   */
  triggerTimeoutAutoReveal() {
    if (this.phase !== "HINT_PHASE" || !this.currentTurn) return null;
    if (this.currentTurn.attemptEndedReason) return null;
    return this._triggerAutoReveal("TIMEOUT_AUTO_REVEAL");
  }

  _triggerAutoReveal(reason) {
    const usedSet = new Set(this.currentTurn.hints.map((h) => h.word));
    const topList = this.engine.getTopNeighbors(this.currentTurn.hiddenEntry.word, 1, usedSet, {
      nounsOnly: this.config.nounsOnly,
    });
    const best = topList[0];

    let autoRecord = null;
    if (best) {
      autoRecord = {
        attempt: this.currentTurn.attempt,
        indexInTurn: this.currentTurn.hints.length + 1,
        word: best.word,
        original: best.word,
        normalizedByLemma: false,
        score: best.score,
        rawCosine: best.rawCosine,
        rank: 1,
        tier: best.tier,
        axes: best.axes,
        triggeredThreshold: best.score >= GAME_CONSTANTS.TRIGGER_THRESHOLD,
        autoRevealed: true,
      };
      this.currentTurn.hints.push(autoRecord);
    }

    this.currentTurn.attemptEndedReason = reason;
    return autoRecord;
  }

  /**
   * Proceed from HINT_PHASE to GUESS_PHASE (also allows teacher manual advance if at least 1 hint exists).
   */
  startGuessPhase(allowManualEarly = false) {
    if (this.phase !== "HINT_PHASE" || !this.currentTurn) {
      throw new Error("Not in HINT_PHASE");
    }
    if (!this.currentTurn.attemptEndedReason) {
      if (!allowManualEarly) {
        throw new Error("Hint phase is not complete yet.");
      }
      this.currentTurn.attemptEndedReason = "MANUAL_EARLY";
    }
    this.phase = "GUESS_PHASE";
    return this.currentTurn;
  }

  /**
   * Evaluate simultaneous guesses from all non-defending teams.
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

    const evaluated = [];
    const winners = [];

    for (const sub of submissions) {
      const team = this.teams.find((t) => t.id === sub.teamId);
      if (!team || team.id === defender.id) continue;

      let usedPiece = false;
      if (sub.usePiece && team.pieces > 0 && sub.extraGuess && String(sub.extraGuess).trim()) {
        team.pieces -= 1;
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

    // Nobody guessed correctly -> Defender scores attempt points!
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
      { nounsOnly: this.config.nounsOnly }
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
   */
  getLeaderboard() {
    return [...this.teams]
      .sort((a, b) => b.score - a.score || b.pieces - a.pieces)
      .map((team, idx) => ({
        rank: idx + 1,
        ...team,
      }));
  }

  /**
   * Export Markdown vocabulary recap sheet for classroom review / printing.
   */
  exportVocabularyMarkdown() {
    const lines = [
      "# English Hidden Word — 수업 어휘 복습표",
      "",
      `총 ${this.turnHistory.length}턴 진행 | 최종 순위: ` +
        this.getLeaderboard()
          .map((t) => `${t.rank}위 ${t.name}(${t.score}점)`)
          .join(", "),
      "",
      "| 라운드 | 출제 모둠 | 히든 워드 | 한글 뜻 | 제시된 힌트 (유사도) | 핵심 연관어 TOP 5 |",
      "|---|---|---|---|---|---|",
    ];

    for (const turn of this.turnHistory) {
      const hintsStr = turn.hints
        .map((h) => `${h.word}(${h.score.toFixed(1)}%${h.autoRevealed ? "*" : ""})`)
        .join(", ");
      const top5Str = turn.topNeighbors
        .slice(0, 5)
        .map((n) => `${n.word}(${n.score.toFixed(1)}%)`)
        .join(", ");
      lines.push(
        `| R${turn.round} | ${turn.defenderName} | **${turn.hiddenEntry.word}** | ${turn.hiddenEntry.ko || "-"} | ${hintsStr || "-"} | ${top5Str} |`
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
      teamName: String(payload.t || "출제 모둠"),
      round: Number(payload.r || 1),
      words: payload.w.map((w) => String(w).trim().toLowerCase()).filter(Boolean),
    };
  } catch {
    return null;
  }
}
