import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import { AIDefender, AISolver } from "../js/ai-opponent.js";
import { ClassroomGame } from "../js/game-rules.js";
import { SimilarityEngine } from "../js/similarity-engine.js";
import {
  decodePackFromShareHash,
  encodePackToShareHash,
  validateCustomWords,
} from "../js/studio.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "..");

const vocabJson = JSON.parse(
  fs.readFileSync(path.join(repoRoot, "data/vocab.json"), "utf-8")
);
const vecBuf = fs.readFileSync(path.join(repoRoot, "data/vectors.bin"));
const int8Vecs = new Int8Array(
  vecBuf.buffer,
  vecBuf.byteOffset,
  vecBuf.byteLength
);
const packsData = JSON.parse(
  fs.readFileSync(path.join(repoRoot, "data/packs.json"), "utf-8")
);

const engine = new SimilarityEngine().loadFromBuffers(vocabJson, int8Vecs);

test("SimilarityEngine loads 20,000 words and calibrates canonical pairs accurately", () => {
  assert.equal(engine.words.length, 20000);
  assert.equal(engine.dims, 128);

  const high1 = engine.scoreWords("volcano", "lava");
  const high2 = engine.scoreWords("raincoat", "waterproof");
  const med1 = engine.scoreWords("raincoat", "storm");
  const low1 = engine.scoreWords("raincoat", "piano");
  const low2 = engine.scoreWords("telescope", "bakery");

  assert.ok(high1.score >= 95.0, `Expected volcano-lava >= 95%, got ${high1.score}`);
  assert.ok(high2.score >= 95.0, `Expected raincoat-waterproof >= 95%, got ${high2.score}`);
  assert.ok(med1.score >= 35.0 && med1.score <= 75.0, `Unexpected raincoat-storm: ${med1.score}`);
  assert.ok(low1.score <= 15.0, `Expected raincoat-piano <= 15%, got ${low1.score}`);
  assert.ok(low2.score <= 10.0, `Expected telescope-bakery <= 10%, got ${low2.score}`);
  assert.ok(high1.score > med1.score && med1.score > low1.score);
});

test("Lemmatizer normalizes plurals and spell-checker suggests typos", () => {
  const plural1 = engine.resolveWord("umbrellas", { preferSingular: true });
  assert.equal(plural1.found, true);
  assert.equal(plural1.word, "umbrella");

  const plural2 = engine.resolveWord("volcanoes", { preferSingular: true });
  assert.equal(plural2.found, true);
  assert.equal(plural2.word, "volcano");

  const guessOk = engine.isCorrectGuess("library", "libraries");
  assert.equal(guessOk, true);

  const typo = engine.resolveWord("umbrela");
  assert.equal(typo.found, false);
  assert.ok(typo.suggestions.includes("umbrella"), `Suggestions: ${typo.suggestions}`);
});

test("Anti-cheat blocks root/compound hints without false positives", () => {
  assert.equal(engine.isRootCheat("raincoat", "rain"), true);
  assert.equal(engine.isRootCheat("raincoat", "coat"), true);
  assert.equal(engine.isRootCheat("airport", "air"), true);
  assert.equal(engine.isRootCheat("airport", "port"), true);
  assert.equal(engine.isRootCheat("democracy", "democratic"), true);
  assert.equal(engine.isRootCheat("raincoat", "umbrella"), false);
  assert.equal(engine.isRootCheat("bat", "combat"), false);

  const blocked = engine.evaluateHint("raincoat", "rain", { blockRootCheat: true });
  assert.equal(blocked.ok, false);
  assert.equal(blocked.code, "ROOT_CHEAT");

  const allowedWhenOff = engine.evaluateHint("raincoat", "rain", { blockRootCheat: false });
  assert.equal(allowedWhenOff.ok, true);
});

test("ClassroomGame enforces 95% trigger, auto-reveal, Piece tokens, and Round 2 2x scoring", () => {
  const wordPool = packsData.packs[0].words; // 35 words
  let seed = 1;
  const deterministicRng = () => {
    seed = (seed * 16807) % 2147483647;
    return (seed - 1) / 2147483646;
  };

  const game = new ClassroomGame(engine, {
    teamNames: ["Team Alpha", "Team Beta", "Team Gamma"],
    wordPool,
    totalRounds: 2,
    round2Double: true,
    maxHintsPerAttempt: 2,
    blockRootCheat: true,
    initialPieces: 2,
    rng: deterministicRng,
  });

  // Round 1, Turn 1 (Team Alpha)
  const avail1 = game.getAvailableWordsForDefender();
  assert.equal(avail1.length, 5);
  const chosen1 = avail1[0].word;
  game.selectHiddenWord(chosen1);
  assert.equal(game.phase, "HINT_PHASE");

  // Submit 2 low-similarity hints -> should trigger automatic #1 closest word reveal!
  const top1 = engine.getTopNeighbors(chosen1, 1)[0];
  const r1 = game.submitHint("banana");
  const r2 = game.submitHint("piano");
  assert.equal(r1.ok, true);
  assert.equal(r2.ok, true);
  assert.equal(r2.hintPhaseComplete, true);
  assert.equal(r2.endReason, "MAX_HINTS_AUTO_REVEAL");
  assert.equal(r2.autoReveal.word, top1.word);
  assert.equal(r2.autoReveal.autoRevealed, true);

  // Move to Guess Phase (Attempt 1): nobody guesses correctly -> defender gets +1
  game.startGuessPhase();
  const res1 = game.resolveGuesses([
    { teamId: "team_2", primaryGuess: "wrongword" },
    { teamId: "team_3", primaryGuess: "anotherwrong" },
  ]);
  assert.equal(res1.outcome, "DEFENDED_CONTINUE");
  assert.equal(game.teams[0].score, 1);
  assert.equal(game.currentTurn.attempt, 2);

  // Attempt 2: submit a >=95% word -> immediately ends hint phase
  const top2 = engine.getTopNeighbors(chosen1, 2, new Set([top1.word]))[0];
  const hit95 = game.submitHint(top2.word);
  assert.equal(hit95.ok, true);
  assert.equal(hit95.hint.score >= 95.0, true);
  assert.equal(hit95.hintPhaseComplete, true);
  assert.equal(hit95.endReason, "THRESHOLD_95");

  // Attempt 2 Guess Phase: Team Beta uses a Piece token for extra guess and hits!
  game.startGuessPhase();
  const res2 = game.resolveGuesses([
    { teamId: "team_2", primaryGuess: "wrong", extraGuess: chosen1, usePiece: true },
    { teamId: "team_3", primaryGuess: "stillwrong" },
  ]);
  assert.equal(res2.outcome, "GUESSED");
  assert.equal(game.teams[1].score, 1);
  assert.equal(game.teams[1].pieces, 1); // decremented from 2 -> 1
  assert.equal(game.phase, "TURN_REVIEW");
  assert.equal(game.currentTurn.topNeighbors.length, 10);

  // Check Markdown export
  const md = game.exportVocabularyMarkdown();
  assert.ok(md.includes(chosen1));

  // Verify Round 2 multiplier = 2x
  game.round = 2;
  assert.equal(game.getScoreMultiplier(), 2);
});

test("AIDefender generates escalating hints and AISolver deduces target via vector trilateration", () => {
  const hiddenEntry = packsData.packs[0].words.find((w) => w.word === "volcano");
  const defender = new AIDefender(engine, hiddenEntry, () => 0.2);
  const hints = defender.generateAttemptHints(1);

  assert.ok(hints.length >= 2 && hints.length <= 4);
  assert.ok(
    hints[hints.length - 1].score >= 95.0,
    `AI Defender final hint should reach >=95%, got ${hints[hints.length - 1].score}`
  );

  // Test blind AI Solver with realistic clues for "volcano"
  const solver = new AISolver(
    engine,
    packsData.packs.flatMap((p) => p.words.map((w) => w.word))
  );
  const obs = ["lava", "eruption", "crater", "piano"].map((w) => ({
    word: w,
    score: engine.scoreWords("volcano", w).score,
  }));
  const deduction = solver.deduce(obs, { blockRootCheat: true, topK: 5 });
  assert.ok(deduction.guess !== null);
  const topWords = deduction.topCandidates.map((c) => c.word);
  assert.ok(
    topWords.includes("volcano"),
    `Expected AI Solver to rank 'volcano' in top 5, got: ${topWords.join(", ")}`
  );
});

test("Studio validates pasted word lists and round-trips URL share hashes", () => {
  const raw = "raincoat - 우비\numbrella - 우산\nvolcanoes\nnotarealwordxyz\nraincoat";
  const res = validateCustomWords(engine, raw);
  assert.equal(res.valid.length, 3);
  assert.equal(res.invalid.length, 1);
  assert.equal(res.duplicates.length, 1);

  const pack = { name: "고2 영어 3과 단어", words: res.valid };
  const hash = encodePackToShareHash(pack);
  const decoded = decodePackFromShareHash(hash);
  assert.equal(decoded.name, pack.name);
  assert.equal(decoded.words.length, 3);
  assert.equal(decoded.words[0].ko, "우비");
});
