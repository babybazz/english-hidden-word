import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import { AIDefender, AISolver } from "../js/ai-opponent.js";
import {
  ClassroomGame,
  decodeSecretCardHash,
  encodeSecretCardHash,
} from "../js/game-rules.js";
import { encodeQRMatrix, generateQRSvg } from "../js/qr-svg.js";
import { renderSemanticRadarSVG } from "../js/radar-map.js";
import { SimilarityEngine } from "../js/similarity-engine.js";
import {
  decodePackFromShareHash,
  encodePackToShareHash,
  validateCustomWords,
} from "../js/studio.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "..");

const vocabJson = JSON.parse(fs.readFileSync(path.join(repoRoot, "data/vocab.json"), "utf-8"));
const vecBuf = fs.readFileSync(path.join(repoRoot, "data/vectors.bin"));
const posBuf = fs.readFileSync(path.join(repoRoot, "data/pos.bin"));
const wnJson = JSON.parse(fs.readFileSync(path.join(repoRoot, "data/wordnet.json"), "utf-8"));
const packsData = JSON.parse(fs.readFileSync(path.join(repoRoot, "data/packs.json"), "utf-8"));

const int8Vecs = new Int8Array(vecBuf.buffer, vecBuf.byteOffset, vecBuf.byteLength);
const uint8Pos = new Uint8Array(posBuf.buffer, posBuf.byteOffset, posBuf.byteLength);

const engine = new SimilarityEngine().loadFromBuffers(vocabJson, int8Vecs, uint8Pos, wnJson);

test("v2.0 SimilarityEngine loads 25,000 words + WordNet POS & calibrates cleanly", () => {
  assert.equal(engine.words.length, 25000);
  assert.equal(engine.dims, 128);
  assert.equal(packsData.packs.length, 7);

  const high1 = engine.scoreWords("volcano", "lava");
  const high2 = engine.scoreWords("raincoat", "overcoat");
  const med1 = engine.scoreWords("raincoat", "storm");
  const low1 = engine.scoreWords("raincoat", "piano");

  assert.ok(high1.score >= 95.0, `Expected volcano-lava >= 95%, got ${high1.score}`);
  assert.ok(high2.score >= 95.0, `Expected raincoat-overcoat >= 95%, got ${high2.score}`);
  assert.ok(med1.score >= 35.0 && med1.score <= 75.0, `Unexpected raincoat-storm: ${med1.score}`);
  assert.ok(low1.score <= 15.0, `Expected raincoat-piano <= 15%, got ${low1.score}`);
});

test("WordNet Nouns-Only mode blocks pure adjectives/adverbs and returns pure-noun Top-10", () => {
  // Pure adjectives/adverbs blocked in Nouns-Only mode
  const adjBlocked = engine.evaluateHint("illusion", "unreal", { nounsOnly: true });
  assert.equal(adjBlocked.ok, false);
  assert.equal(adjBlocked.code, "NOT_A_NOUN");

  const adjBlocked2 = engine.evaluateHint("democracy", "electoral", { nounsOnly: true });
  assert.equal(adjBlocked2.ok, false);
  assert.equal(adjBlocked2.code, "NOT_A_NOUN");

  const advBlocked = engine.evaluateHint("raincoat", "quickly", { nounsOnly: true });
  assert.equal(advBlocked.ok, false);
  assert.equal(advBlocked.code, "NOT_A_NOUN");

  // Allowed when Nouns-Only is OFF
  const adjAllowed = engine.evaluateHint("illusion", "unreal", { nounsOnly: false });
  assert.equal(adjAllowed.ok, true);

  // Top-10 neighbors in Nouns-Only mode are all primary nouns (no 'unreal', 'lit', 'electoral')
  const illusionTop = engine.getTopNeighbors("illusion", 10, null, { nounsOnly: true });
  assert.equal(illusionTop.length, 10);
  assert.ok(!illusionTop.some((n) => n.word === "unreal"), "Adjective 'unreal' should be filtered out");
  assert.ok(illusionTop.every((n) => engine.isPrimaryNoun(n.word)));
});

test("3-Axis WordNet Broadcast Analysis computes shared hypernym & domain context", () => {
  const sameCat = engine.scoreWords("raincoat", "overcoat");
  assert.ok(sameCat.axes.sharedConcept, `Expected shared WordNet concept for raincoat-overcoat`);
  assert.ok(sameCat.axes.relational >= 80, `Expected high relational score, got ${sameCat.axes.relational}`);
  assert.ok(sameCat.axes.summary.length > 10);

  const crossDomain = engine.scoreWords("raincoat", "storm");
  assert.equal(crossDomain.axes.sameDomain, false);
  assert.ok(crossDomain.axes.context > crossDomain.axes.relational);
});

test("Anti-cheat, Lemmatizer, and Spell Suggestions work accurately", () => {
  assert.equal(engine.isRootCheat("raincoat", "rain"), true);
  assert.equal(engine.isRootCheat("raincoat", "coat"), true);
  assert.equal(engine.isRootCheat("airport", "air"), true);
  assert.equal(engine.isRootCheat("democracy", "democratic"), true);
  assert.equal(engine.isRootCheat("bat", "combat"), false);

  const plural = engine.resolveWord("volcanoes", { preferSingular: true });
  assert.equal(plural.word, "volcano");
  assert.equal(engine.isCorrectGuess("library", "libraries"), true);

  const typo = engine.resolveWord("umbrela", { nounsOnly: true });
  assert.equal(typo.found, false);
  assert.ok(typo.suggestions.includes("umbrella"));
});

test("ClassroomGame enforces Nouns-Only, 95% trigger, auto-reveal, Pieces, and Secret QR Card hash", () => {
  const wordPool = packsData.packs[0].words;
  let seed = 7;
  const rng = () => {
    seed = (seed * 16807) % 2147483647;
    return (seed - 1) / 2147483646;
  };

  const game = new ClassroomGame(engine, {
    teamNames: ["Team Alpha", "Team Beta"],
    wordPool,
    totalRounds: 2,
    round2Double: true,
    maxHintsPerAttempt: 2,
    blockRootCheat: true,
    nounsOnly: true,
    initialPieces: 2,
    rng,
  });

  const avail = game.getAvailableWordsForDefender();
  const cardHash = encodeSecretCardHash("Team Alpha", 1, avail);
  const decoded = decodeSecretCardHash(cardHash);
  assert.equal(decoded.teamName, "Team Alpha");
  assert.equal(decoded.words.length, 5);

  // Verify pure-JS QR SVG generation for this card URL
  const qrUrl = `https://babybazz.github.io/english-hidden-word/${cardHash}`;
  const qr = encodeQRMatrix(qrUrl);
  assert.ok(qr.size >= 21 && qr.version >= 1);
  const svg = generateQRSvg(qrUrl);
  assert.ok(svg.startsWith("<svg") && svg.includes("</svg>"));

  const chosen = avail[0].word;
  game.selectHiddenWord(chosen);

  // Non-noun rejected without consuming hint slot
  const badPos = game.submitHint("quickly");
  assert.equal(badPos.ok, false);
  assert.equal(badPos.code, "NOT_A_NOUN");
  assert.equal(game.currentTurn.attemptHintCount, 0);

  // 2 unrelated nouns trigger auto-reveal of #1 primary noun!
  game.submitHint("banana");
  const r2 = game.submitHint("piano");
  assert.equal(r2.hintPhaseComplete, true);
  assert.equal(engine.isPrimaryNoun(r2.autoReveal.word), true);

  game.startGuessPhase();
  const res = game.resolveGuesses([
    { teamId: "team_2", primaryGuess: "nope", extraGuess: chosen, usePiece: true },
  ]);
  assert.equal(res.outcome, "GUESSED");
  assert.equal(game.teams[1].pieces, 1);

  // Render 2D Semantic Radar SVG
  const radarSvg = renderSemanticRadarSVG(engine, chosen, game.currentTurn.hints, game.currentTurn.topNeighbors);
  assert.ok(radarSvg.includes("<svg") && radarSvg.includes(chosen));
});

test("AIDefender gives pure nouns and AISolver deduces target via noun-space vector trilateration", () => {
  const hiddenEntry = packsData.packs[0].words.find((w) => w.word === "volcano");
  const defender = new AIDefender(engine, hiddenEntry, () => 0.2, { nounsOnly: true });
  const hints = defender.generateAttemptHints(1);

  assert.ok(hints.length >= 2);
  assert.ok(hints.every((h) => engine.isPrimaryNoun(h.word)), "All AI Defender hints must be primary nouns");
  assert.ok(hints[hints.length - 1].score >= 95.0);

  const solver = new AISolver(
    engine,
    packsData.packs.flatMap((p) => p.words.map((w) => w.word))
  );
  const obs = ["lava", "eruption", "crater", "piano"].map((w) => ({
    word: w,
    score: engine.scoreWords("volcano", w, { nounsOnly: true }).score,
  }));
  const deduction = solver.deduce(obs, { blockRootCheat: true, nounsOnly: true, topK: 5 });
  assert.ok(deduction.topCandidates.map((c) => c.word).includes("volcano"));
});

test("Studio validates custom lists and round-trips URL share hashes", () => {
  const raw = "raincoat - 우비\numbrella - 우산\nvolcanoes\nnotarealwordxyz\nraincoat";
  const res = validateCustomWords(engine, raw);
  assert.equal(res.valid.length, 3);
  assert.equal(res.invalid.length, 1);
  assert.equal(res.duplicates.length, 1);

  const pack = { name: "고3 수능 어휘", words: res.valid };
  const decoded = decodePackFromShareHash(encodePackToShareHash(pack));
  assert.equal(decoded.name, pack.name);
  assert.equal(decoded.words.length, 3);
});
