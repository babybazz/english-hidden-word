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
  findMatchingPackPresetId,
  formatDurationKo,
  PACK_PRESETS,
  parseDurationInput,
  RULE_PRESETS,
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
const semBuf = fs.readFileSync(path.join(repoRoot, "data/vec_semantic.bin"));
const ctxBuf = fs.readFileSync(path.join(repoRoot, "data/vec_context.bin"));
const posBuf = fs.readFileSync(path.join(repoRoot, "data/pos.bin"));
const wnJson = JSON.parse(fs.readFileSync(path.join(repoRoot, "data/wordnet.json"), "utf-8"));
const packsData = JSON.parse(fs.readFileSync(path.join(repoRoot, "data/packs.json"), "utf-8"));

const semInt8 = new Int8Array(semBuf.buffer, semBuf.byteOffset, semBuf.byteLength);
const ctxInt8 = new Int8Array(ctxBuf.buffer, ctxBuf.byteOffset, ctxBuf.byteLength);
const uint8Pos = new Uint8Array(posBuf.buffer, posBuf.byteOffset, posBuf.byteLength);

const engine = new SimilarityEngine().loadFromBuffers(vocabJson, semInt8, uint8Pos, wnJson, ctxInt8);

test("v5.0 SimilarityEngine loads 28K 3-Axis + Human Association spaces & calibrates sharply", () => {
  assert.equal(engine.words.length, 28000);
  assert.equal(engine.semDims, 128);
  assert.equal(engine.ctxDims, 128);
  assert.equal(packsData.packs.length, 31);
  const totalPackWords = packsData.packs.reduce((acc, p) => acc + p.words.length, 0);
  assert.equal(totalPackWords, 2500);

  const high1 = engine.scoreWords("volcano", "lava");
  const high2 = engine.scoreWords("raincoat", "overcoat");
  const med1 = engine.scoreWords("raincoat", "storm");
  const low1 = engine.scoreWords("raincoat", "piano");
  const low2 = engine.scoreWords("democracy", "banana");

  assert.ok(high1.score >= 95.0, `Expected volcano-lava >= 95%, got ${high1.score}`);
  assert.ok(high2.score >= 95.0, `Expected raincoat-overcoat >= 95%, got ${high2.score}`);
  assert.ok(med1.score >= 45.0 && med1.score <= 92.0, `Unexpected raincoat-storm: ${med1.score}`);
  assert.ok(low1.score <= 10.0, `Expected raincoat-piano <= 10%, got ${low1.score}`);
  assert.ok(low2.score <= 12.0, `Expected democracy-banana <= 12%, got ${low2.score}`);

  // v5.0 Devil's Plan 3 broadcast & human-intuition regression checks
  assert.ok(engine.scoreWords("company", "work").score >= 90.0, "company-work must be >= 90%");
  assert.ok(engine.scoreWords("compass", "north").score >= 95.0, "compass-north must be >= 95%");
  assert.ok(engine.scoreWords("raincoat", "umbrella").score >= 95.0, "raincoat-umbrella must be >= 95%");
  assert.ok(engine.scoreWords("raincoat", "novel").score <= 12.0, "raincoat-novel must be <= 12%");
  assert.ok(engine.scoreWords("movie", "director").score >= 90.0, "movie-director must be >= 90%");
  assert.ok(engine.scoreWords("fire", "water").score >= 85.0, "fire-water must be >= 85%");
  assert.ok(engine.scoreWords("school", "study").score >= 80.0, "school-study must be >= 80%");
});

test("v3.5 Nouns-Only + Proper-Noun filter blocks adj/adv/proper nouns AND accepts modern post-2006 nouns", () => {
  const adjBlocked = engine.evaluateHint("illusion", "unreal", { nounsOnly: true });
  assert.equal(adjBlocked.ok, false);
  assert.equal(adjBlocked.code, "NOT_A_NOUN");

  const advBlocked = engine.evaluateHint("raincoat", "quickly", { nounsOnly: true });
  assert.equal(advBlocked.ok, false);
  assert.equal(advBlocked.code, "NOT_A_NOUN");

  // Proper noun & modern trademark brands blocked in common-noun mode
  const properBlocked = engine.evaluateHint("volcano", "iceland", { nounsOnly: true, blockProperNouns: true });
  assert.equal(properBlocked.ok, false);
  assert.equal(properBlocked.code, "PROPER_NOUN");

  for (const brand of ["iphone", "starbucks"]) {
    const brandBlocked = engine.evaluateHint("smartphone", brand, { nounsOnly: true, blockProperNouns: true });
    assert.equal(brandBlocked.ok, false, `Expected brand "${brand}" to be blocked as proper noun`);
    assert.equal(brandBlocked.code, "PROPER_NOUN");
  }

  // Modern post-2006 & expanded classroom nouns MUST be accepted in Nouns-Only mode!
  for (const modernWord of [
    "smartphone", "barista", "hoodie", "ramen", "kimchi", "podcast", "emoji",
    "whiteboard", "bluetooth", "malware", "photosynthesis", "origami", "ukulele",
    "capybara", "flashcard", "lunchbox", "dandelion", "firefly",
  ]) {
    assert.equal(engine.isPrimaryNoun(modernWord), true, `Expected modern noun "${modernWord}" to be primary noun`);
  }
  const baristaRes = engine.evaluateHint("coffee", "barista", { nounsOnly: true });
  assert.equal(baristaRes.ok, true, `barista should be accepted as noun hint: ${baristaRes.message || ""}`);
  assert.ok(baristaRes.score >= 85.0, `Expected coffee-barista >= 85%, got ${baristaRes.score}`);

  // Volcano Top-10 has zero proper nouns and zero adjectives
  const volcanoTop = engine.getTopNeighbors("volcano", 10, null, { nounsOnly: true });
  assert.equal(volcanoTop.length, 10);
  assert.ok(!volcanoTop.some((n) => engine.isProperNoun(n.word)), "Proper nouns must not appear in Top-10");
  assert.ok(volcanoTop.every((n) => engine.isPrimaryNoun(n.word)));
});

test("v3.5 Singular canonicalization & ConceptNet 5.7 common-sense scene rescue", () => {
  const sing = engine.evaluateHint("doctor", "nurse");
  const plur = engine.evaluateHint("doctor", "nurses");
  assert.equal(sing.ok, true);
  assert.equal(plur.ok, true);
  assert.equal(plur.word, "nurse");
  assert.equal(plur.score, sing.score);

  const irreg = engine.resolveWord("children", { preferSingular: true });
  assert.equal(irreg.found, true);
  assert.equal(irreg.word, "child");

  // Previously blind-spot common-sense pairs now score sensibly with Korean relation labels!
  const libSilence = engine.scoreWords("library", "silence");
  assert.ok(libSilence.score >= 40.0, `Expected library-silence >= 40%, got ${libSilence.score}`);
  assert.ok(libSilence.axes.cnRelLabel, `Expected ConceptNet relation label for library-silence`);

  const phoneCall = engine.scoreWords("smartphone", "call");
  assert.ok(phoneCall.score >= 50.0, `Expected smartphone-call >= 50%, got ${phoneCall.score}`);
  assert.ok(phoneCall.axes.cnRelLabel, `Expected ConceptNet relation label for smartphone-call`);
});

test("v3.5 Independent 3-Axis Broadcast Analysis distinguishes Semantic vs Contextual vs Relational", () => {
  const sameCat = engine.scoreWords("raincoat", "overcoat");
  assert.ok(sameCat.axes.semantic >= 90);
  assert.ok(sameCat.axes.relational >= 80);
  assert.ok(sameCat.axes.summary.length > 10);

  const crossDomain = engine.scoreWords("volcano", "ash");
  assert.ok(crossDomain.axes.context >= 60, `Expected strong context for volcano-ash, got ${crossDomain.axes.context}`);
  assert.ok(crossDomain.axes.summary.length > 10);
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

test("ClassroomGame enforces Devil's Plan per-word 1-Piece limit, Undo, Broadcast Tiers, and Snapshot Recovery", () => {
  const wordPool = packsData.packs.flatMap((p) => p.words);
  let seed = 7;
  const rng = () => {
    seed = (seed * 16807) % 2147483647;
    return (seed - 1) / 2147483646;
  };

  assert.equal(RULE_PRESETS.broadcast.maxHintsPerAttempt, 10);
  assert.equal(RULE_PRESETS.broadcast.hintTimeSec, 900);
  assert.equal(RULE_PRESETS.broadcast.guessTimeSec, 300);

  const game = new ClassroomGame(engine, {
    teamNames: ["Player 1", "Player 2", "Player 3", "Player 4", "Player 5", "Player 6"],
    wordPool,
    totalRounds: 1,
    maxHintsPerAttempt: 2,
    blockRootCheat: true,
    nounsOnly: true,
    blockProperNouns: true,
    broadcastRankings: true,
    initialPieces: 3,
    rng,
  });

  const avail = game.getAvailableWordsForDefender();
  const cardHash = encodeSecretCardHash("Player 1", 1, avail);
  const decoded = decodeSecretCardHash(cardHash);
  assert.equal(decoded.words.length, 5);
  assert.ok(generateQRSvg(`https://babybazz.github.io/english-hidden-word/${cardHash}`).startsWith("<svg"));
  assert.ok(encodeQRMatrix(`https://babybazz.github.io/english-hidden-word/${cardHash}`).size >= 21);

  const chosen = avail[0].word;
  game.selectHiddenWord(chosen);

  // Undo last hint works cleanly
  game.submitHint("piano");
  assert.equal(game.currentTurn.hints.length, 1);
  const undone = game.undoLastHint();
  assert.equal(undone.word, "piano");
  assert.equal(game.currentTurn.hints.length, 0);

  // Submit 2 unrelated hints -> triggers auto-reveal of #1 common noun
  game.submitHint("banana");
  const r2 = game.submitHint("piano");
  assert.equal(r2.hintPhaseComplete, true);
  assert.equal(engine.isPrimaryNoun(r2.autoReveal.word), true);

  // Attempt 1: Team 2 uses 1 Piece (wrong both times) -> Defender survives (+1), Team 2 pieces: 3 -> 2
  game.startGuessPhase();
  assert.equal(game.canTeamUsePieceOnCurrentWord("team_2"), true);
  const res1 = game.resolveGuesses([
    { teamId: "team_2", primaryGuess: "wrong1", extraGuess: "wrong2", usePiece: true },
  ]);
  assert.equal(res1.outcome, "DEFENDED_CONTINUE");
  assert.equal(game.teams[1].pieces, 2);

  // Devil's Plan rule: Team 2 CANNOT use a second Piece on this SAME hidden word in Attempt 2!
  assert.equal(game.canTeamUsePieceOnCurrentWord("team_2"), false);

  // Crash recovery snapshot round-trip preserves exact game state & piece lock
  const snap = JSON.parse(JSON.stringify(game.toSnapshot()));
  const restored = ClassroomGame.fromSnapshot(engine, snap);
  assert.equal(restored.currentTurn.attempt, 2);
  assert.equal(restored.teams[0].score, 1);
  assert.equal(restored.canTeamUsePieceOnCurrentWord("team_2"), false);

  // Attempt 2: Team 2 tries to force usePiece=true with chosen as extraGuess -> must be ignored!
  restored.submitHint("guitar");
  restored.startGuessPhase(true);
  const res2 = restored.resolveGuesses([
    { teamId: "team_2", primaryGuess: "stillwrong", extraGuess: chosen, usePiece: true },
    { teamId: "team_3", primaryGuess: chosen, extraGuess: "", usePiece: false },
  ]);
  assert.equal(res2.outcome, "GUESSED");
  assert.equal(restored.teams[1].pieces, 2, "Team 2 piece count must not decrease on blocked 2nd piece attempt");
  assert.equal(restored.teams[2].score, 1, "Team 3 guessed correctly");

  // Broadcast ranking badges populated for 6-player match
  const lb = restored.getLeaderboard();
  assert.ok(lb[0].broadcastStatus.label.includes("생활동"));
  assert.ok(lb[5].broadcastStatus.label.includes("탈락"));

  // Render 2D Semantic Radar SVG
  const radarSvg = renderSemanticRadarSVG(engine, chosen, restored.currentTurn.hints, restored.currentTurn.topNeighbors);
  assert.ok(radarSvg.includes("<svg") && radarSvg.includes(chosen));
});

test("AIDefender gives clean common nouns and AISolver deduces target via 3-axis trilateration", () => {
  const hiddenEntry = packsData.packs.flatMap((p) => p.words).find((w) => w.word === "volcano");
  assert.ok(hiddenEntry, "Expected volcano to exist in built-in packs");
  const defender = new AIDefender(engine, hiddenEntry, () => 0.2, { nounsOnly: true });
  const hints = defender.generateAttemptHints(1);

  assert.ok(hints.length >= 2);
  assert.ok(hints.every((h) => engine.isPrimaryNoun(h.word)), "All AI Defender hints must be common primary nouns");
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

test("Studio validates custom lists with singular normalization and round-trips URL share hashes", () => {
  const raw = "raincoat - 우비\numbrella - 우산\nvolcanoes\nnotarealwordxyz\nraincoat";
  const res = validateCustomWords(engine, raw);
  assert.equal(res.valid.length, 3);
  assert.equal(res.valid[2].word, "volcano");
  assert.equal(res.invalid.length, 1);
  assert.equal(res.duplicates.length, 1);

  const pack = { name: "고3 수능 어휘", words: res.valid };
  const decoded = decodePackFromShareHash(encodePackToShareHash(pack));
  assert.equal(decoded.name, pack.name);
  assert.equal(decoded.words.length, 3);
});

test("v3.6 Objective High-School Scope (CEFR-J + Oxford 5000 + NGSL/NAWL) filters rare words & guarantees >=95% reachability", () => {
  const hsCount = engine.getHighSchoolNounCount();
  assert.ok(hsCount >= 4000 && hsCount <= 6000, `Unexpected HS-scope primary noun count: ${hsCount}`);

  // Rare out-of-scope words are rejected in HS-scope mode, allowed in full 28K mode
  for (const rare of ["cay", "butte", "annals", "tranquillity"]) {
    const blocked = engine.evaluateHint("island", rare, { nounsOnly: true, hsScopeOnly: true });
    assert.equal(blocked.ok, false, `Expected "${rare}" to be blocked in HS scope`);
    assert.equal(blocked.code, "OUT_OF_HS_SCOPE");
  }

  // Standard high-school nouns pass cleanly in HS-scope mode
  const penRes = engine.evaluateHint("island", "peninsula", { nounsOnly: true, hsScopeOnly: true });
  assert.equal(penRes.ok, true);
  assert.ok(penRes.score >= 90.0, `Expected island-peninsula >= 90%, got ${penRes.score}`);

  // Top-10 neighbors in HS-scope contain 100% HS-scope singular nouns (zero rare words, zero plural dups, zero 2-letter junk)
  for (const sample of ["island", "canyon", "doctor", "raincoat", "chronicle"]) {
    const top10 = engine.getTopNeighbors(sample, 10, null, { nounsOnly: true, hsScopeOnly: true });
    assert.equal(top10.length, 10, `Expected 10 HS neighbors for ${sample}`);
    assert.ok(top10.every((n) => engine.isInHighSchoolScope(n.word)), `Non-HS word in Top-10 of ${sample}`);
    assert.ok(top10.every((n) => !engine.isPluralDup(n.word)), `Plural dup in Top-10 of ${sample}`);
    assert.ok(!top10.some((n) => n.word === "dr"), `Abbreviation "dr" must not appear in Top-10 of ${sample}`);
    assert.ok(top10.filter((n) => n.score >= 95.0).length >= 5, `Expected >=5 >=95% HS neighbors for ${sample}`);
  }

  // Residual plural normalization (organs -> organ, papers -> paper)
  const resPlural = engine.resolveWord("organs", { preferSingular: true });
  assert.equal(resPlural.found, true);
  assert.equal(resPlural.word, "organ");

  // AI Defender & Solver in HS-scope mode strictly stay inside HS-scope nouns
  const islandEntry = packsData.packs.flatMap((p) => p.words).find((w) => w.word === "island");
  const def = new AIDefender(engine, islandEntry, () => 0.3, { nounsOnly: true, hsScopeOnly: true });
  const hints = def.generateAttemptHints(1);
  assert.ok(hints.length >= 2);
  assert.ok(hints.every((h) => engine.isInHighSchoolScope(h.word)), "All HS-scope AI Defender hints must be in HS scope");

  const solver = new AISolver(engine, []);
  const ded = solver.deduce(hints, { blockRootCheat: true, nounsOnly: true, hsScopeOnly: true, topK: 5 });
  assert.ok(ded.topCandidates.every((c) => engine.isInHighSchoolScope(c.word)), "All HS-scope AI Solver candidates must be in HS scope");
});

test("v3.6.1 Review TOP-10 cleanly separates Synonyms vs Context Associations with Antonym guard", () => {
  const docTop = engine.getTopNeighbors("doctor", 10, null, { nounsOnly: true, hsScopeOnly: true });
  const docSyns = docTop.filter((n) => n.relationKind === "synonym").map((n) => n.word);
  const docAssocs = docTop.filter((n) => n.relationKind === "association").map((n) => n.word);
  assert.ok(docSyns.includes("physician"), `Expected physician in doctor synonyms, got: ${docSyns}`);
  assert.ok(docAssocs.includes("nurse") || docAssocs.includes("medicine"), `Expected nurse/medicine in doctor associations, got: ${docAssocs}`);

  const wealthTop = engine.getTopNeighbors("wealth", 10, null, { nounsOnly: true, hsScopeOnly: true });
  const povertyItem = wealthTop.find((n) => n.word === "poverty");
  assert.ok(povertyItem, "Expected poverty in wealth top-10");
  assert.equal(povertyItem.relationKind, "association", "Antonym poverty must never be labeled as synonym");
  assert.equal(povertyItem.isAntonym, true, "Expected isAntonym=true for wealth-poverty");

  const volTop = engine.getTopNeighbors("volcano", 10, null, { nounsOnly: true, hsScopeOnly: true });
  const lavaItem = volTop.find((n) => n.word === "lava");
  assert.ok(lavaItem && lavaItem.relationKind === "association", "volcano-lava should be association");
});

test("v4.0 Polysemy secondary senses & missing-word guess validation work reliably", () => {
  const jamTraffic = engine.scoreWords("jam", "traffic", { nounsOnly: true, hsScopeOnly: true });
  assert.ok(jamTraffic.score >= 60.0, `Expected jam-traffic >= 60%, got ${jamTraffic.score}`);

  const scaleChord = engine.scoreWords("scale", "chord", { nounsOnly: true, hsScopeOnly: true });
  assert.ok(scaleChord.score >= 55.0, `Expected scale-chord >= 55%, got ${scaleChord.score}`);

  const draftWind = engine.scoreWords("draft", "wind", { nounsOnly: true, hsScopeOnly: true });
  assert.ok(draftWind.score >= 60.0, `Expected draft-wind >= 60%, got ${draftWind.score}`);

  const badGuess = engine.validateGuessWord("notarealwordxyz");
  assert.equal(badGuess.ok, false);
  assert.equal(badGuess.code, "NOT_IN_VOCAB");

  const emptyGuess = engine.validateGuessWord("한글입력");
  assert.equal(emptyGuess.ok, false);
  assert.equal(emptyGuess.code, "INVALID_INPUT");

  const okGuess = engine.validateGuessWord("umbrellas");
  assert.equal(okGuess.ok, true);
  assert.equal(okGuess.word, "umbrella");

  // Extended student hint input allowed in classroom while HS scope stays enforced when allowExtendedInput is false
  const vampireAllowed = engine.evaluateHint("bat", "vampire", {
    nounsOnly: true,
    hsScopeOnly: true,
    allowExtendedInput: true,
  });
  assert.equal(vampireAllowed.ok, true);
  assert.ok(vampireAllowed.score >= 85.0);
});

test("v5.2 allows substring/compound hints by default while still blocking exact hidden word", () => {
  const coatAllowed = engine.evaluateHint("raincoat", "coat", { nounsOnly: true });
  assert.equal(coatAllowed.ok, true, `Expected raincoat -> coat allowed by default, got: ${coatAllowed.message}`);

  const rainAllowed = engine.evaluateHint("raincoat", "rain", { nounsOnly: true });
  assert.equal(rainAllowed.ok, true, `Expected raincoat -> rain allowed by default, got: ${rainAllowed.message}`);

  const exactBlocked = engine.evaluateHint("raincoat", "raincoat", { nounsOnly: true });
  assert.equal(exactBlocked.ok, false);
  assert.equal(exactBlocked.code, "EXACT_HIDDEN_WORD");
});

test("v5.3 deduplicates UK/US spelling variants (organisation/colour/harbour/catalogue/stair) and reveals 95-99% on early guess", () => {
  // UK spelling cannot be used as a hint for its US counterpart (treated as exact hidden word)
  const ukHintBlocked = engine.evaluateHint("organization", "organisation", { nounsOnly: true, hsScopeOnly: true });
  assert.equal(ukHintBlocked.ok, false);
  assert.equal(ukHintBlocked.code, "EXACT_HIDDEN_WORD");

  // Plural UK spelling also canonicalizes to US singular
  const ukPluralBlocked = engine.evaluateHint("organization", "organisations", { nounsOnly: true, hsScopeOnly: true });
  assert.equal(ukPluralBlocked.ok, false);
  assert.equal(ukPluralBlocked.code, "EXACT_HIDDEN_WORD");

  // Guessing UK spelling for a US hidden word is accepted as correct
  assert.equal(engine.isCorrectGuess("organization", "organisation"), true);
  assert.equal(engine.isCorrectGuess("color", "colour"), true);
  assert.equal(engine.isCorrectGuess("theater", "theatre"), true);
  assert.equal(engine.isCorrectGuess("stairs", "stair"), true);

  // UK variants and duplicate singular 'stair' never appear in Top-10 neighbors
  const orgTop = engine.getTopNeighbors("organization", 10, null, { nounsOnly: true, hsScopeOnly: true });
  assert.ok(!orgTop.some((n) => n.word === "organisation"), "organisation must not appear in organization Top-10");

  const libTop = engine.getTopNeighbors("library", 10, null, { nounsOnly: true, hsScopeOnly: true });
  assert.ok(!libTop.some((n) => n.word === "catalogue"), "catalogue must not appear in library Top-10");

  const bankTop = engine.getTopNeighbors("bank", 10, null, { nounsOnly: true, hsScopeOnly: true });
  assert.ok(!bankTop.some((n) => n.word === "cheque"), "cheque must not appear in bank Top-10");

  const stairsTop = engine.getTopNeighbors("stairs", 10, null, { nounsOnly: true, hsScopeOnly: true });
  assert.ok(!stairsTop.some((n) => n.word === "stair"), "stair must not appear in stairs Top-10");

  // Early guess transition before 95% always reveals one 95.0-99.4% anchor word
  const pool = packsData.packs.flatMap((p) => p.words).filter((w) => engine.isInHighSchoolScope(w.word));
  const g = new ClassroomGame(engine, {
    teamNames: ["A", "B", "C"],
    wordPool: pool,
    totalRounds: 1,
    hsScopeOnly: true,
    rng: () => 0.35,
  });
  const picked = g.getAvailableWordsForDefender()[0].word;
  g.selectHiddenWord(picked);
  g.submitHint("piano");
  const beforeLen = g.currentTurn.hints.length;
  g.startGuessPhase(true);
  assert.equal(g.phase, "GUESS_PHASE");
  if (!g.currentTurn.hints[0].triggeredThreshold) {
    assert.equal(g.currentTurn.hints.length, beforeLen + 1, "Early guess must auto-reveal a 95-99% word");
    const last = g.currentTurn.hints[g.currentTurn.hints.length - 1];
    assert.equal(last.autoRevealed, true);
    assert.ok(last.score >= 95.0 && last.score <= 99.4, `Expected 95.0-99.4% auto-reveal, got ${last.score}`);
  }
});

test("v5.4 PACK_PRESETS (1안~4안) and natural-language duration parser work accurately", () => {
  assert.equal(PACK_PRESETS.length, 4);
  const validPackIds = new Set(packsData.packs.map((p) => p.id));
  for (const preset of PACK_PRESETS) {
    assert.ok(preset.packIds.length >= 5, `Expected >= 5 packs in ${preset.id}`);
    for (const pid of preset.packIds) {
      assert.ok(validPackIds.has(pid), `Unknown pack id "${pid}" in preset ${preset.id}`);
    }
    assert.equal(findMatchingPackPresetId(preset.packIds), preset.id);
  }
  assert.equal(findMatchingPackPresetId(["everyday_concepts"]), null);

  // Free-form Korean, English, clock, bare-number, and unlimited duration parsing
  assert.equal(parseDurationInput("2분 30초").seconds, 150);
  assert.equal(parseDurationInput("1분 반").seconds, 90);
  assert.equal(parseDurationInput("2분반").seconds, 150);
  assert.equal(parseDurationInput("반분").seconds, 30);
  assert.equal(parseDurationInput("1.5분").seconds, 90);
  assert.equal(parseDurationInput("45초").seconds, 45);
  assert.equal(parseDurationInput("2:30").seconds, 150);
  assert.equal(parseDurationInput("1m 20s").seconds, 80);
  assert.equal(parseDurationInput("90").seconds, 90);

  const unlim1 = parseDurationInput("무제한");
  assert.equal(unlim1.ok, true);
  assert.equal(unlim1.unlimited, true);
  assert.equal(unlim1.seconds, 0);
  assert.equal(parseDurationInput("제한없음").seconds, 0);
  assert.equal(parseDurationInput("0").seconds, 0);

  // Clamping & invalid rejection
  const tooShort = parseDurationInput("2초");
  assert.equal(tooShort.ok, true);
  assert.equal(tooShort.seconds, 5);
  assert.equal(tooShort.clamped, true);

  const tooLong = parseDurationInput("2시간");
  assert.equal(tooLong.ok, true);
  assert.equal(tooLong.seconds, 3600);
  assert.equal(tooLong.clamped, true);

  const invalid = parseDurationInput("아무말");
  assert.equal(invalid.ok, false);

  assert.equal(formatDurationKo(0), "무제한");
  assert.equal(formatDurationKo(150), "2분 30초");
  assert.equal(formatDurationKo(180), "3분");
  assert.equal(formatDurationKo(45), "45초");
});



