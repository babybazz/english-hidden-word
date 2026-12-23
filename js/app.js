/**
 * Main interactive UI controller for English Hidden Word (v2.0).
 * Connects 25K SimilarityEngine + WordNet 3.0, ClassroomGame, Secret QR Envelopes,
 * 3-Axis Broadcast Analysis, 2D Semantic Radar, Native TTS, Solo AI, Studio, and PWA.
 */

import { AIDefender, AISolver } from "./ai-opponent.js";
import {
  ClassroomGame,
  decodeSecretCardHash,
  DEFAULT_PACK_IDS,
  encodeSecretCardHash,
  findMatchingPackPresetId,
  formatDurationKo,
  GAME_CONSTANTS,
  PACK_PRESETS,
  parseDurationInput,
  RULE_PRESETS,
  shuffleArray,
} from "./game-rules.js";
import { generateQRSvg } from "./qr-svg.js";
import { OnlineRoomUI } from "./online-ui.js";
import { renderSemanticRadarSVG } from "./radar-map.js";
import { SimilarityEngine } from "./similarity-engine.js";
import { SoundFX } from "./sound-fx.js";
import { EnglishSpeech } from "./speech-tts.js";
import {
  decodePackFromShareHash,
  encodePackToShareHash,
  loadSavedCustomPacks,
  saveCustomPacks,
  validateCustomWords,
} from "./studio.js";

const THEME_STORAGE_KEY = "ehw_theme_mode";
const MATCH_STORAGE_KEY = "ehw_saved_match_v3";
const DEFAULT_TEAM_NAMES = [
  "Player 1",
  "Player 2",
  "Player 3",
  "Player 4",
  "Player 5",
  "Player 6",
];
const SOLO_GUESS_POINTS = [6, 3, 1];
const SOLO_DEFEND_MAX_HINTS = 10;

const TIER_LABELS = {
  freezing: "관계없음",
  cool: "먼 연관",
  warm: "같은 주제",
  hot: "아주 가까움",
  critical: "95% 이상 도달",
};

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function formatTime(sec) {
  const s = Math.max(0, Math.floor(sec));
  const mm = String(Math.floor(s / 60)).padStart(2, "0");
  const ss = String(s % 60).padStart(2, "0");
  return `${mm}:${ss}`;
}

class AppController {
  constructor() {
    this.engine = new SimilarityEngine();
    this.sound = new SoundFX();
    this.tts = new EnglishSpeech();
    this.builtinPacks = [];
    this.customPacks = loadSavedCustomPacks();
    this.wordLookup = new Map(); // word -> { word, ko, def }

    // Classroom state
    this.activePresetId = "classroom";
    this.setupTeamCount = 4;
    this.setupTeamNames = DEFAULT_TEAM_NAMES.slice(0, 6);
    this.selectedPackIds = new Set(DEFAULT_PACK_IDS);
    this.game = null;
    this.hintSortMode = "score"; // "score" | "order"

    // Countdown timer state
    this.timerSec = 180;
    this.timerUnlimited = false;
    this.timerRunning = false;
    this.timerInterval = null;

    // Gauge animation handle
    this.gaugeAnimId = null;

    // Solo AI state
    this.soloScore = 0;
    this.soloSubMode = "guess"; // "guess" | "defend"
    this.soloGuessState = null;
    this.soloDefendState = null;
    this.aiSolver = null;

    // Studio state
    this.lastStudioValidation = null;
  }

  async init() {
    this._initThemeAndSound();
    this._bindGlobalEvents();
    this._registerServiceWorker();

    const fillEl = document.getElementById("loading-progress-fill");
    const statusEl = document.getElementById("loading-status");

    try {
      // Load packs.json first so QR Secret Card students see their envelope instantly!
      const packsRes = await fetch("./data/packs.json");
      if (!packsRes.ok) throw new Error(`packs.json HTTP ${packsRes.status}`);
      const packsJson = await packsRes.json();
      this.builtinPacks = packsJson.packs || [];
      this._rebuildWordLookup();

      // Check if opened via Classroom QR Secret Envelope (#card=...)
      const secretCard = decodeSecretCardHash(window.location.hash);
      if (secretCard) {
        this._openSecretCardOverlay(secretCard);
        document.getElementById("loading-overlay").classList.add("hidden");
      }

      // Load v3.0 3-Axis Engine (Semantic 128d + Context 96d + WordNet POS & Graph)
      await this.engine.loadFromUrls(
        "./data/vocab.json",
        "./data/vec_semantic.bin",
        (pct, msg) => {
          fillEl.style.width = `${pct}%`;
          statusEl.textContent = `${msg} (${pct}%)`;
        },
        "./data/pos.bin",
        "./data/wordnet.json",
        "./data/vec_context.bin"
      );

      // Check URL hash for a shared teacher custom pack (#pack=...)
      const sharedPack = decodePackFromShareHash(window.location.hash);
      if (sharedPack && sharedPack.words.length > 0) {
        const validShared = sharedPack.words.filter((item) => this.engine.resolveWord(item.word, { preferSingular: true }).found);
        if (validShared.length > 0) {
          sharedPack.words = validShared.map((item) => ({
            ...item,
            word: this.engine.resolveWord(item.word, { preferSingular: true }).word,
          }));
          const alreadyExists = this.customPacks.some((p) => p.name === sharedPack.name);
          if (!alreadyExists) {
            this.customPacks.unshift(sharedPack);
            saveCustomPacks(this.customPacks);
          }
          this.selectedPackIds.add(sharedPack.id);
          this._rebuildWordLookup();
          this.showToast(`공유된 단어장 "${sharedPack.name}" (${sharedPack.words.length}개)을 불러왔습니다!`);
        }
      }

      this.aiSolver = new AISolver(
        this.engine,
        this.getAllPacks().flatMap((p) => p.words.map((w) => w.word))
      );

      document.getElementById("summary-vocab").textContent = "고교 어휘 우선";
      this._renderSetupUI();
      this._renderSavedMatchBanner();
      this._renderSoloPackSelect();
      this._startNewSoloGuess();
      this._renderSoloDefendEnvelope();
      this._renderStudioUI();
      this._runSandbox();

      this.onlineUI = new OnlineRoomUI(this);
      this.onlineUI.init();

      document.getElementById("loading-overlay").classList.add("hidden");
    } catch (err) {
      statusEl.textContent = `로딩 실패: ${err.message}`;
      console.error(err);
    }
  }

  _registerServiceWorker() {
    if ("serviceWorker" in navigator && (location.protocol === "https:" || location.hostname === "localhost")) {
      navigator.serviceWorker.register("./sw.js").catch(() => {});
    }
  }

  _rebuildWordLookup() {
    this.wordLookup.clear();
    for (const pack of this.getAllPacks()) {
      for (const entry of pack.words) {
        const key = String(entry.word || "").toLowerCase();
        if (key && !this.wordLookup.has(key)) {
          this.wordLookup.set(key, entry);
        }
      }
    }
  }

  getAllPacks() {
    return [...this.customPacks, ...this.builtinPacks];
  }

  showToast(message) {
    const toast = document.getElementById("toast");
    toast.textContent = message;
    toast.classList.add("show");
    clearTimeout(this._toastTimer);
    this._toastTimer = setTimeout(() => toast.classList.remove("show"), 2800);
  }

  /* ========================================================================
     Mobile Secret Envelope Card Overlay (QR Scan Target)
     ======================================================================== */

  _openSecretCardOverlay(card) {
    document.getElementById("secret-card-badge").textContent = `ROUND ${card.round} · SECRET ENVELOPE`;
    document.getElementById("secret-card-title").textContent = `${card.teamName} 비밀 단어 봉투`;

    const listEl = document.getElementById("secret-card-list");
    listEl.innerHTML = "";

    card.words.forEach((word, idx) => {
      const meta = this.wordLookup.get(word) || { word, ko: "", def: "" };
      const item = document.createElement("div");
      item.className = "secret-card-item";
      item.innerHTML = `
        <div style="display:flex; align-items:flex-start; gap:12px;">
          <div class="secret-card-num">${idx + 1}</div>
          <div>
            <div style="font-family:var(--font-display); font-size:1.25rem; font-weight:700;">${escapeHtml(word)}</div>
            <div style="font-size:0.9rem; font-weight:600; color:var(--accent-gold-text);">${escapeHtml(meta.ko || "커스텀 영단어")}</div>
            ${meta.def ? `<div style="font-size:0.8rem; color:var(--text-secondary); margin-top:2px;">${escapeHtml(meta.def)}</div>` : ""}
          </div>
        </div>
        <button type="button" class="tts-btn" data-speak="${escapeHtml(word)}">🔊 발음</button>
      `;
      item.querySelector("[data-speak]").addEventListener("click", () => this.tts.speak(word));
      listEl.appendChild(item);
    });

    document.getElementById("secret-card-overlay").classList.remove("hidden");
  }

  /* ========================================================================
     Theme, Sound & Navigation
     ======================================================================== */

  _initThemeAndSound() {
    let savedTheme = "dark";
    try {
      savedTheme = localStorage.getItem(THEME_STORAGE_KEY) || "dark";
    } catch {
      savedTheme = "dark";
    }
    this._applyTheme(savedTheme);
    this._updateSoundButton();
  }

  _applyTheme(mode) {
    if (mode === "projector") {
      document.documentElement.setAttribute("data-theme", "projector");
    } else {
      document.documentElement.removeAttribute("data-theme");
    }
    try {
      localStorage.setItem(THEME_STORAGE_KEY, mode);
    } catch {
      // ignore
    }
    const btn = document.getElementById("btn-theme-toggle");
    btn.textContent = mode === "projector" ? "다크 모드" : "프로젝터 모드";
  }

  _updateSoundButton() {
    const btn = document.getElementById("btn-sound-toggle");
    btn.textContent = this.sound.muted ? "음소거" : "소리 켜짐";
  }

  _switchView(viewName) {
    document.querySelectorAll(".view-section").forEach((sec) => {
      sec.classList.toggle("hidden", sec.id !== `view-${viewName}`);
    });
    document.querySelectorAll(".main-nav .nav-tab").forEach((tab) => {
      tab.classList.toggle("active", tab.dataset.view === viewName);
    });
    if (viewName === "classroom" && !this.game) {
      this._renderSetupUI();
    }
    if (viewName === "solo") {
      this._renderSoloPackSelect();
    }
  }

  _bindGlobalEvents() {
    // Secret Card Overlay close
    document.getElementById("btn-close-secret-card").addEventListener("click", () => {
      document.getElementById("secret-card-overlay").classList.add("hidden");
      if (window.location.hash.includes("card=")) {
        history.replaceState(null, "", window.location.pathname);
      }
    });

    // Top tabs
    document.querySelectorAll(".main-nav .nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => this._switchView(btn.dataset.view));
    });

    // Theme & Sound toggles
    document.getElementById("btn-theme-toggle").addEventListener("click", () => {
      const isProj = document.documentElement.getAttribute("data-theme") === "projector";
      this._applyTheme(isProj ? "dark" : "projector");
    });

    document.getElementById("btn-sound-toggle").addEventListener("click", () => {
      this.sound.toggleMute();
      this._updateSoundButton();
    });

    // Classroom Setup events
    document.getElementById("rule-preset-bar").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-preset]");
      if (!btn) return;
      this._applyRulePreset(btn.dataset.preset);
    });

    document.getElementById("btn-shuffle-teams").addEventListener("click", () => {
      const activeNames = this.setupTeamNames.slice(0, this.setupTeamCount);
      const shuffled = shuffleArray(activeNames);
      for (let i = 0; i < this.setupTeamCount; i++) {
        this.setupTeamNames[i] = shuffled[i];
      }
      this._renderTeamInputs();
      this.showToast("출제 순서를 무작위로 추첨했습니다!");
    });

    document.getElementById("btn-resume-match").addEventListener("click", () => this._resumeSavedMatch());
    document.getElementById("btn-discard-saved").addEventListener("click", () => {
      this._clearMatchSnapshot();
      this._renderSavedMatchBanner();
      this.showToast("저장된 이전 게임 기록을 삭제했습니다.");
    });

    document.getElementById("team-count-bar").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-team-count]");
      if (!btn) return;
      this.setupTeamCount = Number(btn.dataset.teamCount);
      this._renderTeamInputs();
      this._updateSetupSummary();
    });

    document.getElementById("cfg-hs-scope").addEventListener("change", () => {
      this._renderSetupPacks();
      this._updateSetupSummary();
    });

    ["cfg-hint-sec", "cfg-guess-sec"].forEach((id) => {
      const el = document.getElementById(id);
      if (!el) return;
      el.addEventListener("input", () => this._updateClassroomDurationPreviews());
      el.addEventListener("change", () => this._updateClassroomDurationPreviews());
    });

    document.getElementById("btn-start-classroom").addEventListener("click", () => this._startClassroomMatch());

    // Classroom Match events
    document.getElementById("btn-timer-toggle").addEventListener("click", () => this._toggleTimer());
    document.getElementById("btn-timer-reset").addEventListener("click", () => this._resetTimerForPhase());
    document.getElementById("btn-abort-match").addEventListener("click", () => {
      this._stopTimer();
      this._saveMatchSnapshot();
      this.game = null;
      document.getElementById("classroom-match").classList.add("hidden");
      document.getElementById("classroom-setup").classList.remove("hidden");
      this._renderSetupUI();
      this._renderSavedMatchBanner();
    });

    document.getElementById("btn-open-envelope").addEventListener("click", () => {
      document.getElementById("privacy-shield").classList.add("hidden");
      document.getElementById("envelope-picker").classList.remove("hidden");
    });

    document.getElementById("btn-hide-envelope").addEventListener("click", () => {
      document.getElementById("envelope-picker").classList.add("hidden");
      document.getElementById("privacy-shield").classList.remove("hidden");
    });

    document.getElementById("btn-random-pick").addEventListener("click", () => {
      if (!this.game || this.game.phase !== "ENVELOPE_SELECT") return;
      const avail = this.game.getAvailableWordsForDefender();
      const chosen = avail[Math.floor(Math.random() * avail.length)];
      this._onSelectHiddenWord(chosen.word);
    });

    document.getElementById("btn-toggle-classroom-qr")?.addEventListener("click", () => {
      document.getElementById("classroom-qr-section")?.classList.toggle("hidden");
    });

    document.getElementById("hint-form").addEventListener("submit", (e) => {
      e.preventDefault();
      this._onSubmitClassroomHint();
    });

    document.getElementById("btn-proceed-guess").addEventListener("click", () => {
      if (!this.game) return;
      this.game.startGuessPhase(false);
      this._saveMatchSnapshot();
      this._renderMatchStage();
    });

    document.getElementById("btn-timeout-autoreveal").addEventListener("click", () => {
      if (!this.game || this.game.phase !== "HINT_PHASE") return;
      const auto = this.game.triggerTimeoutAutoReveal();
      this._stopTimer();
      if (auto) {
        this._animateGauge(auto.word, auto.score, auto.rank, auto.tier, auto.axes, true);
        this.sound.playThresholdAlert();
        this._setHintFeedback(
          `시간 초과 · 95% 미달! 95–99% 구간 명사 "${auto.word}" (${auto.score.toFixed(1)}%)가 랜덤 자동 공개되었습니다.`,
          "info"
        );
      }
      this._saveMatchSnapshot();
      this._renderHintStageState();
      this._renderHintBoard();
    });

    document.getElementById("btn-early-guess").addEventListener("click", () => {
      if (!this.game || this.game.phase !== "HINT_PHASE") return;
      const auto = this.game.triggerEarlyGuessAutoReveal();
      this._stopTimer();
      this.game.startGuessPhase(true);
      this._saveMatchSnapshot();
      this._renderMatchStage();
      if (auto) {
        this._animateGauge(auto.word, auto.score, auto.rank, auto.tier, auto.axes, true);
        this.sound.playThresholdAlert();
        this.showToast(`바로 추리 · 95–99% 구간 "${auto.word}" (${auto.score.toFixed(1)}%) 공개!`);
      }
    });

    document.getElementById("btn-undo-hint").addEventListener("click", () => {
      if (!this.game || this.game.phase !== "HINT_PHASE") return;
      const undone = this.game.undoLastHint();
      if (!undone) return;
      this._saveMatchSnapshot();
      this._setHintFeedback(`직전 힌트 "${undone.word}"이(가) 취소되었습니다.`, "info");
      this._renderHintStageState();
      this._renderHintBoard();
      document.getElementById("hint-input").focus();
    });

    document.getElementById("btn-sort-score").addEventListener("click", () => {
      this.hintSortMode = "score";
      document.getElementById("btn-sort-score").classList.add("btn-primary");
      document.getElementById("btn-sort-order").classList.remove("btn-primary");
      this._renderHintBoard();
    });

    document.getElementById("btn-sort-order").addEventListener("click", () => {
      this.hintSortMode = "order";
      document.getElementById("btn-sort-order").classList.add("btn-primary");
      document.getElementById("btn-sort-score").classList.remove("btn-primary");
      this._renderHintBoard();
    });

    document.getElementById("btn-resolve-guesses").addEventListener("click", () => this._onResolveGuesses());
    document.getElementById("btn-speak-review-word").addEventListener("click", () => {
      const w = this.game?.currentTurn?.hiddenEntry?.word;
      if (w) this.tts.speak(w);
    });
    document.getElementById("btn-next-turn").addEventListener("click", () => {
      if (!this.game) return;
      this.game.advanceTurn();
      if (this.game.phase === "GAME_OVER") {
        this._clearMatchSnapshot();
      } else {
        this._saveMatchSnapshot();
      }
      this._renderMatchStage();
    });

    document.getElementById("btn-print-recap").addEventListener("click", () => window.print());
    document.getElementById("btn-copy-recap").addEventListener("click", async () => {
      if (!this.game) return;
      const md = this.game.exportVocabularyMarkdown();
      try {
        await navigator.clipboard.writeText(md);
        this.showToast("라운드 결과 리포트가 클립보드에 복사되었습니다!");
      } catch {
        this.showToast("복사에 실패했습니다. 인쇄 버튼을 이용해 주세요.");
      }
    });
    document.getElementById("btn-new-classroom-game").addEventListener("click", () => {
      this.game = null;
      this._clearMatchSnapshot();
      document.getElementById("classroom-match").classList.add("hidden");
      document.getElementById("classroom-setup").classList.remove("hidden");
      this._renderSetupUI();
      this._renderSavedMatchBanner();
    });

    // Solo Mode events
    document.getElementById("solo-subtab-guess").addEventListener("click", () => this._switchSoloSubMode("guess"));
    document.getElementById("solo-subtab-defend").addEventListener("click", () => this._switchSoloSubMode("defend"));
    document.getElementById("solo-pack-select").addEventListener("change", () => {
      this._startNewSoloGuess();
      this._renderSoloDefendEnvelope();
    });
    document.getElementById("solo-hs-scope").addEventListener("change", () => {
      this._startNewSoloGuess();
      this._renderSoloDefendEnvelope();
    });
    document.getElementById("btn-solo-guess-new").addEventListener("click", () => this._startNewSoloGuess());
    document.getElementById("solo-guess-form").addEventListener("submit", (e) => {
      e.preventDefault();
      this._onSoloGuessSubmit();
    });
    document.getElementById("btn-solo-defend-redraw").addEventListener("click", () => this._renderSoloDefendEnvelope());
    document.getElementById("btn-solo-defend-reset").addEventListener("click", () => this._renderSoloDefendEnvelope());
    document.getElementById("solo-defend-form").addEventListener("submit", (e) => {
      e.preventDefault();
      this._onSoloDefendSubmit();
    });

    // Studio events
    document.getElementById("btn-studio-validate").addEventListener("click", () => this._onStudioValidate());
    document.getElementById("btn-studio-save").addEventListener("click", () => this._onStudioSave());
    document.getElementById("btn-studio-share-url").addEventListener("click", () => this._onStudioShareUrl());
    document.getElementById("btn-studio-export-json").addEventListener("click", () => this._onStudioExportJson());
    document.getElementById("studio-import-file").addEventListener("change", (e) => this._onStudioImportJson(e));
    document.getElementById("sandbox-form").addEventListener("submit", (e) => {
      e.preventDefault();
      this._runSandbox();
    });
    document.getElementById("sandbox-nouns-only").addEventListener("change", () => this._runSandbox());
    document.getElementById("sandbox-hs-scope").addEventListener("change", () => this._runSandbox());
    document.getElementById("studio-builtin-select").addEventListener("change", () => this._renderStudioBuiltinChips());
  }

  /* ========================================================================
     VIEW 1A: Classroom Setup, Rule Presets & Crash Recovery
     ======================================================================== */

  _applyRulePreset(presetId) {
    const preset = RULE_PRESETS[presetId];
    if (!preset) return;
    this.activePresetId = presetId;
    this.setupTeamCount = preset.teamCount;

    document.querySelectorAll("#rule-preset-bar [data-preset]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.preset === presetId);
    });

    document.getElementById("cfg-rounds").value = String(preset.totalRounds);
    document.getElementById("cfg-max-hints").value = String(preset.maxHintsPerAttempt);
    document.getElementById("cfg-hint-sec").value = formatDurationKo(preset.hintTimeSec);
    document.getElementById("cfg-guess-sec").value = formatDurationKo(preset.guessTimeSec);
    document.getElementById("cfg-pieces").value = String(preset.initialPieces);
    document.getElementById("cfg-nouns-only").checked = preset.nounsOnly;
    document.getElementById("cfg-hs-scope").checked = Boolean(preset.hsScopeOnly);
    document.getElementById("cfg-round2-double").checked = preset.round2Double;
    document.getElementById("cfg-block-cheat").checked = preset.blockRootCheat;
    document.getElementById("cfg-broadcast-rankings").checked = preset.broadcastRankings;

    this._renderTeamInputs();
    this._renderSetupPacks();
    this._updateClassroomDurationPreviews();
    this._updateSetupSummary();
    this.showToast(`${preset.label}이(가) 적용되었습니다.`);
  }

  _updateClassroomDurationPreviews() {
    const pairs = [
      ["cfg-hint-sec", "cfg-hint-sec-preview", 180],
      ["cfg-guess-sec", "cfg-guess-sec-preview", 60],
    ];
    for (const [inputId, previewId, fallback] of pairs) {
      const inp = document.getElementById(inputId);
      const prev = document.getElementById(previewId);
      if (!inp || !prev) continue;
      const parsed = parseDurationInput(inp.value, fallback);
      if (!parsed.ok) {
        prev.textContent = parsed.error;
        prev.classList.add("is-error");
      } else if (parsed.unlimited) {
        prev.textContent = "적용: 제한시간 없음 (무제한)";
        prev.classList.remove("is-error");
      } else {
        const clampNote = parsed.clamped ? " · 범위 자동 보정" : "";
        prev.textContent = `적용: ${parsed.label} (${parsed.seconds}초)${clampNote}`;
        prev.classList.remove("is-error");
      }
    }
  }

  _saveMatchSnapshot() {
    if (!this.game || this.game.phase === "GAME_OVER") return;
    try {
      localStorage.setItem(MATCH_STORAGE_KEY, JSON.stringify(this.game.toSnapshot()));
    } catch {
      // Ignore storage quota errors
    }
  }

  _clearMatchSnapshot() {
    try {
      localStorage.removeItem(MATCH_STORAGE_KEY);
    } catch {
      // ignore
    }
  }

  _loadMatchSnapshot() {
    try {
      const raw = localStorage.getItem(MATCH_STORAGE_KEY);
      if (!raw) return null;
      const snap = JSON.parse(raw);
      if (!snap || !Array.isArray(snap.teams) || snap.phase === "GAME_OVER") return null;
      return snap;
    } catch {
      return null;
    }
  }

  _renderSavedMatchBanner() {
    const banner = document.getElementById("resume-match-banner");
    const snap = this._loadMatchSnapshot();
    if (!snap) {
      banner.classList.add("hidden");
      return;
    }
    const def = snap.teams[snap.turnIndex];
    const scoreLine = snap.teams.map((t) => `${t.name} ${t.score}점`).join(" · ");
    document.getElementById("resume-match-meta").textContent =
      `ROUND ${snap.round}/${snap.config?.totalRounds || 2} · 현재 출제: ${def?.name || "-"} | ${scoreLine}`;
    banner.classList.remove("hidden");
  }

  _resumeSavedMatch() {
    const snap = this._loadMatchSnapshot();
    if (!snap) return;
    try {
      this.game = ClassroomGame.fromSnapshot(this.engine, snap);
      document.getElementById("classroom-setup").classList.add("hidden");
      document.getElementById("classroom-match").classList.remove("hidden");
      this._renderMatchStage();
      this.showToast("저장된 게임을 복구했습니다!");
    } catch (err) {
      this._clearMatchSnapshot();
      this._renderSavedMatchBanner();
      this.showToast(`복구 실패: ${err.message}`);
    }
  }

  _renderSetupUI() {
    this._renderTeamInputs();
    this._renderSetupPacks();
    this._updateClassroomDurationPreviews();
    this._updateSetupSummary();
  }

  _renderTeamInputs() {
    document.querySelectorAll("#team-count-bar [data-team-count]").forEach((btn) => {
      btn.classList.toggle("btn-primary", Number(btn.dataset.teamCount) === this.setupTeamCount);
    });

    const container = document.getElementById("team-inputs-grid");
    container.innerHTML = "";
    for (let i = 0; i < this.setupTeamCount; i++) {
      const inp = document.createElement("input");
      inp.type = "text";
      inp.className = "input";
      inp.value = this.setupTeamNames[i] || `Player ${i + 1}`;
      inp.placeholder = `플레이어 ${i + 1} 이름`;
      inp.dataset.teamIdx = String(i);
      inp.addEventListener("input", () => {
        this.setupTeamNames[i] = inp.value;
      });
      container.appendChild(inp);
    }
  }

  _countPresetWords(packIds, hsScopeOnly) {
    const idSet = new Set(packIds);
    const seen = new Set();
    for (const pack of this.getAllPacks()) {
      if (!idSet.has(pack.id)) continue;
      for (const w of pack.words) {
        if (hsScopeOnly && !pack.isCustom && this.engine?.ready && !this.engine.isInHighSchoolScope(w.word)) {
          continue;
        }
        seen.add(w.word.toLowerCase());
      }
    }
    return seen.size;
  }

  _renderSetupPackPresets(hsScopeOnly) {
    const bar = document.getElementById("setup-pack-presets");
    if (!bar) return;
    const activeId = findMatchingPackPresetId(this.selectedPackIds);
    bar.innerHTML = "";

    const grid = document.createElement("div");
    grid.className = "pack-preset-grid";
    for (const preset of PACK_PRESETS) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `pack-preset-btn ${activeId === preset.id ? "active" : ""}`;
      btn.dataset.packPreset = preset.id;
      const wordCount = this._countPresetWords(preset.packIds, hsScopeOnly);
      btn.innerHTML = `
        <strong>${escapeHtml(preset.label)}</strong>
        <span>${preset.packIds.length}팩 · ${wordCount}단어 · ${escapeHtml(preset.desc)}</span>
      `;
      btn.addEventListener("click", () => {
        this.selectedPackIds = new Set(preset.packIds);
        this._renderSetupPacks();
        this._updateSetupSummary();
      });
      grid.appendChild(btn);
    }
    bar.appendChild(grid);

    const util = document.createElement("div");
    util.className = "pack-preset-util";
    util.innerHTML = `
      <button type="button" class="btn btn-sm btn-ghost" data-pack-util="all">전체 선택</button>
      <button type="button" class="btn btn-sm btn-ghost" data-pack-util="none">선택 해제</button>
    `;
    util.querySelector('[data-pack-util="all"]').addEventListener("click", () => {
      this.selectedPackIds = new Set(this.getAllPacks().map((p) => p.id));
      this._renderSetupPacks();
      this._updateSetupSummary();
    });
    util.querySelector('[data-pack-util="none"]').addEventListener("click", () => {
      this.selectedPackIds = new Set();
      this._renderSetupPacks();
      this._updateSetupSummary();
    });
    bar.appendChild(util);
  }

  _renderSetupPacks() {
    const container = document.getElementById("setup-pack-list");
    container.innerHTML = "";
    const hsScopeOnly = Boolean(document.getElementById("cfg-hs-scope")?.checked);
    this._renderSetupPackPresets(hsScopeOnly);

    for (const pack of this.getAllPacks()) {
      const isSelected = this.selectedPackIds.has(pack.id);
      const hsCount =
        this.engine?.ready && !pack.isCustom
          ? pack.words.filter((w) => this.engine.isInHighSchoolScope(w.word)).length
          : pack.words.length;
      const countText =
        hsScopeOnly && !pack.isCustom
          ? `${hsCount}단어`
          : `${pack.words.length}단어`;

      const label = document.createElement("label");
      label.className = `pack-option ${isSelected ? "selected" : ""}`;
      label.innerHTML = `
        <input type="checkbox" ${isSelected ? "checked" : ""} />
        <div>
          <div class="pack-option-title">${escapeHtml(pack.name)} ${pack.isCustom ? '<span class="badge badge-gold" style="padding:1px 6px; font-size:0.7rem;">커스텀</span>' : ""}</div>
          <div class="pack-option-meta">${escapeHtml(pack.difficulty || "영어 단어팩")} · ${countText}</div>
        </div>
      `;
      const cb = label.querySelector("input");
      cb.addEventListener("change", () => {
        if (cb.checked) {
          this.selectedPackIds.add(pack.id);
        } else {
          this.selectedPackIds.delete(pack.id);
        }
        label.classList.toggle("selected", cb.checked);
        this._renderSetupPackPresets(hsScopeOnly);
        this._updateSetupSummary();
      });
      container.appendChild(label);
    }
  }

  _collectSelectedWordPool() {
    const hsScopeOnly = Boolean(document.getElementById("cfg-hs-scope")?.checked);
    const pool = [];
    for (const pack of this.getAllPacks()) {
      if (!this.selectedPackIds.has(pack.id)) continue;
      for (const w of pack.words) {
        if (hsScopeOnly && !pack.isCustom && this.engine?.ready && !this.engine.isInHighSchoolScope(w.word)) {
          continue;
        }
        pool.push({ ...w, packName: pack.name });
      }
    }
    return pool;
  }

  _updateSetupSummary() {
    const needed = this.setupTeamCount * GAME_CONSTANTS.ENVELOPE_SIZE;
    const pool = this._collectSelectedWordPool();
    const uniqueCount = new Set(pool.map((w) => w.word.toLowerCase())).size;
    const hsScopeOnly = Boolean(document.getElementById("cfg-hs-scope")?.checked);

    document.getElementById("summary-teams").textContent = `${this.setupTeamCount}인`;
    document.getElementById("summary-needed").textContent = `${needed}개`;
    document.getElementById("summary-available").textContent = `${uniqueCount}개`;

    if (this.engine?.ready) {
      document.getElementById("summary-vocab").textContent = hsScopeOnly
        ? "핵심 어휘 우선"
        : "전체 어휘 확장";
    }

    const errBox = document.getElementById("setup-error");
    const startBtn = document.getElementById("btn-start-classroom");

    if (uniqueCount < needed) {
      errBox.textContent = `선택한 단어팩에 고유 단어가 ${uniqueCount}개뿐입니다. ${this.setupTeamCount}인 진행에는 최소 ${needed}개가 필요하므로 단어팩을 더 선택해 주세요.`;
      errBox.classList.remove("hidden");
      startBtn.disabled = true;
    } else {
      errBox.classList.add("hidden");
      startBtn.disabled = false;
    }
  }

  _startClassroomMatch() {
    const teamNames = this.setupTeamNames.slice(0, this.setupTeamCount).map((n, i) => n.trim() || `Team ${i + 1}`);
    const wordPool = this._collectSelectedWordPool();
    const nounsOnly = document.getElementById("cfg-nouns-only").checked;
    const hsScopeOnly = document.getElementById("cfg-hs-scope").checked;
    const errBox = document.getElementById("setup-error");

    const hintParsed = parseDurationInput(document.getElementById("cfg-hint-sec").value, 180);
    if (!hintParsed.ok) {
      errBox.textContent = `힌트 제한시간 형식을 확인해 주세요. (${hintParsed.error})`;
      errBox.classList.remove("hidden");
      document.getElementById("cfg-hint-sec").focus();
      return;
    }
    const guessParsed = parseDurationInput(document.getElementById("cfg-guess-sec").value, 60);
    if (!guessParsed.ok) {
      errBox.textContent = `추리 제한시간 형식을 확인해 주세요. (${guessParsed.error})`;
      errBox.classList.remove("hidden");
      document.getElementById("cfg-guess-sec").focus();
      return;
    }

    try {
      this.game = new ClassroomGame(this.engine, {
        teamNames,
        wordPool,
        totalRounds: Number(document.getElementById("cfg-rounds").value),
        round2Double: document.getElementById("cfg-round2-double").checked,
        maxHintsPerAttempt: Number(document.getElementById("cfg-max-hints").value),
        hintTimeSec: hintParsed.seconds,
        guessTimeSec: guessParsed.seconds,
        blockRootCheat: document.getElementById("cfg-block-cheat").checked,
        nounsOnly,
        blockProperNouns: nounsOnly,
        hsScopeOnly,
        broadcastRankings: document.getElementById("cfg-broadcast-rankings").checked,
        initialPieces: Number(document.getElementById("cfg-pieces").value),
      });
    } catch (err) {
      errBox.textContent = err.message;
      errBox.classList.remove("hidden");
      return;
    }

    errBox.classList.add("hidden");
    this._saveMatchSnapshot();
    document.getElementById("classroom-setup").classList.add("hidden");
    document.getElementById("classroom-match").classList.remove("hidden");
    this._renderMatchStage();
  }

  /* ========================================================================
     VIEW 1B: Classroom Match Stage Controller
     ======================================================================== */

  _renderMatchStage() {
    if (!this.game) return;
    this._stopTimer();

    const g = this.game;
    const defender = g.getCurrentDefender();
    const multText = g.getScoreMultiplier() > 1 ? ` · ${g.getScoreMultiplier()}×` : "";

    document.getElementById("match-round-badge").textContent = `ROUND ${g.round}/${g.config.totalRounds}${multText}`;
    document.getElementById("match-defender-badge").textContent = `출제: ${defender.name}`;
    document.getElementById("match-attempt-badge").textContent = g.currentTurn
      ? `${g.currentTurn.attempt}차 시도`
      : "대기 중";

    const posBadge = document.getElementById("match-pos-badge");
    posBadge.textContent = g.config.nounsOnly ? "명사 전용" : "전 품사 허용";

    const scopeBadge = document.getElementById("match-scope-badge");
    if (scopeBadge) {
      scopeBadge.textContent = g.config.hsScopeOnly ? "핵심 어휘" : "전체 어휘";
      scopeBadge.className = g.config.hsScopeOnly ? "badge badge-gold" : "badge";
    }

    const phaseNames = {
      ENVELOPE_SELECT: "봉투 선택",
      HINT_PHASE: "힌트 제시",
      GUESS_PHASE: "정답 추리",
      TURN_REVIEW: "정답 공개",
      GAME_OVER: "최종 결과",
    };
    document.getElementById("match-phase-badge").textContent = phaseNames[g.phase] || g.phase;

    this._renderScoreboardRibbon();

    const stepperEl = document.getElementById("match-attempt-stepper");
    if (stepperEl) {
      const showStepper = (g.phase === "HINT_PHASE" || g.phase === "GUESS_PHASE") && Boolean(g.currentTurn);
      stepperEl.classList.toggle("hidden", !showStepper);
      if (showStepper) {
        this.renderAttemptStepper(stepperEl, {
          currentAttempt: g.currentTurn.attempt,
          multiplier: g.currentTurn.multiplier || 1,
          attemptResults: g.currentTurn.attemptResults || [],
          phase: g.phase,
        });
      }
    }

    ["stage-envelope", "stage-active", "stage-review", "stage-gameover"].forEach((id) => {
      document.getElementById(id).classList.add("hidden");
    });

    if (g.phase === "ENVELOPE_SELECT") {
      this._renderEnvelopeStage();
      this._setTimer(g.config.hintTimeSec);
    } else if (g.phase === "HINT_PHASE") {
      document.getElementById("stage-active").classList.remove("hidden");
      document.getElementById("hint-control-area").classList.remove("hidden");
      document.getElementById("guess-control-area").classList.add("hidden");
      this._setTimer(g.config.hintTimeSec);
      this._renderHintStageState();
      this._renderHintBoard();
      document.getElementById("hint-input").focus();
    } else if (g.phase === "GUESS_PHASE") {
      document.getElementById("stage-active").classList.remove("hidden");
      document.getElementById("hint-control-area").classList.add("hidden");
      document.getElementById("guess-control-area").classList.remove("hidden");
      this._setTimer(g.config.guessTimeSec);
      this._renderGuessStageState();
      this._renderHintBoard();
    } else if (g.phase === "TURN_REVIEW") {
      this._renderTurnReviewStage();
    } else if (g.phase === "GAME_OVER") {
      this._renderGameOverStage();
    }
  }

  _renderScoreboardRibbon() {
    const ribbon = document.getElementById("scoreboard-ribbon");
    const defender = this.game.getCurrentDefender();
    ribbon.innerHTML = this.game.teams
      .map((team) => {
        const isDef = this.game.phase !== "GAME_OVER" && team.id === defender.id;
        return `
          <div class="score-tile ${isDef ? "defending" : ""}">
            <div class="score-tile-top">
              <span>${escapeHtml(team.name)}</span>
              ${isDef ? '<span class="badge badge-gold" style="padding:1px 6px; font-size:0.7rem;">출제</span>' : ""}
            </div>
            <div class="score-tile-num">${team.score}점</div>
            <div class="score-tile-sub">피스 ${team.pieces}개 · 남은 단어 ${team.envelope.length - team.usedWords.length}개</div>
          </div>
        `;
      })
      .join("");
  }

  _renderEnvelopeStage() {
    const defender = this.game.getCurrentDefender();
    const avail = this.game.getAvailableWordsForDefender();

    document.getElementById("stage-envelope").classList.remove("hidden");
    document.getElementById("privacy-shield").classList.remove("hidden");
    document.getElementById("envelope-picker").classList.add("hidden");

    document.getElementById("shield-heading").textContent = `${defender.name}의 비밀 단어 봉투`;
    document.getElementById("picker-title").textContent = `${defender.name} · 히든 워드를 선택하세요`;
    document.getElementById("classroom-qr-section")?.classList.add("hidden");

    // Render offline pure-JS QR code encoding defender's remaining words!
    const qrContainer = document.getElementById("secret-qr-container");
    try {
      const cardHash = encodeSecretCardHash(defender.name, this.game.round, avail);
      const cardUrl = `${window.location.origin}${window.location.pathname}${cardHash}`;
      qrContainer.innerHTML = generateQRSvg(cardUrl);
    } catch {
      qrContainer.innerHTML = `<span style="color:#333; font-size:0.8rem; text-align:center;">QR 생성 불가<br/>직접 열기 사용</span>`;
    }

    // Render Masked Number Buttons (1번 ~ N번) so teacher can select WITHOUT revealing words on screen!
    const maskedGrid = document.getElementById("masked-pick-grid");
    maskedGrid.innerHTML = "";
    avail.forEach((entry, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "masked-card-btn";
      btn.dataset.maskedIdx = String(idx);
      btn.textContent = `${idx + 1}번 카드`;
      btn.addEventListener("click", () => this._onSelectHiddenWord(entry.word));
      maskedGrid.appendChild(btn);
    });

    // Render Direct Screen Picker Cards (fallback if phones are not used)
    const cardsEl = document.getElementById("envelope-cards");
    cardsEl.innerHTML = "";
    avail.forEach((entry, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "envelope-card";
      btn.innerHTML = `
        <div style="font-family:var(--font-mono); font-size:0.76rem; color:var(--text-muted); margin-bottom:2px;">#${idx + 1}</div>
        <div class="envelope-word">${escapeHtml(entry.word)}</div>
        <div class="envelope-ko">${escapeHtml(entry.ko || "커스텀 단어")}</div>
        <div class="envelope-def">${escapeHtml(entry.def || "클릭하여 이번 라운드 히든 워드로 선택")}</div>
      `;
      btn.addEventListener("click", () => this._onSelectHiddenWord(entry.word));
      cardsEl.appendChild(btn);
    });
  }

  _onSelectHiddenWord(word) {
    this.game.selectHiddenWord(word);
    this._saveMatchSnapshot();
    this._resetGaugeDisplay();
    this._clearHintFeedback();
    this._renderMatchStage();
    this.showToast(`${this.game.getCurrentDefender().name}의 히든 워드가 비밀리에 설정되었습니다!`);
  }

  _resetGaugeDisplay() {
    document.getElementById("gauge-word").textContent = "Ready for Hint";
    const scoreEl = document.getElementById("gauge-score");
    scoreEl.textContent = "0.0%";
    scoreEl.className = "gauge-score color-freezing";
    const barEl = document.getElementById("gauge-bar-fill");
    barEl.style.width = "0%";
    barEl.className = "gauge-bar-fill bg-freezing";
    document.getElementById("gauge-tier-label").textContent =
      "영어 힌트 명사를 입력하면 유사도가 공개됩니다.";
    document.getElementById("gauge-rank-label").textContent = "";
    document.getElementById("gauge-axes").classList.add("hidden");
  }

  _renderAxesPanel(axes) {
    const panel = document.getElementById("gauge-axes");
    if (!axes) {
      panel.classList.add("hidden");
      return;
    }
    panel.classList.remove("hidden");
    document.getElementById("axis-semantic-val").textContent = `${axes.semantic}%`;
    document.getElementById("axis-semantic-bar").style.width = `${axes.semantic}%`;
    document.getElementById("axis-context-val").textContent = `${axes.context}%`;
    document.getElementById("axis-context-bar").style.width = `${axes.context}%`;
    document.getElementById("axis-relational-val").textContent = `${axes.relational}%`;
    document.getElementById("axis-relational-bar").style.width = `${axes.relational}%`;
    document.getElementById("axis-summary").textContent = axes.summary || "";
  }

  _animateGauge(word, targetScore, rank, tier, axes = null, autoRevealed = false) {
    cancelAnimationFrame(this.gaugeAnimId);

    const wordEl = document.getElementById("gauge-word");
    const scoreEl = document.getElementById("gauge-score");
    const barEl = document.getElementById("gauge-bar-fill");
    const tierEl = document.getElementById("gauge-tier-label");
    const rankEl = document.getElementById("gauge-rank-label");

    wordEl.textContent = autoRevealed ? `${word} · 95–99% 랜덤 공개` : word;
    tierEl.textContent = TIER_LABELS[tier] || "";
    rankEl.textContent = rank ? `#${rank.toLocaleString()}위` : "";
    this._renderAxesPanel(axes);

    const durationMs = 520;
    const startTs = performance.now();
    let lastTickStep = -1;

    const frame = (now) => {
      const progress = Math.min(1, (now - startTs) / durationMs);
      const eased = 1 - Math.pow(1 - progress, 3);
      const val = targetScore * eased;
      const liveTier = this.engine.getHeatTier(val);

      scoreEl.textContent = `${val.toFixed(1)}%`;
      scoreEl.className = `gauge-score color-${liveTier}`;
      barEl.style.width = `${Math.min(100, val)}%`;
      barEl.className = `gauge-bar-fill bg-${liveTier}`;

      const tickStep = Math.floor(progress * 6);
      if (tickStep > lastTickStep && progress < 1) {
        lastTickStep = tickStep;
        this.sound.playTick(val / 100);
      }

      if (progress < 1) {
        this.gaugeAnimId = requestAnimationFrame(frame);
      } else {
        scoreEl.textContent = `${targetScore.toFixed(1)}%`;
        scoreEl.className = `gauge-score color-${tier}`;
        barEl.style.width = `${Math.min(100, targetScore)}%`;
        barEl.className = `gauge-bar-fill bg-${tier}`;
        this.sound.playReveal(targetScore);
      }
    };

    this.gaugeAnimId = requestAnimationFrame(frame);
  }

  _setHintFeedback(msg, kind = "info", suggestions = []) {
    const el = document.getElementById("hint-feedback");
    el.className = `feedback-banner feedback-${kind}`;
    let html = `<div>${escapeHtml(msg)}</div>`;
    if (suggestions && suggestions.length > 0) {
      html += `<div class="suggestion-chips">혹시 이 단어인가요? ${suggestions
        .map((s) => `<button type="button" class="chip-btn" data-suggest="${escapeHtml(s)}">${escapeHtml(s)}</button>`)
        .join("")}</div>`;
    }
    el.innerHTML = html;
    el.classList.remove("hidden");

    el.querySelectorAll("[data-suggest]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const input = document.getElementById("hint-input");
        input.value = btn.dataset.suggest;
        input.focus();
      });
    });
  }

  _clearHintFeedback() {
    document.getElementById("hint-feedback").classList.add("hidden");
  }

  _renderHintStageState() {
    const turn = this.game.currentTurn;
    const maxH = this.game.config.maxHintsPerAttempt;
    const rem = Math.max(0, maxH - turn.attemptHintCount);
    const ended = Boolean(turn.attemptEndedReason);

    document.getElementById("hint-phase-title").textContent = `${turn.attempt}차 힌트 제시 · ${turn.defenderName}`;
    document.getElementById("hint-quota-desc").textContent = ended
      ? "이번 차수 힌트 제시가 끝났습니다. 정답 추리 단계로 이동하세요."
      : `남은 힌트 ${rem} / ${maxH}개 · 95.0% 이상 도달 시 즉시 종료`;

    const inputEl = document.getElementById("hint-input");
    inputEl.placeholder = this.game.config.nounsOnly
      ? "영어 명사 힌트 입력"
      : "영어 힌트 단어 입력";
    inputEl.disabled = ended;
    document.getElementById("btn-submit-hint").disabled = ended;
    document.getElementById("btn-proceed-guess").classList.toggle("hidden", !ended);
    document.getElementById("btn-timeout-autoreveal").classList.toggle("hidden", ended);
    document.getElementById("btn-early-guess").classList.toggle("hidden", ended);

    const canUndo =
      turn.hints.length > 0 && turn.hints[turn.hints.length - 1].attempt === turn.attempt;
    document.getElementById("btn-undo-hint").classList.toggle("hidden", !canUndo);
  }

  _onSubmitClassroomHint() {
    const input = document.getElementById("hint-input");
    const raw = input.value.trim();
    if (!raw) return;

    const res = this.game.submitHint(raw);
    if (!res.ok) {
      this._setHintFeedback(res.message, "error", res.suggestions || []);
      return;
    }

    input.value = "";
    this._clearHintFeedback();

    const hint = res.hint;
    if (res.autoReveal) {
      this._animateGauge(
        res.autoReveal.word,
        res.autoReveal.score,
        res.autoReveal.rank || 1,
        res.autoReveal.tier,
        res.autoReveal.axes,
        true
      );
      this._setHintFeedback(
        `"${hint.word}" (${hint.score.toFixed(1)}%)까지 95% 미달! 95–99% 구간 명사 "${res.autoReveal.word}" (${res.autoReveal.score.toFixed(1)}%)가 랜덤 자동 공개되었습니다.`,
        "info"
      );
      this._stopTimer();
    } else {
      this._animateGauge(hint.word, hint.score, hint.rank, hint.tier, hint.axes, false);
      if (res.hintPhaseComplete) {
        this._stopTimer();
        this._setHintFeedback(
          `95.0% 이상 도달! "${hint.word}" (${hint.score.toFixed(1)}%) — 힌트 제시가 즉시 종료됩니다.`,
          "success"
        );
      } else if (hint.normalizedByLemma) {
        this._setHintFeedback(`"${hint.original}"을(를) "${hint.word}"로 채점했습니다.`, "info");
      }
    }

    this._saveMatchSnapshot();
    this._renderHintStageState();
    this._renderHintBoard();
    if (!res.hintPhaseComplete) input.focus();
  }

  /**
   * Shared 1차 / 2차 / 3차 visual stepper bar (used in Screen Match, Online Room, and Solo Mode).
   */
  renderAttemptStepper(
    container,
    { currentAttempt = 1, multiplier = 1, attemptResults = [], phase = "HINT_PHASE", mode = "match", finished = false } = {}
  ) {
    if (!container) return;
    const basePts = mode === "solo-guess" ? SOLO_GUESS_POINTS : GAME_CONSTANTS.DEFENSE_ATTEMPT_POINTS;
    const resultsByAttempt = new Map((attemptResults || []).map((r) => [r.attempt, r]));

    container.innerHTML = [1, 2, 3]
      .map((num) => {
        const pts = (basePts[num - 1] || 1) * (mode === "solo-guess" ? 1 : multiplier);
        const rec = resultsByAttempt.get(num);
        const isPast = num < currentAttempt || Boolean(rec);
        const isCurrent = num === currentAttempt && !finished;
        let cls = "is-pending";
        let status = num === 1 ? "대기" : `${num - 1}차 전원 오답 시`;
        if (isPast) {
          cls = "is-done";
          if (mode === "solo-guess") {
            status = rec?.hit ? "정답 적중 ✓" : `오답 (${rec?.guess || "-"})`;
          } else {
            status = rec?.winners?.length ? "정답 적중" : `방어 성공 +${rec?.defenderAwarded ?? pts}점 ✓`;
          }
        } else if (isCurrent) {
          cls = "is-active";
          if (mode === "solo-guess") {
            status = "추리 진행 중";
          } else if (mode === "solo-defend") {
            status = "수비 진행 중";
          } else {
            status = phase === "GUESS_PHASE" ? "정답 추리 중" : "힌트 제시 중";
          }
        } else if (finished && num === currentAttempt) {
          cls = "is-done";
          status = "종료";
        }
        const ptsLabel = mode === "solo-guess" ? `적중 +${pts}점` : `방어 +${pts}점`;
        return `
          <div class="attempt-step ${cls}">
            <div class="attempt-step-top">
              <span class="attempt-step-label">${num}차 시도</span>
              <span class="attempt-step-pts">${ptsLabel}</span>
            </div>
            <div class="attempt-step-sub">${escapeHtml(status)}</div>
          </div>
        `;
      })
      .join("");
  }

  /**
   * Shared completely separated 1차 / 2차 / 3차 Hint Board renderer.
   */
  renderSeparatedHintBoard(
    container,
    {
      hints = [],
      currentAttempt = 1,
      attemptResults = [],
      maxHints = 10,
      sortMode = "score",
      multiplier = 1,
      endedReason = null,
      mode = "match",
    } = {}
  ) {
    if (!container) return;
    const resultsByAttempt = new Map((attemptResults || []).map((r) => [r.attempt, r]));

    container.innerHTML = [1, 2, 3]
      .map((num) => {
        const aHints = hints.filter((h) => (h.attempt || 1) === num);
        const rec = resultsByAttempt.get(num);
        const isLocked = num > currentAttempt && aHints.length === 0 && !rec;
        const isDone = num < currentAttempt || Boolean(rec);
        const isActive = num === currentAttempt && !rec;

        const basePts = mode === "solo-guess" ? SOLO_GUESS_POINTS[num - 1] : (GAME_CONSTANTS.DEFENSE_ATTEMPT_POINTS[num - 1] || 3) * multiplier;
        const ptsTag = mode === "solo-guess" ? `+${basePts}점` : `방어 +${basePts}점`;

        if (isLocked) {
          return `
            <div class="attempt-section is-locked">
              <div class="attempt-section-head">
                <div class="attempt-section-title">
                  <span class="badge">${num}차 시도</span>
                  <span style="font-size:0.82rem; color:var(--text-muted); font-weight:500;">${num - 1}차 전원 오답 시 열립니다</span>
                </div>
                <span class="attempt-section-meta">${ptsTag}</span>
              </div>
            </div>
          `;
        }

        const sorted = [...aHints];
        if (sortMode === "score") {
          sorted.sort((a, b) => b.score - a.score || (a.indexInTurn || 0) - (b.indexInTurn || 0));
        } else {
          sorted.sort((a, b) => (a.indexInTurn || 0) - (b.indexInTurn || 0));
        }

        const manualCount = aHints.filter((h) => !h.autoRevealed).length;
        let statusBadge = `<span class="badge badge-gold">진행 중</span>`;
        if (isDone) {
          statusBadge = rec?.winners?.length || rec?.hit
            ? `<span class="badge badge-danger">정답 적중</span>`
            : `<span class="badge badge-success">방어 성공</span>`;
        } else if (isActive && endedReason) {
          statusBadge =
            endedReason === "THRESHOLD_95"
              ? `<span class="badge badge-danger">95%+ 종료</span>`
              : `<span class="badge badge-danger">95–99% 랜덤 공개</span>`;
        }

        const rowsHtml = sorted.length
          ? sorted
              .map(
                (h, idx) => `
                  <div class="hint-row tier-${h.tier}">
                    <span class="hint-attempt-pill">#${h.indexInTurn || idx + 1}</span>
                    <div class="hint-word-col">
                      <div class="hint-word-text">
                        <span>${escapeHtml(h.word)}</span>
                        ${h.autoRevealed ? '<span class="badge badge-danger" style="padding:1px 6px; font-size:0.7rem;">95–99% 랜덤 공개</span>' : ""}
                        ${h.triggeredThreshold && !h.autoRevealed ? '<span class="badge badge-danger" style="padding:1px 6px; font-size:0.7rem;">95%+</span>' : ""}
                        ${h.axes?.cnRelLabel || h.axes?.sharedConcept ? `<span style="font-size:0.74rem; color:var(--text-muted); font-weight:500;">· ${escapeHtml(h.axes.cnRelLabel || h.axes.sharedConcept)}</span>` : ""}
                      </div>
                      <div class="hint-mini-bar">
                        <div class="hint-mini-fill bg-${h.tier}" style="width:${Math.min(100, h.score)}%;"></div>
                      </div>
                    </div>
                    <div class="hint-score-col color-${h.tier}">${h.score.toFixed(1)}%</div>
                  </div>
                `
              )
              .join("")
          : `<p class="attempt-empty-msg">아직 ${num}차 힌트가 없습니다.</p>`;

        let recapHtml = "";
        if (rec) {
          if (mode === "solo-guess" || mode === "solo-defend") {
            const label = mode === "solo-guess" ? "내 오답" : "AI 오답";
            recapHtml = `
              <div class="attempt-guess-recap">
                <div><strong>${num}차 추리 결과</strong> · ${escapeHtml(rec.summary || "")}</div>
                ${rec.guess ? `<div class="attempt-guess-chips"><span class="attempt-guess-chip">${label}: ${escapeHtml(rec.guess)}</span></div>` : ""}
              </div>
            `;
          } else if (Array.isArray(rec.submissions) && rec.submissions.length > 0) {
            const chips = rec.submissions
              .map((s) => {
                const ans = s.extraGuess ? `${s.primaryGuess || "-"} / ${s.extraGuess}` : s.primaryGuess || "-";
                return `<span class="attempt-guess-chip">${escapeHtml(s.teamName)}: ${escapeHtml(ans)}${s.isCorrect ? " ✓" : ""}</span>`;
              })
              .join("");
            const outcomeLine = rec.winners?.length
              ? `정답 적중 (${rec.winners.map((w) => escapeHtml(w.teamName)).join(", ")})`
              : `전원 오답 → 출제자 +${rec.defenderAwarded}점`;
            recapHtml = `
              <div class="attempt-guess-recap">
                <div><strong>${num}차 추리 결과</strong> · ${outcomeLine}</div>
                <div class="attempt-guess-chips">${chips}</div>
              </div>
            `;
          }
        }

        const countMeta = maxHints > 0 ? `${manualCount} / ${maxHints}개` : `${aHints.length}개`;
        return `
          <div class="attempt-section ${isActive ? "is-active" : "is-done"}">
            <div class="attempt-section-head">
              <div class="attempt-section-title">
                <span>${num}차 시도</span>
                ${statusBadge}
              </div>
              <span class="attempt-section-meta">${countMeta} · ${ptsTag}</span>
            </div>
            <div class="attempt-section-body">
              ${rowsHtml}
              ${recapHtml}
            </div>
          </div>
        `;
      })
      .join("");
  }

  _renderHintBoard() {
    const container = document.getElementById("hint-rows");
    const turn = this.game?.currentTurn;
    const hints = turn?.hints || [];
    document.getElementById("hint-board-count").textContent = `총 ${hints.length}개 힌트 · 현재 ${turn?.attempt || 1}차`;

    this.renderSeparatedHintBoard(container, {
      hints,
      currentAttempt: turn?.attempt || 1,
      attemptResults: turn?.attemptResults || [],
      maxHints: this.game?.config?.maxHintsPerAttempt || 10,
      sortMode: this.hintSortMode,
      multiplier: turn?.multiplier || 1,
      endedReason: turn?.attemptEndedReason || null,
      mode: "match",
    });
  }

  _renderGuessStageState() {
    const turn = this.game.currentTurn;
    const guessers = this.game.getGuessingTeams();
    document.getElementById("guess-phase-title").textContent = `${turn.attempt}차 정답 추리 · ${turn.defenderName} 수비`;
    document.getElementById("guess-feedback")?.classList.add("hidden");

    const container = document.getElementById("guess-team-list");
    container.innerHTML = "";

    for (const team of guessers) {
      const card = document.createElement("div");
      card.className = "guess-team-card";
      card.dataset.teamId = team.id;

      const alreadyUsedOnWord = (turn.pieceUsedTeamIds || []).includes(team.id);
      const canPiece = this.game.canTeamUsePieceOnCurrentWord(team.id);
      const pieceLabel = alreadyUsedOnWord
        ? "이번 워드 피스 사용 완료 (워드당 1개 제한)"
        : team.pieces <= 0
          ? "잔여 피스 없음"
          : "피스 1개 사용 (+2번째 답안)";

      card.innerHTML = `
        <div class="guess-team-top">
          <strong>${escapeHtml(team.name)} <span style="color:var(--text-muted); font-weight:500;">(${team.score}점 · 피스 ${team.pieces})</span></strong>
          <label class="piece-toggle">
            <input type="checkbox" class="piece-cb" ${canPiece ? "" : "disabled"} />
            <span>${pieceLabel}</span>
          </label>
        </div>
        <div class="guess-inputs-row single">
          <input type="text" class="input guess-primary" placeholder="영어 정답 1 입력" autocomplete="off" />
          <input type="text" class="input guess-extra hidden" placeholder="추가 영어 정답 2 입력" autocomplete="off" />
        </div>
      `;

      const cb = card.querySelector(".piece-cb");
      const row = card.querySelector(".guess-inputs-row");
      const extraInp = card.querySelector(".guess-extra");
      cb.addEventListener("change", () => {
        extraInp.classList.toggle("hidden", !cb.checked);
        row.classList.toggle("single", !cb.checked);
        if (cb.checked) extraInp.focus();
      });

      container.appendChild(card);
    }
  }

  _onResolveGuesses() {
    const cards = [...document.querySelectorAll("#guess-team-list .guess-team-card")];
    const fb = document.getElementById("guess-feedback");
    if (fb) fb.classList.add("hidden");

    // Validate all non-empty guesses against the English dictionary before scoring
    for (const card of cards) {
      const team = this.game.teams.find((t) => t.id === card.dataset.teamId);
      const teamLabel = team ? team.name : "플레이어";
      const primaryInp = card.querySelector(".guess-primary");
      const extraInp = card.querySelector(".guess-extra");
      const usePiece = card.querySelector(".piece-cb").checked;

      const checks = [{ inp: primaryInp, val: primaryInp.value.trim(), label: "정답 1" }];
      if (usePiece && extraInp.value.trim()) {
        checks.push({ inp: extraInp, val: extraInp.value.trim(), label: "추가 정답 2" });
      }

      for (const chk of checks) {
        if (!chk.val) continue;
        const v = this.engine.validateGuessWord(chk.val);
        if (!v.ok) {
          if (fb) {
            fb.className = "feedback-banner feedback-error";
            let html = `<div><strong>${escapeHtml(teamLabel)} ${chk.label}</strong>: ${escapeHtml(v.message)}</div>`;
            if (v.suggestions?.length) {
              html += `<div class="suggestion-chips">혹시 이 단어인가요? ${v.suggestions
                .map((s) => `<button type="button" class="chip-btn" data-fix-guess="${escapeHtml(s)}">${escapeHtml(s)}</button>`)
                .join("")}</div>`;
            }
            fb.innerHTML = html;
            fb.classList.remove("hidden");
            fb.querySelectorAll("[data-fix-guess]").forEach((btn) => {
              btn.addEventListener("click", () => {
                chk.inp.value = btn.dataset.fixGuess;
                chk.inp.focus();
                fb.classList.add("hidden");
              });
            });
          }
          chk.inp.focus();
          return;
        }
      }
    }

    const submissions = cards.map((card) => ({
      teamId: card.dataset.teamId,
      primaryGuess: card.querySelector(".guess-primary").value.trim(),
      extraGuess: card.querySelector(".guess-extra").value.trim(),
      usePiece: card.querySelector(".piece-cb").checked,
    }));

    const res = this.game.resolveGuesses(submissions);
    this._stopTimer();

    if (res.outcome === "GUESSED") {
      this.sound.playCorrect();
      const names = res.attemptSummary.winners.map((w) => `${w.teamName} (+${w.points}점)`).join(", ");
      this.showToast(`정답자 탄생! ${names}`);
    } else if (res.outcome === "DEFENDED_CONTINUE") {
      this.sound.playDefenseWin();
      this.showToast(
        `전원 오답! ${this.game.getCurrentDefender().name} 수비 성공 (+${res.attemptSummary.defenderAwarded}점) → ${res.nextAttempt}차 힌트 시작!`
      );
      this._setHintFeedback(
        `${res.attemptSummary.attempt}차 추리 방어 성공 (+${res.attemptSummary.defenderAwarded}점)! 이제 ${res.nextAttempt}차 힌트를 제시하세요.`,
        "success"
      );
    } else {
      this.sound.playDefenseWin();
      this.showToast(`3차까지 완벽 수비! ${this.game.getCurrentDefender().name} 대량 득점!`);
    }

    this._saveMatchSnapshot();
    this._renderMatchStage();
  }

  _renderTurnReviewStage() {
    const turn = this.game.currentTurn;
    const entry = turn.hiddenEntry;
    document.getElementById("stage-review").classList.remove("hidden");

    const badge = document.getElementById("review-outcome-badge");
    if (turn.winnerTeamIds.length > 0) {
      badge.className = "badge badge-success";
      badge.textContent = "정답 적중!";
    } else {
      badge.className = "badge badge-gold";
      badge.textContent = "출제자 3차 완벽 방어!";
    }

    document.getElementById("review-word").textContent = entry.word;
    document.getElementById("review-ko").textContent = entry.ko || "커스텀 영단어";
    document.getElementById("review-def").textContent = entry.def || "";

    const lastAttempt = turn.attemptResults[turn.attemptResults.length - 1];
    const summaryParts = [];
    if (turn.defenderPointsEarned > 0) {
      summaryParts.push(`${turn.defenderName} 수비 +${turn.defenderPointsEarned}점`);
    }
    if (lastAttempt && lastAttempt.winners.length > 0) {
      summaryParts.push(
        "정답: " + lastAttempt.winners.map((w) => `${w.teamName} +${w.points}점`).join(", ")
      );
    }
    document.getElementById("review-score-summary").textContent = summaryParts.join("  |  ");

    // Render 2D Semantic Constellation / Radar Map!
    document.getElementById("review-radar-container").innerHTML = renderSemanticRadarSVG(
      this.engine,
      entry.word,
      turn.hints,
      turn.topNeighbors
    );

    // Render Top-10 Common Nouns split cleanly into Synonyms vs Context Associations
    this._renderCategorizedNeighbors(
      document.getElementById("review-neighbors-grid"),
      turn.topNeighbors,
      (n) => this.tts.speak(n.word)
    );

    document.getElementById("review-attempts-log").innerHTML = turn.attemptResults
      .map((ar) => {
        const subs = ar.submissions
          .map((s) => {
            const ans = s.usedPiece ? `${s.primaryGuess || "-"} / ${s.extraGuess || "-"} (피스)` : (s.primaryGuess || "-");
            return `<span class="badge ${s.isCorrect ? "badge-success" : ""}">${escapeHtml(s.teamName)}: ${escapeHtml(ans)}</span>`;
          })
          .join(" ");
        return `<div style="display:flex; gap:8px; align-items:center; flex-wrap:wrap;"><strong>${ar.attempt}차</strong> ${subs}</div>`;
      })
      .join("");

    const isLastTurn =
      this.game.turnIndex + 1 >= this.game.teams.length &&
      this.game.round >= this.game.config.totalRounds;
    document.getElementById("btn-next-turn").textContent = isLastTurn
      ? "최종 순위 및 결과 보기 →"
      : "다음 차례로 →";
  }

  _renderCategorizedNeighbors(container, neighbors, onCardClick) {
    container.innerHTML = "";
    if (!neighbors || neighbors.length === 0) return;

    const indexed = neighbors.map((n, idx) => ({ ...n, rankIdx: idx + 1 }));
    const synonyms = indexed.filter((n) => n.relationKind === "synonym");
    const associations = indexed.filter((n) => n.relationKind !== "synonym");

    const buildGroup = (title, badgeClass, items) => {
      if (items.length === 0) return;
      const group = document.createElement("div");
      group.className = "neighbor-group";

      const header = document.createElement("div");
      header.className = "neighbor-group-header";
      header.innerHTML = `<span class="neighbor-group-badge ${badgeClass}">${title}</span><span style="font-size:0.78rem; color:var(--text-muted);">${items.length}개</span>`;
      group.appendChild(header);

      const grid = document.createElement("div");
      grid.className = "neighbors-grid";
      items.forEach((n) => {
        const card = document.createElement("button");
        card.type = "button";
        card.className = `neighbor-card speakable ${n.relationKind === "synonym" ? "kind-synonym" : "kind-association"}`;
        card.title = `${n.word} 영어 발음 듣기`;
        const antHtml = n.isAntonym ? '<span class="antonym-tag">반의어</span>' : "";
        card.innerHTML = `
          <span><span style="color:var(--text-muted); font-size:0.78rem;">#${n.rankIdx}</span> ${escapeHtml(n.word)}${antHtml} 🔊</span>
          <span class="neighbor-pct color-${n.tier}">${n.score.toFixed(1)}%</span>
        `;
        card.addEventListener("click", () => onCardClick(n));
        grid.appendChild(card);
      });
      group.appendChild(grid);
      container.appendChild(group);
    };

    buildGroup("핵심 유의어 · 비슷한 뜻", "syn", synonyms);
    buildGroup("문맥 · 장면 연상어", "assoc", associations);
  }

  _renderGameOverStage() {
    document.getElementById("stage-gameover").classList.remove("hidden");
    const board = this.game.getLeaderboard();

    document.getElementById("gameover-podium").innerHTML = board
      .map((t) => {
        const statusBadge = t.broadcastStatus
          ? `<div style="margin-top:6px;"><span class="badge ${
              t.broadcastStatus.tone === "gold"
                ? "badge-gold"
                : t.broadcastStatus.tone === "success"
                  ? "badge-success"
                  : t.broadcastStatus.tone === "danger"
                    ? "badge-danger"
                    : ""
            }">${escapeHtml(t.broadcastStatus.label)}</span></div>`
          : "";
        return `
          <div class="podium-card ${t.rank === 1 ? "rank-1" : ""}">
            <div style="font-size:0.85rem; color:var(--text-secondary); font-weight:700;">${t.rank}위</div>
            <div style="font-size:1.25rem; font-weight:700; margin:4px 0;">${escapeHtml(t.name)}</div>
            <div style="font-family:var(--font-mono); font-size:1.9rem; font-weight:700; color:var(--accent-gold-text);">${t.score}점</div>
            <div style="font-size:0.8rem; color:var(--text-muted);">잔여 피스 ${t.pieces}개</div>
            ${statusBadge}
          </div>
        `;
      })
      .join("");

    document.getElementById("gameover-recap-tbody").innerHTML = this.game.turnHistory
      .map((turn) => {
        const hints = turn.hints
          .map((h) => `${escapeHtml(h.word)} (${h.score.toFixed(1)}%${h.autoRevealed ? "*" : ""})`)
          .join(", ");
        const syns = turn.topNeighbors
          .filter((n) => n.relationKind === "synonym")
          .slice(0, 5)
          .map((n) => `<strong>${escapeHtml(n.word)}</strong> (${n.score.toFixed(1)}%)`)
          .join(", ");
        const assocs = turn.topNeighbors
          .filter((n) => n.relationKind !== "synonym")
          .slice(0, 5)
          .map((n) => `${escapeHtml(n.word)} (${n.score.toFixed(1)}%${n.isAntonym ? "·반의어" : ""})`)
          .join(", ");
        return `
          <tr>
            <td>R${turn.round}</td>
            <td>${escapeHtml(turn.defenderName)}</td>
            <td><strong>${escapeHtml(turn.hiddenEntry.word)}</strong></td>
            <td>${escapeHtml(turn.hiddenEntry.ko || "-")}</td>
            <td>${hints || "-"}</td>
            <td>${syns || "-"}</td>
            <td>${assocs || "-"}</td>
          </tr>
        `;
      })
      .join("");
  }

  /* ========================================================================
     Countdown Timer
     ======================================================================== */

  _setTimer(sec) {
    this._stopTimer();
    const numeric = Number(sec);
    this.timerUnlimited = !Number.isFinite(numeric) || numeric <= 0;
    this.timerSec = this.timerUnlimited ? 0 : Math.round(numeric);
    this._renderTimer();
  }

  _resetTimerForPhase() {
    if (!this.game) return;
    const sec = this.game.phase === "GUESS_PHASE" ? this.game.config.guessTimeSec : this.game.config.hintTimeSec;
    this._setTimer(sec);
  }

  _toggleTimer() {
    if (this.timerUnlimited) return;
    if (this.timerRunning) {
      this._stopTimer();
    } else {
      if (this.timerSec <= 0) this._resetTimerForPhase();
      if (this.timerUnlimited) return;
      this.timerRunning = true;
      document.getElementById("btn-timer-toggle").textContent = "일시정지";
      this.timerInterval = setInterval(() => {
        this.timerSec -= 1;
        this._renderTimer();
        if (this.timerSec <= 10 && this.timerSec > 0) {
          this.sound.playCountdownBeep(false);
        } else if (this.timerSec <= 0) {
          this.sound.playCountdownBeep(true);
          this._stopTimer();
          if (this.game && this.game.phase === "HINT_PHASE" && !this.game.currentTurn.attemptEndedReason) {
            const auto = this.game.triggerTimeoutAutoReveal();
            if (auto) {
              this._animateGauge(auto.word, auto.score, auto.rank || 1, auto.tier, auto.axes, true);
              this._setHintFeedback(
                `제한시간 종료! 95–99% 구간 명사 "${auto.word}" (${auto.score.toFixed(1)}%)가 랜덤 자동 공개되었습니다.`,
                "info"
              );
              this._renderHintStageState();
              this._renderHintBoard();
            }
          }
        }
      }, 1000);
    }
  }

  _stopTimer() {
    this.timerRunning = false;
    clearInterval(this.timerInterval);
    this.timerInterval = null;
    const btn = document.getElementById("btn-timer-toggle");
    if (btn) btn.textContent = "시작";
  }

  _renderTimer() {
    const el = document.getElementById("match-timer");
    if (!el) return;
    const toggleBtn = document.getElementById("btn-timer-toggle");
    const resetBtn = document.getElementById("btn-timer-reset");
    if (this.timerUnlimited) {
      el.textContent = "무제한";
      el.classList.remove("urgent");
      if (toggleBtn) toggleBtn.disabled = true;
      if (resetBtn) resetBtn.disabled = true;
    } else {
      el.textContent = formatTime(this.timerSec);
      el.classList.toggle("urgent", this.timerSec <= 15);
      if (toggleBtn) toggleBtn.disabled = false;
      if (resetBtn) resetBtn.disabled = false;
    }
  }

  /* ========================================================================
     VIEW 2: 1-Player Solo AI Practice Mode
     ======================================================================== */

  _renderSoloPackSelect() {
    const sel = document.getElementById("solo-pack-select");
    const prev = sel.value;
    sel.innerHTML = this.getAllPacks()
      .map((p) => `<option value="${escapeHtml(p.id)}">${escapeHtml(p.name)} (${p.words.length})</option>`)
      .join("");
    if (prev && [...sel.options].some((o) => o.value === prev)) {
      sel.value = prev;
    }
  }

  _getSelectedSoloPack() {
    const id = document.getElementById("solo-pack-select").value;
    return this.getAllPacks().find((p) => p.id === id) || this.builtinPacks[0];
  }

  _switchSoloSubMode(sub) {
    this.soloSubMode = sub;
    document.getElementById("solo-subtab-guess").classList.toggle("active", sub === "guess");
    document.getElementById("solo-subtab-defend").classList.toggle("active", sub === "defend");
    document.getElementById("solo-guess-panel").classList.toggle("hidden", sub !== "guess");
    document.getElementById("solo-defend-panel").classList.toggle("hidden", sub !== "defend");
  }

  _updateSoloScore(delta) {
    this.soloScore += delta;
    document.getElementById("solo-score-badge").textContent = `누적 점수: ${this.soloScore}점`;
  }

  _isSoloHsScope() {
    return Boolean(document.getElementById("solo-hs-scope")?.checked);
  }

  _getSoloPackWords(pack) {
    if (!pack || !pack.words) return [];
    if (!this._isSoloHsScope() || pack.isCustom) return pack.words;
    const filtered = pack.words.filter((w) => this.engine.isInHighSchoolScope(w.word));
    return filtered.length >= 5 ? filtered : pack.words;
  }

  _startNewSoloGuess() {
    const pack = this._getSelectedSoloPack();
    const candidates = this._getSoloPackWords(pack);
    if (!pack || candidates.length === 0) return;

    const hsScopeOnly = this._isSoloHsScope();
    const entry = candidates[Math.floor(Math.random() * candidates.length)];
    const aiDef = new AIDefender(this.engine, entry, Math.random, { nounsOnly: true, hsScopeOnly });
    const attempt1Hints = aiDef.generateAttemptHints(1);

    this.soloGuessState = {
      packName: pack.name,
      entry,
      aiDef,
      hsScopeOnly,
      attempt: 1,
      hints: [...attempt1Hints],
      attemptResults: [],
      finished: false,
    };

    document.getElementById("solo-guess-input").value = "";
    document.getElementById("solo-guess-input").disabled = false;
    document.getElementById("btn-solo-guess-submit").disabled = false;
    document.getElementById("solo-guess-feedback").classList.add("hidden");
    document.getElementById("solo-guess-review").classList.add("hidden");
    this._renderSoloGuessUI();
  }

  _renderSoloGuessUI() {
    const st = this.soloGuessState;
    if (!st) return;

    const pts = SOLO_GUESS_POINTS[st.attempt - 1] || 1;
    document.getElementById("solo-guess-attempt-badge").textContent = `${st.attempt}차 추리 (+${pts}점)`;
    document.getElementById("solo-guess-pack-badge").textContent = st.packName;

    this.renderAttemptStepper(document.getElementById("solo-guess-stepper"), {
      currentAttempt: st.attempt,
      attemptResults: st.attemptResults || [],
      mode: "solo-guess",
      finished: st.finished,
    });
    this.renderSeparatedHintBoard(document.getElementById("solo-ai-hints"), {
      hints: st.hints,
      currentAttempt: st.attempt,
      attemptResults: st.attemptResults || [],
      maxHints: 0,
      sortMode: "score",
      mode: "solo-guess",
    });
  }

  _onSoloGuessSubmit() {
    const st = this.soloGuessState;
    if (!st || st.finished) return;

    const input = document.getElementById("solo-guess-input");
    const guess = input.value.trim();
    if (!guess) return;

    const fb = document.getElementById("solo-guess-feedback");
    const check = this.engine.validateGuessWord(guess);
    if (!check.ok) {
      fb.className = "feedback-banner feedback-error";
      let html = `<div>${escapeHtml(check.message)}</div>`;
      if (check.suggestions?.length) {
        html += `<div class="suggestion-chips">혹시 이 단어인가요? ${check.suggestions
          .map((s) => `<button type="button" class="chip-btn" data-solo-suggest="${escapeHtml(s)}">${escapeHtml(s)}</button>`)
          .join("")}</div>`;
      }
      fb.innerHTML = html;
      fb.classList.remove("hidden");
      fb.querySelectorAll("[data-solo-suggest]").forEach((btn) => {
        btn.addEventListener("click", () => {
          input.value = btn.dataset.soloSuggest;
          input.focus();
        });
      });
      return;
    }

    if (this.engine.isCorrectGuess(st.entry.word, guess)) {
      const pts = SOLO_GUESS_POINTS[st.attempt - 1] || 1;
      this._updateSoloScore(pts);
      this.sound.playCorrect();
      st.attemptResults.push({ attempt: st.attempt, guess: check.word, hit: true, summary: `정답 적중 (+${pts}점)` });
      st.finished = true;
      fb.className = "feedback-banner feedback-success";
      fb.textContent = `정답입니다! "${st.entry.word}" · ${st.entry.ko || ""} (+${pts}점)`;
      fb.classList.remove("hidden");
      this._renderSoloGuessUI();
      this._showSoloGuessReview();
      return;
    }

    const sc = this.engine.scoreWords(st.entry.word, check.word, {
      nounsOnly: true,
      hsScopeOnly: Boolean(st.hsScopeOnly),
    });
    const closenessNote = ` · "${check.word}" 유사도 ${sc.score.toFixed(1)}%`;
    st.attemptResults.push({
      attempt: st.attempt,
      guess: check.word,
      hit: false,
      summary: `오답 (유사도 ${sc.score.toFixed(1)}%)`,
    });

    if (st.attempt < 3) {
      st.attempt += 1;
      const more = st.aiDef.generateAttemptHints(st.attempt);
      st.hints.push(...more);
      input.value = "";
      fb.className = "feedback-banner feedback-error";
      fb.textContent = `오답입니다${closenessNote}. AI가 ${st.attempt}차 추가 힌트를 공개했습니다.`;
      fb.classList.remove("hidden");
      this._renderSoloGuessUI();
      input.focus();
    } else {
      st.finished = true;
      fb.className = "feedback-banner feedback-error";
      fb.textContent = `3차 종료! 정답은 "${st.entry.word}" · ${st.entry.ko || ""}였습니다${closenessNote}.`;
      fb.classList.remove("hidden");
      this._renderSoloGuessUI();
      this._showSoloGuessReview();
    }
  }

  _showSoloGuessReview() {
    const st = this.soloGuessState;
    document.getElementById("solo-guess-input").disabled = true;
    document.getElementById("btn-solo-guess-submit").disabled = true;

    const top8 = this.engine.getTopNeighbors(st.entry.word, 8, null, {
      nounsOnly: true,
      hsScopeOnly: Boolean(st.hsScopeOnly),
    });
    const rev = document.getElementById("solo-guess-review");
    rev.innerHTML = `
      <div class="reveal-banner" style="padding:18px; margin-bottom:12px;">
        <div style="display:flex; align-items:center; justify-content:center; gap:10px;">
          <div class="reveal-word" style="font-size:1.9rem;">${escapeHtml(st.entry.word)}</div>
          <button type="button" class="tts-btn" id="btn-solo-speak-ans">🔊 발음</button>
        </div>
        <div class="reveal-ko" style="font-size:1rem;">${escapeHtml(st.entry.ko || "")}</div>
        <div class="reveal-def" style="margin-bottom:0; font-size:0.88rem;">${escapeHtml(st.entry.def || "")}</div>
      </div>
      <div class="neighbor-split-wrap" id="solo-review-neighbors"></div>
    `;
    rev.querySelector("#btn-solo-speak-ans").addEventListener("click", () => this.tts.speak(st.entry.word));
    this._renderCategorizedNeighbors(
      rev.querySelector("#solo-review-neighbors"),
      top8,
      (n) => this.tts.speak(n.word)
    );
    rev.classList.remove("hidden");
  }

  /* Solo Mode B: Defend against Algorithmic Vector Solver AI */

  _renderSoloDefendEnvelope() {
    const pack = this._getSelectedSoloPack();
    const candidates = this._getSoloPackWords(pack);
    if (!pack || candidates.length === 0) return;

    document.getElementById("solo-defend-pick").classList.remove("hidden");
    document.getElementById("solo-defend-play").classList.add("hidden");

    const envelope = shuffleArray(candidates).slice(0, 5);
    const container = document.getElementById("solo-defend-envelope");
    container.innerHTML = "";

    for (const entry of envelope) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "envelope-card";
      btn.innerHTML = `
        <div class="envelope-word">${escapeHtml(entry.word)}</div>
        <div class="envelope-ko">${escapeHtml(entry.ko || "")}</div>
        <div class="envelope-def">${escapeHtml(entry.def || "")}</div>
      `;
      btn.addEventListener("click", () => this._startSoloDefend(entry));
      container.appendChild(btn);
    }
  }

  _startSoloDefend(entry) {
    this.aiSolver.reset();
    this.soloDefendState = {
      entry,
      hsScopeOnly: this._isSoloHsScope(),
      attempt: 1,
      hints: [],
      attemptResults: [],
      attemptHintCount: 0,
      finished: false,
    };

    document.getElementById("solo-defend-pick").classList.add("hidden");
    document.getElementById("solo-defend-play").classList.remove("hidden");
    document.getElementById("solo-my-word").textContent = `${entry.word}${entry.ko ? ` (${entry.ko})` : ""}`;
    document.getElementById("solo-defend-input").value = "";
    document.getElementById("solo-defend-input").disabled = false;
    document.getElementById("btn-solo-defend-submit").disabled = false;
    document.getElementById("solo-defend-feedback").classList.add("hidden");
    document.getElementById("solo-ai-deduction-box").classList.add("hidden");
    this._renderSoloDefendUI();
  }

  _renderSoloDefendUI() {
    const st = this.soloDefendState;
    if (!st) return;

    const rem = Math.max(0, SOLO_DEFEND_MAX_HINTS - st.attemptHintCount);
    document.getElementById("solo-defend-attempt-badge").textContent = `${st.attempt}차 수비 (남은 힌트 ${rem})`;
    document.getElementById("solo-defend-status").textContent = st.finished
      ? "수비 게임이 종료되었습니다. '다른 단어로'를 눌러 새 라운드를 시작하세요."
      : `명사 힌트 ${rem}개 안에 95.0% 이상을 채우거나 ${SOLO_DEFEND_MAX_HINTS}개를 소진하면 95–99% 단어가 랜덤 공개된 뒤 AI가 추리합니다.`;

    this.renderAttemptStepper(document.getElementById("solo-defend-stepper"), {
      currentAttempt: st.attempt,
      attemptResults: st.attemptResults || [],
      mode: "solo-defend",
      finished: st.finished,
    });
    this.renderSeparatedHintBoard(document.getElementById("solo-defend-hints"), {
      hints: st.hints,
      currentAttempt: st.attempt,
      attemptResults: st.attemptResults || [],
      maxHints: SOLO_DEFEND_MAX_HINTS,
      sortMode: "score",
      mode: "solo-defend",
    });
  }

  _onSoloDefendSubmit() {
    const st = this.soloDefendState;
    if (!st || st.finished) return;

    const input = document.getElementById("solo-defend-input");
    const raw = input.value.trim();
    if (!raw) return;

    const res = this.engine.evaluateHint(st.entry.word, raw, {
      blockRootCheat: false,
      nounsOnly: true,
      hsScopeOnly: Boolean(st.hsScopeOnly),
      allowExtendedInput: true,
      usedHints: st.hints.map((h) => h.word),
    });

    const fb = document.getElementById("solo-defend-feedback");
    if (!res.ok) {
      fb.className = "feedback-banner feedback-error";
      fb.textContent = res.message + (res.suggestions?.length ? ` (추천: ${res.suggestions.join(", ")})` : "");
      fb.classList.remove("hidden");
      return;
    }

    input.value = "";
    fb.classList.add("hidden");

    st.hints.push({
      attempt: st.attempt,
      word: res.word,
      score: res.score,
      tier: res.tier,
      autoRevealed: false,
    });
    st.attemptHintCount += 1;
    this.sound.playReveal(res.score);

    let triggerAI = false;
    if (res.triggeredThreshold) {
      triggerAI = true;
    } else if (st.attemptHintCount >= SOLO_DEFEND_MAX_HINTS) {
      const usedSet = new Set(st.hints.map((h) => h.word));
      const topPool = this.engine.getTopNeighbors(st.entry.word, 16, usedSet, {
        nounsOnly: true,
        hsScopeOnly: Boolean(st.hsScopeOnly),
      });
      const band95 = topPool.filter((n) => n.score >= 95.0 && n.score <= 99.4);
      const pool = band95.length > 0 ? band95 : topPool.slice(0, 1);
      const picked = pool[Math.floor(Math.random() * pool.length)] || topPool[0];
      if (picked) {
        st.hints.push({
          attempt: st.attempt,
          word: picked.word,
          score: picked.score,
          tier: picked.tier,
          autoRevealed: true,
        });
      }
      triggerAI = true;
    }

    if (triggerAI) {
      this._runSoloAISolverGuess();
    }
    this._renderSoloDefendUI();
  }

  _runSoloAISolverGuess() {
    const st = this.soloDefendState;
    const result = this.aiSolver.deduce(st.hints, {
      blockRootCheat: false,
      nounsOnly: true,
      hsScopeOnly: Boolean(st.hsScopeOnly),
      topK: 4,
    });
    const aiHit = result.guess && this.engine.isCorrectGuess(st.entry.word, result.guess);

    const box = document.getElementById("solo-ai-deduction-box");
    box.classList.remove("hidden");

    const candChips = result.topCandidates
      .map((c, idx) => `<span class="badge ${idx === 0 ? "badge-gold" : ""}">#${idx + 1} ${escapeHtml(c.word)} (${c.confidence}%)</span>`)
      .join(" ");

    if (aiHit) {
      st.attemptResults.push({
        attempt: st.attempt,
        guess: result.guess,
        hit: true,
        summary: "AI 정답 적중",
      });
      st.finished = true;
      document.getElementById("solo-defend-input").disabled = true;
      document.getElementById("btn-solo-defend-submit").disabled = true;
      this.sound.playThresholdAlert();
      box.innerHTML = `
        <div class="ai-thought-box">
          <div style="margin-bottom:6px;"><span class="badge badge-danger">AI 정답 적중!</span> <strong>AI 최종 추리: "${escapeHtml(result.guess)}"</strong></div>
          <p style="margin:0 0 8px; color:var(--text-secondary);">${escapeHtml(result.reasoning)}</p>
          <div style="display:flex; gap:6px; flex-wrap:wrap;">${candChips}</div>
        </div>
      `;
    } else {
      const earned = GAME_CONSTANTS.DEFENSE_ATTEMPT_POINTS[st.attempt - 1] || 3;
      this._updateSoloScore(earned);
      this.sound.playDefenseWin();
      st.attemptResults.push({
        attempt: st.attempt,
        guess: result.guess || "-",
        hit: false,
        defenderAwarded: earned,
        summary: `수비 성공 (+${earned}점)`,
      });

      if (st.attempt < 3) {
        const curAttempt = st.attempt;
        st.attempt += 1;
        st.attemptHintCount = 0;
        box.innerHTML = `
          <div class="ai-thought-box">
            <div style="margin-bottom:6px;"><span class="badge badge-success">${curAttempt}차 수비 성공 (+${earned}점)!</span> <strong>AI 오답: "${escapeHtml(result.guess || "-")}"</strong></div>
            <p style="margin:0 0 8px; color:var(--text-secondary);">${escapeHtml(result.reasoning)}</p>
            <div style="display:flex; gap:6px; flex-wrap:wrap;">${candChips}</div>
          </div>
        `;
      } else {
        st.finished = true;
        document.getElementById("solo-defend-input").disabled = true;
        document.getElementById("btn-solo-defend-submit").disabled = true;
        box.innerHTML = `
          <div class="ai-thought-box">
            <div style="margin-bottom:6px;"><span class="badge badge-gold">3차 완벽 수비 성공 (+${earned}점)!</span> <strong>AI 최종 오답: "${escapeHtml(result.guess || "-")}"</strong></div>
            <p style="margin:0 0 8px; color:var(--text-secondary);">${escapeHtml(result.reasoning)}</p>
            <div style="display:flex; gap:6px; flex-wrap:wrap;">${candChips}</div>
          </div>
        `;
      }
    }
  }

  /* ========================================================================
     VIEW 3: Teacher Custom Word Bank Studio & 3-Axis Sandbox
     ======================================================================== */

  _renderStudioUI() {
    this._renderSavedCustomPacks();

    const sel = document.getElementById("studio-builtin-select");
    sel.innerHTML = this.builtinPacks
      .map((p) => `<option value="${escapeHtml(p.id)}">${escapeHtml(p.name)} (${p.words.length})</option>`)
      .join("");
    this._renderStudioBuiltinChips();
  }

  _renderStudioBuiltinChips() {
    const id = document.getElementById("studio-builtin-select").value;
    const pack = this.builtinPacks.find((p) => p.id === id) || this.builtinPacks[0];
    if (!pack) return;

    const cloud = document.getElementById("studio-builtin-chips");
    cloud.innerHTML = "";
    for (const entry of pack.words) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "word-chip clickable";
      const inHs = this.engine?.ready && this.engine.isInHighSchoolScope(entry.word);
      btn.innerHTML = `${escapeHtml(entry.word)} (${escapeHtml(entry.ko)}) ${inHs ? "" : '<small style="color:var(--text-muted); font-size:0.72rem;">· 확장</small>'}`;
      btn.addEventListener("click", () => {
        this.tts.speak(entry.word);
        document.getElementById("sandbox-word-a").value = entry.word;
        const nounsOnly = document.getElementById("sandbox-nouns-only").checked;
        const hsScopeOnly = document.getElementById("sandbox-hs-scope").checked;
        const top1 = this.engine.getTopNeighbors(entry.word, 1, null, { nounsOnly, hsScopeOnly })[0];
        if (top1) document.getElementById("sandbox-word-b").value = top1.word;
        this._runSandbox();
      });
      cloud.appendChild(btn);
    }
  }

  _runSandbox() {
    const rawA = document.getElementById("sandbox-word-a").value.trim();
    const rawB = document.getElementById("sandbox-word-b").value.trim();
    const nounsOnly = document.getElementById("sandbox-nouns-only").checked;
    const hsScopeOnly = document.getElementById("sandbox-hs-scope").checked;
    const out = document.getElementById("sandbox-output");
    const axesEl = document.getElementById("sandbox-axes");
    const top10El = document.getElementById("sandbox-top10");

    const resA = this.engine.resolveWord(rawA, { preferSingular: true });
    const resB = this.engine.resolveWord(rawB, { preferSingular: true });

    if (!resA.found) {
      out.className = "feedback-banner feedback-error";
      out.textContent = `"${rawA}"은(는) 사전에 없습니다.` + (resA.suggestions.length ? ` 추천: ${resA.suggestions.join(", ")}` : "");
      axesEl.innerHTML = "";
      top10El.innerHTML = "";
      return;
    }

    const top10 = this.engine.getTopNeighbors(resA.word, 10, null, { nounsOnly, hsScopeOnly });
    this._renderCategorizedNeighbors(top10El, top10, (n) => {
      this.tts.speak(n.word);
      document.getElementById("sandbox-word-b").value = n.word;
      this._runSandbox();
    });

    if (!resB.found) {
      out.className = "feedback-banner feedback-error";
      out.textContent = `"${rawB}"은(는) 사전에 없습니다.` + (resB.suggestions.length ? ` 추천: ${resB.suggestions.join(", ")}` : "");
      axesEl.innerHTML = "";
      return;
    }

    const sc = this.engine.scoreWords(resA.word, resB.word, { nounsOnly, hsScopeOnly });
    const notNounWarn = nounsOnly && !this.engine.isNoun(resB.word);
    const properWarn = nounsOnly && this.engine.isProperNoun(resB.word);
    const hsWarn = hsScopeOnly && !this.engine.isInHighSchoolScope(resB.word);

    out.className = `feedback-banner ${sc.score >= 95 ? "feedback-success" : "feedback-info"}`;
    out.innerHTML = `
      <strong>${escapeHtml(resA.word)} ↔ ${escapeHtml(resB.word)}</strong>
      <strong style="font-family:var(--font-mono); font-size:1.15rem; margin-left:6px;">${sc.score.toFixed(1)}%</strong>
      <span style="color:var(--text-secondary); margin-left:6px;">#${sc.rank.toLocaleString()}위 · ${escapeHtml(sc.pos.primaryLabel)}</span>
      ${notNounWarn ? ' · <span class="badge badge-danger" style="padding:1px 6px;">명사만 가능</span>' : ""}
      ${properWarn ? ' · <span class="badge badge-danger" style="padding:1px 6px;">고유명사 제외</span>' : ""}
    `;

    const ax = sc.axes;
    axesEl.innerHTML = `
      <div class="axes-bars" style="margin-bottom:6px;">
        <div class="axis-card">
          <div class="axis-head"><span>의미</span><strong>${ax.semantic}%</strong></div>
          <div class="axis-track"><div class="axis-fill" style="width:${ax.semantic}%"></div></div>
        </div>
        <div class="axis-card">
          <div class="axis-head"><span>문맥</span><strong>${ax.context}%</strong></div>
          <div class="axis-track"><div class="axis-fill" style="width:${ax.context}%"></div></div>
        </div>
        <div class="axis-card">
          <div class="axis-head"><span>관계</span><strong>${ax.relational}%</strong></div>
          <div class="axis-track"><div class="axis-fill" style="width:${ax.relational}%"></div></div>
        </div>
      </div>
      <div class="axes-summary">${escapeHtml(ax.summary)}</div>
    `;
  }

  _onStudioValidate() {
    const raw = document.getElementById("studio-raw-words").value;
    const res = validateCustomWords(this.engine, raw);
    this.lastStudioValidation = res;

    const canSave = res.valid.length >= 5;
    document.getElementById("btn-studio-save").disabled = !canSave;
    document.getElementById("btn-studio-share-url").disabled = !canSave;
    document.getElementById("btn-studio-export-json").disabled = !canSave;

    const box = document.getElementById("studio-validation-result");
    box.classList.remove("hidden");

    const hsInCount = res.valid.filter((w) => w.inHsScope).length;
    const invalidHtml = res.invalid.length
      ? `<div class="feedback-banner feedback-error" style="margin-top:10px;">
           <strong>사전에 없는 단어 (${res.invalid.length}개):</strong><br/>
           ${res.invalid
             .map(
               (inv) =>
                 `• ${escapeHtml(inv.raw)}${inv.suggestions.length ? ` → 추천: ${inv.suggestions.map(escapeHtml).join(", ")}` : ""}`
             )
             .join("<br/>")}
         </div>`
      : "";

    box.innerHTML = `
      <div class="feedback-banner ${canSave ? "feedback-success" : "feedback-info"}">
        검증 완료: <strong>유효 단어 ${res.valid.length}개</strong> (고교 표준 ${hsInCount}개 · 확장 ${res.valid.length - hsInCount}개)${res.duplicates.length ? ` · 중복 제외 ${res.duplicates.length}개` : ""}
        ${canSave ? " — 저장하거나 URL로 바로 공유할 수 있습니다!" : " — 봉투 구성을 위해 최소 5개 이상 입력해 주세요."}
      </div>
      <div class="word-chip-cloud">
        ${res.valid
          .map((w) => {
            const pos = this.engine.getPosInfo(w.word);
            const scopeTag = w.inHsScope ? "고교표준" : "확장";
            return `<span class="word-chip">${escapeHtml(w.word)}${w.ko ? ` (${escapeHtml(w.ko)})` : ""} <small style="color:var(--text-muted)">${escapeHtml(pos.primaryLabel)} · ${scopeTag}</small></span>`;
          })
          .join("")}
      </div>
      ${invalidHtml}
    `;
  }

  _buildCurrentStudioPack() {
    if (!this.lastStudioValidation || this.lastStudioValidation.valid.length < 5) return null;
    const name =
      document.getElementById("studio-pack-name").value.trim() ||
      `우리 반 단어장 (${new Date().toLocaleDateString("ko-KR")})`;
    return {
      id: `custom_${Date.now()}`,
      name,
      nameEn: "Custom Classroom Pack",
      difficulty: "교사 커스텀",
      description: `직접 만든 커스텀 단어장 (${this.lastStudioValidation.valid.length}개)`,
      isCustom: true,
      words: this.lastStudioValidation.valid,
    };
  }

  _onStudioSave() {
    const pack = this._buildCurrentStudioPack();
    if (!pack) return;
    this.customPacks.unshift(pack);
    saveCustomPacks(this.customPacks);
    this._rebuildWordLookup();
    this.selectedPackIds.add(pack.id);
    this._renderSavedCustomPacks();
    this._renderSetupPacks();
    this._updateSetupSummary();
    this._renderSoloPackSelect();
    this.onlineUI?.refreshPackList();
    this.showToast(`"${pack.name}" 단어장을 저장했습니다.`);
  }

  async _onStudioShareUrl() {
    const pack = this._buildCurrentStudioPack();
    if (!pack) return;
    const hash = encodePackToShareHash(pack);
    const shareUrl = `${window.location.origin}${window.location.pathname}${hash}`;
    try {
      await navigator.clipboard.writeText(shareUrl);
      this.showToast("공유 URL이 복사되었습니다! 교실 PC에서 열면 단어장이 자동 로드됩니다.");
    } catch {
      window.prompt("아래 공유 URL을 복사하세요:", shareUrl);
    }
  }

  _onStudioExportJson() {
    const pack = this._buildCurrentStudioPack();
    if (!pack) return;
    const blob = new Blob([JSON.stringify(pack, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${pack.name.replace(/[^\w가-힣-]+/g, "_")}.json`;
    a.click();
    URL.revokeObjectURL(url);
  }

  async _onStudioImportJson(e) {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const text = await file.text();
      const parsed = JSON.parse(text);
      if (!parsed || !Array.isArray(parsed.words)) throw new Error("올바른 단어장 JSON 형식이 아닙니다.");
      const rawLines = parsed.words.map((w) => (w.ko ? `${w.word} - ${w.ko}` : w.word)).join("\n");
      document.getElementById("studio-pack-name").value = parsed.name || file.name.replace(/\.json$/i, "");
      document.getElementById("studio-raw-words").value = rawLines;
      this._onStudioValidate();
      this.showToast("JSON 단어장을 불러왔습니다. '단어장 저장'을 눌러 추가하세요!");
    } catch (err) {
      this.showToast(`JSON 불러오기 실패: ${err.message}`);
    } finally {
      e.target.value = "";
    }
  }

  _renderSavedCustomPacks() {
    const container = document.getElementById("studio-saved-list");
    if (this.customPacks.length === 0) {
      container.innerHTML = `<p style="color:var(--text-muted); font-size:0.88rem; margin:0;">아직 저장된 커스텀 단어장이 없습니다.</p>`;
      return;
    }

    container.innerHTML = "";
    for (const pack of this.customPacks) {
      const row = document.createElement("div");
      row.className = "summary-stat";
      row.innerHTML = `
        <div>
          <strong>${escapeHtml(pack.name)}</strong>
          <span style="color:var(--text-muted); font-size:0.82rem; margin-left:6px;">${pack.words.length}개</span>
        </div>
        <div style="display:flex; gap:6px;">
          <button type="button" class="btn btn-sm" data-share>URL 복사</button>
          <button type="button" class="btn btn-sm btn-danger" data-delete>삭제</button>
        </div>
      `;
      row.querySelector("[data-share]").addEventListener("click", async () => {
        const shareUrl = `${window.location.origin}${window.location.pathname}${encodePackToShareHash(pack)}`;
        try {
          await navigator.clipboard.writeText(shareUrl);
          this.showToast(`"${pack.name}" 공유 URL이 복사되었습니다!`);
        } catch {
          window.prompt("공유 URL:", shareUrl);
        }
      });
      row.querySelector("[data-delete]").addEventListener("click", () => {
        this.customPacks = this.customPacks.filter((p) => p.id !== pack.id);
        this.selectedPackIds.delete(pack.id);
        saveCustomPacks(this.customPacks);
        this._rebuildWordLookup();
        this._renderSavedCustomPacks();
        this._renderSetupPacks();
        this._updateSetupSummary();
        this._renderSoloPackSelect();
        this.onlineUI?.refreshPackList();
        this.showToast("단어장을 삭제했습니다.");
      });
      container.appendChild(row);
    }
  }
}

const app = new AppController();
app.init();
