/**
 * Online Multiplayer Room UI Controller (Phone & Classroom TV)
 * Connects #view-online DOM with OnlineRoomManager (WebRTC P2P).
 */

import {
  DEFAULT_PACK_IDS,
  findMatchingPackPresetId,
  formatDurationKo,
  PACK_PRESETS,
  parseDurationInput,
} from "./game-rules.js";
import { normalizeRoomCode, OnlineRoomManager } from "./multiplayer.js";
import { generateQRSvg } from "./qr-svg.js";
import { renderSemanticRadarSVG } from "./radar-map.js";

const NICK_STORAGE_KEY = "ehw_online_nickname";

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

export class OnlineRoomUI {
  constructor(app) {
    this.app = app;
    this.codeMasked = false;
    this.lastAnimatedHintKey = "";
    this.gaugeAnimId = null;

    this.room = new OnlineRoomManager(app.engine, {
      getWordPool: (packIds, hsScopeOnly) => this._collectWordPool(packIds, hsScopeOnly),
      onStateChange: (state) => this._onStateChange(state),
      onEvent: (evt) => this._onActionFeedback(evt),
      onError: (msg) => {
        this.app.showToast(msg);
      },
    });
  }

  init() {
    this._loadSavedNickname();
    this._bindEvents();
    this._renderHostPackList();
    this._checkInviteUrlParam();
  }

  refreshPackList() {
    this._renderHostPackList();
  }

  _loadSavedNickname() {
    const inp = document.getElementById("online-nickname");
    if (!inp) return;
    try {
      const saved = localStorage.getItem(NICK_STORAGE_KEY);
      if (saved) inp.value = saved;
    } catch {
      // ignore
    }
  }

  _saveNickname(name) {
    try {
      if (name) localStorage.setItem(NICK_STORAGE_KEY, name);
    } catch {
      // ignore
    }
  }

  _checkInviteUrlParam() {
    const params = new URLSearchParams(window.location.search);
    const roomParam = normalizeRoomCode(params.get("room") || "");
    if (roomParam.length >= 4) {
      this.app._switchView("online");
      const codeInput = document.getElementById("online-room-code-input");
      if (codeInput) codeInput.value = roomParam;
      const nickInput = document.getElementById("online-nickname");
      if (nickInput && !nickInput.value.trim()) {
        nickInput.focus();
      } else if (codeInput) {
        document.getElementById("btn-online-join")?.focus();
      }
      this.app.showToast(`초대받은 방 코드 ${roomParam}이(가) 입력되었습니다. 닉네임을 입력하고 입장하세요.`);
    }
  }

  _collectWordPool(packIds, hsScopeOnly) {
    const idSet = new Set(packIds || []);
    const pool = [];
    for (const pack of this.app.getAllPacks()) {
      if (!idSet.has(pack.id)) continue;
      for (const w of pack.words) {
        if (hsScopeOnly && !pack.isCustom && this.app.engine?.ready && !this.app.engine.isInHighSchoolScope(w.word)) {
          continue;
        }
        pool.push({ ...w, packName: pack.name });
      }
    }
    return pool;
  }

  _getEnteredNickname() {
    const inp = document.getElementById("online-nickname");
    const raw = (inp?.value || "").trim();
    if (raw) {
      this._saveNickname(raw);
      return raw;
    }
    const fallback = `플레이어${Math.floor(100 + Math.random() * 900)}`;
    if (inp) inp.value = fallback;
    this._saveNickname(fallback);
    return fallback;
  }

  _setEntryError(msg) {
    const el = document.getElementById("online-entry-error");
    if (!el) return;
    if (!msg) {
      el.classList.add("hidden");
      return;
    }
    el.textContent = msg;
    el.classList.remove("hidden");
  }

  _bindEvents() {
    document.getElementById("online-room-code-input")?.addEventListener("input", (e) => {
      e.target.value = normalizeRoomCode(e.target.value);
    });

    document.getElementById("btn-online-create")?.addEventListener("click", async () => {
      this._setEntryError("");
      const btn = document.getElementById("btn-online-create");
      const nick = this._getEnteredNickname();
      const spectatorMode = Boolean(document.getElementById("online-spectator-mode")?.checked);
      btn.disabled = true;
      btn.textContent = "방 만드는 중...";
      try {
        await this.room.createRoom(nick, {
          spectatorMode,
          settings: this._readHostSettingsFromUI(),
        });
        this.codeMasked = false;
        this.lastAnimatedHintKey = "";
        this._updateUrlRoomParam(this.room.roomCode);
        this.app.showToast(`방 ${this.room.roomCode}이(가) 생성되었습니다.`);
      } catch (err) {
        this._setEntryError(err.message || "방을 만들지 못했습니다.");
      } finally {
        btn.disabled = false;
        btn.textContent = "+ 방 만들기";
      }
    });

    document.getElementById("online-join-form")?.addEventListener("submit", async (e) => {
      e.preventDefault();
      this._setEntryError("");
      const code = normalizeRoomCode(document.getElementById("online-room-code-input")?.value || "");
      const nick = this._getEnteredNickname();
      const btn = document.getElementById("btn-online-join");
      btn.disabled = true;
      btn.textContent = "입장 중...";
      try {
        await this.room.joinRoom(code, nick);
        this.lastAnimatedHintKey = "";
        this._updateUrlRoomParam(code);
        this.app.showToast(`방 ${code}에 입장했습니다.`);
      } catch (err) {
        this._setEntryError(err.message || "방에 입장하지 못했습니다.");
      } finally {
        btn.disabled = false;
        btn.textContent = "입장하기";
      }
    });

    // Lobby controls
    document.getElementById("btn-online-mask-code")?.addEventListener("click", () => {
      this.codeMasked = !this.codeMasked;
      const btn = document.getElementById("btn-online-mask-code");
      const codeEl = document.getElementById("online-lobby-code");
      if (btn) btn.textContent = this.codeMasked ? "코드 보기" : "코드 숨기기";
      if (codeEl) codeEl.textContent = this.codeMasked ? "••••" : this.room.roomCode;
    });

    document.getElementById("btn-online-copy-code")?.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(this.room.roomCode);
        this.app.showToast(`방 코드 ${this.room.roomCode} 복사 완료`);
      } catch {
        window.prompt("방 코드:", this.room.roomCode);
      }
    });

    document.getElementById("btn-online-copy-link")?.addEventListener("click", async () => {
      const inviteUrl = `${window.location.origin}${window.location.pathname}?room=${this.room.roomCode}`;
      try {
        await navigator.clipboard.writeText(inviteUrl);
        this.app.showToast("초대 링크가 복사되었습니다.");
      } catch {
        window.prompt("초대 링크:", inviteUrl);
      }
    });

    document.getElementById("btn-online-toggle-qr")?.addEventListener("click", () => {
      const box = document.getElementById("online-lobby-qr-box");
      if (!box) return;
      const willShow = box.classList.contains("hidden");
      box.classList.toggle("hidden", !willShow);
      if (willShow && this.room.roomCode) {
        const inviteUrl = `${window.location.origin}${window.location.pathname}?room=${this.room.roomCode}`;
        const qrEl = document.getElementById("online-lobby-qr");
        if (qrEl) {
          try {
            qrEl.innerHTML = generateQRSvg(inviteUrl);
          } catch {
            qrEl.textContent = inviteUrl;
          }
        }
      }
    });

    const leaveRoom = () => {
      this.room.destroy();
      this._updateUrlRoomParam("");
      this._onStateChange(null);
      this.app.showToast("방에서 나왔습니다.");
    };
    document.getElementById("btn-online-leave-lobby")?.addEventListener("click", leaveRoom);
    document.getElementById("btn-online-leave-match")?.addEventListener("click", leaveRoom);

    document.getElementById("btn-online-add-bot")?.addEventListener("click", () => {
      this.room.addBot();
    });

    document.getElementById("btn-online-start")?.addEventListener("click", () => {
      const errEl = document.getElementById("online-lobby-error");
      const hintParsed = parseDurationInput(document.getElementById("online-cfg-hint-sec")?.value, 180);
      const guessParsed = parseDurationInput(document.getElementById("online-cfg-guess-sec")?.value, 60);
      if (!hintParsed.ok || !guessParsed.ok) {
        if (errEl) {
          errEl.textContent = !hintParsed.ok
            ? `힌트 제한시간 형식을 확인해 주세요. (${hintParsed.error})`
            : `추리 제한시간 형식을 확인해 주세요. (${guessParsed.error})`;
          errEl.classList.remove("hidden");
        }
        return;
      }
      this.room.updateSettings(this._readHostSettingsFromUI());
      const res = this.room.startGame();
      if (!res.ok) {
        if (errEl) {
          errEl.textContent = res.message;
          errEl.classList.remove("hidden");
        }
      } else if (errEl) {
        errEl.classList.add("hidden");
      }
    });

    document.getElementById("btn-online-back-lobby")?.addEventListener("click", () => {
      this.room.backToLobby();
    });
    document.getElementById("btn-online-play-again")?.addEventListener("click", () => {
      this.room.backToLobby();
    });
    document.getElementById("btn-online-print-recap")?.addEventListener("click", () => {
      window.print();
    });

    // Host settings sync
    ["online-cfg-rounds", "online-cfg-hints", "online-cfg-hs-scope"].forEach((id) => {
      document.getElementById(id)?.addEventListener("change", () => {
        this.room.updateSettings(this._readHostSettingsFromUI());
        if (id === "online-cfg-hs-scope") {
          this._renderHostPackList();
        }
      });
    });

    ["online-cfg-hint-sec", "online-cfg-guess-sec"].forEach((id) => {
      const el = document.getElementById(id);
      if (!el) return;
      const syncDur = () => {
        this._updateOnlineDurationPreviews();
        this.room.updateSettings(this._readHostSettingsFromUI());
      };
      el.addEventListener("input", syncDur);
      el.addEventListener("change", syncDur);
    });

    // Match actions
    document.getElementById("btn-online-speak-secret")?.addEventListener("click", () => {
      const w = document.getElementById("online-my-secret-word")?.textContent;
      if (w) this.app.tts.speak(w);
    });
    document.getElementById("btn-online-speak-review")?.addEventListener("click", () => {
      const w = document.getElementById("online-review-word")?.textContent;
      if (w) this.app.tts.speak(w);
    });

    document.getElementById("online-hint-form")?.addEventListener("submit", (e) => {
      e.preventDefault();
      const input = document.getElementById("online-hint-input");
      const word = (input?.value || "").trim();
      if (!word) return;
      document.getElementById("online-hint-feedback")?.classList.add("hidden");
      this.room.sendAction({ type: "SUBMIT_HINT", word });
      if (input) {
        input.value = "";
        input.focus();
      }
    });

    document.getElementById("btn-online-early-guess")?.addEventListener("click", () => {
      this.room.sendAction({ type: "EARLY_GUESS" });
    });

    document.getElementById("online-use-piece")?.addEventListener("change", (e) => {
      const checked = e.target.checked;
      document.getElementById("online-guess-extra")?.classList.toggle("hidden", !checked);
      document.getElementById("online-guess-inputs-row")?.classList.toggle("single", !checked);
      if (checked) document.getElementById("online-guess-extra")?.focus();
    });

    document.getElementById("online-guess-form")?.addEventListener("submit", (e) => {
      e.preventDefault();
      const g1 = (document.getElementById("online-guess-primary")?.value || "").trim();
      const g2 = (document.getElementById("online-guess-extra")?.value || "").trim();
      const usePiece = Boolean(document.getElementById("online-use-piece")?.checked);
      if (!g1) return;
      this.room.sendAction({ type: "SUBMIT_GUESS", primaryGuess: g1, extraGuess: g2, usePiece });
    });

    document.getElementById("btn-online-force-resolve")?.addEventListener("click", () => {
      this.room.sendAction({ type: "FORCE_RESOLVE_GUESSES" });
    });

    document.getElementById("btn-online-next-turn")?.addEventListener("click", () => {
      this.room.sendAction({ type: "NEXT_TURN" });
    });
  }

  _updateUrlRoomParam(code) {
    try {
      const url = new URL(window.location.href);
      if (code) {
        url.searchParams.set("room", code);
      } else {
        url.searchParams.delete("room");
      }
      history.replaceState(null, "", url.pathname + url.search + url.hash);
    } catch {
      // ignore
    }
  }

  _updateOnlineDurationPreviews() {
    const pairs = [
      ["online-cfg-hint-sec", "online-hint-sec-preview", 180],
      ["online-cfg-guess-sec", "online-guess-sec-preview", 60],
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

  _readHostSettingsFromUI() {
    const selectedPacks = [];
    document.querySelectorAll("#online-pack-list input[type=checkbox]:checked").forEach((cb) => {
      selectedPacks.push(cb.value);
    });
    const hintParsed = parseDurationInput(document.getElementById("online-cfg-hint-sec")?.value, 180);
    const guessParsed = parseDurationInput(document.getElementById("online-cfg-guess-sec")?.value, 60);
    return {
      packIds: selectedPacks.length ? selectedPacks : [...DEFAULT_PACK_IDS],
      totalRounds: Number(document.getElementById("online-cfg-rounds")?.value || 2),
      maxHintsPerAttempt: Number(document.getElementById("online-cfg-hints")?.value || 10),
      hintTimeSec: hintParsed.seconds,
      guessTimeSec: guessParsed.seconds,
      hsScopeOnly: Boolean(document.getElementById("online-cfg-hs-scope")?.checked ?? true),
    };
  }

  _countPresetWords(packIds, hsScopeOnly) {
    const idSet = new Set(packIds);
    const seen = new Set();
    for (const pack of this.app.getAllPacks()) {
      if (!idSet.has(pack.id)) continue;
      for (const w of pack.words) {
        if (hsScopeOnly && !pack.isCustom && this.app.engine?.ready && !this.app.engine.isInHighSchoolScope(w.word)) {
          continue;
        }
        seen.add(w.word.toLowerCase());
      }
    }
    return seen.size;
  }

  _renderHostPackPresets(selectedSet, hsScopeOnly) {
    const bar = document.getElementById("online-pack-presets");
    if (!bar) return;
    const activeId = findMatchingPackPresetId(selectedSet);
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
        this.room.updateSettings({ ...this._readHostSettingsFromUI(), packIds: [...preset.packIds] });
        this._renderHostPackList();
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
      const allIds = this.app.getAllPacks().map((p) => p.id);
      this.room.updateSettings({ ...this._readHostSettingsFromUI(), packIds: allIds });
      this._renderHostPackList();
    });
    util.querySelector('[data-pack-util="none"]').addEventListener("click", () => {
      this.room.roomSettings.packIds = [];
      this._renderHostPackList();
      this.room.updateSettings({ ...this._readHostSettingsFromUI(), packIds: [] });
    });
    bar.appendChild(util);
  }

  _renderHostPackList() {
    const list = document.getElementById("online-pack-list");
    if (!list) return;
    const defaultSelected = new Set(
      Array.isArray(this.room.roomSettings.packIds) ? this.room.roomSettings.packIds : DEFAULT_PACK_IDS
    );
    const hsScopeOnly = Boolean(document.getElementById("online-cfg-hs-scope")?.checked ?? true);
    this._renderHostPackPresets(defaultSelected, hsScopeOnly);
    this._updateOnlineDurationPreviews();

    list.innerHTML = "";
    for (const pack of this.app.getAllPacks()) {
      const hsCount =
        this.app.engine?.ready && !pack.isCustom
          ? pack.words.filter((w) => this.app.engine.isInHighSchoolScope(w.word)).length
          : pack.words.length;
      const countText = hsScopeOnly && !pack.isCustom ? `${hsCount}단어` : `${pack.words.length}단어`;
      const label = document.createElement("label");
      label.className = `pack-option ${defaultSelected.has(pack.id) ? "selected" : ""}`;
      label.innerHTML = `
        <input type="checkbox" value="${escapeHtml(pack.id)}" ${defaultSelected.has(pack.id) ? "checked" : ""} />
        <div>
          <div class="pack-option-title">${escapeHtml(pack.name)}</div>
          <div class="pack-option-meta">${escapeHtml(pack.difficulty || "단어팩")} · ${countText}</div>
        </div>
      `;
      const cb = label.querySelector("input");
      cb.addEventListener("change", () => {
        label.classList.toggle("selected", cb.checked);
        const nextSettings = this._readHostSettingsFromUI();
        const checkedIds = [];
        list.querySelectorAll("input[type=checkbox]:checked").forEach((el) => checkedIds.push(el.value));
        nextSettings.packIds = checkedIds;
        this.room.updateSettings(nextSettings);
        this._renderHostPackPresets(new Set(checkedIds), hsScopeOnly);
      });
      list.appendChild(label);
    }
  }

  _onActionFeedback(msg) {
    const targetId = msg.scope === "guess" ? "online-guess-feedback" : "online-hint-feedback";
    const inputId = msg.scope === "guess" ? "online-guess-primary" : "online-hint-input";
    const el = document.getElementById(targetId);
    if (!el) return;
    el.className = `feedback-banner feedback-${msg.level || "info"}`;
    let html = `<div>${escapeHtml(msg.message)}</div>`;
    if (msg.suggestions && msg.suggestions.length > 0) {
      html += `<div class="suggestion-chips">혹시 이 단어인가요? ${msg.suggestions
        .map((s) => `<button type="button" class="chip-btn" data-suggest="${escapeHtml(s)}">${escapeHtml(s)}</button>`)
        .join("")}</div>`;
    }
    el.innerHTML = html;
    el.classList.remove("hidden");
    el.querySelectorAll("[data-suggest]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const inp = document.getElementById(inputId);
        if (inp) {
          inp.value = btn.dataset.suggest;
          inp.focus();
        }
      });
    });
  }

  _onStateChange(state) {
    const entryEl = document.getElementById("online-entry");
    const lobbyEl = document.getElementById("online-lobby");
    const matchEl = document.getElementById("online-match");

    if (!state) {
      entryEl?.classList.remove("hidden");
      lobbyEl?.classList.add("hidden");
      matchEl?.classList.add("hidden");
      return;
    }

    entryEl?.classList.add("hidden");

    if (state.phase === "LOBBY") {
      lobbyEl?.classList.remove("hidden");
      matchEl?.classList.add("hidden");
      this._renderLobby(state);
      return;
    }

    lobbyEl?.classList.add("hidden");
    matchEl?.classList.remove("hidden");
    this._renderMatch(state);
  }

  _renderLobby(state) {
    const codeEl = document.getElementById("online-lobby-code");
    if (codeEl) codeEl.textContent = this.codeMasked ? "••••" : state.roomCode;

    document.getElementById("online-player-count").textContent = `${state.players.length} / 6`;
    document.getElementById("btn-online-add-bot")?.classList.toggle("hidden", !state.isHost || state.players.length >= 6);
    document.getElementById("online-host-start-bar")?.classList.toggle("hidden", !state.isHost);
    document.getElementById("online-guest-wait-bar")?.classList.toggle("hidden", state.isHost);
    document.getElementById("online-settings-host")?.classList.toggle("hidden", !state.isHost);
    document.getElementById("online-settings-guest")?.classList.toggle("hidden", state.isHost);

    const listEl = document.getElementById("online-player-list");
    listEl.innerHTML = "";
    if (state.players.length === 0) {
      listEl.innerHTML = `<p style="color:var(--text-muted); margin:8px 0;">참가자를 기다리고 있습니다. 방 코드 <strong>${escapeHtml(state.roomCode)}</strong>를 공유해 주세요.</p>`;
    } else {
      for (const p of state.players) {
        const row = document.createElement("div");
        row.className = `online-player-row ${p.id === state.myId ? "is-me" : ""}`;
        const tags = [];
        if (p.isHost) tags.push('<span class="badge badge-gold">방장</span>');
        if (p.isBot) tags.push('<span class="badge">AI 봇</span>');
        if (p.id === state.myId) tags.push('<span class="badge badge-success">나</span>');
        row.innerHTML = `
          <div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap;">
            <strong>${escapeHtml(p.name)}</strong>
            ${tags.join(" ")}
          </div>
          ${state.isHost && !p.isHost ? `<button type="button" class="btn btn-sm btn-ghost" data-kick="${escapeHtml(p.id)}">제외</button>` : ""}
        `;
        const kickBtn = row.querySelector("[data-kick]");
        if (kickBtn) {
          kickBtn.addEventListener("click", () => this.room.removePlayer(p.id));
        }
        listEl.appendChild(row);
      }
    }

    if (!state.isHost) {
      const packNames = this.app
        .getAllPacks()
        .filter((p) => (state.settings.packIds || []).includes(p.id))
        .map((p) => p.name)
        .join(", ");
      const guestSet = document.getElementById("online-settings-guest");
      if (guestSet) {
        guestSet.innerHTML = `
          <div class="summary-stat"><span>단어팩</span><strong>${escapeHtml(packNames || "기본")}</strong></div>
          <div class="summary-stat"><span>라운드</span><strong>${state.settings.totalRounds}라운드</strong></div>
          <div class="summary-stat"><span>차수당 최대 힌트</span><strong>${state.settings.maxHintsPerAttempt}개</strong></div>
          <div class="summary-stat"><span>힌트 / 추리 시간</span><strong>${escapeHtml(formatDurationKo(state.settings.hintTimeSec))} / ${escapeHtml(formatDurationKo(state.settings.guessTimeSec))}</strong></div>
          <div class="summary-stat"><span>어휘 범위</span><strong>${state.settings.hsScopeOnly ? "핵심 어휘 우선" : "전체 확장"}</strong></div>
        `;
      }
    }
  }

  _renderMatch(state) {
    const gm = state.game;
    if (!gm) return;

    // Timer-only tick optimization so inputs don't lose focus
    const timerEl = document.getElementById("online-timer");
    if (timerEl) {
      const isUnlimited = state.timerSec < 0;
      timerEl.textContent = isUnlimited ? "무제한" : formatTime(state.timerSec);
      timerEl.classList.toggle("danger", !isUnlimited && state.timerSec <= 15 && state.timerSec > 0);
    }
    if (state.event === "TICK") return;

    const multText = gm.multiplier > 1 ? ` · ${gm.multiplier}×` : "";
    document.getElementById("online-room-badge").textContent = `방 ${state.roomCode}`;
    document.getElementById("online-round-badge").textContent = `ROUND ${gm.round}/${gm.totalRounds}${multText}`;
    document.getElementById("online-defender-badge").textContent = `출제: ${gm.defenderName}`;
    document.getElementById("online-attempt-badge").textContent = gm.turn ? `${gm.turn.attempt}차 시도` : "단어 선택";
    const phaseMap = {
      ENVELOPE_SELECT: "비밀 단어 선택",
      HINT_PHASE: "힌트 제시",
      GUESS_PHASE: "정답 추리",
      TURN_REVIEW: "정답 공개",
      GAME_OVER: "최종 결과",
    };
    document.getElementById("online-phase-badge").textContent = phaseMap[state.phase] || state.phase;
    document.getElementById("btn-online-back-lobby")?.classList.toggle("hidden", !state.isHost);

    // Scoreboard
    const sb = document.getElementById("online-scoreboard");
    sb.innerHTML = gm.teams
      .map((t) => {
        const isDef = state.phase !== "GAME_OVER" && t.id === gm.defenderId;
        const isMe = t.id === state.myTeamId;
        return `
          <div class="score-tile ${isDef ? "defending" : ""}">
            <div class="score-tile-top">
              <span>${escapeHtml(t.name)}${isMe ? " · 나" : ""}</span>
              ${isDef ? '<span class="badge badge-gold" style="padding:1px 6px; font-size:0.7rem;">출제</span>' : ""}
            </div>
            <div class="score-tile-num">${t.score}점</div>
            <div class="score-tile-sub">피스 ${t.pieces}개</div>
          </div>
        `;
      })
      .join("");

    // Sound effects on key events
    if (state.event === "TURN_GUESSED") this.app.sound.playCorrect();
    else if (state.event === "TURN_DEFENDED_SWEEP" || state.event === "DEFENDED_CONTINUE") this.app.sound.playDefenseWin();

    // 1차 / 2차 / 3차 visual stepper
    const onlineStepper = document.getElementById("online-attempt-stepper");
    if (onlineStepper) {
      const showStepper = (state.phase === "HINT_PHASE" || state.phase === "GUESS_PHASE") && Boolean(gm.turn);
      onlineStepper.classList.toggle("hidden", !showStepper);
      if (showStepper) {
        this.app.renderAttemptStepper(onlineStepper, {
          currentAttempt: gm.turn.attempt,
          multiplier: gm.turn.multiplier || gm.multiplier || 1,
          attemptResults: gm.turn.attemptResults || [],
          phase: state.phase,
        });
      }
    }

    ["online-stage-envelope", "online-stage-active", "online-stage-review", "online-stage-gameover"].forEach((id) => {
      document.getElementById(id)?.classList.add("hidden");
    });

    if (state.phase === "ENVELOPE_SELECT") {
      this._renderOnlineEnvelope(state);
    } else if (state.phase === "HINT_PHASE" || state.phase === "GUESS_PHASE") {
      this._renderOnlineActive(state);
    } else if (state.phase === "TURN_REVIEW") {
      this._renderOnlineReview(state);
    } else if (state.phase === "GAME_OVER") {
      this._renderOnlineGameOver(state);
    }
  }

  _renderOnlineEnvelope(state) {
    const gm = state.game;
    document.getElementById("online-stage-envelope")?.classList.remove("hidden");
    const myWrap = document.getElementById("online-my-envelope-wrap");
    const waitWrap = document.getElementById("online-wait-envelope-wrap");

    if (gm.isMyDefense) {
      myWrap?.classList.remove("hidden");
      waitWrap?.classList.add("hidden");
      const grid = document.getElementById("online-envelope-cards");
      grid.innerHTML = "";
      gm.myEnvelope.forEach((entry, idx) => {
        const card = document.createElement("button");
        card.type = "button";
        card.className = "envelope-card";
        card.innerHTML = `
          <div style="display:flex; justify-content:space-between; align-items:center;">
            <span class="badge badge-gold">${idx + 1}번</span>
            <span class="badge">${escapeHtml(entry.packName || "단어")}</span>
          </div>
          <div class="envelope-word">${escapeHtml(entry.word)}</div>
          <div class="envelope-ko">${escapeHtml(entry.ko || "")}</div>
          <div class="envelope-def">${escapeHtml(entry.def || "")}</div>
        `;
        card.addEventListener("click", () => {
          this.room.sendAction({ type: "PICK_WORD", word: entry.word });
        });
        grid.appendChild(card);
      });
    } else {
      myWrap?.classList.add("hidden");
      waitWrap?.classList.remove("hidden");
      document.getElementById("online-wait-envelope-title").textContent = `${gm.defenderName}님이 히든 워드를 고르고 있습니다`;
    }
  }

  _renderOnlineActive(state) {
    const gm = state.game;
    const turn = gm.turn;
    document.getElementById("online-stage-active")?.classList.remove("hidden");

    // Defender's private hidden word banner
    const secretBanner = document.getElementById("online-my-secret-banner");
    if (gm.isMyDefense && turn?.hiddenEntry) {
      secretBanner?.classList.remove("hidden");
      document.getElementById("online-my-secret-word").textContent = turn.hiddenEntry.word;
      document.getElementById("online-my-secret-ko").textContent = turn.hiddenEntry.ko || "";
    } else {
      secretBanner?.classList.add("hidden");
    }

    // Gauge display & animation on new hint
    const hints = turn?.hints || [];
    const latest = hints[hints.length - 1];
    if (latest) {
      const key = `${turn.round}_${turn.defenderId}_${turn.attempt}_${latest.indexInTurn}_${latest.word}`;
      if (key !== this.lastAnimatedHintKey) {
        this.lastAnimatedHintKey = key;
        this._animateOnlineGauge(latest);
      }
    } else {
      this.lastAnimatedHintKey = "";
      document.getElementById("online-gauge-word").textContent = "힌트 대기 중";
      const sEl = document.getElementById("online-gauge-score");
      sEl.textContent = "0.0%";
      sEl.className = "gauge-score color-freezing";
      const bEl = document.getElementById("online-gauge-bar-fill");
      bEl.style.width = "0%";
      bEl.className = "gauge-bar-fill bg-freezing";
      document.getElementById("online-gauge-tier-label").textContent = "출제자가 힌트를 입력하면 유사도가 공개됩니다.";
      document.getElementById("online-gauge-rank-label").textContent = "";
      document.getElementById("online-gauge-axes")?.classList.add("hidden");
    }

    // Hints board (completely separated by 1차 / 2차 / 3차)
    document.getElementById("online-hint-count").textContent = `총 ${hints.length}개 · 현재 ${turn?.attempt || 1}차`;
    const rowsEl = document.getElementById("online-hint-rows");
    this.app.renderSeparatedHintBoard(rowsEl, {
      hints,
      currentAttempt: turn?.attempt || 1,
      attemptResults: turn?.attemptResults || [],
      maxHints: gm.maxHintsPerAttempt || 10,
      sortMode: "score",
      multiplier: turn?.multiplier || gm.multiplier || 1,
      endedReason: turn?.attemptEndedReason || null,
      mode: "match",
    });

    // Phase-specific control panels
    const hintArea = document.getElementById("online-hint-area");
    const hintWait = document.getElementById("online-hint-wait");
    const guessArea = document.getElementById("online-guess-area");

    if (state.phase === "HINT_PHASE") {
      guessArea?.classList.add("hidden");
      if (gm.isMyDefense) {
        hintArea?.classList.remove("hidden");
        hintWait?.classList.add("hidden");
        const rem = Math.max(0, gm.maxHintsPerAttempt - turn.attemptHintCount);
        const ended = Boolean(turn.attemptEndedReason);
        document.getElementById("online-hint-title").textContent = `${turn.attempt}차 힌트 제시`;
        document.getElementById("online-hint-quota").textContent = ended
          ? "잠시 후 정답 추리 단계로 넘어갑니다."
          : `남은 힌트 ${rem} / ${gm.maxHintsPerAttempt}개 · 95% 이상 도달 시 종료`;
        document.getElementById("online-hint-input").disabled = ended;
        document.getElementById("btn-online-submit-hint").disabled = ended;
        document.getElementById("btn-online-early-guess").classList.toggle("hidden", ended);
      } else {
        hintArea?.classList.add("hidden");
        hintWait?.classList.remove("hidden");
        hintWait.textContent = turn.attemptEndedReason
          ? "힌트 제시가 끝났습니다. 잠시 후 정답 추리가 시작됩니다."
          : `${gm.defenderName}님이 영어 힌트를 입력하고 있습니다.`;
      }
    } else if (state.phase === "GUESS_PHASE") {
      hintArea?.classList.add("hidden");
      hintWait?.classList.add("hidden");
      guessArea?.classList.remove("hidden");

      const form = document.getElementById("online-guess-form");
      const fb = document.getElementById("online-guess-feedback");
      document.getElementById("online-guess-title").textContent = `${turn.attempt}차 정답 추리`;

      const canGuess = !gm.isMyDefense && !state.isSpectator && Boolean(state.myTeamId);
      if (canGuess && !gm.mySubmittedGuess) {
        form?.classList.remove("hidden");
        document.getElementById("online-guess-desc").textContent = "정답이라고 생각하는 영어 단어를 입력하세요.";
        if (state.event === "GUESS_STARTED") {
          document.getElementById("online-guess-primary").value = "";
          document.getElementById("online-guess-extra").value = "";
          const cb = document.getElementById("online-use-piece");
          if (cb) cb.checked = false;
          document.getElementById("online-guess-extra")?.classList.add("hidden");
          document.getElementById("online-guess-inputs-row")?.classList.add("single");
          fb?.classList.add("hidden");
        }
        const pieceWrap = document.getElementById("online-piece-wrap");
        const pieceCb = document.getElementById("online-use-piece");
        if (pieceWrap && pieceCb) {
          pieceCb.disabled = !gm.canUsePiece;
          document.getElementById("online-piece-label").textContent = gm.canUsePiece
            ? "피스 1개 사용해 답안 1개 추가"
            : "이번 단어 피스 사용 불가";
        }
      } else {
        form?.classList.add("hidden");
        if (gm.isMyDefense) {
          document.getElementById("online-guess-desc").textContent = "다른 참가자들이 정답을 추리하고 있습니다.";
        } else if (state.isSpectator) {
          document.getElementById("online-guess-desc").textContent = "참가자들이 각자 기기에서 정답을 제출하고 있습니다.";
        } else if (gm.mySubmittedGuess) {
          document.getElementById("online-guess-desc").textContent = `내 제출 답안: "${gm.mySubmittedGuess.primaryGuess}"${
            gm.mySubmittedGuess.extraGuess ? ` / "${gm.mySubmittedGuess.extraGuess}"` : ""
          }`;
        }
      }

      // Live submission pills
      const statusList = document.getElementById("online-guess-status-list");
      statusList.innerHTML = gm.teams
        .filter((t) => t.id !== gm.defenderId)
        .map(
          (t) =>
            `<span class="online-guess-pill ${t.hasSubmittedGuess ? "done" : ""}">${escapeHtml(t.name)} · ${
              t.hasSubmittedGuess ? "제출 완료 ✓" : "입력 중..."
            }</span>`
        )
        .join("");

      document.getElementById("btn-online-force-resolve")?.classList.toggle("hidden", !state.isHost);
    }
  }

  _animateOnlineGauge(hint) {
    cancelAnimationFrame(this.gaugeAnimId);
    const wordEl = document.getElementById("online-gauge-word");
    const scoreEl = document.getElementById("online-gauge-score");
    const barEl = document.getElementById("online-gauge-bar-fill");
    const tierEl = document.getElementById("online-gauge-tier-label");
    const rankEl = document.getElementById("online-gauge-rank-label");

    wordEl.textContent = hint.autoRevealed ? `${hint.word} · 95–99% 랜덤 공개` : hint.word;
    tierEl.textContent = TIER_LABELS[hint.tier] || "";
    rankEl.textContent = hint.rank ? `#${hint.rank.toLocaleString()}위` : "";

    const axesPanel = document.getElementById("online-gauge-axes");
    if (hint.axes) {
      axesPanel?.classList.remove("hidden");
      document.getElementById("online-axis-semantic-val").textContent = `${hint.axes.semantic}%`;
      document.getElementById("online-axis-semantic-bar").style.width = `${hint.axes.semantic}%`;
      document.getElementById("online-axis-context-val").textContent = `${hint.axes.context}%`;
      document.getElementById("online-axis-context-bar").style.width = `${hint.axes.context}%`;
      document.getElementById("online-axis-relational-val").textContent = `${hint.axes.relational}%`;
      document.getElementById("online-axis-relational-bar").style.width = `${hint.axes.relational}%`;
      document.getElementById("online-axis-summary").textContent = hint.axes.summary || "";
    } else {
      axesPanel?.classList.add("hidden");
    }

    const target = Number(hint.score || 0);
    const startTs = performance.now();
    const duration = 500;
    let lastStep = -1;

    const frame = (now) => {
      const p = Math.min(1, (now - startTs) / duration);
      const val = target * (1 - Math.pow(1 - p, 3));
      const liveTier = this.app.engine.getHeatTier(val);
      scoreEl.textContent = `${val.toFixed(1)}%`;
      scoreEl.className = `gauge-score color-${liveTier}`;
      barEl.style.width = `${Math.min(100, val)}%`;
      barEl.className = `gauge-bar-fill bg-${liveTier}`;
      const step = Math.floor(p * 6);
      if (step > lastStep && p < 1) {
        lastStep = step;
        this.app.sound.playTick(val / 100);
      }
      if (p < 1) {
        this.gaugeAnimId = requestAnimationFrame(frame);
      } else {
        scoreEl.textContent = `${target.toFixed(1)}%`;
        scoreEl.className = `gauge-score color-${hint.tier}`;
        barEl.style.width = `${Math.min(100, target)}%`;
        barEl.className = `gauge-bar-fill bg-${hint.tier}`;
        this.app.sound.playReveal(target);
      }
    };
    this.gaugeAnimId = requestAnimationFrame(frame);
  }

  _renderOnlineReview(state) {
    const gm = state.game;
    const turn = gm.turn;
    const entry = turn.hiddenEntry;
    document.getElementById("online-stage-review")?.classList.remove("hidden");

    const badge = document.getElementById("online-review-badge");
    if (turn.winnerTeamIds.length > 0) {
      badge.className = "badge badge-success";
      badge.textContent = "정답 적중";
    } else {
      badge.className = "badge badge-gold";
      badge.textContent = "출제자 수비 성공";
    }

    document.getElementById("online-review-word").textContent = entry.word;
    document.getElementById("online-review-ko").textContent = entry.ko || "";
    document.getElementById("online-review-def").textContent = entry.def || "";

    const lastAtt = turn.attemptResults[turn.attemptResults.length - 1];
    const parts = [];
    if (turn.defenderPointsEarned > 0) parts.push(`${turn.defenderName} 수비 +${turn.defenderPointsEarned}점`);
    if (lastAtt?.winners?.length) {
      parts.push("정답: " + lastAtt.winners.map((w) => `${w.teamName} +${w.points}점`).join(", "));
    }
    document.getElementById("online-review-summary").textContent = parts.join(" · ");

    if (this.app.engine?.ready) {
      document.getElementById("online-review-radar").innerHTML = renderSemanticRadarSVG(
        this.app.engine,
        entry.word,
        turn.hints,
        turn.topNeighbors
      );
    }

    this.app._renderCategorizedNeighbors(document.getElementById("online-review-neighbors"), turn.topNeighbors, (n) => {
      this.app.tts.speak(n.word);
    });

    const logEl = document.getElementById("online-review-attempts");
    logEl.innerHTML = turn.attemptResults
      .map((ar) => {
        const subs = ar.submissions
          .map((s) => {
            const ans = s.usedPiece ? `${s.primaryGuess || "-"} / ${s.extraGuess || "-"}` : s.primaryGuess || "-";
            return `<span class="badge ${s.isCorrect ? "badge-success" : ""}">${escapeHtml(s.teamName)}: ${escapeHtml(ans)}${s.isCorrect ? " ✓" : ""}</span>`;
          })
          .join(" ");
        return `<div style="display:flex; gap:8px; align-items:center; flex-wrap:wrap;"><strong>${ar.attempt}차</strong> ${subs}</div>`;
      })
      .join("");

    document.getElementById("btn-online-next-turn")?.classList.toggle("hidden", !state.isHost);
    document.getElementById("online-wait-next-turn")?.classList.toggle("hidden", state.isHost);
  }

  _renderOnlineGameOver(state) {
    const gm = state.game;
    document.getElementById("online-stage-gameover")?.classList.remove("hidden");
    document.getElementById("btn-online-play-again")?.classList.toggle("hidden", !state.isHost);

    const podium = document.getElementById("online-gameover-podium");
    podium.innerHTML = (gm.leaderboard || [])
      .map(
        (t) => `
        <div class="podium-card ${t.rank === 1 ? "rank-1" : ""}">
          <div class="podium-rank">#${t.rank}</div>
          <div class="podium-name">${escapeHtml(t.name)}</div>
          <div class="podium-score">${t.score}점</div>
        </div>
      `
      )
      .join("");

    const tbody = document.getElementById("online-gameover-tbody");
    tbody.innerHTML = (gm.turnHistory || [])
      .map((t) => {
        const hints = t.hints.map((h) => `${escapeHtml(h.word)} ${h.score.toFixed(0)}%`).join(", ");
        const syns = (t.topNeighbors || [])
          .filter((n) => n.relationKind === "synonym")
          .slice(0, 5)
          .map((n) => escapeHtml(n.word))
          .join(", ");
        const assocs = (t.topNeighbors || [])
          .filter((n) => n.relationKind !== "synonym")
          .slice(0, 5)
          .map((n) => escapeHtml(n.word))
          .join(", ");
        return `
          <tr>
            <td>R${t.round}</td>
            <td>${escapeHtml(t.defenderName)}</td>
            <td><strong>${escapeHtml(t.hiddenEntry.word)}</strong></td>
            <td>${escapeHtml(t.hiddenEntry.ko || "")}</td>
            <td>${hints}</td>
            <td>${syns || "-"}</td>
            <td>${assocs || "-"}</td>
          </tr>
        `;
      })
      .join("");
  }
}
