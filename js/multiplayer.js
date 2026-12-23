/**
 * Host-Authoritative Multiplayer Room Controller (WebRTC P2P via PeerJS)
 * - Zero backend server, zero API keys, works directly on GitHub Pages.
 * - Host runs SimilarityEngine + ClassroomGame locally and broadcasts sanitized per-player state.
 * - Guests NEVER receive other players' envelopes or the hidden word before reveal.
 */

import { AIDefender, AISolver } from "./ai-opponent.js";
import { ClassroomGame } from "./game-rules.js";

const PEERJS_URLS = [
  "https://unpkg.com/peerjs@1.5.4/dist/peerjs.min.js",
  "https://cdn.jsdelivr.net/npm/peerjs@1.5.4/dist/peerjs.min.js",
];

const ROOM_CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789";
const PEER_PREFIX = "ehw4-";
const ICE_SERVERS = [
  { urls: "stun:stun.l.google.com:19302" },
  { urls: "stun:stun1.l.google.com:19302" },
  { urls: "stun:stun2.l.google.com:19302" },
  { urls: "stun:stun.cloudflare.com:3478" },
];

let peerJsLoadPromise = null;

export function loadPeerJs() {
  if (typeof window === "undefined") {
    return Promise.reject(new Error("브라우저 환경에서만 온라인 방을 사용할 수 있습니다."));
  }
  if (window.Peer) return Promise.resolve(window.Peer);
  if (peerJsLoadPromise) return peerJsLoadPromise;

  peerJsLoadPromise = (async () => {
    for (const url of PEERJS_URLS) {
      try {
        await new Promise((resolve, reject) => {
          const script = document.createElement("script");
          script.src = url;
          script.async = true;
          script.onload = () => (window.Peer ? resolve() : reject(new Error("PeerJS global missing")));
          script.onerror = () => reject(new Error(`Failed to load ${url}`));
          document.head.appendChild(script);
        });
        if (window.Peer) return window.Peer;
      } catch {
        // Try next CDN
      }
    }
    peerJsLoadPromise = null;
    throw new Error("온라인 연결 모듈을 불러오지 못했습니다. 인터넷 연결을 확인해 주세요.");
  })();

  return peerJsLoadPromise;
}

export function generateRoomCode(len = 4) {
  let out = "";
  for (let i = 0; i < len; i++) {
    out += ROOM_CODE_ALPHABET[Math.floor(Math.random() * ROOM_CODE_ALPHABET.length)];
  }
  return out;
}

export function normalizeRoomCode(raw) {
  return String(raw || "")
    .toUpperCase()
    .replace(/[^A-Z0-9]/g, "")
    .slice(0, 6);
}

/**
 * Unified Room Client for both Host and Guest roles.
 */
export class OnlineRoomManager {
  constructor(engine, callbacks = {}) {
    this.engine = engine;
    this.onStateChange = callbacks.onStateChange || (() => {});
    this.onEvent = callbacks.onEvent || (() => {});
    this.onError = callbacks.onError || (() => {});

    this.role = null; // "host" | "guest" | null
    this.roomCode = "";
    this.myId = "";
    this.myName = "";
    this.isSpectatorHost = false;

    this.peer = null;
    // Host-side state
    this.connections = new Map(); // playerId -> DataConnection
    this.players = []; // [{ id, name, isHost, isBot, connected, teamId }]
    this.roomSettings = {
      packIds: [
        "basic_food",
        "basic_home_objects",
        "basic_people_body",
        "basic_world_nature",
        "easy_life",
        "nature_animals",
        "everyday_concepts",
        "everyday_extra_fun",
        "extra_daily_objects",
        "extra_nature_animals",
        "culture_hobby",
        "modern_daily",
        "theme_fantasy_culture",
        "extra_people_culture",
        "theme_nature_places",
        "theme_health_body_life",
        "mid_abstract_context",
        "theme_emotion_mind",
        "extra_mind_language",
        "hs_daily_society",
        "hs_thinking_expression",
        "polysemy",
      ],
      totalRounds: 2,
      maxHintsPerAttempt: 10,
      hintTimeSec: 180,
      guessTimeSec: 60,
      hsScopeOnly: true,
      initialPieces: 2,
    };
    this.game = null;
    this.pendingGuesses = new Map(); // teamId -> { primaryGuess, extraGuess, usePiece }
    this.timerSec = 0;
    this.timerRunning = false;
    this._timerInterval = null;
    this._botTimeouts = [];
    this._aiDefenders = new Map(); // turnKey -> AIDefender
    this._aiSolvers = new Map(); // teamId -> AISolver
    this._wordPoolProvider = callbacks.getWordPool || (() => []);

    // Guest-side state
    this.hostConn = null;
    this.viewState = null;
    this._joinTimeout = null;
  }

  _clearTimers() {
    if (this._timerInterval) {
      clearInterval(this._timerInterval);
      this._timerInterval = null;
    }
    this.timerRunning = false;
    for (const tid of this._botTimeouts) clearTimeout(tid);
    this._botTimeouts = [];
  }

  _scheduleBot(fn, delayMs) {
    const tid = setTimeout(() => {
      this._botTimeouts = this._botTimeouts.filter((t) => t !== tid);
      fn();
    }, delayMs);
    this._botTimeouts.push(tid);
  }

  destroy() {
    this._clearTimers();
    if (this._joinTimeout) {
      clearTimeout(this._joinTimeout);
      this._joinTimeout = null;
    }
    for (const conn of this.connections.values()) {
      try {
        conn.close();
      } catch {
        // ignore
      }
    }
    this.connections.clear();
    if (this.hostConn) {
      try {
        this.hostConn.close();
      } catch {
        // ignore
      }
      this.hostConn = null;
    }
    if (this.peer) {
      try {
        this.peer.destroy();
      } catch {
        // ignore
      }
      this.peer = null;
    }
    this.role = null;
    this.roomCode = "";
    this.game = null;
    this.players = [];
    this.pendingGuesses.clear();
    this.viewState = null;
  }

  /* ========================================================================
     HOST: Create Room & Manage Connections
     ======================================================================== */

  async createRoom(nickname, { spectatorMode = false, settings = null } = {}) {
    this.destroy();
    const PeerClass = await loadPeerJs();
    const cleanName = String(nickname || "").trim().slice(0, 14) || "방장";

    if (settings) {
      this.roomSettings = { ...this.roomSettings, ...settings };
    }

    for (let attempt = 0; attempt < 5; attempt++) {
      const code = generateRoomCode(4);
      const peerId = `${PEER_PREFIX}${code}`;
      try {
        const peer = await new Promise((resolve, reject) => {
          const p = new PeerClass(peerId, {
            debug: 0,
            config: { iceServers: ICE_SERVERS },
          });
          const timeout = setTimeout(() => {
            try {
              p.destroy();
            } catch {
              // ignore
            }
            reject(new Error("방 생성 시간이 초과되었습니다. 네트워크를 확인해 주세요."));
          }, 12000);

          p.on("open", () => {
            clearTimeout(timeout);
            resolve(p);
          });
          p.on("error", (err) => {
            clearTimeout(timeout);
            try {
              p.destroy();
            } catch {
              // ignore
            }
            reject(err);
          });
        });

        this.peer = peer;
        this.role = "host";
        this.roomCode = code;
        this.myId = "host";
        this.myName = cleanName;
        this.isSpectatorHost = Boolean(spectatorMode);
        this.players = [];

        if (!this.isSpectatorHost) {
          this.players.push({
            id: "host",
            name: cleanName,
            isHost: true,
            isBot: false,
            connected: true,
            teamId: null,
          });
        }

        peer.on("connection", (conn) => this._handleIncomingConnection(conn));
        peer.on("error", (err) => {
          this.onError(`연결 오류: ${err?.message || "네트워크 상태를 확인해 주세요."}`);
        });

        this._broadcastState();
        return { roomCode: code };
      } catch (err) {
        if (err?.type === "unavailable-id" && attempt < 4) {
          continue;
        }
        throw new Error(
          err?.message || "방을 만들지 못했습니다. 와이파이에서 차단된 경우 모바일 데이터를 사용해 주세요."
        );
      }
    }
    throw new Error("사용 가능한 방 코드를 찾지 못했습니다. 다시 시도해 주세요.");
  }

  _handleIncomingConnection(conn) {
    let boundPlayerId = null;

    conn.on("data", (msg) => {
      if (!msg || typeof msg !== "object") return;
      if (msg.type === "JOIN") {
        boundPlayerId = this._handleGuestJoin(conn, msg);
        return;
      }
      if (!boundPlayerId) return;
      this._handlePlayerAction(boundPlayerId, msg);
    });

    conn.on("close", () => {
      if (!boundPlayerId) return;
      if (this.connections.get(boundPlayerId) === conn) {
        this.connections.delete(boundPlayerId);
      }
      const p = this.players.find((pl) => pl.id === boundPlayerId);
      if (!p) return;
      if (!this.game) {
        this.players = this.players.filter((pl) => pl.id !== boundPlayerId);
      } else {
        p.connected = false;
      }
      this._broadcastState();
    });
  }

  _handleGuestJoin(conn, msg) {
    const cleanName = String(msg.name || "").trim().slice(0, 14) || "플레이어";

    // Reconnect existing disconnected player with same name mid-game
    if (this.game) {
      const existing = this.players.find(
        (p) => !p.isBot && !p.connected && p.name.toLowerCase() === cleanName.toLowerCase()
      );
      if (existing) {
        existing.connected = true;
        this.connections.set(existing.id, conn);
        conn.send({ type: "JOINED", playerId: existing.id, roomCode: this.roomCode });
        this._broadcastState();
        return existing.id;
      }
      conn.send({ type: "JOIN_ERROR", message: "이미 게임이 진행 중인 방입니다." });
      setTimeout(() => conn.close(), 300);
      return null;
    }

    if (this.players.length >= 6) {
      conn.send({ type: "JOIN_ERROR", message: "방 정원(6명)이 가득 찼습니다." });
      setTimeout(() => conn.close(), 300);
      return null;
    }

    // Deduplicate nickname
    let finalName = cleanName;
    let suffix = 2;
    while (this.players.some((p) => p.name.toLowerCase() === finalName.toLowerCase())) {
      finalName = `${cleanName.slice(0, 11)}${suffix++}`;
    }

    const playerId = `p_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
    this.players.push({
      id: playerId,
      name: finalName,
      isHost: false,
      isBot: false,
      connected: true,
      teamId: null,
    });
    this.connections.set(playerId, conn);
    conn.send({ type: "JOINED", playerId, name: finalName, roomCode: this.roomCode });
    this._broadcastState();
    return playerId;
  }

  /* ========================================================================
     GUEST: Join Room by Code
     ======================================================================== */

  async joinRoom(roomCode, nickname) {
    this.destroy();
    const code = normalizeRoomCode(roomCode);
    if (code.length < 4) {
      throw new Error("4자리 방 코드를 입력해 주세요.");
    }
    const cleanName = String(nickname || "").trim().slice(0, 14) || "플레이어";
    const PeerClass = await loadPeerJs();

    return new Promise((resolve, reject) => {
      let settled = false;
      const fail = (message) => {
        if (settled) return;
        settled = true;
        this.destroy();
        reject(new Error(message));
      };

      const peer = new PeerClass(undefined, {
        debug: 0,
        config: { iceServers: ICE_SERVERS },
      });
      this.peer = peer;
      this.role = "guest";
      this.roomCode = code;
      this.myName = cleanName;

      this._joinTimeout = setTimeout(() => {
        fail("방에 연결하지 못했습니다. 코드를 다시 확인하거나 모바일 데이터로 시도해 주세요.");
      }, 13000);

      peer.on("open", () => {
        const conn = peer.connect(`${PEER_PREFIX}${code}`, { reliable: true });
        this.hostConn = conn;

        conn.on("open", () => {
          conn.send({ type: "JOIN", name: cleanName });
        });

        conn.on("data", (msg) => {
          if (!msg || typeof msg !== "object") return;
          if (msg.type === "JOIN_ERROR") {
            fail(msg.message || "입장할 수 없는 방입니다.");
            return;
          }
          if (msg.type === "JOINED") {
            clearTimeout(this._joinTimeout);
            this._joinTimeout = null;
            this.myId = msg.playerId;
            if (msg.name) this.myName = msg.name;
            settled = true;
            resolve({ roomCode: code, playerId: this.myId });
            return;
          }
          if (msg.type === "STATE_SYNC") {
            this.viewState = msg.state;
            this.onStateChange(this.viewState);
            return;
          }
          if (msg.type === "ACTION_FEEDBACK") {
            this.onEvent(msg);
            return;
          }
        });

        conn.on("close", () => {
          if (!settled) {
            fail("방장과의 연결이 종료되었습니다.");
          } else {
            this.onError("방장과의 연결이 끊어졌습니다.");
            this.destroy();
            this.onStateChange(null);
          }
        });

        conn.on("error", () => {
          fail("방에 연결할 수 없습니다. 방 코드를 확인해 주세요.");
        });
      });

      peer.on("error", (err) => {
        if (err?.type === "peer-unavailable") {
          fail(`"${code}" 방을 찾을 수 없습니다. 방 코드를 확인해 주세요.`);
        } else {
          fail("네트워크 연결에 실패했습니다. 학교 와이파이에서는 모바일 데이터로 시도해 주세요.");
        }
      });
    });
  }

  /* ========================================================================
     HOST LOBBY ACTIONS
     ======================================================================== */

  updateSettings(partial) {
    if (this.role !== "host" || this.game) return;
    this.roomSettings = { ...this.roomSettings, ...partial };
    this._broadcastState();
  }

  addBot() {
    if (this.role !== "host" || this.game) return;
    if (this.players.length >= 6) return;
    const botNum = this.players.filter((p) => p.isBot).length + 1;
    this.players.push({
      id: `bot_${Date.now().toString(36)}_${botNum}`,
      name: `AI 봇 ${botNum}`,
      isHost: false,
      isBot: true,
      connected: true,
      teamId: null,
    });
    this._broadcastState();
  }

  removePlayer(playerId) {
    if (this.role !== "host" || this.game) return;
    if (playerId === "host") return;
    const conn = this.connections.get(playerId);
    if (conn) {
      try {
        conn.close();
      } catch {
        // ignore
      }
      this.connections.delete(playerId);
    }
    this.players = this.players.filter((p) => p.id !== playerId);
    this._broadcastState();
  }

  startGame() {
    if (this.role !== "host") return { ok: false, message: "방장만 게임을 시작할 수 있습니다." };
    if (this.players.length < 2) {
      return { ok: false, message: "최소 2명 이상 모여야 시작할 수 있습니다. 봇을 추가할 수도 있습니다." };
    }

    const wordPool = this._wordPoolProvider(this.roomSettings.packIds, this.roomSettings.hsScopeOnly);
    const needed = this.players.length * 5;
    if (wordPool.length < needed) {
      return {
        ok: false,
        message: `선택한 단어팩에 단어가 부족합니다. 최소 ${needed}개 이상 필요합니다.`,
      };
    }

    this._clearTimers();
    this.pendingGuesses.clear();
    this._aiDefenders.clear();
    this._aiSolvers.clear();

    // Shuffle player order for turn sequence
    const shuffled = [...this.players].sort(() => Math.random() - 0.5);
    this.players = shuffled;

    this.game = new ClassroomGame(this.engine, {
      teamNames: this.players.map((p) => p.name),
      wordPool,
      totalRounds: Number(this.roomSettings.totalRounds || 2),
      round2Double: true,
      maxHintsPerAttempt: Number(this.roomSettings.maxHintsPerAttempt || 10),
      hintTimeSec: Number(this.roomSettings.hintTimeSec || 180),
      guessTimeSec: Number(this.roomSettings.guessTimeSec || 60),
      initialPieces: Number(this.roomSettings.initialPieces ?? 2),
      nounsOnly: true,
      blockProperNouns: true,
      blockRootCheat: false,
      hsScopeOnly: Boolean(this.roomSettings.hsScopeOnly),
      broadcastRankings: this.players.length >= 4,
    });

    this.players.forEach((p, idx) => {
      p.teamId = this.game.teams[idx].id;
      if (p.isBot) {
        this._aiSolvers.set(
          p.teamId,
          new AISolver(
            this.engine,
            wordPool.map((w) => w.word)
          )
        );
      }
    });

    this._broadcastState();
    this._maybeRunBotTurn();
    return { ok: true };
  }

  backToLobby() {
    if (this.role !== "host") return;
    this._clearTimers();
    this.game = null;
    this.pendingGuesses.clear();
    this.players = this.players.filter((p) => p.isBot || p.connected || p.isHost);
    this.players.forEach((p) => {
      p.teamId = null;
    });
    this._broadcastState();
  }

  /* ========================================================================
     UNIFIED ACTIONS (Host calls locally; Guest sends over DataChannel)
     ======================================================================== */

  sendAction(action) {
    if (this.role === "host") {
      this._handlePlayerAction(this.myId, action);
    } else if (this.role === "guest" && this.hostConn && this.hostConn.open) {
      this.hostConn.send(action);
    }
  }

  _sendFeedback(playerId, payload) {
    const msg = { type: "ACTION_FEEDBACK", ...payload };
    if (playerId === this.myId) {
      this.onEvent(msg);
      return;
    }
    const conn = this.connections.get(playerId);
    if (conn && conn.open) {
      conn.send(msg);
    }
  }

  _handlePlayerAction(playerId, msg) {
    if (!this.game || !msg || typeof msg !== "object") return;
    const player = this.players.find((p) => p.id === playerId);
    const isHost = playerId === "host";
    const g = this.game;

    if (msg.type === "PICK_WORD") {
      if (g.phase !== "ENVELOPE_SELECT") return;
      const defender = g.getCurrentDefender();
      if (!player || player.teamId !== defender.id) return;
      try {
        g.selectHiddenWord(msg.word);
        this.pendingGuesses.clear();
        this._startPhaseTimer(g.config.hintTimeSec, () => this._onHintTimeout());
        this._broadcastState({ event: "WORD_PICKED" });
      } catch (err) {
        this._sendFeedback(playerId, { scope: "pick", level: "error", message: err.message });
      }
      return;
    }

    if (msg.type === "SUBMIT_HINT") {
      if (g.phase !== "HINT_PHASE") return;
      const defender = g.getCurrentDefender();
      if (!player || player.teamId !== defender.id) return;

      const res = g.submitHint(msg.word);
      if (!res.ok) {
        this._sendFeedback(playerId, {
          scope: "hint",
          level: "error",
          message: res.message,
          suggestions: res.suggestions || [],
        });
        return;
      }

      if (res.hintPhaseComplete) {
        this._clearTimers();
        this._broadcastState({
          event: res.autoReveal ? "AUTO_REVEAL" : "HINT_95",
          lastHint: res.autoReveal || res.hint,
        });
        // Smooth transition into GUESS_PHASE after dramatic reveal
        this._scheduleBot(() => {
          if (this.game && this.game.phase === "HINT_PHASE" && this.game.currentTurn?.attemptEndedReason) {
            this._enterGuessPhase();
          }
        }, 2000);
      } else {
        this._broadcastState({ event: "HINT_ADDED", lastHint: res.hint });
      }
      return;
    }

    if (msg.type === "EARLY_GUESS") {
      if (g.phase !== "HINT_PHASE") return;
      const defender = g.getCurrentDefender();
      if (!isHost && (!player || player.teamId !== defender.id)) return;
      if (g.currentTurn?.attemptEndedReason) return;

      const auto = g.triggerEarlyGuessAutoReveal();
      this._clearTimers();
      this._broadcastState({ event: "AUTO_REVEAL", lastHint: auto });
      this._scheduleBot(() => {
        if (this.game && this.game.phase === "HINT_PHASE") {
          this._enterGuessPhase(true);
        }
      }, 2000);
      return;
    }

    if (msg.type === "SUBMIT_GUESS") {
      if (g.phase !== "GUESS_PHASE") return;
      const defender = g.getCurrentDefender();
      if (!player || !player.teamId || player.teamId === defender.id) return;

      const g1 = String(msg.primaryGuess || "").trim();
      const g2 = String(msg.extraGuess || "").trim();
      const usePiece = Boolean(msg.usePiece);

      const v1 = this.engine.validateGuessWord(g1);
      if (!v1.ok) {
        this._sendFeedback(playerId, {
          scope: "guess",
          level: "error",
          message: v1.message,
          suggestions: v1.suggestions || [],
        });
        return;
      }

      if (usePiece && g2) {
        const v2 = this.engine.validateGuessWord(g2);
        if (!v2.ok) {
          this._sendFeedback(playerId, {
            scope: "guess",
            level: "error",
            message: `2번째 답안 오류: ${v2.message}`,
            suggestions: v2.suggestions || [],
          });
          return;
        }
      }

      this.pendingGuesses.set(player.teamId, {
        primaryGuess: v1.word,
        extraGuess: usePiece && g2 ? this.engine.sanitize(g2) : "",
        usePiece: usePiece && Boolean(g2),
      });

      this._sendFeedback(playerId, {
        scope: "guess",
        level: "success",
        message: "답안을 제출했습니다. 다른 참가자를 기다리는 중...",
      });

      this._broadcastState({ event: "GUESS_SUBMITTED" });
      this._checkAllGuessesSubmitted();
      return;
    }

    if (msg.type === "FORCE_RESOLVE_GUESSES") {
      if (!isHost || g.phase !== "GUESS_PHASE") return;
      this._finalizeGuesses();
      return;
    }

    if (msg.type === "NEXT_TURN") {
      if (!isHost || g.phase !== "TURN_REVIEW") return;
      this._clearTimers();
      g.advanceTurn();
      this.pendingGuesses.clear();
      this._broadcastState({ event: "TURN_ADVANCED" });
      this._maybeRunBotTurn();
      return;
    }
  }

  _startPhaseTimer(seconds, onExpire) {
    this._clearTimers();
    this.timerSec = Math.max(5, Number(seconds || 60));
    this.timerRunning = true;
    this._timerInterval = setInterval(() => {
      if (this.timerSec > 0) {
        this.timerSec -= 1;
        this._broadcastTimerOnly();
      }
      if (this.timerSec <= 0) {
        this._clearTimers();
        if (onExpire) onExpire();
      }
    }, 1000);
  }

  _broadcastTimerOnly() {
    this._broadcastState({ event: "TICK" });
  }

  _onHintTimeout() {
    if (!this.game || this.game.phase !== "HINT_PHASE") return;
    const auto = this.game.triggerTimeoutAutoReveal();
    this._broadcastState({ event: "AUTO_REVEAL", lastHint: auto });
    this._scheduleBot(() => {
      if (this.game && this.game.phase === "HINT_PHASE") {
        this._enterGuessPhase(true);
      }
    }, 2000);
  }

  _enterGuessPhase(allowEarly = false) {
    if (!this.game || this.game.phase !== "HINT_PHASE") return;
    this._clearTimers();
    this.game.startGuessPhase(allowEarly);
    this.pendingGuesses.clear();
    this._startPhaseTimer(this.game.config.guessTimeSec, () => this._finalizeGuesses());
    this._broadcastState({ event: "GUESS_STARTED" });
    this._runBotGuesses();
  }

  _checkAllGuessesSubmitted() {
    if (!this.game || this.game.phase !== "GUESS_PHASE") return;
    const defender = this.game.getCurrentDefender();
    const activeGuessers = this.players.filter(
      (p) => p.teamId && p.teamId !== defender.id && (p.isBot || p.connected)
    );
    const allDone = activeGuessers.every((p) => this.pendingGuesses.has(p.teamId));
    if (allDone && activeGuessers.length > 0) {
      this._scheduleBot(() => this._finalizeGuesses(), 600);
    }
  }

  _finalizeGuesses() {
    if (!this.game || this.game.phase !== "GUESS_PHASE") return;
    this._clearTimers();
    const guessers = this.game.getGuessingTeams();
    const submissions = guessers.map((t) => {
      const sub = this.pendingGuesses.get(t.id) || { primaryGuess: "", extraGuess: "", usePiece: false };
      return {
        teamId: t.id,
        primaryGuess: sub.primaryGuess,
        extraGuess: sub.extraGuess,
        usePiece: sub.usePiece,
      };
    });

    const res = this.game.resolveGuesses(submissions);
    this.pendingGuesses.clear();

    if (res.outcome === "DEFENDED_CONTINUE") {
      this._startPhaseTimer(this.game.config.hintTimeSec, () => this._onHintTimeout());
      this._broadcastState({ event: "DEFENDED_CONTINUE", lastAttemptResult: res.attemptSummary });
      this._maybeRunBotTurn();
    } else {
      this._broadcastState({
        event: res.outcome === "GUESSED" ? "TURN_GUESSED" : "TURN_DEFENDED_SWEEP",
        lastAttemptResult: res.attemptSummary,
      });
    }
  }

  /* ========================================================================
     BOT AUTOMATION (When room has AI bots)
     ======================================================================== */

  _maybeRunBotTurn() {
    if (!this.game) return;
    const defenderTeam = this.game.getCurrentDefender();
    const defenderPlayer = this.players.find((p) => p.teamId === defenderTeam.id);
    if (!defenderPlayer || !defenderPlayer.isBot) return;

    if (this.game.phase === "ENVELOPE_SELECT") {
      this._scheduleBot(() => {
        if (!this.game || this.game.phase !== "ENVELOPE_SELECT") return;
        const avail = this.game.getAvailableWordsForDefender();
        const pick = avail[Math.floor(Math.random() * avail.length)];
        this.game.selectHiddenWord(pick.word);
        const turnKey = `${this.game.round}_${this.game.turnIndex}`;
        this._aiDefenders.set(
          turnKey,
          new AIDefender(this.engine, pick, Math.random, {
            nounsOnly: this.game.config.nounsOnly,
            hsScopeOnly: this.game.config.hsScopeOnly,
          })
        );
        this._startPhaseTimer(this.game.config.hintTimeSec, () => this._onHintTimeout());
        this._broadcastState({ event: "WORD_PICKED" });
        this._runBotHints();
      }, 1100);
    } else if (this.game.phase === "HINT_PHASE") {
      this._runBotHints();
    }
  }

  _runBotHints() {
    if (!this.game || this.game.phase !== "HINT_PHASE") return;
    const turn = this.game.currentTurn;
    const turnKey = `${this.game.round}_${this.game.turnIndex}`;
    let aiDef = this._aiDefenders.get(turnKey);
    if (!aiDef) {
      aiDef = new AIDefender(this.engine, turn.hiddenEntry, Math.random, {
        nounsOnly: this.game.config.nounsOnly,
        hsScopeOnly: this.game.config.hsScopeOnly,
      });
      this._aiDefenders.set(turnKey, aiDef);
    }

    const planned = aiDef.generateAttemptHints(turn.attempt);
    let idx = 0;
    const step = () => {
      if (!this.game || this.game.phase !== "HINT_PHASE" || this.game.currentTurn?.attemptEndedReason) return;
      if (idx >= planned.length) {
        this._enterGuessPhase(true);
        return;
      }
      const next = planned[idx++];
      const res = this.game.submitHint(next.word);
      if (res.ok) {
        this._broadcastState({
          event: res.hintPhaseComplete ? (res.autoReveal ? "AUTO_REVEAL" : "HINT_95") : "HINT_ADDED",
          lastHint: res.autoReveal || res.hint,
        });
        if (res.hintPhaseComplete) {
          this._clearTimers();
          this._scheduleBot(() => this._enterGuessPhase(true), 2000);
          return;
        }
      }
      this._scheduleBot(step, 1500);
    };
    this._scheduleBot(step, 1200);
  }

  _runBotGuesses() {
    if (!this.game || this.game.phase !== "GUESS_PHASE") return;
    const defender = this.game.getCurrentDefender();
    const botGuessers = this.players.filter((p) => p.isBot && p.teamId && p.teamId !== defender.id);
    if (botGuessers.length === 0) return;

    this._scheduleBot(() => {
      if (!this.game || this.game.phase !== "GUESS_PHASE") return;
      const hints = this.game.currentTurn.hints.map((h) => ({ word: h.word, score: h.score }));
      for (const bot of botGuessers) {
        const solver = this._aiSolvers.get(bot.teamId);
        if (!solver) continue;
        const ded = solver.deduce(hints, {
          blockRootCheat: this.game.config.blockRootCheat,
          nounsOnly: this.game.config.nounsOnly,
          hsScopeOnly: this.game.config.hsScopeOnly,
          topK: 3,
        });
        const guessWord = ded.guess || "";
        this.pendingGuesses.set(bot.teamId, {
          primaryGuess: guessWord,
          extraGuess: "",
          usePiece: false,
        });
      }
      this._broadcastState({ event: "GUESS_SUBMITTED" });
      this._checkAllGuessesSubmitted();
    }, 1500);
  }

  /* ========================================================================
     STATE SERIALIZATION (Strictly Sanitized Per Player!)
     ======================================================================== */

  _buildStateForPlayer(recipientId, extra = {}) {
    const recipient = this.players.find((p) => p.id === recipientId) || null;
    const isHost = recipientId === "host";
    const base = {
      roomCode: this.roomCode,
      isHost,
      isSpectator: isHost && this.isSpectatorHost,
      myId: recipientId,
      myTeamId: recipient?.teamId || null,
      myName: recipient?.name || this.myName,
      settings: { ...this.roomSettings },
      players: this.players.map((p) => ({
        id: p.id,
        name: p.name,
        isHost: p.isHost,
        isBot: p.isBot,
        connected: p.connected,
        teamId: p.teamId,
      })),
      phase: this.game ? this.game.phase : "LOBBY",
      timerSec: this.timerSec,
      event: extra.event || null,
      lastHint: extra.lastHint || null,
      lastAttemptResult: extra.lastAttemptResult || null,
    };

    if (!this.game) return base;

    const g = this.game;
    const defender = g.getCurrentDefender();
    const isMyDefense = Boolean(recipient && recipient.teamId === defender.id);

    base.game = {
      round: g.round,
      totalRounds: g.config.totalRounds,
      multiplier: g.getScoreMultiplier(),
      maxHintsPerAttempt: g.config.maxHintsPerAttempt,
      hsScopeOnly: g.config.hsScopeOnly,
      defenderId: defender.id,
      defenderName: defender.name,
      isMyDefense,
      teams: g.teams.map((t) => ({
        id: t.id,
        name: t.name,
        score: t.score,
        pieces: t.pieces,
        usedCount: t.usedWords.length,
        hasSubmittedGuess: this.pendingGuesses.has(t.id),
      })),
      // Only send the recipient's OWN remaining envelope words!
      myEnvelope:
        recipient && recipient.teamId
          ? (() => {
              const myTeam = g.teams.find((t) => t.id === recipient.teamId);
              if (!myTeam) return [];
              const used = new Set(myTeam.usedWords);
              return myTeam.envelope.filter((e) => !used.has(e.word));
            })()
          : [],
      canUsePiece: recipient?.teamId ? g.canTeamUsePieceOnCurrentWord(recipient.teamId) : false,
      mySubmittedGuess: recipient?.teamId ? this.pendingGuesses.get(recipient.teamId) || null : null,
      turn: g.currentTurn
        ? {
            round: g.currentTurn.round,
            multiplier: g.currentTurn.multiplier,
            defenderId: g.currentTurn.defenderId,
            defenderName: g.currentTurn.defenderName,
            attempt: g.currentTurn.attempt,
            attemptHintCount: g.currentTurn.attemptHintCount,
            attemptEndedReason: g.currentTurn.attemptEndedReason,
            hints: g.currentTurn.hints,
            attemptResults: g.currentTurn.attemptResults,
            winnerTeamIds: g.currentTurn.winnerTeamIds,
            defenderPointsEarned: g.currentTurn.defenderPointsEarned,
            // ONLY reveal hiddenEntry to defender OR after TURN_REVIEW / GAME_OVER!
            hiddenEntry:
              isMyDefense || g.phase === "TURN_REVIEW" || g.phase === "GAME_OVER"
                ? g.currentTurn.hiddenEntry
                : null,
            topNeighbors:
              g.phase === "TURN_REVIEW" || g.phase === "GAME_OVER" ? g.currentTurn.topNeighbors : [],
          }
        : null,
      leaderboard: g.phase === "GAME_OVER" ? g.getLeaderboard() : [],
      turnHistory: g.phase === "GAME_OVER" ? g.turnHistory : [],
    };

    return base;
  }

  _broadcastState(extra = {}) {
    if (this.role !== "host") return;
    // Update host's own UI
    this.viewState = this._buildStateForPlayer("host", extra);
    this.onStateChange(this.viewState);

    // Send per-player sanitized state to each connected guest
    for (const [playerId, conn] of this.connections.entries()) {
      if (!conn || !conn.open) continue;
      try {
        conn.send({
          type: "STATE_SYNC",
          state: this._buildStateForPlayer(playerId, extra),
        });
      } catch {
        // ignore transient send errors
      }
    }
  }
}
