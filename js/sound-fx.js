/**
 * Classroom-ready Web Audio API sound effects for Hidden Word.
 * Generates dramatic tension ticks, similarity reveal chimes, 95%+ alert siren,
 * timer warnings, and round victory fanfares with zero external audio assets.
 */

const STORAGE_MUTE_KEY = "ehw_sound_muted";

export class SoundFX {
  constructor() {
    this.ctx = null;
    this.muted = this._loadMuted();
  }

  _loadMuted() {
    try {
      return localStorage.getItem(STORAGE_MUTE_KEY) === "1";
    } catch {
      return false;
    }
  }

  setMuted(muted) {
    this.muted = Boolean(muted);
    try {
      localStorage.setItem(STORAGE_MUTE_KEY, this.muted ? "1" : "0");
    } catch {
      // Ignore storage errors in restricted environments
    }
  }

  toggleMute() {
    this.setMuted(!this.muted);
    return this.muted;
  }

  _ensureContext() {
    if (this.muted) return null;
    if (typeof window === "undefined") return null;
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return null;
    if (!this.ctx) {
      this.ctx = new AudioCtx();
    }
    if (this.ctx.state === "suspended") {
      this.ctx.resume().catch(() => {});
    }
    return this.ctx;
  }

  _tone(freq, startOffsetSec, durationSec, type = "sine", peakGain = 0.14) {
    const ctx = this._ensureContext();
    if (!ctx) return;

    const now = ctx.currentTime + startOffsetSec;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = type;
    osc.frequency.setValueAtTime(freq, now);

    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.exponentialRampToValueAtTime(peakGain, now + 0.015);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + durationSec);

    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + durationSec + 0.02);
  }

  /** Subtle mechanical tick while similarity gauge climbs */
  playTick(progressRatio = 0.5) {
    const baseFreq = 320 + progressRatio * 480;
    this._tone(baseFreq, 0, 0.04, "triangle", 0.05);
  }

  /** Reveal chime scaled to similarity score */
  playReveal(scorePct) {
    if (scorePct >= 95.0) {
      this.playThresholdAlert();
      return;
    }
    if (scorePct >= 80.0) {
      this._tone(523.25, 0.0, 0.14, "triangle", 0.14);
      this._tone(659.25, 0.09, 0.16, "triangle", 0.15);
      this._tone(783.99, 0.18, 0.28, "sine", 0.16);
    } else if (scorePct >= 45.0) {
      this._tone(440.0, 0.0, 0.14, "sine", 0.12);
      this._tone(554.37, 0.1, 0.22, "sine", 0.12);
    } else {
      this._tone(261.63, 0.0, 0.16, "sine", 0.1);
      this._tone(220.0, 0.12, 0.22, "sine", 0.09);
    }
  }

  /** Dramatic 95%+ threshold trigger alert */
  playThresholdAlert() {
    this._tone(587.33, 0.0, 0.14, "sawtooth", 0.11);
    this._tone(880.0, 0.12, 0.18, "sawtooth", 0.12);
    this._tone(1174.66, 0.26, 0.42, "triangle", 0.15);
  }

  /** Correct guess victory fanfare */
  playCorrect() {
    this._tone(523.25, 0.0, 0.12, "triangle", 0.14);
    this._tone(659.25, 0.1, 0.12, "triangle", 0.14);
    this._tone(783.99, 0.2, 0.14, "triangle", 0.15);
    this._tone(1046.5, 0.32, 0.38, "triangle", 0.17);
  }

  /** Defense survived / nobody guessed */
  playDefenseWin() {
    this._tone(392.0, 0.0, 0.16, "triangle", 0.13);
    this._tone(493.88, 0.14, 0.16, "triangle", 0.13);
    this._tone(587.33, 0.28, 0.34, "triangle", 0.14);
  }

  /** Countdown warning beep for final 10 seconds */
  playCountdownBeep(isFinal = false) {
    if (isFinal) {
      this._tone(330, 0, 0.35, "sawtooth", 0.12);
    } else {
      this._tone(660, 0, 0.08, "sine", 0.08);
    }
  }
}
