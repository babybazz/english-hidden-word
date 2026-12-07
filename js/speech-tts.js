/**
 * Native browser Web Speech API (TTS) English pronunciation helper.
 * Picks a crisp en-US / en-GB voice at classroom-friendly speed (0.92x).
 */

export class EnglishSpeech {
  constructor() {
    this.supported = typeof window !== "undefined" && "speechSynthesis" in window;
    this.voice = null;
    if (this.supported) {
      this._selectVoice();
      if (typeof window.speechSynthesis.onvoiceschanged !== "undefined") {
        window.speechSynthesis.onvoiceschanged = () => this._selectVoice();
      }
    }
  }

  _selectVoice() {
    if (!this.supported) return;
    const voices = window.speechSynthesis.getVoices() || [];
    if (!voices.length) return;
    this.voice =
      voices.find((v) => /en-US/i.test(v.lang) && /Google|Samantha|Alex|Natural|Neural/i.test(v.name)) ||
      voices.find((v) => /^en-US$/i.test(v.lang)) ||
      voices.find((v) => /^en-/i.test(v.lang)) ||
      null;
  }

  speak(word) {
    if (!this.supported || !word) return false;
    try {
      window.speechSynthesis.cancel();
      const utter = new SpeechSynthesisUtterance(String(word).trim());
      utter.lang = this.voice ? this.voice.lang : "en-US";
      if (this.voice) utter.voice = this.voice;
      utter.rate = 0.92;
      utter.pitch = 1.0;
      window.speechSynthesis.speak(utter);
      return true;
    } catch {
      return false;
    }
  }
}
