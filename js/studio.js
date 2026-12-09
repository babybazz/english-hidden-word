/**
 * Teacher Custom Word Bank Studio.
 * Parses pasted English vocabulary lists (CSV / TSV / "word - 뜻" / newline-separated),
 * validates every word against the 20,000-word embedding dictionary,
 * supports localStorage persistence, JSON export/import, and compact URL sharing.
 */

const CUSTOM_PACKS_STORAGE_KEY = "ehw_custom_packs_v1";

/**
 * Parse raw pasted text into candidate entries:
 * Supports formats:
 *   - "raincoat, umbrella, volcano"
 *   - "raincoat - 우비\numbrella : 우산"
 *   - "raincoat\t우비\tA waterproof coat"
 */
export function parseRawWordList(rawText) {
  const lines = String(rawText || "")
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);

  const parsed = [];
  for (const line of lines) {
    // If line has tab or dash/colon delimiter with Korean/definition, treat as single annotated line
    if (/[\t:\-–—]/.test(line) && !line.includes(",")) {
      const parts = line.split(/\t|\s*[:\-–—]\s*/).map((p) => p.trim());
      if (parts[0]) {
        parsed.push({
          rawWord: parts[0],
          ko: parts[1] || "",
          def: parts[2] || "",
        });
      }
      continue;
    }

    // Otherwise split by comma or semicolon (supports pasted comma-separated vocab lists)
    const tokens = line.split(/[,;]+/).map((t) => t.trim()).filter(Boolean);
    for (const tok of tokens) {
      const sub = tok.split(/\s*[:\-–—]\s*/).map((p) => p.trim());
      if (sub[0]) {
        parsed.push({
          rawWord: sub[0],
          ko: sub[1] || "",
          def: sub[2] || "",
        });
      }
    }
  }
  return parsed;
}

/**
 * Validate parsed word list against SimilarityEngine vocabulary.
 */
export function validateCustomWords(engine, rawText) {
  const parsed = parseRawWordList(rawText);
  const valid = [];
  const invalid = [];
  const duplicates = [];
  const seen = new Set();

  for (const item of parsed) {
    const resolved = engine.resolveWord(item.rawWord, { preferSingular: true });
    if (!resolved.found) {
      invalid.push({
        raw: item.rawWord,
        suggestions: resolved.suggestions,
      });
      continue;
    }
    if (seen.has(resolved.word)) {
      duplicates.push(resolved.word);
      continue;
    }
    seen.add(resolved.word);
    valid.push({
      word: resolved.word,
      ko: item.ko || "",
      def: item.def || "",
      normalizedFrom: resolved.normalizedByLemma ? item.rawWord : null,
      inHsScope: engine.isInHighSchoolScope(resolved.word),
    });
  }

  return { valid, invalid, duplicates };
}

/**
 * Save and load custom packs from localStorage.
 */
export function loadSavedCustomPacks() {
  try {
    const raw = localStorage.getItem(CUSTOM_PACKS_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

export function saveCustomPacks(packs) {
  try {
    localStorage.setItem(CUSTOM_PACKS_STORAGE_KEY, JSON.stringify(packs));
  } catch {
    // Ignore quota errors
  }
}

/**
 * Encode a custom pack cleanly into a shareable URL hash parameter (UTF-8 safe Base64).
 */
export function encodePackToShareHash(pack) {
  const payload = {
    n: pack.name,
    w: pack.words.map((item) => (item.ko ? `${item.word}|${item.ko}` : item.word)),
  };
  const jsonStr = JSON.stringify(payload);
  const bytes = new TextEncoder().encode(jsonStr);
  let bin = "";
  for (let i = 0; i < bytes.length; i++) {
    bin += String.fromCharCode(bytes[i]);
  }
  const b64 = btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
  return `#pack=${b64}`;
}

/**
 * Decode a custom pack from URL hash if present.
 */
export function decodePackFromShareHash(hashStr) {
  if (!hashStr || !hashStr.includes("pack=")) return null;
  try {
    const match = hashStr.match(/pack=([A-Za-z0-9\-_]+)/);
    if (!match) return null;
    let b64 = match[1].replace(/-/g, "+").replace(/_/g, "/");
    while (b64.length % 4 !== 0) b64 += "=";
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const jsonStr = new TextDecoder().decode(bytes);
    const payload = JSON.parse(jsonStr);
    if (!payload || !Array.isArray(payload.w)) return null;

    const words = payload.w
      .map((entry) => {
        const [word, ko = ""] = String(entry).split("|");
        return { word: word.trim().toLowerCase(), ko: ko.trim(), def: "" };
      })
      .filter((item) => item.word);

    return {
      id: `shared_${Date.now()}`,
      name: String(payload.n || "공유된 커스텀 단어장").slice(0, 60),
      nameEn: "Shared Custom Pack",
      difficulty: "교사 커스텀",
      description: `URL 링크로 불러온 단어장 (${words.length}개)`,
      isCustom: true,
      words,
    };
  } catch {
    return null;
  }
}
