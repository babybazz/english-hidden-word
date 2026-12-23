/**
 * Browser-Native v3.0 3-Axis English Semantic Similarity Engine.
 * Zero API keys, zero server calls, ~6ms per hidden-word profile in pure JS.
 *
 * True 3-Axis Architecture (matching The Devil's Plan: Dead Again <Hidden Word>):
 *   Axis 1 — Semantic Meaning   : vec_semantic.bin (128d Int8: ConceptNet Numberbatch + MiniLM WordNet Definitions)
 *   Axis 2 — Contextual Co-occur: vec_context.bin  (96d Int8 : Arctic-XS Contextual + GloVe 6B Co-occurrence)
 *   Axis 3 — Relational Graph   : wordnet.json     (Princeton WordNet 3.0 domains, hypernyms, direct syn/meronym/antonym links)
 *   POS & Common-Noun Filter    : pos.bin          (Noun/Verb/Adj/Adv/PrimaryNoun/ProperNoun bitmask)
 */

export const POS_FLAGS = Object.freeze({
  NOUN: 1 << 0,
  VERB: 1 << 1,
  ADJ: 1 << 2,
  ADV: 1 << 3,
  PRIMARY_NOUN: 1 << 4,
  PROPER_NOUN: 1 << 5,
  HS_SCOPE: 1 << 6,
  PLURAL_DUP: 1 << 7,
});

export const CN_RELATION_KO = Object.freeze([
  "유의·상위 개념",
  "부분·구성 관계",
  "용도·기능 관계",
  "장소·장면 공생",
  "원인·결과 관계",
  "핵심 인간 연상",
]);

const SIMPLE_SUFFIXES = new Set([
  "s", "es", "ed", "er", "est", "ing", "ly", "al", "ic", "y", "d", "n", "r",
]);

const IRREGULAR_PLURALS = Object.freeze({
  children: "child",
  mice: "mouse",
  teeth: "tooth",
  feet: "foot",
  geese: "goose",
  women: "woman",
  men: "man",
  oxen: "ox",
  people: "person",
  cacti: "cactus",
  fungi: "fungus",
  nuclei: "nucleus",
  radii: "radius",
  alumni: "alumnus",
  criteria: "criterion",
  phenomena: "phenomenon",
  analyses: "analysis",
  crises: "crisis",
  theses: "thesis",
  oases: "oasis",
  axes: "axis",
  diagnoses: "diagnosis",
  hypotheses: "hypothesis",
  leaves: "leaf",
  knives: "knife",
  wolves: "wolf",
  wives: "wife",
  lives: "life",
  halves: "half",
  shelves: "shelf",
  thieves: "thief",
  loaves: "loaf",
  calves: "calf",
  scarves: "scarf",
  potatoes: "potato",
  tomatoes: "tomato",
  heroes: "hero",
  echoes: "echo",
  volcanoes: "volcano",
  tornadoes: "tornado",
  mosquitoes: "mosquito",
});

// Deduplicate British/American spelling pairs and singular/plural pair duplicates (e.g. organisation -> organization, stair -> stairs)
const VARIANT_TO_CANONICAL = Object.freeze({
  acknowledgement: "acknowledgment",
  aeroplane: "airplane",
  ageing: "aging",
  aluminium: "aluminum",
  amphitheatre: "amphitheater",
  analyse: "analyze",
  apologise: "apologize",
  armour: "armor",
  artefact: "artifact",
  authorisation: "authorization",
  ax: "axe",
  behaviour: "behavior",
  calibre: "caliber",
  cancelled: "canceled",
  cancelling: "canceling",
  catalogue: "catalog",
  centre: "center",
  characterisation: "characterization",
  cheque: "check",
  civilisation: "civilization",
  colonisation: "colonization",
  colour: "color",
  colours: "color",
  counselling: "counseling",
  counsellor: "counselor",
  criticise: "criticize",
  defence: "defense",
  demeanour: "demeanor",
  dialog: "dialogue",
  diarrhoea: "diarrhea",
  dishonour: "dishonor",
  doughnut: "donut",
  draught: "draft",
  endeavour: "endeavor",
  enrolment: "enrollment",
  equaliser: "equalizer",
  favour: "favor",
  fertiliser: "fertilizer",
  fervour: "fervor",
  fibre: "fiber",
  flavour: "flavor",
  foetus: "fetus",
  fulfilment: "fulfillment",
  globalisation: "globalization",
  grey: "gray",
  haemorrhage: "hemorrhage",
  harbour: "harbor",
  honour: "honor",
  humour: "humor",
  industrialisation: "industrialization",
  jewellery: "jewelry",
  judgement: "judgment",
  kilometre: "kilometer",
  labelled: "labeled",
  labelling: "labeling",
  labour: "labor",
  leukaemia: "leukemia",
  liberalisation: "liberalization",
  licence: "license",
  litre: "liter",
  lustre: "luster",
  manoeuvre: "maneuver",
  marvellous: "marvelous",
  metre: "meter",
  minimise: "minimize",
  mobilisation: "mobilization",
  modelled: "modeled",
  modelling: "modeling",
  modernisation: "modernization",
  mould: "mold",
  neighbour: "neighbor",
  neighbourhood: "neighborhood",
  odour: "odor",
  offence: "offense",
  optimisation: "optimization",
  organisation: "organization",
  organise: "organize",
  organiser: "organizer",
  organising: "organizing",
  paedophile: "pedophile",
  parlour: "parlor",
  plough: "plow",
  practise: "practice",
  pretence: "pretense",
  privatisation: "privatization",
  programme: "program",
  realisation: "realization",
  realise: "realize",
  realising: "realizing",
  recognise: "recognize",
  recognising: "recognizing",
  reorganisation: "reorganization",
  rigour: "rigor",
  rumour: "rumor",
  saviour: "savior",
  savour: "savor",
  scepticism: "skepticism",
  signalling: "signaling",
  specialising: "specializing",
  spectre: "specter",
  splendour: "splendor",
  stabilisation: "stabilization",
  stair: "stairs",
  sulphur: "sulfur",
  theatre: "theater",
  travelled: "traveled",
  traveller: "traveler",
  travelling: "traveling",
  tumour: "tumor",
  tyre: "tire",
  utilisation: "utilization",
  valour: "valor",
  vapour: "vapor",
  vigour: "vigor",
  watercolour: "watercolor",
  whisky: "whiskey",
  woollen: "woolen",
  yoghurt: "yogurt",
});

function commonPrefixLen(a, b) {
  const limit = Math.min(a.length, b.length);
  let i = 0;
  while (i < limit && a.charCodeAt(i) === b.charCodeAt(i)) i++;
  return i;
}

/**
 * Bounded Levenshtein distance (returns maxDist + 1 if distance exceeds maxDist).
 */
export function levenshteinBounded(a, b, maxDist = 2) {
  const m = a.length;
  const n = b.length;
  if (Math.abs(m - n) > maxDist) return maxDist + 1;
  if (a === b) return 0;

  let prev = new Int32Array(n + 1);
  let curr = new Int32Array(n + 1);
  for (let j = 0; j <= n; j++) prev[j] = j;

  for (let i = 1; i <= m; i++) {
    curr[0] = i;
    let rowMin = i;
    const ca = a.charCodeAt(i - 1);
    for (let j = 1; j <= n; j++) {
      const cost = ca === b.charCodeAt(j - 1) ? 0 : 1;
      let val = prev[j] + 1;
      const ins = curr[j - 1] + 1;
      const sub = prev[j - 1] + cost;
      if (ins < val) val = ins;
      if (sub < val) val = sub;
      curr[j] = val;
      if (val < rowMin) rowMin = val;
    }
    if (rowMin > maxDist) return maxDist + 1;
    const tmp = prev;
    prev = curr;
    curr = tmp;
  }
  return prev[n];
}

export class SimilarityEngine {
  constructor() {
    this.ready = false;
    this.words = [];
    this.wordToIdx = new Map();

    // Axis 1: Semantic Meaning space (also aliased to .vectors / .dims / .invNorms for Radar)
    this.semDims = 128;
    this.semVectors = null; // Int8Array (N * semDims)
    this.semInvNorms = null; // Float32Array (N)
    this.dims = 128;
    this.vectors = null;
    this.invNorms = null;

    // Axis 2: Contextual Co-occurrence & Human Association space
    this.ctxDims = 128;
    this.ctxVectors = null; // Int8Array (N * ctxDims)
    this.ctxInvNorms = null; // Float32Array (N)

    // Axis 3: WordNet POS + Relational Graph
    this.posFlags = null; // Uint8Array (N)
    this.wordnet = null; // { lexnames, lexnamesKo, domains, concepts, chains, links }

    this.meta = null;
    this.calibration = null;
    this._profileCache = new Map();
  }

  /**
   * Load v3.0 3-axis model files in browser via parallel fetch().
   */
  async loadFromUrls(
    vocabUrl = "./data/vocab.json",
    semUrl = "./data/vec_semantic.bin",
    onProgress = null,
    posUrl = "./data/pos.bin",
    wordnetUrl = "./data/wordnet.json",
    ctxUrl = "./data/vec_context.bin"
  ) {
    if (onProgress) onProgress(12, "영어 단어 사전 불러오는 중...");
    const [vocabRes, semRes, ctxRes, posRes, wnRes] = await Promise.all([
      fetch(vocabUrl),
      fetch(semUrl),
      fetch(ctxUrl),
      fetch(posUrl),
      fetch(wordnetUrl),
    ]);
    if (!vocabRes.ok) throw new Error(`Failed to load ${vocabUrl}: HTTP ${vocabRes.status}`);
    if (!semRes.ok) throw new Error(`Failed to load ${semUrl}: HTTP ${semRes.status}`);
    if (!ctxRes.ok) throw new Error(`Failed to load ${ctxUrl}: HTTP ${ctxRes.status}`);
    if (!posRes.ok) throw new Error(`Failed to load ${posUrl}: HTTP ${posRes.status}`);
    if (!wnRes.ok) throw new Error(`Failed to load ${wordnetUrl}: HTTP ${wnRes.status}`);

    if (onProgress) onProgress(64, "유사도 데이터 준비 중...");
    const [vocabData, semBuf, ctxBuf, posBuf, wnData] = await Promise.all([
      vocabRes.json(),
      semRes.arrayBuffer(),
      ctxRes.arrayBuffer(),
      posRes.arrayBuffer(),
      wnRes.json(),
    ]);

    if (onProgress) onProgress(88, "게임 준비 중...");
    this.loadFromBuffers(
      vocabData,
      new Int8Array(semBuf),
      new Uint8Array(posBuf),
      wnData,
      new Int8Array(ctxBuf)
    );
    if (onProgress) onProgress(100, "준비 완료!");
    return this;
  }

  /**
   * Initialize directly from parsed buffers (works in Browser & Node.js tests).
   */
  loadFromBuffers(vocabData, semInt8, uint8Pos = null, wordnetData = null, ctxInt8 = null) {
    const words = vocabData.words;
    const count = words.length;
    const semDims = Number(vocabData.semanticDims || vocabData.dims || 128);
    const ctxDims = Number(vocabData.contextDims || 128);

    if (semInt8.length !== count * semDims) {
      throw new Error(
        `Semantic vector buffer mismatch: expected ${count * semDims} bytes, got ${semInt8.length}`
      );
    }
    if (ctxInt8 && ctxInt8.length !== count * ctxDims) {
      throw new Error(
        `Context vector buffer mismatch: expected ${count * ctxDims} bytes, got ${ctxInt8.length}`
      );
    }

    this.meta = vocabData;
    this.calibration = vocabData.calibration;
    this.words = words;
    this.semDims = semDims;
    this.dims = semDims;
    this.semVectors = semInt8;
    this.vectors = semInt8;

    this.ctxDims = ctxInt8 ? ctxDims : 0;
    this.ctxVectors = ctxInt8 || null;

    this.posFlags =
      uint8Pos && uint8Pos.length === count
        ? uint8Pos
        : new Uint8Array(count).fill(POS_FLAGS.NOUN | POS_FLAGS.PRIMARY_NOUN);
    this.wordnet = wordnetData;
    this.wordToIdx = new Map();
    this.semInvNorms = new Float32Array(count);
    this.invNorms = this.semInvNorms;
    this.ctxInvNorms = ctxInt8 ? new Float32Array(count) : null;

    for (let i = 0; i < count; i++) {
      this.wordToIdx.set(words[i], i);

      const sOff = i * semDims;
      let sSumSq = 0;
      for (let d = 0; d < semDims; d++) {
        const v = semInt8[sOff + d];
        sSumSq += v * v;
      }
      this.semInvNorms[i] = sSumSq > 0 ? 1.0 / Math.sqrt(sSumSq) : 0.0;

      if (ctxInt8) {
        const cOff = i * ctxDims;
        let cSumSq = 0;
        for (let d = 0; d < ctxDims; d++) {
          const v = ctxInt8[cOff + d];
          cSumSq += v * v;
        }
        this.ctxInvNorms[i] = cSumSq > 0 ? 1.0 / Math.sqrt(cSumSq) : 0.0;
      }
    }

    this.variantIndices = new Set();
    for (const [variant, canonical] of Object.entries(VARIANT_TO_CANONICAL)) {
      const vIdx = this.wordToIdx.get(variant);
      const cIdx = this.wordToIdx.get(canonical);
      if (vIdx !== undefined && cIdx !== undefined && vIdx !== cIdx) {
        this.variantIndices.add(vIdx);
      }
    }

    this._profileCache.clear();
    this.ready = true;
    return this;
  }

  sanitize(raw) {
    return String(raw || "")
      .trim()
      .toLowerCase()
      .replace(/[^a-z]/g, "");
  }

  canonicalizeVariant(word) {
    const clean = this.sanitize(word);
    const mapped = VARIANT_TO_CANONICAL[clean];
    if (mapped && this.wordToIdx.has(mapped)) {
      return mapped;
    }
    return clean;
  }

  isSpellingVariant(word) {
    const idx = this.wordToIdx.get(this.sanitize(word));
    return idx !== undefined && Boolean(this.variantIndices && this.variantIndices.has(idx));
  }

  /* ========================================================================
     WordNet POS & Proper-Noun Inspection
     ======================================================================== */

  getPosInfo(word) {
    const idx = this.wordToIdx.get(this.sanitize(word));
    if (idx === undefined) {
      return {
        isNoun: false,
        isVerb: false,
        isAdj: false,
        isAdv: false,
        isPrimaryNoun: false,
        isProperNoun: false,
        labels: [],
        primaryLabel: "미분류",
      };
    }
    const f = this.posFlags[idx];
    const isNoun = Boolean(f & POS_FLAGS.NOUN);
    const isVerb = Boolean(f & POS_FLAGS.VERB);
    const isAdj = Boolean(f & POS_FLAGS.ADJ);
    const isAdv = Boolean(f & POS_FLAGS.ADV);
    const isPrimaryNoun = Boolean(f & POS_FLAGS.PRIMARY_NOUN);
    const isProperNoun = Boolean(f & POS_FLAGS.PROPER_NOUN);

    const labels = [];
    if (isProperNoun) labels.push("고유명사");
    else if (isNoun) labels.push("명사");
    if (isAdj) labels.push("형용사");
    if (isVerb) labels.push("동사");
    if (isAdv) labels.push("부사");

    let primaryLabel = "명사";
    if (isProperNoun) primaryLabel = "고유명사";
    else if (isPrimaryNoun) primaryLabel = "명사";
    else if (isAdj && !isNoun) primaryLabel = "형용사";
    else if (isVerb && !isNoun) primaryLabel = "동사";
    else if (isAdv && !isNoun) primaryLabel = "부사";
    else if (isNoun) primaryLabel = "명사";
    else if (labels.length > 0) primaryLabel = labels[0];
    else primaryLabel = "기타 품사";

    return { isNoun, isVerb, isAdj, isAdv, isPrimaryNoun, isProperNoun, labels, primaryLabel };
  }

  isNoun(word) {
    const idx = this.wordToIdx.get(this.sanitize(word));
    return idx !== undefined && Boolean(this.posFlags[idx] & POS_FLAGS.NOUN);
  }

  isPrimaryNoun(word) {
    const idx = this.wordToIdx.get(this.sanitize(word));
    return idx !== undefined && Boolean(this.posFlags[idx] & POS_FLAGS.PRIMARY_NOUN);
  }

  isProperNoun(word) {
    const idx = this.wordToIdx.get(this.sanitize(word));
    return idx !== undefined && Boolean(this.posFlags[idx] & POS_FLAGS.PROPER_NOUN);
  }

  isInHighSchoolScope(word) {
    const idx = this.wordToIdx.get(this.sanitize(word));
    return idx !== undefined && Boolean(this.posFlags[idx] & POS_FLAGS.HS_SCOPE);
  }

  isPluralDup(word) {
    const idx = this.wordToIdx.get(this.sanitize(word));
    return idx !== undefined && Boolean(this.posFlags[idx] & POS_FLAGS.PLURAL_DUP);
  }

  getHighSchoolNounCount() {
    if (!this.posFlags) return 0;
    let cnt = 0;
    for (let i = 0; i < this.posFlags.length; i++) {
      if (this.variantIndices && this.variantIndices.has(i)) continue;
      const f = this.posFlags[i];
      if ((f & POS_FLAGS.PRIMARY_NOUN) && (f & POS_FLAGS.HS_SCOPE) && !(f & POS_FLAGS.PLURAL_DUP)) {
        cnt++;
      }
    }
    return cnt;
  }

  _passesPoolFilter(idx, nounsOnly, hsScopeOnly) {
    if (this.variantIndices && this.variantIndices.has(idx)) return false;
    const f = this.posFlags[idx];
    if (f & POS_FLAGS.PLURAL_DUP) return false;
    if (nounsOnly && !(f & POS_FLAGS.PRIMARY_NOUN)) return false;
    if (hsScopeOnly && !(f & POS_FLAGS.HS_SCOPE)) return false;
    return true;
  }

  /* ========================================================================
     WordNet & ConceptNet 5.7 Typed Relational Helpers + Real 3-Axis Analysis
     ======================================================================== */

  _getWordNetRelation(idxA, idxB) {
    let domainA = "";
    let domainB = "";
    let sameDomain = false;
    let sharedConcept = null;
    let sharedDepthScore = 0;
    let directLink = false;
    let cnRelCode = null;
    let cnRelLabel = null;
    let haTier = 0;

    if (this.wordnet && idxA !== undefined && idxB !== undefined) {
      const domIdA = this.wordnet.domains[idxA] || 0;
      const domIdB = this.wordnet.domains[idxB] || 0;
      domainA = this.wordnet.lexnamesKo[domIdA] || "";
      domainB = this.wordnet.lexnamesKo[domIdB] || "";
      sameDomain = domIdA > 0 && domIdA === domIdB;

      const linksA = this.wordnet.links && this.wordnet.links[String(idxA)];
      if (linksA && linksA.includes(idxB)) {
        directLink = true;
      }

      const cnFlat = this.wordnet.cn && this.wordnet.cn[String(idxA)];
      if (cnFlat) {
        for (let k = 0; k < cnFlat.length; k += 2) {
          if (cnFlat[k] === idxB) {
            cnRelCode = cnFlat[k + 1];
            cnRelLabel = CN_RELATION_KO[cnRelCode] || "핵심 인간 연상";
            break;
          }
        }
      }

      const haFlatA = this.wordnet.ha && this.wordnet.ha[String(idxA)];
      if (haFlatA) {
        for (let k = 0; k < haFlatA.length; k += 2) {
          if (haFlatA[k] === idxB) {
            haTier = Math.max(haTier, haFlatA[k + 1] || 0);
            break;
          }
        }
      }
      const haFlatB = this.wordnet.ha && this.wordnet.ha[String(idxB)];
      if (haFlatB) {
        for (let k = 0; k < haFlatB.length; k += 2) {
          if (haFlatB[k] === idxA) {
            haTier = Math.max(haTier, haFlatB[k + 1] || 0);
            break;
          }
        }
      }

      const chainA = this.wordnet.chains[String(idxA)] || [];
      const chainB = this.wordnet.chains[String(idxB)] || [];
      if (chainA.length > 0 && chainB.length > 0) {
        const setB = new Map();
        chainB.forEach((cid, pos) => setB.set(cid, pos));
        for (let posA = 0; posA < chainA.length; posA++) {
          const cid = chainA[posA];
          if (setB.has(cid)) {
            const posB = setB.get(cid);
            sharedConcept = (this.wordnet.concepts[cid] || "").replace(/_/g, " ");
            sharedDepthScore = Math.max(0.5, 1.0 - (posA + posB) * 0.12);
            break;
          }
        }
      }
    }

    return {
      domainA,
      domainB,
      sameDomain,
      sharedConcept,
      sharedDepthScore,
      directLink,
      cnRelCode,
      cnRelLabel,
      haTier,
    };
  }

  /**
   * True 3-Axis Broadcast Analysis computed from 3 independent models:
   *   1. semantic   <- vec_semantic.bin (Numberbatch + MiniLM OEWN-2024 + ConceptNet Definitions)
   *   2. context    <- vec_context.bin  (Arctic-XS + GloVe 6B Co-occurrence)
   *   3. relational <- wordnet.json     (WordNet 3.0 + ConceptNet 5.7 typed common-sense graph)
   */
  analyzeThreeAxes(hiddenWord, hintWord, calibratedScore, profile = null) {
    const h = this.sanitize(hiddenWord);
    const w = this.sanitize(hintWord);
    const idxA = this.wordToIdx.get(h);
    const idxB = this.wordToIdx.get(w);
    const rel = this._getWordNetRelation(idxA, idxB);

    if (h === w) {
      return {
        semantic: 100,
        context: 100,
        relational: 100,
        sharedConcept: rel.sharedConcept,
        cnRelLabel: rel.cnRelLabel,
        directLink: true,
        domainA: rel.domainA,
        domainB: rel.domainB,
        sameDomain: true,
        summary: "히든 워드와 완벽히 일치하는 동일 단어입니다.",
      };
    }

    // Calibrate Axis 1 (Semantic Meaning) & Axis 2 (Contextual Co-occurrence) independently!
    let semantic;
    let context;
    if (profile && idxB !== undefined) {
      semantic = Math.round(this.calibrateCosine(profile.semCosines[idxB], profile.semAnchorsX));
      context = profile.ctxCosines
        ? Math.round(this.calibrateCosine(profile.ctxCosines[idxB], profile.ctxAnchorsX))
        : Math.round(Math.max(1, Math.min(99, calibratedScore * 0.94)));
    } else {
      semantic = Math.round(Math.max(1, Math.min(99, calibratedScore)));
      context = Math.round(Math.max(1, Math.min(99, calibratedScore * 0.94)));
    }

    // Axis 3 (Relational Structure): Human Free-Association + ConceptNet + WordNet taxonomy
    const s = Math.max(0, Math.min(100, calibratedScore));
    let relational;
    if (rel.haTier >= 3 || (rel.directLink && rel.cnRelLabel)) {
      relational = Math.round(Math.min(99, Math.max(88, s * 0.52 + 48)));
    } else if (rel.haTier === 2 || rel.cnRelLabel) {
      relational = Math.round(Math.min(97, Math.max(78, s * 0.55 + 42)));
    } else if (rel.haTier === 1 || rel.directLink) {
      relational = Math.round(Math.min(96, Math.max(72, s * 0.55 + 40)));
    } else if (rel.sharedConcept) {
      relational = Math.round(Math.min(96, s * 0.52 + rel.sharedDepthScore * 44));
    } else if (rel.sameDomain) {
      relational = Math.round(Math.min(92, s * 0.62 + 22));
    } else {
      relational = Math.round(Math.max(1, Math.min(78, s * 0.52)));
    }

    // Generate natural Korean 1-sentence commentary from 3-axis + human association
    let summary = "";
    const ctxMinusSem = context - semantic;
    const semMinusCtx = semantic - context;

    if (s >= 90) {
      if (rel.cnRelLabel) {
        summary = `[${rel.cnRelLabel}]로 직접 연결된 아주 가까운 핵심 연관어입니다.`;
      } else if (rel.haTier >= 2) {
        summary = "사람들이 가장 먼저 떠올리는 매우 강력한 핵심 연상어입니다.";
      } else if (rel.directLink) {
        summary = "의미와 문맥, 관계가 모두 최상위로 맞닿은 핵심 연관어입니다.";
      } else if (rel.sharedConcept) {
        summary = `의미와 문맥이 모두 매우 가깝고 '${rel.sharedConcept}' 계통을 공유합니다.`;
      } else if (rel.sameDomain && rel.domainA) {
        summary = `같은 '${rel.domainA}' 영역에서 의미와 문맥이 아주 가깝게 연결됩니다.`;
      } else {
        summary = "의미와 문맥이 모두 극도로 가까운 핵심 연관어입니다.";
      }
    } else if (s >= 42) {
      if (rel.cnRelLabel) {
        const extra = ctxMinusSem >= 14 ? " 같은 장면에서도 자주 함께 쓰입니다." : "";
        summary = `[${rel.cnRelLabel}]로 이어지는 연관 단어입니다.${extra}`;
      } else if (rel.haTier >= 1) {
        summary = "같은 상황이나 주제에서 자연스럽게 함께 떠오르는 연상어입니다.";
      } else if (ctxMinusSem >= 16) {
        summary = "뜻 자체는 다르지만 같은 장면이나 문맥에서 자주 함께 등장하는 단어입니다.";
      } else if (semMinusCtx >= 16) {
        summary = rel.sharedConcept
          ? `일상 장면은 다소 다르지만 '${rel.sharedConcept}' 계통으로 의미가 겹칩니다.`
          : "일상 문맥보다 사전적 의미와 개념이 더 가깝게 연결됩니다.";
      } else if (rel.directLink) {
        summary = "유의·구성·대립 등 직접적인 관계로 이어지며 문맥 연관성도 뚜렷합니다.";
      } else if (rel.sharedConcept) {
        summary = `같은 '${rel.sharedConcept}' 계통에 속하며 의미와 문맥이 고르게 가깝습니다.`;
      } else if (!rel.sameDomain && rel.domainA && rel.domainB) {
        summary = "분류는 다르지만 같은 주제나 장면에서 자주 함께 쓰입니다.";
      } else if (rel.sameDomain && rel.domainA) {
        summary = `같은 '${rel.domainA}' 영역에 속하며 주제적 거리가 가깝습니다.`;
      } else {
        summary = "의미와 문맥이 고르게 연결된 같은 주제군 단어입니다.";
      }
    } else if (s >= 18) {
      if (rel.cnRelLabel) {
        summary = `뜻은 다르지만 [${rel.cnRelLabel}]로 간접 연결된 연상어입니다.`;
      } else if (ctxMinusSem >= 18) {
        summary = "뜻 자체는 다르지만 특정 상황 속에서 간접적으로 함께 쓰입니다.";
      } else if (rel.sharedConcept) {
        summary = `넓은 '${rel.sharedConcept}' 계통은 같지만 세부 쓰임은 거리가 멉니다.`;
      } else if (rel.sameDomain && rel.domainA) {
        summary = `같은 '${rel.domainA}' 범주이지만 직접적인 연상은 약한 편입니다.`;
      } else {
        summary = "직접적 의미는 다르며 약한 간접 연상만 존재합니다.";
      }
    } else {
      summary = "의미, 문맥, 관계 모두 거의 관련이 없는 단어입니다.";
    }

    return {
      semantic,
      context,
      relational,
      sharedConcept: rel.sharedConcept,
      cnRelLabel: rel.cnRelLabel,
      directLink: rel.directLink || Boolean(rel.cnRelLabel) || rel.haTier >= 2,
      domainA: rel.domainA,
      domainB: rel.domainB,
      sameDomain: rel.sameDomain,
      summary,
    };
  }

  /* ========================================================================
     Anti-Cheat, Lemmatization & Spell Suggestions
     ======================================================================== */

  isRootCheat(hidden, candidate) {
    const h = this.sanitize(hidden);
    const c = this.sanitize(candidate);
    if (!h || !c) return false;
    if (h === c) return true;

    const shorter = h.length <= c.length ? h : c;
    const longer = h.length <= c.length ? c : h;

    if (longer.startsWith(shorter) && shorter.length >= 3) {
      const tail = longer.slice(shorter.length);
      if (SIMPLE_SUFFIXES.has(tail)) return true;
    }

    if (shorter.length >= 3) {
      if (longer.startsWith(shorter)) {
        const rem = longer.slice(shorter.length);
        if (rem.length >= 4 && this.wordToIdx.has(rem)) return true;
      }
      if (longer.endsWith(shorter)) {
        const rem = longer.slice(0, longer.length - shorter.length);
        if (rem.length >= 4 && this.wordToIdx.has(rem)) return true;
      }
    }

    const pref = commonPrefixLen(h, c);
    if (pref >= 5 && pref / shorter.length >= 0.68) return true;

    if (shorter.length >= 4 && (longer.startsWith(shorter) || longer.endsWith(shorter))) {
      return true;
    }

    return false;
  }

  _lemmaCandidates(clean) {
    const cands = [];
    if (IRREGULAR_PLURALS[clean]) {
      cands.push(IRREGULAR_PLURALS[clean]);
    }
    if (clean.length <= 3) return cands;

    if (clean.endsWith("ies") && clean.length > 4) {
      cands.push(clean.slice(0, -3) + "y");
    }
    if (clean.endsWith("ves") && clean.length > 4) {
      cands.push(clean.slice(0, -3) + "f");
      cands.push(clean.slice(0, -3) + "fe");
    }
    if (/(oes|shes|ches|xes|zes)$/.test(clean) && clean.length > 4) {
      cands.push(clean.slice(0, -2));
    }
    if (clean.endsWith("es") && clean.length > 4) {
      cands.push(clean.slice(0, -2));
      cands.push(clean.slice(0, -1));
    }
    if (clean.endsWith("s") && !clean.endsWith("ss") && clean.length > 3) {
      cands.push(clean.slice(0, -1));
    }
    if (clean.endsWith("ing") && clean.length > 5) {
      const stem = clean.slice(0, -3);
      cands.push(stem);
      cands.push(stem + "e");
      if (stem.length >= 3 && stem[stem.length - 1] === stem[stem.length - 2]) {
        cands.push(stem.slice(0, -1));
      }
    }
    if (clean.endsWith("ed") && clean.length > 4) {
      const stem = clean.slice(0, -2);
      cands.push(stem);
      cands.push(stem + "e");
      if (stem.endsWith("i")) cands.push(stem.slice(0, -1) + "y");
    }
    return cands;
  }

  resolveWord(raw, { preferSingular = false, nounsOnly = false, hsScopeOnly = false } = {}) {
    const clean = this.sanitize(raw);
    if (!clean) {
      return { found: false, clean: "", suggestions: [] };
    }

    const canonDirect = this.canonicalizeVariant(clean);
    if (canonDirect !== clean && this.wordToIdx.has(canonDirect)) {
      return {
        found: true,
        word: canonDirect,
        original: clean,
        normalizedByLemma: true,
      };
    }

    if (IRREGULAR_PLURALS[clean] && this.wordToIdx.has(IRREGULAR_PLURALS[clean])) {
      const base = this.canonicalizeVariant(IRREGULAR_PLURALS[clean]);
      if (preferSingular || !this.wordToIdx.has(clean)) {
        return {
          found: true,
          word: base,
          original: clean,
          normalizedByLemma: base !== clean,
        };
      }
    }

    if (preferSingular && clean.endsWith("s") && !clean.endsWith("ss") && clean.length > 3) {
      const exactIdx = this.wordToIdx.get(clean);
      const mustSingularize = exactIdx === undefined || Boolean(this.posFlags[exactIdx] & POS_FLAGS.PLURAL_DUP);
      if (mustSingularize) {
        for (const cand of this._lemmaCandidates(clean)) {
          const finalCand = this.canonicalizeVariant(cand);
          if (this.wordToIdx.has(finalCand)) {
            return {
              found: true,
              word: finalCand,
              original: clean,
              normalizedByLemma: finalCand !== clean,
            };
          }
        }
      }
    }

    if (this.wordToIdx.has(clean)) {
      return {
        found: true,
        word: clean,
        original: clean,
        normalizedByLemma: false,
      };
    }

    for (const cand of this._lemmaCandidates(clean)) {
      const finalCand = this.canonicalizeVariant(cand);
      if (this.wordToIdx.has(finalCand)) {
        return {
          found: true,
          word: finalCand,
          original: clean,
          normalizedByLemma: true,
        };
      }
    }

    return {
      found: false,
      clean,
      suggestions: this.suggestSpellings(clean, 5, { nounsOnly, hsScopeOnly }),
    };
  }

  suggestSpellings(clean, limit = 5, { nounsOnly = false, hsScopeOnly = false } = {}) {
    if (!clean || clean.length < 2) return [];
    const maxDist = clean.length <= 4 ? 1 : 2;
    const matches = [];
    const n = this.words.length;

    for (let i = 0; i < n; i++) {
      if (this.variantIndices && this.variantIndices.has(i)) continue;
      const f = this.posFlags[i];
      if (f & POS_FLAGS.PLURAL_DUP) continue;
      if (nounsOnly && !(f & POS_FLAGS.NOUN)) continue;
      if (nounsOnly && (f & POS_FLAGS.PROPER_NOUN)) continue;
      if (hsScopeOnly && !(f & POS_FLAGS.HS_SCOPE)) continue;
      const w = this.words[i];
      if (Math.abs(w.length - clean.length) > maxDist) continue;
      const dist = levenshteinBounded(clean, w, maxDist);
      if (dist <= maxDist) {
        matches.push({ word: w, dist, freqRank: i });
      }
    }

    matches.sort((a, b) => a.dist - b.dist || a.freqRank - b.freqRank);
    return matches.slice(0, limit).map((m) => m.word);
  }

  /* ========================================================================
     Profile Computation & 9-Point Calibration (True 3-Axis Fusion!)
     ======================================================================== */

  _computeAnchors(scoreArray, hiddenWord, hIdx, nounsOnly, hsScopeOnly = false) {
    const count = this.words.length;
    const validScores = [];

    for (let i = 0; i < count; i++) {
      if (i === hIdx) continue;
      if (!this._passesPoolFilter(i, nounsOnly, hsScopeOnly)) continue;
      if (!this.isRootCheat(hiddenWord, this.words[i])) {
        validScores.push(scoreArray[i]);
      }
    }

    const sortedValid = Float32Array.from(validScores);
    sortedValid.sort(); // ascending
    const n = sortedValid.length;
    const atDesc = (descIdx) => sortedValid[Math.max(0, n - 1 - descIdx)];

    // Guarantee >=5 stem-deduplicated common nouns inside the active scope reach >= 95.4%
    const cutTop50 = atDesc(Math.min(55, n - 1));
    const topBand = [];
    for (let i = 0; i < count; i++) {
      if (i === hIdx || scoreArray[i] < cutTop50) continue;
      if (!this._passesPoolFilter(i, nounsOnly, hsScopeOnly)) continue;
      const w = this.words[i];
      if (this.isRootCheat(hiddenWord, w)) continue;
      topBand.push({ val: scoreArray[i], word: w });
    }
    topBand.sort((a, b) => b.val - a.val);

    const seenTop = [];
    let top5DistinctVal = atDesc(Math.min(4, n - 1));
    for (const item of topBand) {
      if (seenTop.some((prev) => this.isRootCheat(prev, item.word))) continue;
      seenTop.push(item.word);
      if (seenTop.length === 5) {
        top5DistinctVal = item.val;
        break;
      }
    }

    // Preserve identical percentile curve when active candidate pool is High-School Scope (~4.5K) vs Clean 12.5K Primary Nouns
    const idxMidLow = hsScopeOnly ? Math.min(Math.floor(n * 0.045), 220) : Math.min(400, n - 1);
    const idxMidHigh = hsScopeOnly ? Math.min(Math.floor(n * 0.015), 75) : Math.min(130, n - 1);
    const idxHot = hsScopeOnly ? Math.min(18, n - 1) : Math.min(28, n - 1);

    const anchorsX = [
      atDesc(Math.floor(n * 0.90)),     // p10  -> 0.5%
      atDesc(Math.floor(n * 0.50)),     // p50  -> 2.0%
      atDesc(Math.floor(n * 0.15)),     // p85  -> 6.5%
      atDesc(Math.floor(n * 0.07)),     // p93  -> 11.5%
      atDesc(idxMidLow),                // top450 (or 4.5% HS) -> 34.0%
      atDesc(idxMidHigh),               // top140 (or 1.5% HS) -> 64.0%
      atDesc(idxHot),                   // top25  (or top18 HS) -> 87.5%
      top5DistinctVal,                  // top5_distinct -> 95.4%
      atDesc(0),                        // top1 -> 98.6%
    ];

    for (let k = 1; k < anchorsX.length; k++) {
      if (anchorsX[k] <= anchorsX[k - 1]) {
        anchorsX[k] = anchorsX[k - 1] + 1e-5;
      }
    }
    return anchorsX;
  }

  getProfile(hiddenWord, { nounsOnly = true, hsScopeOnly = false } = {}) {
    if (!this.ready) throw new Error("SimilarityEngine not loaded yet.");
    const h = this.sanitize(hiddenWord);
    const cacheKey = `${h}|${nounsOnly ? "n" : "a"}|${hsScopeOnly ? "hs" : "all"}`;
    if (this._profileCache.has(cacheKey)) {
      return this._profileCache.get(cacheKey);
    }

    const hIdx = this.wordToIdx.get(h);
    if (hIdx === undefined) {
      throw new Error(`Hidden word not in vocabulary: "${hiddenWord}"`);
    }

    const count = this.words.length;
    const semDims = this.semDims;
    const semVecs = this.semVectors;
    const semInv = this.semInvNorms;
    const hSemOff = hIdx * semDims;
    const hSemInv = semInv[hIdx];

    const hasCtx = Boolean(this.ctxVectors);
    const ctxDims = this.ctxDims;
    const ctxVecs = this.ctxVectors;
    const ctxInv = this.ctxInvNorms;
    const hCtxOff = hIdx * ctxDims;
    const hCtxInv = hasCtx ? ctxInv[hIdx] : 0;

    const wSem = hasCtx ? (this.calibration.semanticWeight ?? 0.54) : 1.0;
    const wCtx = hasCtx ? (this.calibration.contextWeight ?? 0.46) : 0.0;
    const directBoost = this.calibration.wordnetDirectBoost ?? 0.042;
    const hyperBoost = this.calibration.wordnetHypernymBoost ?? 0.024;
    const domBoost = this.calibration.wordnetDomainBoost ?? 0.008;
    const cnBoosts = this.calibration.cnRelationBoosts || [0.042, 0.048, 0.046, 0.044, 0.042, 0.034];
    const haLifts = this.calibration.haLifts || [0.0, 0.085, 0.155, 0.235];
    const haFloors = this.calibration.haFloors || [0.0, 0.34, 0.44, 0.52];
    const haRescueRate = this.calibration.haRescueRate ?? 0.65;

    // Precompute WordNet + ConceptNet 5.7 + Human Free Association lookups for hiddenWord (O(1) per candidate!)
    const wn = this.wordnet;
    const hDom = wn ? (wn.domains[hIdx] || 0) : 0;
    const hDirectSet = new Set(wn && wn.links && wn.links[String(hIdx)] ? wn.links[String(hIdx)] : []);
    const hCnMap = new Map();
    if (wn && wn.cn && wn.cn[String(hIdx)]) {
      const flat = wn.cn[String(hIdx)];
      for (let k = 0; k < flat.length; k += 2) {
        hCnMap.set(flat[k], flat[k + 1]);
      }
    }
    const hHaMap = new Map();
    if (wn && wn.ha && wn.ha[String(hIdx)]) {
      const flat = wn.ha[String(hIdx)];
      for (let k = 0; k < flat.length; k += 2) {
        hHaMap.set(flat[k], flat[k + 1]);
      }
    }
    const hChainMap = new Map();
    if (wn && wn.chains && wn.chains[String(hIdx)]) {
      wn.chains[String(hIdx)].forEach((cid, pos) => hChainMap.set(cid, pos));
    }

    const semCosines = new Float32Array(count);
    const ctxCosines = hasCtx ? new Float32Array(count) : null;
    const cosines = new Float32Array(count); // Final fused 3-axis + ConceptNet similarity score

    for (let i = 0; i < count; i++) {
      // Axis 1: Semantic Meaning dot product
      const sOff = i * semDims;
      let sDot = 0;
      for (let d = 0; d < semDims; d++) {
        sDot += semVecs[hSemOff + d] * semVecs[sOff + d];
      }
      const cSem = sDot * hSemInv * semInv[i];
      semCosines[i] = cSem;

      // Axis 2: Contextual Co-occurrence dot product
      let cCtx = 0;
      if (hasCtx) {
        const cOff = i * ctxDims;
        let cDot = 0;
        for (let d = 0; d < ctxDims; d++) {
          cDot += ctxVecs[hCtxOff + d] * ctxVecs[cOff + d];
        }
        cCtx = cDot * hCtxInv * ctxInv[i];
        ctxCosines[i] = cCtx;
      }

      const baseBlend = wSem * cSem + wCtx * cCtx;

      // Axis 3: Empirical Human Association (USF+EAT) + ConceptNet 5.7 + WordNet Relational Lift
      let wnLift = 0;
      if (wn && i !== hIdx) {
        const haTier = hHaMap.get(i) || 0;
        let haLift = 0;
        if (haTier > 0) {
          const floor = haFloors[haTier] ?? 0.34;
          const rescue = baseBlend < floor ? (floor - baseBlend) * haRescueRate : 0;
          haLift = (haLifts[haTier] ?? 0.085) + rescue;
        }

        const cnCode = hCnMap.get(i);
        if (cnCode !== undefined) {
          const relLift = cnBoosts[cnCode] ?? 0.04;
          const sceneRescue = cnCode <= 4 && baseBlend < 0.30 ? (0.30 - baseBlend) * 0.55 : 0;
          const cnTotal = relLift + sceneRescue + (hDirectSet.has(i) ? 0.014 : 0);
          wnLift = Math.max(haLift, cnTotal) + (haTier > 0 ? 0.015 : 0);
        } else if (haTier > 0) {
          wnLift = haLift + (hDirectSet.has(i) ? 0.014 : 0);
        } else if (hDirectSet.has(i)) {
          wnLift = directBoost;
        } else if (baseBlend > 0.14) {
          if (hChainMap.size > 0) {
            const chainB = wn.chains[String(i)];
            if (chainB) {
              for (let posB = 0; posB < chainB.length; posB++) {
                const posA = hChainMap.get(chainB[posB]);
                if (posA !== undefined) {
                  const depthFactor = Math.max(0.4, 1.0 - (posA + posB) * 0.18);
                  wnLift = hyperBoost * depthFactor;
                  break;
                }
              }
            }
          }
          if (wnLift === 0 && hDom > 0 && wn.domains[i] === hDom && baseBlend > 0.22) {
            wnLift = domBoost;
          }
        }
      }

      cosines[i] = baseBlend + wnLift;
    }

    const anchorsX = this._computeAnchors(cosines, h, hIdx, nounsOnly, hsScopeOnly);
    const semAnchorsX = this._computeAnchors(semCosines, h, hIdx, nounsOnly, hsScopeOnly);
    const ctxAnchorsX = hasCtx ? this._computeAnchors(ctxCosines, h, hIdx, nounsOnly, hsScopeOnly) : null;

    const profile = {
      hiddenWord: h,
      hiddenIdx: hIdx,
      nounsOnly,
      hsScopeOnly,
      cosines,
      anchorsX,
      semCosines,
      semAnchorsX,
      ctxCosines,
      ctxAnchorsX,
    };

    if (this._profileCache.size >= 40) {
      const oldestKey = this._profileCache.keys().next().value;
      this._profileCache.delete(oldestKey);
    }
    this._profileCache.set(cacheKey, profile);
    return profile;
  }

  calibrateCosine(rawVal, anchorsX) {
    const targetsY = this.calibration.anchorTargets;
    const minScore = this.calibration.minScore;
    const maxDistinct = this.calibration.maxDistinctScore;

    let pct;
    if (rawVal <= anchorsX[0]) {
      const ratio = Math.max(0, (rawVal + 0.35) / (anchorsX[0] + 0.35 + 1e-6));
      pct = minScore + (targetsY[0] - minScore) * ratio;
    } else if (rawVal >= anchorsX[anchorsX.length - 1]) {
      const topX = anchorsX[anchorsX.length - 1];
      const extra = (rawVal - topX) / Math.max(0.05, 1.0 - topX);
      pct = targetsY[targetsY.length - 1] + extra * (maxDistinct - targetsY[targetsY.length - 1]);
    } else {
      let seg = 0;
      while (seg < anchorsX.length - 2 && rawVal > anchorsX[seg + 1]) {
        seg++;
      }
      const x0 = anchorsX[seg];
      const x1 = anchorsX[seg + 1];
      const y0 = targetsY[seg];
      const y1 = targetsY[seg + 1];
      const t = (rawVal - x0) / Math.max(1e-6, x1 - x0);
      pct = y0 + t * (y1 - y0);
    }

    pct = Math.max(minScore, Math.min(maxDistinct, pct));
    return Math.round(pct * 10) / 10;
  }

  scoreWords(hiddenWord, hintWord, { nounsOnly = true, hsScopeOnly = false } = {}) {
    const h = this.sanitize(hiddenWord);
    const w = this.sanitize(hintWord);
    if (h === w) {
      return {
        score: 100.0,
        rawCosine: 1.0,
        rank: 0,
        tier: "exact",
        pos: this.getPosInfo(w),
        axes: this.analyzeThreeAxes(h, w, 100.0, null),
      };
    }

    const profile = this.getProfile(h, { nounsOnly, hsScopeOnly });
    const wIdx = this.wordToIdx.get(w);
    if (wIdx === undefined) {
      throw new Error(`Hint word not in vocabulary: "${hintWord}"`);
    }

    const rawCos = profile.cosines[wIdx];
    const score = this.calibrateCosine(rawCos, profile.anchorsX);

    let rank = 0;
    const cosines = profile.cosines;
    for (let i = 0; i < cosines.length; i++) {
      if (!this._passesPoolFilter(i, nounsOnly, hsScopeOnly)) continue;
      if (cosines[i] > rawCos) rank++;
    }

    return {
      score,
      rawCosine: Math.round(rawCos * 10000) / 10000,
      rank,
      tier: this.getHeatTier(score),
      pos: this.getPosInfo(w),
      axes: this.analyzeThreeAxes(h, w, score, profile),
    };
  }

  getHeatTier(score) {
    if (score >= 95.0) return "critical";
    if (score >= 80.0) return "hot";
    if (score >= 50.0) return "warm";
    if (score >= 20.0) return "cool";
    return "freezing";
  }

  /**
   * Full gameplay hint validation & evaluation:
   *   - Auto singular/lemma normalization (nurses -> nurse, cities -> city)
   *   - WordNet Nouns-Only + Common-Noun (non-proper) verification
   *   - Optional Objective High-School Standard scope (CEFR A1-C1 / Oxford 5000 / NGSL+NAWL)
   *   - Compound / stem anti-cheat
   *   - True 3-Axis Broadcast Analysis
   */
  validateGuessWord(rawGuess, { nounsOnly = false } = {}) {
    const clean = this.sanitize(rawGuess);
    if (!clean) {
      return {
        ok: false,
        code: "INVALID_INPUT",
        message: "영어 단어를 입력해 주세요.",
        suggestions: [],
      };
    }

    const resolved = this.resolveWord(rawGuess, { preferSingular: true, nounsOnly, hsScopeOnly: false });
    if (!resolved.found) {
      return {
        ok: false,
        code: "NOT_IN_VOCAB",
        message: `"${rawGuess}"은(는) 사전에 없는 단어입니다. 철자를 확인해 주세요.`,
        suggestions: resolved.suggestions,
      };
    }

    return {
      ok: true,
      word: resolved.word,
      original: resolved.original,
      normalizedByLemma: resolved.normalizedByLemma,
    };
  }

  evaluateHint(
    hiddenWord,
    rawHint,
    {
      blockRootCheat = false,
      nounsOnly = true,
      blockProperNouns = true,
      hsScopeOnly = false,
      allowExtendedInput = false,
      usedHints = [],
    } = {}
  ) {
    const cleanInput = this.sanitize(rawHint);
    if (!cleanInput) {
      return {
        ok: false,
        code: "INVALID_INPUT",
        message: "영어 단어를 입력해 주세요.",
        suggestions: [],
      };
    }

    const resolved = this.resolveWord(rawHint, {
      preferSingular: true,
      nounsOnly,
      hsScopeOnly: hsScopeOnly && !allowExtendedInput,
    });
    if (!resolved.found) {
      return {
        ok: false,
        code: "NOT_IN_VOCAB",
        message: `"${rawHint}"은(는) 사전에 없는 단어입니다. 철자를 확인해 주세요.`,
        suggestions: resolved.suggestions,
      };
    }

    const h = this.canonicalizeVariant(hiddenWord);
    const word = resolved.word;

    if (word === h) {
      return {
        ok: false,
        code: "EXACT_HIDDEN_WORD",
        message: "정답 단어 자체는 힌트로 입력할 수 없습니다.",
      };
    }

    const usedSet = new Set(usedHints.map((u) => this.canonicalizeVariant(u)));
    if (usedSet.has(word)) {
      return {
        ok: false,
        code: "DUPLICATE_HINT",
        message: `"${word}"은(는) 이미 제출한 힌트입니다.`,
      };
    }

    if (nounsOnly && !this.isNoun(word)) {
      const posInfo = this.getPosInfo(word);
      return {
        ok: false,
        code: "NOT_A_NOUN",
        message: `"${word}"은(는) ${posInfo.primaryLabel}입니다. 영어 명사만 입력할 수 있습니다.`,
        posInfo,
      };
    }

    if (nounsOnly && blockProperNouns && this.isProperNoun(word)) {
      return {
        ok: false,
        code: "PROPER_NOUN",
        message: `"${word}"은(는) 고유명사입니다. 일반 영어 명사를 입력해 주세요.`,
      };
    }

    if (hsScopeOnly && !allowExtendedInput && !this.isInHighSchoolScope(word)) {
      return {
        ok: false,
        code: "OUT_OF_HS_SCOPE",
        message: `고교 어휘 범위를 벗어난 단어입니다: "${word}".`,
      };
    }

    if (blockRootCheat && this.isRootCheat(h, word)) {
      return {
        ok: false,
        code: "ROOT_CHEAT",
        message: `"${word}"은(는) 정답 단어와 철자나 어근이 직접 겹쳐 사용할 수 없습니다.`,
      };
    }

    const result = this.scoreWords(h, word, { nounsOnly, hsScopeOnly });
    return {
      ok: true,
      word,
      original: resolved.original,
      normalizedByLemma: resolved.normalizedByLemma,
      score: result.score,
      rawCosine: result.rawCosine,
      rank: result.rank,
      tier: result.tier,
      pos: result.pos,
      axes: result.axes,
      triggeredThreshold: result.score >= (this.calibration.triggerThreshold || 95.0),
    };
  }

  isCorrectGuess(hiddenWord, rawGuess) {
    const h = this.canonicalizeVariant(hiddenWord);
    const clean = this.sanitize(rawGuess);
    if (!clean) return false;
    if (clean === h || this.canonicalizeVariant(clean) === h) return true;

    const resolved = this.resolveWord(clean, { preferSingular: true });
    if (resolved.found && resolved.word === h) return true;

    for (const cand of this._lemmaCandidates(clean)) {
      if (cand === h || this.canonicalizeVariant(cand) === h) return true;
    }
    return false;
  }

  /**
   * Classify a related word into "synonym" (substitutable / same-class near-synonym)
   * vs "association" (contextual / scene / topic / antonym partner) using WordNet lexical
   * syn/ant links + ConceptNet typed relations + independent semantic vs context axes.
   * Does NOT alter similarity scores.
   */
  getLexicalRole(hiddenWord, candidateWord, axes = null) {
    const h = this.sanitize(hiddenWord);
    const w = this.sanitize(candidateWord);
    const hIdx = this.wordToIdx.get(h);
    const wIdx = this.wordToIdx.get(w);
    const wn = this.wordnet;

    if (wn && hIdx !== undefined && wIdx !== undefined) {
      const antA = wn.ant && wn.ant[String(hIdx)];
      const antB = wn.ant && wn.ant[String(wIdx)];
      if ((antA && antA.includes(wIdx)) || (antB && antB.includes(hIdx))) {
        return { relationKind: "association", isAntonym: true };
      }

      const synA = wn.syn && wn.syn[String(hIdx)];
      const synB = wn.syn && wn.syn[String(wIdx)];
      if ((synA && synA.includes(wIdx)) || (synB && synB.includes(hIdx))) {
        return { relationKind: "synonym", isAntonym: false };
      }
    }

    const ax = axes || {};
    if (ax.cnRelLabel === "유의·상위 개념") {
      return { relationKind: "synonym", isAntonym: false };
    }
    if (
      ax.cnRelLabel === "부분·구성 관계" ||
      ax.cnRelLabel === "용도·기능 관계" ||
      ax.cnRelLabel === "장소·장면 공생" ||
      ax.cnRelLabel === "원인·결과 관계"
    ) {
      return { relationKind: "association", isAntonym: false };
    }

    // Sibling-synset close synonyms (e.g. empathy-compassion, raincoat-overcoat, journey-voyage)
    // Avoid broad same-domain leakage (e.g. raincoat-pajamas) by requiring semantic >= 95 or specific sharedConcept + >= 92
    if (
      (ax.semantic >= 95 && ax.semantic >= (ax.context ?? 0)) ||
      (ax.semantic >= 92 && ax.sharedConcept && ax.semantic >= (ax.context ?? 0) + 2)
    ) {
      return { relationKind: "synonym", isAntonym: false };
    }

    return { relationKind: "association", isAntonym: false };
  }

  /**
   * Return top-K valid associates (common singular primary nouns when nounsOnly=true).
   */
  getTopNeighbors(
    hiddenWord,
    k = 10,
    excludeSet = null,
    { nounsOnly = true, hsScopeOnly = false, blockRootCheat = false } = {}
  ) {
    const profile = this.getProfile(hiddenWord, { nounsOnly, hsScopeOnly });
    const h = profile.hiddenWord;
    const cosines = profile.cosines;
    const count = this.words.length;

    const minCut = profile.anchorsX[4]; // broad enough to always find k deduplicated neighbors
    const candidates = [];
    for (let i = 0; i < count; i++) {
      if (i === profile.hiddenIdx) continue;
      if (!this._passesPoolFilter(i, nounsOnly, hsScopeOnly)) continue;
      if (cosines[i] >= minCut) {
        candidates.push(i);
      }
    }
    candidates.sort((a, b) => cosines[b] - cosines[a]);

    const results = [];
    const seen = [];
    for (const idx of candidates) {
      const w = this.words[idx];
      if (excludeSet && excludeSet.has(w)) continue;
      if (blockRootCheat && this.isRootCheat(h, w)) continue;
      if (seen.some((prev) => this.isRootCheat(prev, w))) continue;

      const score = this.calibrateCosine(cosines[idx], profile.anchorsX);
      const axes = this.analyzeThreeAxes(h, w, score, profile);
      const lexical = this.getLexicalRole(h, w, axes);
      results.push({
        word: w,
        score,
        rawCosine: Math.round(cosines[idx] * 10000) / 10000,
        tier: this.getHeatTier(score),
        axes,
        relationKind: lexical.relationKind,
        isAntonym: lexical.isAntonym,
      });
      seen.push(w);
      if (results.length >= k) break;
    }
    return results;
  }

  /**
   * Return calibrated words inside a target score band [minScore, maxScore] (used by AI Defender).
   */
  getNeighborsInBand(
    hiddenWord,
    minScore,
    maxScore,
    excludeSet = null,
    limit = 25,
    { nounsOnly = true, hsScopeOnly = false, blockRootCheat = false } = {}
  ) {
    const profile = this.getProfile(hiddenWord, { nounsOnly, hsScopeOnly });
    const h = profile.hiddenWord;
    const cosines = profile.cosines;
    const count = this.words.length;
    const matches = [];

    const cut = minScore >= 30 ? profile.anchorsX[4] : profile.anchorsX[1];
    for (let i = 0; i < count; i++) {
      if (i === profile.hiddenIdx) continue;
      if (!this._passesPoolFilter(i, nounsOnly, hsScopeOnly)) continue;
      if (cosines[i] < cut) continue;
      const w = this.words[i];
      if (excludeSet && excludeSet.has(w)) continue;
      if (blockRootCheat && this.isRootCheat(h, w)) continue;

      const score = this.calibrateCosine(cosines[i], profile.anchorsX);
      if (score >= minScore && score <= maxScore) {
        matches.push({ word: w, score, freqRank: i });
      }
    }

    matches.sort((a, b) => a.freqRank - b.freqRank);
    return matches.slice(0, limit);
  }
}
