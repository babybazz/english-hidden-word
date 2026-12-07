/**
 * Pure zero-dependency ISO/IEC 18004 QR Code SVG Generator (Byte Mode, ECC Level L, Versions 1-10).
 * Generates crisp, offline-capable QR codes for Classroom Secret Envelope Cards (#card=...).
 */

// Version 1..10 (ECC Level L): [totalCodewords, numBlocks, ecCodewordsPerBlock, alignmentCoords]
const VERSION_SPEC = [
  null,
  [26, 1, 7, []],
  [44, 1, 10, [6, 18]],
  [70, 1, 15, [6, 22]],
  [100, 1, 20, [6, 26]],
  [134, 1, 26, [6, 30]],
  [172, 2, 18, [6, 34]],
  [196, 2, 20, [6, 22, 38]],
  [242, 2, 24, [6, 24, 42]],
  [292, 2, 30, [6, 26, 46]],
  [346, 4, 18, [6, 28, 50]],
];

// Precomputed BCH(15,5) format strings for ECC Level L (bits 01) and masks 0..7, XORed with 0x5412
const FORMAT_BITS_L = [
  0x77c4, 0x72f3, 0x7daa, 0x789d, 0x662f, 0x6318, 0x6c41, 0x6976,
];

// Precomputed Golay(18,6) version info bits for Versions 7..10
const VERSION_BITS = {
  7: 0x07c94,
  8: 0x085bc,
  9: 0x09a99,
  10: 0x0a4d3,
};

function gfMul(x, y) {
  let z = 0;
  for (let i = 7; i >= 0; i--) {
    z = (z << 1) ^ ((z >>> 7) * 0x11d);
    z ^= ((y >>> i) & 1) * x;
  }
  return z;
}

function rsDivisor(degree) {
  const result = new Uint8Array(degree);
  result[degree - 1] = 1;
  let root = 1;
  for (let i = 0; i < degree; i++) {
    for (let j = 0; j < degree; j++) {
      result[j] = gfMul(result[j], root);
      if (j + 1 < degree) result[j] ^= result[j + 1];
    }
    root = gfMul(root, 0x02);
  }
  return result;
}

function rsRemainder(data, divisor) {
  const result = new Uint8Array(divisor.length);
  for (const b of data) {
    const factor = b ^ result[0];
    result.copyWithin(0, 1);
    result[result.length - 1] = 0;
    for (let i = 0; i < divisor.length; i++) {
      result[i] ^= gfMul(divisor[i], factor);
    }
  }
  return result;
}

function pickVersion(byteLen) {
  for (let v = 1; v <= 10; v++) {
    const [totalCw, blocks, ecPerBlock] = VERSION_SPEC[v];
    const dataCw = totalCw - blocks * ecPerBlock;
    const countBits = v <= 9 ? 8 : 16;
    const totalBitsNeeded = 4 + countBits + byteLen * 8;
    if (totalBitsNeeded <= dataCw * 8) return v;
  }
  throw new Error(`QR payload too long (${byteLen} bytes, max 271 bytes)`);
}

function buildCodewords(bytes, version) {
  const [totalCw, numBlocks, ecPerBlock] = VERSION_SPEC[version];
  const dataCwCount = totalCw - numBlocks * ecPerBlock;
  const countBits = version <= 9 ? 8 : 16;

  // Bit buffer
  const bits = [];
  const pushBits = (val, len) => {
    for (let i = len - 1; i >= 0; i--) bits.push((val >>> i) & 1);
  };

  pushBits(0b0100, 4); // Byte mode indicator
  pushBits(bytes.length, countBits);
  for (const b of bytes) pushBits(b, 8);

  // Terminator (up to 4 zero bits)
  const capBits = dataCwCount * 8;
  const termLen = Math.min(4, capBits - bits.length);
  for (let i = 0; i < termLen; i++) bits.push(0);
  while (bits.length % 8 !== 0) bits.push(0);

  const dataCw = [];
  for (let i = 0; i < bits.length; i += 8) {
    let byte = 0;
    for (let b = 0; b < 8; b++) byte = (byte << 1) | bits[i + b];
    dataCw.push(byte);
  }
  let padToggle = 0;
  while (dataCw.length < dataCwCount) {
    dataCw.push(padToggle === 0 ? 0xec : 0x11);
    padToggle ^= 1;
  }

  // Split into RS blocks (handling short/long block sizes per ISO/IEC 18004)
  const numLongBlocks = totalCw % numBlocks;
  const numShortBlocks = numBlocks - numLongBlocks;
  const shortBlockLen = Math.floor(totalCw / numBlocks);
  const shortDataLen = shortBlockLen - ecPerBlock;
  const divisor = rsDivisor(ecPerBlock);

  const dataBlocks = [];
  const ecBlocks = [];
  let cursor = 0;
  for (let i = 0; i < numBlocks; i++) {
    const len = shortDataLen + (i >= numShortBlocks ? 1 : 0);
    const blk = Uint8Array.from(dataCw.slice(cursor, cursor + len));
    cursor += len;
    dataBlocks.push(blk);
    ecBlocks.push(rsRemainder(blk, divisor));
  }

  // Interleave data codewords, then EC codewords
  const finalCw = [];
  const maxDataLen = shortDataLen + (numLongBlocks > 0 ? 1 : 0);
  for (let i = 0; i < maxDataLen; i++) {
    for (let b = 0; b < numBlocks; b++) {
      if (i < dataBlocks[b].length) finalCw.push(dataBlocks[b][i]);
    }
  }
  for (let i = 0; i < ecPerBlock; i++) {
    for (let b = 0; b < numBlocks; b++) {
      finalCw.push(ecBlocks[b][i]);
    }
  }
  return Uint8Array.from(finalCw);
}

function drawFunctionPatterns(size, version) {
  const modules = Array.from({ length: size }, () => new Uint8Array(size));
  const isFunc = Array.from({ length: size }, () => new Uint8Array(size));

  const setFunc = (r, c, dark) => {
    if (r < 0 || c < 0 || r >= size || c >= size) return;
    modules[r][c] = dark ? 1 : 0;
    isFunc[r][c] = 1;
  };

  // Timing patterns
  for (let i = 0; i < size; i++) {
    setFunc(6, i, i % 2 === 0);
    setFunc(i, 6, i % 2 === 0);
  }

  // Finder patterns + separators
  const drawFinder = (cr, cc) => {
    for (let dr = -4; dr <= 4; dr++) {
      for (let dc = -4; dc <= 4; dc++) {
        const dist = Math.max(Math.abs(dr), Math.abs(dc));
        setFunc(cr + dr, cc + dc, dist !== 2 && dist !== 4);
      }
    }
  };
  drawFinder(3, 3);
  drawFinder(3, size - 4);
  drawFinder(size - 4, 3);

  // Alignment patterns
  const coords = VERSION_SPEC[version][3];
  for (const r of coords) {
    for (const c of coords) {
      if ((r === 6 && c === 6) || (r === 6 && c === size - 7) || (r === size - 7 && c === 6)) {
        continue;
      }
      for (let dr = -2; dr <= 2; dr++) {
        for (let dc = -2; dc <= 2; dc++) {
          const dist = Math.max(Math.abs(dr), Math.abs(dc));
          setFunc(r + dr, c + dc, dist !== 1);
        }
      }
    }
  }

  // Reserve format info areas + dark module
  for (let i = 0; i <= 8; i++) {
    setFunc(8, i, false);
    setFunc(i, 8, false);
  }
  for (let i = 0; i < 8; i++) {
    setFunc(8, size - 1 - i, false);
    setFunc(size - 1 - i, 8, false);
  }
  setFunc(size - 8, 8, true); // Dark module

  // Version info for versions >= 7
  if (version >= 7) {
    const bits = VERSION_BITS[version];
    for (let i = 0; i < 18; i++) {
      const dark = ((bits >>> i) & 1) === 1;
      const a = size - 11 + (i % 3);
      const b = Math.floor(i / 3);
      setFunc(a, b, dark);
      setFunc(b, a, dark);
    }
  }

  return { modules, isFunc };
}

function drawFormatBits(modules, size, maskIdx) {
  const bits = FORMAT_BITS_L[maskIdx];
  // Around top-left finder
  for (let i = 0; i <= 5; i++) modules[i][8] = (bits >>> i) & 1;
  modules[7][8] = (bits >>> 6) & 1;
  modules[8][8] = (bits >>> 7) & 1;
  modules[8][7] = (bits >>> 8) & 1;
  for (let i = 9; i < 15; i++) modules[8][14 - i] = (bits >>> i) & 1;

  // Around bottom-left & top-right finders
  for (let i = 0; i < 8; i++) modules[8][size - 1 - i] = (bits >>> i) & 1;
  for (let i = 8; i < 15; i++) modules[size - 15 + i][8] = (bits >>> i) & 1;
  modules[size - 8][8] = 1;
}

function placeCodewords(modules, isFunc, size, codewords) {
  let bitIdx = 0;
  const totalBits = codewords.length * 8;
  let upward = true;

  for (let right = size - 1; right >= 1; right -= 2) {
    if (right === 6) right = 5;
    for (let vert = 0; vert < size; vert++) {
      const r = upward ? size - 1 - vert : vert;
      for (let j = 0; j < 2; j++) {
        const c = right - j;
        if (isFunc[r][c]) continue;
        let dark = 0;
        if (bitIdx < totalBits) {
          dark = (codewords[bitIdx >>> 3] >>> (7 - (bitIdx & 7))) & 1;
          bitIdx++;
        }
        modules[r][c] = dark;
      }
    }
    upward = !upward;
  }
}

function maskBit(maskIdx, r, c) {
  switch (maskIdx) {
    case 0: return (r + c) % 2 === 0;
    case 1: return r % 2 === 0;
    case 2: return c % 3 === 0;
    case 3: return (r + c) % 3 === 0;
    case 4: return (Math.floor(r / 2) + Math.floor(c / 3)) % 2 === 0;
    case 5: return ((r * c) % 2) + ((r * c) % 3) === 0;
    case 6: return (((r * c) % 2) + ((r * c) % 3)) % 2 === 0;
    case 7: return (((r + c) % 2) + ((r * c) % 3)) % 2 === 0;
    default: return false;
  }
}

function penaltyScore(modules, size) {
  let score = 0;
  // Rule 1: adjacent runs >= 5
  for (let r = 0; r < size; r++) {
    let runColor = modules[r][0];
    let runLen = 1;
    for (let c = 1; c < size; c++) {
      if (modules[r][c] === runColor) {
        runLen++;
        if (runLen === 5) score += 3;
        else if (runLen > 5) score += 1;
      } else {
        runColor = modules[r][c];
        runLen = 1;
      }
    }
  }
  for (let c = 0; c < size; c++) {
    let runColor = modules[0][c];
    let runLen = 1;
    for (let r = 1; r < size; r++) {
      if (modules[r][c] === runColor) {
        runLen++;
        if (runLen === 5) score += 3;
        else if (runLen > 5) score += 1;
      } else {
        runColor = modules[r][c];
        runLen = 1;
      }
    }
  }
  // Rule 2: 2x2 solid blocks
  for (let r = 0; r < size - 1; r++) {
    for (let c = 0; c < size - 1; c++) {
      const v = modules[r][c];
      if (v === modules[r][c + 1] && v === modules[r + 1][c] && v === modules[r + 1][c + 1]) {
        score += 3;
      }
    }
  }
  return score;
}

/**
 * Encode text into a QR boolean matrix { size, version, modules }.
 */
export function encodeQRMatrix(text) {
  const bytes = new TextEncoder().encode(String(text));
  const version = pickVersion(bytes.length);
  const size = version * 4 + 17;
  const codewords = buildCodewords(bytes, version);
  const { modules: baseModules, isFunc } = drawFunctionPatterns(size, version);
  placeCodewords(baseModules, isFunc, size, codewords);

  let bestMask = 0;
  let bestPenalty = Infinity;
  let bestModules = null;

  for (let m = 0; m < 8; m++) {
    const candidate = baseModules.map((row) => Uint8Array.from(row));
    for (let r = 0; r < size; r++) {
      for (let c = 0; c < size; c++) {
        if (!isFunc[r][c] && maskBit(m, r, c)) {
          candidate[r][c] ^= 1;
        }
      }
    }
    drawFormatBits(candidate, size, m);
    const pen = penaltyScore(candidate, size);
    if (pen < bestPenalty) {
      bestPenalty = pen;
      bestMask = m;
      bestModules = candidate;
    }
  }

  return { size, version, mask: bestMask, modules: bestModules };
}

/**
 * Render text as a crisp self-contained SVG QR code string.
 */
export function generateQRSvg(text, { quietZone = 4, darkColor = "#111318", lightColor = "#ffffff" } = {}) {
  const { size, modules } = encodeQRMatrix(text);
  const full = size + quietZone * 2;
  const rects = [];

  for (let r = 0; r < size; r++) {
    for (let c = 0; c < size; c++) {
      if (modules[r][c]) {
        rects.push(`M${c + quietZone},${r + quietZone}h1v1h-1z`);
      }
    }
  }

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${full} ${full}" class="qr-svg" shape-rendering="crispEdges" role="img" aria-label="비밀 단어 봉투 QR 코드"><rect width="${full}" height="${full}" fill="${lightColor}"/><path d="${rects.join("")}" fill="${darkColor}"/></svg>`;
}
