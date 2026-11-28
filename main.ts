// main.ts — PNG Squeeze entry: scaffolding only.
// Decodes the input PNG, picks the colour representation per image, drives
// the WASM SIMD128 module (squeeze.wasm) for the filter search + deflate,
// and assembles the output PNG. No JavaScript deflate or filter engine:
// all compression happens inside the WebAssembly module.
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { inflateSync } from "node:zlib";
import path from "node:path";

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? "/input";
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
const IDS = ["i001", "i002", "i003", "i004", "i005", "i006", "i007", "i008"];

// ---------- CRC32 for PNG chunk checksums ----------
const CRC_TABLE: Uint32Array = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c >>> 0;
  }
  return t;
})();

function crc32(buf: Uint8Array): number {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

function chunk(type: string, data: Uint8Array): Buffer {
  const out = Buffer.alloc(12 + data.length);
  out.writeUInt32BE(data.length, 0);
  out.write(type, 4, "ascii");
  Buffer.from(data).copy(out, 8);
  const crcIn = Buffer.concat([Buffer.from(type, "ascii"), Buffer.from(data)]);
  out.writeUInt32BE(crc32(crcIn) >>> 0, 8 + data.length);
  return out;
}

// ---------- PNG decode (input is colour type 6, 8-bit) ----------
function paeth(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  if (pb <= pc) return b;
  return c;
}

function decodePng(buf: Buffer): { w: number; h: number; rgba: Uint8Array } {
  if (buf[0] !== 0x89 || buf[1] !== 0x50) throw new Error("not a png");
  let off = 8;
  let w = 0;
  let h = 0;
  let bitDepth = 0;
  let colorType = 0;
  const idat: Buffer[] = [];
  while (off < buf.length) {
    const len = buf.readUInt32BE(off);
    const type = buf.toString("ascii", off + 4, off + 8);
    const data = buf.subarray(off + 8, off + 8 + len);
    if (type === "IHDR") {
      w = data.readUInt32BE(0);
      h = data.readUInt32BE(4);
      bitDepth = data[8];
      colorType = data[9];
    } else if (type === "IDAT") {
      idat.push(Buffer.from(data));
    } else if (type === "IEND") {
      break;
    }
    off += 12 + len;
  }
  if (bitDepth !== 8 || colorType !== 6) throw new Error("unexpected input format");
  const raw = inflateSync(Buffer.concat(idat));
  const bpp = 4;
  const stride = w * bpp;
  const rgba = new Uint8Array(w * h * bpp);
  let p = 0;
  for (let y = 0; y < h; y++) {
    const f = raw[p++];
    const row = rgba.subarray(y * stride, (y + 1) * stride);
    const prev = y ? rgba.subarray((y - 1) * stride, y * stride) : new Uint8Array(stride);
    for (let x = 0; x < stride; x++) {
      const a = x >= bpp ? row[x - bpp] : 0;
      const b = prev[x];
      const c = x >= bpp ? prev[x - bpp] : 0;
      const v = raw[p++];
      let pred = 0;
      if (f === 0) pred = 0;
      else if (f === 1) pred = a;
      else if (f === 2) pred = b;
      else if (f === 3) pred = (a + b) >> 1;
      else pred = paeth(a, b, c);
      row[x] = (v + pred) & 0xff;
    }
  }
  return { w, h, rgba };
}

// ---------- colour representation ----------
type Reduced = {
  bpp: number;
  ctype: number;
  data: Uint8Array;
  palette: Uint8Array | null;
  trns: Uint8Array | null;
};

function reduce(rgba: Uint8Array, w: number, h: number): Reduced {
  const n = w * h;
  const seen = new Map<number, number>();
  let allGrey = true;
  let allOpaque = true;
  for (let i = 0; i < n; i++) {
    const r = rgba[i * 4];
    const g = rgba[i * 4 + 1];
    const b = rgba[i * 4 + 2];
    const a = rgba[i * 4 + 3];
    if (r !== g || g !== b) allGrey = false;
    if (a !== 255) allOpaque = false;
    const key = (r << 24) | (g << 16) | (b << 8) | a;
    if (!seen.has(key)) seen.set(key, 0);
  }
  /* Opaque grey first: a grey image with <= 256 levels must use colour
   * type 0 (one byte per pixel, no palette chunk), not a palette, which
   * would waste up to ~780 bytes on a PLTE chunk for identical pixels. */
  if (allGrey && allOpaque) {
    const data = new Uint8Array(n);
    for (let i = 0; i < n; i++) data[i] = rgba[i * 4];
    return { bpp: 1, ctype: 0, data, palette: null, trns: null };
  }
  if (seen.size <= 256) {
    const cols = [...seen.keys()].sort((x, y) => {
      const bx = ((x >>> 24) & 255) + ((x >>> 16) & 255) + ((x >>> 8) & 255);
      const by = ((y >>> 24) & 255) + ((y >>> 16) & 255) + ((y >>> 8) & 255);
      return bx - by;
    });
    const idx = new Map<number, number>();
    cols.forEach((c, i) => idx.set(c, i));
    const data = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      const key =
        (rgba[i * 4] << 24) | (rgba[i * 4 + 1] << 16) | (rgba[i * 4 + 2] << 8) | rgba[i * 4 + 3];
      data[i] = idx.get(key) as number;
    }
    const palette = new Uint8Array(cols.length * 3);
    const alphas = new Uint8Array(cols.length);
    cols.forEach((c, i) => {
      palette[i * 3] = (c >>> 24) & 255;
      palette[i * 3 + 1] = (c >>> 16) & 255;
      palette[i * 3 + 2] = (c >>> 8) & 255;
      alphas[i] = c & 255;
    });
    let tlen = cols.length;
    while (tlen > 0 && alphas[tlen - 1] === 255) tlen--;
    const trns = tlen > 0 ? alphas.subarray(0, tlen) : null;
    return { bpp: 1, ctype: 3, data, palette, trns };
  }
  if (allGrey) {
    if (allOpaque) {
      const data = new Uint8Array(n);
      for (let i = 0; i < n; i++) data[i] = rgba[i * 4];
      return { bpp: 1, ctype: 0, data, palette: null, trns: null };
    }
    const data = new Uint8Array(n * 2);
    for (let i = 0; i < n; i++) {
      data[i * 2] = rgba[i * 4];
      data[i * 2 + 1] = rgba[i * 4 + 3];
    }
    return { bpp: 2, ctype: 4, data, palette: null, trns: null };
  }
  if (allOpaque) {
    const data = new Uint8Array(n * 3);
    for (let i = 0; i < n; i++) {
      data[i * 3] = rgba[i * 4];
      data[i * 3 + 1] = rgba[i * 4 + 1];
      data[i * 3 + 2] = rgba[i * 4 + 2];
    }
    return { bpp: 3, ctype: 2, data, palette: null, trns: null };
  }
  return { bpp: 4, ctype: 6, data: rgba, palette: null, trns: null };
}

// ---------- PNG encode ----------
function encodePng(w: number, h: number, red: Reduced, zlibStream: Uint8Array): Buffer {
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(w, 0);
  ihdr.writeUInt32BE(h, 4);
  ihdr[8] = 8;
  ihdr[9] = red.ctype;
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;
  const parts: Buffer[] = [
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    chunk("IHDR", ihdr),
  ];
  if (red.palette) parts.push(chunk("PLTE", red.palette));
  if (red.trns) parts.push(chunk("tRNS", red.trns));
  parts.push(chunk("IDAT", zlibStream));
  parts.push(chunk("IEND", new Uint8Array(0)));
  return Buffer.concat(parts);
}

// ---------- main ----------
async function main(): Promise<void> {
  const wasmBuf = readFileSync(new URL("./squeeze.wasm", import.meta.url));
  const { instance } = await WebAssembly.instantiate(wasmBuf, {});
  const ex = instance.exports as unknown as {
    memory: WebAssembly.Memory;
    input_ptr: () => number;
    output_ptr: () => number;
    squeeze: (w: number, h: number, bpp: number) => number;
  };
  const inPtr = ex.input_ptr();
  const outPtr = ex.output_ptr();
  for (const id of IDS) {
    const png = readFileSync(path.join(INPUT_DIR, id, "image.png"));
    const { w, h, rgba } = decodePng(png);
    const red = reduce(rgba, w, h);
    const mem = new Uint8Array(ex.memory.buffer);
    mem.set(red.data, inPtr);
    const outLen = ex.squeeze(w, h, red.bpp);
    if (outLen <= 0) throw new Error("squeeze failed for " + id);
    const stream = mem.subarray(outPtr, outPtr + outLen);
    const out = encodePng(w, h, red, stream);
    const outDir = path.join(OUTPUT_DIR, id);
    mkdirSync(outDir, { recursive: true });
    writeFileSync(path.join(outDir, "image.png"), out);
    console.error(id + " ctype=" + red.ctype + " bpp=" + red.bpp + " -> " + out.length + " bytes");
  }
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
