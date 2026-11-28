/* squeeze.c — WASM SIMD128 PNG compressor core (freestanding, no libc).
 *
 * One WebAssembly module does the hot work for PNG Squeeze: the per-row
 * filter search and the optimal-parse deflate (zopfli-style shortest-path
 * parse with dynamic Huffman coding). The JavaScript side only decodes the
 * input PNG, picks the colour representation, drives this module and
 * assembles the output PNG chunks.
 *
 * Deterministic by construction: fixed work budgets, no clock, no random
 * input, no environment reads. Same input bytes -> same output bytes.
 *
 * Build (on this machine):
 *   clang --target=wasm32 -O3 -msimd128 -nostdlib \
 *     -Wl,--no-entry -Wl,--export-memory -Wl,--initial-memory=33554432 \
 *     -Wl,--max-memory=67108864 -Wl,--strip-all \
 *     -o squeeze.wasm src/squeeze.c
 */

#include <stdint.h>
#include <stddef.h>
#include <wasm_simd128.h>

/* ---------------- configuration (fixed, deterministic) ---------------- */
#define BLOCK_LEN 524288   /* filtered bytes per deflate block */
#define CHAIN_LIMIT 1024     /* hash-chain steps while finding matches */
#define CHAIN_LIMIT_GOOD 16 /* chain steps once a long match is found */
#define GOOD_LEN 32
#define HASH_BITS 15
#define HASH_SIZE (1 << HASH_BITS)
#define HASH_MASK (HASH_SIZE - 1)
#define WIN_SIZE 32768
#define MAX_MATCH 258
#define MIN_MATCH 3
#define COST_SCALE 8       /* costs are in 1/8 bit */
#define NUM_LL 288
#define NUM_D 32
#define MAX_BITS 15
#define REFINE_FILTERS 1   /* second filter pass scored by Huffman cost table */

/* ---------------- static buffers (WASM linear memory) ---------------- */
#define MAX_PIXELS (1280 * 720 * 4)          /* 3686400 */
#define MAX_FILT (720 * (1 + 1280 * 4))      /* 3687120 */

static uint8_t inbuf[MAX_PIXELS];
static uint8_t filt[MAX_FILT];
static uint8_t outbuf[MAX_FILT + 4096];
static uint8_t outbuf2[MAX_FILT + 4096]; /* scratch for the losing strategy */
static uint8_t tmprow[1280 * 4];

static int32_t head[HASH_SIZE];
static int32_t prevv[BLOCK_LEN];
static uint16_t match_len[BLOCK_LEN];
static uint16_t match_dist[BLOCK_LEN];
/* Second candidate per position: the longest match at a near distance
 * (<= 1024). The DP otherwise only sees the single longest match, so it
 * cannot pick a slightly shorter match whose distance code is far cheaper. */
static uint16_t match_len2[BLOCK_LEN];
static uint16_t match_dist2[BLOCK_LEN];
static int32_t dp_cost[BLOCK_LEN + 1];
static uint16_t dp_len[BLOCK_LEN + 1];   /* 0 = literal, else match length */
static uint16_t dp_dist[BLOCK_LEN + 1];
static uint32_t freq_ll[NUM_LL];
static uint32_t freq_d[NUM_D];
static uint8_t len_ll[NUM_LL];
static uint8_t len_d[NUM_D];
static uint16_t code_ll[NUM_LL];
static uint16_t code_d[NUM_D];
static uint8_t costab[256];              /* filter cost table (1/8 bit) */
static size_t dbg_flen = 0;

static uint16_t len_sym[259];            /* match length -> lit/len symbol */
static uint8_t len_eb[259];              /* match length -> extra bits */
static uint8_t dist_sym[WIN_SIZE + 1];   /* distance -> dist symbol */
static uint8_t dist_eb[WIN_SIZE + 1];    /* distance -> extra bits */

/* RFC 1951 length / distance tables */
static const uint16_t LEN_BASE[29] = { 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17,
  19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258 };
static const uint8_t LEN_EXTRA[29] = { 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2,
  2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0 };
static const uint16_t DIST_BASE[30] = { 1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33,
  49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145,
  8193, 12289, 16385, 24577 };
static const uint8_t DIST_EXTRA[30] = { 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5,
  5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13 };

/* fixed Huffman lengths (RFC 1951) */
static const uint8_t FIX_LL[NUM_LL] = {
  8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,
  8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,
  8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,
  8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,
  8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,
  9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,
  9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,
  9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,
  9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,
  7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,
  8,8,8,8,8,8,8,8
};
static const uint8_t FIX_D[NUM_D] = {
  5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5
};

/* ---------------- tiny freestanding helpers ---------------- */
static void *my_memcpy(void *dst, const void *src, size_t n) {
  uint8_t *d = (uint8_t *)dst;
  const uint8_t *s = (const uint8_t *)src;
  for (size_t i = 0; i < n; i++) d[i] = s[i];
  return dst;
}
static void *my_memset(void *dst, int v, size_t n) {
  uint8_t *d = (uint8_t *)dst;
  for (size_t i = 0; i < n; i++) d[i] = (uint8_t)v;
  return dst;
}
/* Provide the names clang may emit calls to. */
void *memcpy(void *dst, const void *src, size_t n) { return my_memcpy(dst, src, n); }
void *memset(void *dst, int v, size_t n) { return my_memset(dst, v, n); }

/* ---------------- adler32 ---------------- */
static uint32_t adler32_of(const uint8_t *data, size_t len) {
  uint32_t a = 1, b = 0;
  size_t i = 0;
  while (i + 16 <= len) {
    for (int k = 0; k < 16; k++) { a += data[i + k]; b += a; }
    a %= 65521; b %= 65521;
    i += 16;
  }
  while (i < len) { a += data[i]; b += a; i++; }
  a %= 65521; b %= 65521;
  return (b << 16) | a;
}

/* ---------------- bit writer (LSB-first, RFC 1951) ---------------- */
typedef struct {
  uint8_t *out;
  size_t pos;        /* bytes written */
  uint32_t bitbuf;
  int bitcnt;
} BitW;

static void bw_init(BitW *w, uint8_t *out) {
  w->out = out; w->pos = 0; w->bitbuf = 0; w->bitcnt = 0;
}
static void bw_bits(BitW *w, uint32_t code, int nbits) {
  if (nbits == 0) return;
  w->bitbuf |= (code << w->bitcnt);
  w->bitcnt += nbits;
  while (w->bitcnt >= 8) {
    w->out[w->pos++] = (uint8_t)(w->bitbuf & 0xFF);
    w->bitbuf >>= 8;
    w->bitcnt -= 8;
  }
}
static void bw_align(BitW *w) {
  if (w->bitcnt > 0) {
    w->out[w->pos++] = (uint8_t)(w->bitbuf & 0xFF);
    w->bitbuf = 0; w->bitcnt = 0;
  }
}
/* total bits emitted so far (including buffered partial byte) */
static size_t bw_total_bits(const BitW *w) { return w->pos * 8 + (size_t)w->bitcnt; }

/* ---------------- Huffman: length-limited code lengths ----------------
 * Builds code lengths (maxbits) for `n` symbols with the given frequencies.
 * Classic tree build with a small heap, then the standard overflow fix
 * (redistribute counts from the deepest levels) and a frequency-ordered
 * reassignment of lengths. Symbols with zero frequency get length 0.
 * Returns the number of symbols with a nonzero length.
 */
static int build_lengths(const uint32_t *freq, int n, int maxbits, uint8_t *lengths) {
  /* node storage: leaves 0..n-1, internal nodes n.. */
  static int32_t heap_freq[2 * 288 + 4];
  static int32_t heap_node[2 * 288 + 4];
  static int32_t parent[2 * 288 + 4];
  static int32_t depth_arr[2 * 288 + 4];
  int bl_count[16];
  int nonzero = 0;
  int single = -1;

  for (int i = 0; i < n; i++) lengths[i] = 0;
  for (int i = 0; i < n; i++) if (freq[i]) { nonzero++; single = i; }
  if (nonzero == 0) return 0;
  if (nonzero == 1) { lengths[single] = 1; return 1; }

  /* heap of (freq, node); smallest on top. Simple array heap. */
  int hsize = 0;
  for (int i = 0; i < n; i++) {
    if (!freq[i]) continue;
    int p = hsize++;
    heap_freq[p] = (int32_t)freq[i];
    heap_node[p] = i;
    while (p > 0) {
      int q = (p - 1) / 2;
      if (heap_freq[q] <= heap_freq[p]) break;
      int32_t tf = heap_freq[q]; heap_freq[q] = heap_freq[p]; heap_freq[p] = tf;
      int32_t tn = heap_node[q]; heap_node[q] = heap_node[p]; heap_node[p] = tn;
      p = q;
    }
  }
  for (int i = 0; i < 2 * n; i++) parent[i] = -1;
  int next_node = n;
  while (hsize > 1) {
    /* pop smallest a */
    int32_t fa = heap_freq[0]; int32_t na = heap_node[0];
    hsize--;
    heap_freq[0] = heap_freq[hsize]; heap_node[0] = heap_node[hsize];
    int p = 0;
    for (;;) {
      int l = 2 * p + 1, r = l + 1, m = p;
      if (l < hsize && heap_freq[l] < heap_freq[m]) m = l;
      if (r < hsize && heap_freq[r] < heap_freq[m]) m = r;
      if (m == p) break;
      int32_t tf = heap_freq[m]; heap_freq[m] = heap_freq[p]; heap_freq[p] = tf;
      int32_t tn = heap_node[m]; heap_node[m] = heap_node[p]; heap_node[p] = tn;
      p = m;
    }
    /* pop smallest b */
    int32_t fb = heap_freq[0]; int32_t nb = heap_node[0];
    hsize--;
    heap_freq[0] = heap_freq[hsize]; heap_node[0] = heap_node[hsize];
    p = 0;
    for (;;) {
      int l = 2 * p + 1, r = l + 1, m = p;
      if (l < hsize && heap_freq[l] < heap_freq[m]) m = l;
      if (r < hsize && heap_freq[r] < heap_freq[m]) m = r;
      if (m == p) break;
      int32_t tf = heap_freq[m]; heap_freq[m] = heap_freq[p]; heap_freq[p] = tf;
      int32_t tn = heap_node[m]; heap_node[m] = heap_node[p]; heap_node[p] = tn;
      p = m;
    }
    int nn = next_node++;
    parent[na] = nn; parent[nb] = nn;
    heap_freq[nn] = fa + fb;
    /* push combined node */
    p = hsize++;
    heap_freq[p] = fa + fb; heap_node[p] = nn;
    while (p > 0) {
      int q = (p - 1) / 2;
      if (heap_freq[q] <= heap_freq[p]) break;
      int32_t tf = heap_freq[q]; heap_freq[q] = heap_freq[p]; heap_freq[p] = tf;
      int32_t tn = heap_node[q]; heap_node[q] = heap_node[p]; heap_node[p] = tn;
      p = q;
    }
  }
  int root = heap_node[0];

  /* Depths of all nodes. A parent's id always exceeds its children's (it
   * is created after them), so one downward pass suffices; the root has
   * parent -1 and depth 0. */
  for (int i = 0; i < next_node; i++) depth_arr[i] = 0;
  for (int x = next_node - 1; x >= 0; x--) {
    if (parent[x] != -1) depth_arr[x] = depth_arr[parent[x]] + 1;
  }
  (void)root;

  for (int i = 0; i <= maxbits; i++) bl_count[i] = 0;
  int overflow = 0;
  for (int i = 0; i < n; i++) {
    if (!freq[i]) continue;
    if (depth_arr[i] > maxbits) {
      /* Cap the depth and count the symbol at maxbits: it still needs a
       * length. (Excluding it here used to leave `overflow` symbols with
       * length 0, which made the emitted Huffman code incomplete and the
       * deflate stream undecodable.) */
      overflow++;
      bl_count[maxbits]++;
    } else bl_count[depth_arr[i]]++;
  }
  if (overflow == 0) {
    for (int i = 0; i < n; i++) lengths[i] = freq[i] ? (uint8_t)depth_arr[i] : 0;
  } else {
    /* The deep leaves hang under depth-maxbits internal nodes, each such
     * subtree contributing exactly 2^-maxbits of true Kraft. So the capped
     * code is oversubscribed by (overflow - groups) units of 2^-maxbits,
     * and each redistribution step removes exactly one such unit. */
    int groups = 0;
    for (int x = n; x < next_node; x++) if (depth_arr[x] == maxbits) groups++;
    int fix = overflow - groups;
    while (fix > 0) {
      int m = maxbits - 1;
      while (m > 0 && bl_count[m] == 0) m--;
      bl_count[m]--;
      bl_count[m + 1] += 2;
      bl_count[maxbits]--;
      fix--;
    }
    /* reassign lengths by frequency: most frequent gets shortest lengths */
    /* order symbols by decreasing frequency (simple selection, n <= 288) */
    static int32_t order[288];
    int on = 0;
    for (int i = 0; i < n; i++) if (freq[i]) order[on++] = i;
    for (int i = 0; i < on; i++) {
      int best = i;
      for (int j = i + 1; j < on; j++)
        if (freq[order[j]] > freq[order[best]]) best = j;
      int32_t t = order[i]; order[i] = order[best]; order[best] = t;
    }
    int idx = 0;
    for (int bits = 1; bits <= maxbits; bits++) {
      for (int k = 0; k < bl_count[bits]; k++) {
        lengths[order[idx++]] = (uint8_t)bits;
      }
    }
  }
  int used = 0;
  for (int i = 0; i < n; i++) if (lengths[i]) used++;
  return used;
}

/* Reverse the low `len` bits of a code. DEFLATE packs Huffman codes
 * most-significant-bit first, but bw_bits packs least-significant-bit
 * first, so codes are stored reversed here (the standard zlib trick):
 * writing a reversed code LSB-first puts the code's MSB on the wire
 * first. Non-code fields (header values, extra bits) are LSB-first by
 * the spec and are written as-is. */
static uint16_t reverse_bits(uint16_t code, int len) {
  uint16_t rev = 0;
  for (int i = 0; i < len; i++) {
    rev = (uint16_t)((rev << 1) | (code & 1));
    code = (uint16_t)(code >> 1);
  }
  return rev;
}

/* Canonical codes from lengths (RFC 1951): symbols sorted by (len, symbol). */
static void build_codes(const uint8_t *lengths, int n, uint16_t *codes) {
  int bl_count[16];
  uint16_t next_code[16];
  for (int i = 0; i < 16; i++) { bl_count[i] = 0; next_code[i] = 0; }
  for (int i = 0; i < n; i++) bl_count[lengths[i]]++;
  bl_count[0] = 0;
  uint16_t code = 0;
  for (int bits = 1; bits <= 15; bits++) {
    code = (uint16_t)((code + bl_count[bits - 1]) << 1);
    next_code[bits] = code;
  }
  for (int i = 0; i < n; i++) {
    if (lengths[i]) {
      codes[i] = reverse_bits(next_code[lengths[i]], lengths[i]);
      next_code[lengths[i]]++;
    } else {
      codes[i] = 0;
    }
  }
}

/* ---------------- per-row filter search (SIMD128) ---------------- */
static const uint8_t zero_row[1280 * 4];
static uint8_t tmprows[5][1280 * 4];

static inline int paeth_pred(int a, int b, int c) {
  int p = a + b - c;
  int pa = p - a; if (pa < 0) pa = -pa;
  int pb = p - b; if (pb < 0) pb = -pb;
  int pc = p - c; if (pc < 0) pc = -pc;
  if (pa <= pb && pa <= pc) return a;
  if (pb <= pc) return b;
  return c;
}
static inline int filter_byte(int f, int cur, int left, int up, int upleft) {
  switch (f) {
    case 0: return cur;
    case 1: return cur - left;
    case 2: return cur - up;
    case 3: return cur - ((left + up) >> 1);
    default: return cur - paeth_pred(left, up, upleft);
  }
}

static inline void msad_add(v128_t *acc, v128_t d) {
  v128_t a = wasm_i8x16_abs(d);
  v128_t s16 = wasm_i16x8_extadd_pairwise_i8x16(a);
  v128_t s32 = wasm_i32x4_extadd_pairwise_i16x8(s16);
  *acc = wasm_i32x4_add(*acc, s32);
}
static inline uint32_t msad_sum(v128_t acc) {
  return (uint32_t)wasm_i32x4_extract_lane(acc, 0)
       + (uint32_t)wasm_i32x4_extract_lane(acc, 1)
       + (uint32_t)wasm_i32x4_extract_lane(acc, 2)
       + (uint32_t)wasm_i32x4_extract_lane(acc, 3);
}

/* Paeth predictor over 8 lanes of i16 (inputs 0..255). */
static inline v128_t paeth16(v128_t a, v128_t b, v128_t c) {
  v128_t p = wasm_i16x8_sub(wasm_i16x8_add(a, b), c);
  v128_t pa = wasm_i16x8_abs(wasm_i16x8_sub(p, a));
  v128_t pb = wasm_i16x8_abs(wasm_i16x8_sub(p, b));
  v128_t pc = wasm_i16x8_abs(wasm_i16x8_sub(p, c));
  v128_t m1 = wasm_v128_and(wasm_i16x8_le(pa, pb), wasm_i16x8_le(pa, pc));
  v128_t m2 = wasm_i16x8_le(pb, pc);
  return wasm_v128_bitselect(a, wasm_v128_bitselect(b, c, m2), m1);
}

/* Filter one row with filter f into tmp; return MSAD cost
 * (sum of |filtered byte| with bytes read as signed). */
static uint32_t filter_row(const uint8_t *cur, const uint8_t *up,
                           int rowlen, int bpp, int f, uint8_t *tmp) {
  uint32_t cost = 0;
  for (int i = 0; i < bpp; i++) {
    int v = filter_byte(f, cur[i], 0, up[i], 0) & 0xFF;
    tmp[i] = (uint8_t)v;
    int s = (int8_t)v;
    cost += (uint32_t)(s < 0 ? -s : s);
  }
  int i = bpp;
  int simd_end = bpp + ((rowlen - bpp) / 16) * 16;
  v128_t acc = wasm_i32x4_splat(0);
  if (f == 0) {
    for (; i < simd_end; i += 16) {
      v128_t c = wasm_v128_load(cur + i);
      wasm_v128_store(tmp + i, c);
      msad_add(&acc, c);
    }
  } else if (f == 1) {
    for (; i < simd_end; i += 16) {
      v128_t c = wasm_v128_load(cur + i);
      v128_t l = wasm_v128_load(cur + i - bpp);
      v128_t d = wasm_i8x16_sub(c, l);
      wasm_v128_store(tmp + i, d);
      msad_add(&acc, d);
    }
  } else if (f == 2) {
    for (; i < simd_end; i += 16) {
      v128_t c = wasm_v128_load(cur + i);
      v128_t u = wasm_v128_load(up + i);
      v128_t d = wasm_i8x16_sub(c, u);
      wasm_v128_store(tmp + i, d);
      msad_add(&acc, d);
    }
  } else if (f == 3) {
    for (; i < simd_end; i += 16) {
      v128_t c = wasm_v128_load(cur + i);
      v128_t l = wasm_v128_load(cur + i - bpp);
      v128_t u = wasm_v128_load(up + i);
      v128_t al = wasm_u16x8_shr(wasm_i16x8_add(
          wasm_u16x8_extend_low_u8x16(l), wasm_u16x8_extend_low_u8x16(u)), 1);
      v128_t ah = wasm_u16x8_shr(wasm_i16x8_add(
          wasm_u16x8_extend_high_u8x16(l), wasm_u16x8_extend_high_u8x16(u)), 1);
      v128_t avg = wasm_u8x16_narrow_i16x8(al, ah);
      v128_t d = wasm_i8x16_sub(c, avg);
      wasm_v128_store(tmp + i, d);
      msad_add(&acc, d);
    }
  } else {
    for (; i < simd_end; i += 16) {
      v128_t c = wasm_v128_load(cur + i);
      v128_t l = wasm_v128_load(cur + i - bpp);
      v128_t u = wasm_v128_load(up + i);
      v128_t ul = wasm_v128_load(up + i - bpp);
      v128_t p0 = paeth16(wasm_u16x8_extend_low_u8x16(l),
                          wasm_u16x8_extend_low_u8x16(u),
                          wasm_u16x8_extend_low_u8x16(ul));
      v128_t p1 = paeth16(wasm_u16x8_extend_high_u8x16(l),
                          wasm_u16x8_extend_high_u8x16(u),
                          wasm_u16x8_extend_high_u8x16(ul));
      v128_t pred = wasm_u8x16_narrow_i16x8(p0, p1);
      v128_t d = wasm_i8x16_sub(c, pred);
      wasm_v128_store(tmp + i, d);
      msad_add(&acc, d);
    }
  }
  cost += msad_sum(acc);
  for (; i < rowlen; i++) {
    int v = filter_byte(f, cur[i], cur[i - bpp], up[i], up[i - bpp]) & 0xFF;
    tmp[i] = (uint8_t)v;
    int s = (int8_t)v;
    cost += (uint32_t)(s < 0 ? -s : s);
  }
  return cost;
}

/* Choose every row's filter and build the filtered stream in `filt`.
 * Pass 1 scores by MSAD; pass 2 (REFINE_FILTERS) re-scores each row by the
 * true literal cost under a Huffman table built from pass 1's histogram.
 * Returns the filtered stream length. */
static size_t choose_filters(int w, int h, int bpp) {
  int rowlen = w * bpp;
  size_t fpos = 0;
  uint32_t hist[256];
  for (int b = 0; b < 256; b++) hist[b] = 0;

  for (int y = 0; y < h; y++) {
    const uint8_t *cur = inbuf + (size_t)y * (size_t)rowlen;
    const uint8_t *up = y ? cur - rowlen : zero_row;
    uint32_t costs[5];
    for (int f = 0; f < 5; f++)
      costs[f] = filter_row(cur, up, rowlen, bpp, f, tmprows[f]);
    int bestf = 0;
    for (int f = 1; f < 5; f++) if (costs[f] < costs[bestf]) bestf = f;
    filt[fpos++] = (uint8_t)bestf;
    my_memcpy(filt + fpos, tmprows[bestf], (size_t)rowlen);
    for (int i = 0; i < rowlen; i++) hist[tmprows[bestf][i]]++;
    fpos += (size_t)rowlen;
  }

#if REFINE_FILTERS
  {
    static uint8_t hl[256];
    build_lengths(hist, 256, 15, hl);
    for (int b = 0; b < 256; b++)
      costab[b] = (uint8_t)(hist[b] ? hl[b] * COST_SCALE : 15 * COST_SCALE);
    fpos = 0;
    for (int y = 0; y < h; y++) {
      const uint8_t *cur = inbuf + (size_t)y * (size_t)rowlen;
      const uint8_t *up = y ? cur - rowlen : zero_row;
      /* Previous row's chosen filtered bytes (already written by this
       * pass). Runs of equal bytes against them compress via LZ77
       * matches at distance rowlen, so they earn a bonus below. */
      const uint8_t *prev = y ? filt + (size_t)(y - 1) * (size_t)(rowlen + 1) + 1 : NULL;
      int32_t bestc = 0x7FFFFFFF;
      int bestf = 0;
      for (int f = 0; f < 5; f++) {
        filter_row(cur, up, rowlen, bpp, f, tmprows[f]);
        int32_t c = (int32_t)costab[f]; /* the filter-type byte itself */
        for (int i = 0; i < rowlen; i++) c += (int32_t)costab[tmprows[f][i]];
        if (prev) {
          /* Bonus: bytes in runs of >= 3 that equal the previous row's
           * filtered bytes at the same position. A run of L such bytes
           * becomes one match, saving roughly L literals minus one
           * length/distance pair, about 4 bits per byte. */
          int run = 0;
          int32_t bonus = 0;
          for (int i = 0; i < rowlen; i++) {
            if (tmprows[f][i] == prev[i]) run++;
            else {
              if (run >= 3) bonus += (int32_t)(run * 32);
              run = 0;
            }
          }
          if (run >= 3) bonus += (int32_t)(run * 32);
          c -= bonus;
        }
        if (c < bestc) { bestc = c; bestf = f; }
      }
      filt[fpos++] = (uint8_t)bestf;
      my_memcpy(filt + fpos, tmprows[bestf], (size_t)rowlen);
      fpos += (size_t)rowlen;
    }
  }
#endif
  return fpos;
}

/* Fill filt with every row using the same filter f (no per-row search).
 * Uniform filter 0 (None) is often best on flat/patterned images, where
 * per-row filtering breaks the cross-row LZ77 matches that make the raw
 * data compress well. */
static size_t choose_filters_uniform(int w, int h, int bpp, int f) {
  int rowlen = w * bpp;
  size_t fpos = 0;
  for (int y = 0; y < h; y++) {
    const uint8_t *cur = inbuf + (size_t)y * (size_t)rowlen;
    const uint8_t *up = y ? cur - rowlen : zero_row;
    filter_row(cur, up, rowlen, bpp, f, tmprows[0]);
    filt[fpos++] = (uint8_t)f;
    my_memcpy(filt + fpos, tmprows[0], (size_t)rowlen);
    fpos += (size_t)rowlen;
  }
  return fpos;
}

/* Fill len_sym/len_eb/dist_sym/dist_eb from the RFC 1951 tables. */
static void init_tables(void) {
  static int done = 0;
  if (done) return;
  done = 1;
  for (int k = 0; k < 29; k++) {
    int span = 1 << LEN_EXTRA[k];
    for (int L = LEN_BASE[k]; L < LEN_BASE[k] + span && L <= MAX_MATCH; L++) {
      len_sym[L] = (uint16_t)(257 + k);
      len_eb[L] = LEN_EXTRA[k];
    }
  }
  for (int k = 0; k < 30; k++) {
    int span = 1 << DIST_EXTRA[k];
    for (int d = DIST_BASE[k]; d < DIST_BASE[k] + span && d <= WIN_SIZE; d++) {
      dist_sym[d] = (uint8_t)k;
      dist_eb[d] = DIST_EXTRA[k];
    }
  }
}

/* ---------------- LZ77 match finding (hash chains, SIMD compare) ---------------- */
/* Chain limit actually used by find_matches. The full compress uses
 * CHAIN_LIMIT; the fast filter scoring below lowers it (and restores it). */
static int chain_limit_cur = CHAIN_LIMIT;
static inline uint32_t hash3(const uint8_t *p) {
  return (uint32_t)(((uint32_t)p[0] << 10) ^ ((uint32_t)p[1] << 5) ^ (uint32_t)p[2]) & HASH_MASK;
}

/* Length of the match between blk+cand and blk+pos, capped at maxlen.
 * Compares 16 bytes at a time with SIMD128. */
static int match_length(const uint8_t *blk, int pos, int cand, int maxlen) {
  int len = 0;
  while (len + 16 <= maxlen) {
    v128_t a = wasm_v128_load(blk + cand + len);
    v128_t b = wasm_v128_load(blk + pos + len);
    uint32_t diff = (uint32_t)wasm_i8x16_bitmask(wasm_i8x16_ne(a, b));
    if (diff) return len + __builtin_ctz(diff);
    len += 16;
  }
  while (len < maxlen && blk[cand + len] == blk[pos + len]) len++;
  return len;
}

/* Longest match per position of one block (lengths/distances arrays). */
static void find_matches(const uint8_t *blk, int n) {
  for (int i = 0; i < HASH_SIZE; i++) head[i] = -1;
  for (int i = 0; i < n; i++) { match_len[i] = 0; match_dist[i] = 0; match_len2[i] = 0; match_dist2[i] = 0; }
  for (int i = 0; i + MIN_MATCH <= n; i++) {
    uint32_t h = hash3(blk + i);
    int best_len = 0, best_dist = 0;
    int near_len = 0, near_dist = 0;
    int cand = head[h];
    int limit = chain_limit_cur;
    int steps = 0;
    int maxlen = n - i;
    if (maxlen > MAX_MATCH) maxlen = MAX_MATCH;
    while (cand >= 0 && steps < limit) {
      int dist = i - cand;
      if (dist > WIN_SIZE) break;
      int len = match_length(blk, i, cand, maxlen);
      if (dist <= 1024 && len > near_len) {
        near_len = len;
        near_dist = dist;
      }
      if (len > best_len) {
        best_len = len;
        best_dist = dist;
        if (len >= maxlen) break;
        if (len >= GOOD_LEN) limit = steps + CHAIN_LIMIT_GOOD;
      }
      cand = prevv[cand];
      steps++;
    }
    if (best_len >= MIN_MATCH) {
      match_len[i] = (uint16_t)best_len;
      match_dist[i] = (uint16_t)best_dist;
    }
    if (near_len >= MIN_MATCH && near_dist != best_dist) {
      match_len2[i] = (uint16_t)near_len;
      match_dist2[i] = (uint16_t)near_dist;
    }
    prevv[i] = head[h];
    head[h] = i;
  }
}

/* Plain greedy parse; only used to seed symbol frequencies for the first
 * Huffman table. The optimal parse below produces the emitted sequence. */
static void greedy_parse(const uint8_t *blk, int n) {
  for (int i = 0; i < NUM_LL; i++) freq_ll[i] = 0;
  for (int i = 0; i < NUM_D; i++) freq_d[i] = 0;
  int i = 0;
  while (i < n) {
    int ml = match_len[i];
    if (ml >= MIN_MATCH) {
      freq_ll[len_sym[ml]]++;
      freq_d[dist_sym[match_dist[i]]]++;
      i += ml;
    } else {
      freq_ll[blk[i]]++;
      i++;
    }
  }
  freq_ll[256]++;
}



/* ---------------- optimal parse (shortest path) ---------------- */
static int32_t lit_cost[NUM_LL];
static int32_t len_cost[259];
static int32_t dist_cost[WIN_SIZE + 1];
static uint16_t fw_len[BLOCK_LEN];
static uint16_t fw_dist[BLOCK_LEN];
/* Backup of the forward sequence + frequencies, for keeping the better of
 * two optimal-parse rounds (see compress_block). */
static uint16_t fw_len_bk[BLOCK_LEN];
static uint16_t fw_dist_bk[BLOCK_LEN];
static uint32_t freq_ll_bk[NUM_LL];
static uint32_t freq_d_bk[NUM_D];
/* Item boundaries of the current forward sequence, for block splitting. */
static int32_t item_pos[BLOCK_LEN + 1];
static int nitems;

static void build_cost_tables(void) {
  for (int s = 0; s < NUM_LL; s++) {
    int l = len_ll[s] ? len_ll[s] : FIX_LL[s];
    lit_cost[s] = l * COST_SCALE;
  }
  for (int L = MIN_MATCH; L <= MAX_MATCH; L++) {
    int sym = len_sym[L];
    int l = len_ll[sym] ? len_ll[sym] : FIX_LL[sym];
    len_cost[L] = (l + len_eb[L]) * COST_SCALE;
  }
  for (int d = 1; d <= WIN_SIZE; d++) {
    int sym = dist_sym[d];
    int l = len_d[sym] ? len_d[sym] : FIX_D[sym];
    dist_cost[d] = (l + dist_eb[d]) * COST_SCALE;
  }
}

/* Consider a match (length ml, distance dist) starting at position i in
 * the shortest-path DP: for each length-code group, the longest length
 * sharing that code dominates, so only it is tried. */
static void dp_consider(int i, int n, int ml, int dist) {
  int32_t c = dp_cost[i];
  int32_t dc = dist_cost[dist];
  int maxlen = n - i;
  if (maxlen > MAX_MATCH) maxlen = MAX_MATCH;
  if (ml > maxlen) ml = maxlen;
  for (int k = 0; k < 29; k++) {
    int lo = LEN_BASE[k];
    if (lo < MIN_MATCH) lo = MIN_MATCH;
    int hi = LEN_BASE[k] + (1 << LEN_EXTRA[k]) - 1;
    if (hi > MAX_MATCH) hi = MAX_MATCH;
    if (hi > ml) hi = ml;
    if (lo > hi) continue;
    int L = hi; /* longest length sharing this length code */
    int32_t nc2 = c + len_cost[L] + dc;
    if (nc2 < dp_cost[i + L]) {
      dp_cost[i + L] = nc2;
      dp_len[i + L] = (uint16_t)L;
      dp_dist[i + L] = (uint16_t)dist;
    }
  }
}

/* Forward shortest-path DP. dp_len/dp_dist are indexed by END position. */
static void dp_parse(const uint8_t *blk, int n) {
  const int32_t INF = 1 << 29;
  dp_cost[0] = 0;
  for (int i = 1; i <= n; i++) dp_cost[i] = INF;
  for (int i = 0; i < n; i++) {
    int32_t c = dp_cost[i];
    if (c == INF) continue;
    int32_t nc = c + lit_cost[blk[i]];
    if (nc < dp_cost[i + 1]) {
      dp_cost[i + 1] = nc;
      dp_len[i + 1] = 0;
    }
    int ml = match_len[i];
    if (ml >= MIN_MATCH) dp_consider(i, n, ml, match_dist[i]);
    int ml2 = match_len2[i];
    if (ml2 >= MIN_MATCH) dp_consider(i, n, ml2, match_dist2[i]);
  }
}

/* Backtrack the DP into forward choices (fw_len/fw_dist by START position)
 * and count the emitted symbol frequencies. */
static void dp_backtrack(const uint8_t *blk, int n) {
  for (int i = 0; i < NUM_LL; i++) freq_ll[i] = 0;
  for (int i = 0; i < NUM_D; i++) freq_d[i] = 0;
  int j = n;
  while (j > 0) {
    int L = dp_len[j];
    if (L == 0) {
      freq_ll[blk[j - 1]]++;
      fw_len[j - 1] = 0;
      j--;
    } else {
      int d = dp_dist[j];
      freq_ll[len_sym[L]]++;
      freq_d[dist_sym[d]]++;
      fw_len[j - L] = (uint16_t)L;
      fw_dist[j - L] = (uint16_t)d;
      j -= L;
    }
  }
  freq_ll[256]++;
}

/* ---------------- deflate block emission ---------------- */
static uint16_t fix_code_ll[NUM_LL];
static uint16_t fix_code_d[NUM_D];

static const uint8_t CL_ORDER[19] = { 16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11,
  4, 12, 3, 13, 2, 14, 1, 15 };

typedef struct {
  int hlit, hdist, hclen;
  int rle_count;
  uint8_t rle_sym[1024];
  uint16_t rle_extra[1024];
  uint8_t rle_ebits[1024];
  uint8_t cl_len[19];
  uint16_t cl_code[19];
  size_t header_bits;
} DynPrep;

/* RLE-encode the lit/len + dist code lengths and build the code-length code. */
static void prep_dynamic(const uint8_t *l_ll, const uint8_t *l_d, DynPrep *p) {
  int hlit = NUM_LL;
  while (hlit > 257 && l_ll[hlit - 1] == 0) hlit--;
  int hdist = NUM_D;
  while (hdist > 1 && l_d[hdist - 1] == 0) hdist--;
  p->hlit = hlit;
  p->hdist = hdist;
  uint8_t lens[NUM_LL + NUM_D];
  for (int i = 0; i < hlit; i++) lens[i] = l_ll[i];
  for (int i = 0; i < hdist; i++) lens[hlit + i] = l_d[i];
  int total = hlit + hdist;
  uint32_t cl_freq[19];
  for (int i = 0; i < 19; i++) cl_freq[i] = 0;
  int rc = 0;
  int i = 0;
  while (i < total) {
    int v = lens[i];
    if (v == 0) {
      int run = 0;
      while (i + run < total && lens[i + run] == 0) run++;
      while (run >= 11) {
        int take = run > 138 ? 138 : run;
        p->rle_sym[rc] = 18; p->rle_extra[rc] = (uint16_t)(take - 11); p->rle_ebits[rc] = 7;
        cl_freq[18]++; rc++; i += take; run -= take;
      }
      if (run >= 3) {
        p->rle_sym[rc] = 17; p->rle_extra[rc] = (uint16_t)(run - 3); p->rle_ebits[rc] = 3;
        cl_freq[17]++; rc++; i += run; run = 0;
      }
      while (run > 0) {
        p->rle_sym[rc] = 0; p->rle_extra[rc] = 0; p->rle_ebits[rc] = 0;
        cl_freq[0]++; rc++; i++; run--;
      }
    } else {
      p->rle_sym[rc] = (uint8_t)v; p->rle_extra[rc] = 0; p->rle_ebits[rc] = 0;
      cl_freq[v]++; rc++; i++;
      int run = 0;
      while (i + run < total && lens[i + run] == v) run++;
      while (run >= 3) {
        int take = run > 6 ? 6 : run;
        p->rle_sym[rc] = 16; p->rle_extra[rc] = (uint16_t)(take - 3); p->rle_ebits[rc] = 2;
        cl_freq[16]++; rc++; i += take; run -= take;
      }
      while (run > 0) {
        p->rle_sym[rc] = (uint8_t)v; p->rle_extra[rc] = 0; p->rle_ebits[rc] = 0;
        cl_freq[v]++; rc++; i++; run--;
      }
    }
  }
  p->rle_count = rc;
  build_lengths(cl_freq, 19, 7, p->cl_len);
  build_codes(p->cl_len, 19, p->cl_code);
  int hclen = 19;
  while (hclen > 4 && p->cl_len[CL_ORDER[hclen - 1]] == 0) hclen--;
  p->hclen = hclen;
  size_t hb = 3 + 5 + 5 + 4 + (size_t)3 * (size_t)hclen;
  for (int k = 0; k < rc; k++) hb += p->cl_len[p->rle_sym[k]] + p->rle_ebits[k];
  p->header_bits = hb;
}

static void emit_dynamic_header(BitW *w, int bfinal, const DynPrep *p) {
  bw_bits(w, (uint32_t)bfinal, 1);
  bw_bits(w, 2, 2);
  bw_bits(w, (uint32_t)(p->hlit - 257), 5);
  bw_bits(w, (uint32_t)(p->hdist - 1), 5);
  bw_bits(w, (uint32_t)(p->hclen - 4), 4);
  for (int k = 0; k < p->hclen; k++)
    bw_bits(w, p->cl_len[CL_ORDER[k]], 3);
  for (int k = 0; k < p->rle_count; k++) {
    int s = p->rle_sym[k];
    bw_bits(w, p->cl_code[s], p->cl_len[s]);
    if (p->rle_ebits[k]) bw_bits(w, p->rle_extra[k], p->rle_ebits[k]);
  }
}

/* Bit cost of the forward sequence under the given length tables. */
static size_t seq_bits(const uint8_t *blk, int n,
                       const uint8_t *l_ll, const uint8_t *l_d) {
  size_t bits = 0;
  int i = 0;
  while (i < n) {
    int L = fw_len[i];
    if (L == 0) { bits += l_ll[blk[i]]; i++; }
    else {
      int sym = len_sym[L];
      bits += l_ll[sym] + len_eb[L];
      int d = fw_dist[i];
      bits += l_d[dist_sym[d]] + dist_eb[d];
      i += L;
    }
  }
  bits += l_ll[256];
  return bits;
}

/* Dynamic-block bit cost of the current forward sequence: rebuild the
 * lit/len and dist trees from the sequence's frequencies, then add the
 * header cost and the sequence cost. Overwrites len_ll/len_d. */
static size_t seq_dyn_bits(const uint8_t *blk, int n) {
  build_lengths(freq_ll, NUM_LL, MAX_BITS, len_ll);
  build_lengths(freq_d, NUM_D, MAX_BITS, len_d);
  DynPrep prep;
  prep_dynamic(len_ll, len_d, &prep);
  return prep.header_bits + seq_bits(blk, n, len_ll, len_d);
}

static void emit_seq(BitW *w, const uint8_t *blk, int n,
                     const uint8_t *l_ll, const uint16_t *c_ll,
                     const uint8_t *l_d, const uint16_t *c_d) {
  int i = 0;
  while (i < n) {
    int L = fw_len[i];
    if (L == 0) {
      int s = blk[i];
      bw_bits(w, c_ll[s], l_ll[s]);
      i++;
    } else {
      int sym = len_sym[L];
      bw_bits(w, c_ll[sym], l_ll[sym]);
      if (len_eb[L]) bw_bits(w, (uint32_t)(L - LEN_BASE[sym - 257]), len_eb[L]);
      int d = fw_dist[i];
      int ds = dist_sym[d];
      bw_bits(w, c_d[ds], l_d[ds]);
      if (dist_eb[d]) bw_bits(w, (uint32_t)(d - DIST_BASE[ds]), dist_eb[d]);
      i += L;
    }
  }
  bw_bits(w, c_ll[256], l_ll[256]);
}

/* Bit cost of emitting this block stored (uncompressed). */
static size_t stored_bits(size_t cur_bits, int n) {
  size_t bits = 0;
  size_t pos = cur_bits;
  int rem = n;
  while (rem > 0) {
    int chunk = rem > 65535 ? 65535 : rem;
    bits += 3; pos += 3;
    size_t align = (8 - (pos % 8)) % 8;
    bits += align; pos += align;
    bits += 32 + (size_t)chunk * 8;
    pos += 32 + (size_t)chunk * 8;
    rem -= chunk;
  }
  if (n == 0) { bits += 3; pos += 3; bits += (8 - (pos % 8)) % 8 + 32; }
  return bits;
}

static void emit_stored(BitW *w, int bfinal, const uint8_t *blk, int n) {
  int off = 0;
  if (n == 0) {
    bw_bits(w, (uint32_t)bfinal, 1);
    bw_bits(w, 0, 2);
    bw_align(w);
    w->out[w->pos++] = 0; w->out[w->pos++] = 0;
    w->out[w->pos++] = 0xFF; w->out[w->pos++] = 0xFF;
    return;
  }
  while (off < n) {
    int chunk = n - off;
    if (chunk > 65535) chunk = 65535;
    int last = (off + chunk >= n) ? bfinal : 0;
    bw_bits(w, (uint32_t)last, 1);
    bw_bits(w, 0, 2);
    bw_align(w);
    w->out[w->pos++] = (uint8_t)(chunk & 0xFF);
    w->out[w->pos++] = (uint8_t)((chunk >> 8) & 0xFF);
    int nlen = (~chunk) & 0xFFFF;
    w->out[w->pos++] = (uint8_t)(nlen & 0xFF);
    w->out[w->pos++] = (uint8_t)((nlen >> 8) & 0xFF);
    my_memcpy(w->out + w->pos, blk + off, (size_t)chunk);
    w->pos += (size_t)chunk;
    off += chunk;
  }
}

/* Fast bit estimate of one filtered block (blk, n bytes) using greedy LZ77
 * with a short hash chain, scored under both the dynamic Huffman trees
 * built from the greedy frequencies and the fixed trees (cheaper wins).
 * Used only to RANK filter strategies; the full optimal-parse compress
 * decides the winner. Unlike MSAD or literal-cost estimates, this sees
 * LZ77 matches, which is what makes one filter genuinely better than
 * another. The dynamic tree matters: per-row filtering skews the symbol
 * distribution (many zeros), and fixed Huffman gives that no credit. */
static size_t fast_score(const uint8_t *blk, int n) {
  int saved = chain_limit_cur;
  chain_limit_cur = 32;
  find_matches(blk, n);
  chain_limit_cur = saved;
  greedy_parse(blk, n);
  build_lengths(freq_ll, NUM_LL, MAX_BITS, len_ll);
  build_lengths(freq_d, NUM_D, MAX_BITS, len_d);
  DynPrep prep;
  prep_dynamic(len_ll, len_d, &prep);
  size_t dyn_bits = prep.header_bits;
  size_t fix_bits = 3;
  int i = 0;
  while (i < n) {
    int ml = match_len[i];
    if (ml >= MIN_MATCH) {
      int sym = len_sym[ml];
      dyn_bits += (size_t)len_ll[sym] + len_eb[ml];
      fix_bits += (size_t)FIX_LL[sym] + len_eb[ml];
      int d = match_dist[i];
      dyn_bits += (size_t)len_d[dist_sym[d]] + dist_eb[d];
      fix_bits += (size_t)FIX_D[dist_sym[d]] + dist_eb[d];
      i += ml;
    } else {
      dyn_bits += (size_t)len_ll[blk[i]];
      fix_bits += (size_t)FIX_LL[blk[i]];
      i++;
    }
  }
  dyn_bits += (size_t)len_ll[256];
  fix_bits += (size_t)FIX_LL[256];
  return dyn_bits < fix_bits ? dyn_bits : fix_bits;
}

/* Fast bit estimate of a whole filtered stream, block by block (the match
 * arrays only hold one BLOCK_LEN block, and the full compress is per-block
 * too, so the estimate stays faithful to it). */
static size_t fast_score_stream(size_t flen) {
  size_t total = 0;
  size_t off = 0;
  while (off < flen) {
    size_t chunk = flen - off;
    if (chunk > BLOCK_LEN) chunk = BLOCK_LEN;
    total += fast_score(filt + off, (int)chunk);
    off += chunk;
  }
  return total;
}

/* ---------------- cost-chosen block splitting ----------------
 * A fixed 256 KB block forces one Huffman tree on content that may mix
 * flat and rich regions. Splitting a block only pays when the two parts'
 * own trees save more than the extra header costs, so split points are
 * chosen by measurement on the parsed sequence, never assumed. Matches
 * that would reference before a part's start are counted as literals in
 * the estimate, because a part compressed on its own cannot see them. */

/* Build the item boundary list for the current forward sequence over
 * [0,n). item_pos[k] is the start byte of item k; item_pos[nitems] == n. */
static void build_items(int n) {
  nitems = 0;
  int pos = 0;
  while (pos < n) {
    item_pos[nitems++] = pos;
    int L = fw_len[pos];
    pos += (L ? L : 1);
  }
  item_pos[nitems] = n;
}

/* Symbol frequencies for items [i0,i1) into f_ll/f_d. Matches that
 * reference before byte `lo` are counted as literals. */
static void part_freq(int i0, int i1, int lo, const uint8_t *blk,
                      uint32_t *f_ll, uint32_t *f_d) {
  for (int i = 0; i < NUM_LL; i++) f_ll[i] = 0;
  for (int i = 0; i < NUM_D; i++) f_d[i] = 0;
  for (int k = i0; k < i1; k++) {
    int s = item_pos[k];
    int L = fw_len[s];
    if (L == 0) {
      f_ll[blk[s]]++;
    } else {
      int d = fw_dist[s];
      if (s - d < lo) {
        for (int t = 0; t < L; t++) f_ll[blk[s + t]]++;
      } else {
        f_ll[len_sym[L]]++;
        f_d[dist_sym[d]]++;
      }
    }
  }
  f_ll[256]++;
}

/* Bit cost of items [i0,i1) under length tables l_ll/l_d. Matches that
 * reference before byte `lo` are counted as literals. End marker not
 * included. */
static size_t part_seq_bits(int i0, int i1, int lo, const uint8_t *blk,
                            const uint8_t *l_ll, const uint8_t *l_d) {
  size_t bits = 0;
  for (int k = i0; k < i1; k++) {
    int s = item_pos[k];
    int L = fw_len[s];
    if (L == 0) {
      bits += l_ll[blk[s]];
    } else {
      int d = fw_dist[s];
      if (s - d < lo) {
        for (int t = 0; t < L; t++) bits += l_ll[blk[s + t]];
      } else {
        bits += l_ll[len_sym[L]] + len_eb[L];
        bits += l_d[dist_sym[d]] + dist_eb[d];
      }
    }
  }
  return bits;
}

/* Dynamic-block bit cost of items [i0,i1) (a candidate split part): its
 * own Huffman trees (built from the part's frequencies) plus header plus
 * sequence plus end marker. Uses scratch arrays, not the globals. */
static size_t part_dyn_cost(int i0, int i1, int lo, const uint8_t *blk) {
  static uint32_t pf_ll[NUM_LL];
  static uint32_t pf_d[NUM_D];
  static uint8_t pl_ll[NUM_LL];
  static uint8_t pl_d[NUM_D];
  part_freq(i0, i1, lo, blk, pf_ll, pf_d);
  build_lengths(pf_ll, NUM_LL, MAX_BITS, pl_ll);
  build_lengths(pf_d, NUM_D, MAX_BITS, pl_d);
  DynPrep prep;
  prep_dynamic(pl_ll, pl_d, &prep);
  size_t bits = prep.header_bits + part_seq_bits(i0, i1, lo, blk, pl_ll, pl_d);
  bits += pl_ll[256];
  return bits;
}

/* Best cost-chosen split point for the current forward sequence over
 * [0,n), or -1. Tries item boundaries every 8192 bytes (a content boundary
 * can sit anywhere, not only at quarter points); a split must save more
 * than 8 bytes to be worth the extra block header and re-parse. */
static int find_best_split(const uint8_t *blk, int n, size_t unsplit_bits) {
  build_items(n);
  if (nitems < 4) return -1;
  int best_p = -1;
  size_t best_total = unsplit_bits;
  for (int target = 8192; target < n; target += 8192) {
    int lo_i = 0, hi_i = nitems;
    while (lo_i < hi_i) {
      int mid = (lo_i + hi_i) / 2;
      if (item_pos[mid] < target) lo_i = mid + 1;
      else hi_i = mid;
    }
    for (int cand = lo_i - 1; cand <= lo_i; cand++) {
      if (cand <= 0 || cand >= nitems) continue;
      int p = item_pos[cand];
      if (p < 2048 || n - p < 2048) continue;
      size_t costA = part_dyn_cost(0, cand, 0, blk);
      size_t costB = part_dyn_cost(cand, nitems, p, blk);
      size_t total = costA + costB;
      if (total + 64 < best_total) {
        best_total = total;
        best_p = p;
      }
    }
  }
  return best_p;
}

/* One deflate block: find matches, greedy seed, optimal parse, then emit the
 * cheapest of dynamic / fixed / stored for this block. Split parts recurse
 * through compress_block_rec with depth 1; the plain entry point below
 * starts at depth 0. */
static void compress_block_rec(BitW *w, const uint8_t *blk, int n, int bfinal, int depth) {
  chain_limit_cur = CHAIN_LIMIT; /* fast filter scoring may have lowered it */
  find_matches(blk, n);
  greedy_parse(blk, n);
  build_lengths(freq_ll, NUM_LL, MAX_BITS, len_ll);
  build_lengths(freq_d, NUM_D, MAX_BITS, len_d);
  build_cost_tables();
  dp_parse(blk, n);
  dp_backtrack(blk, n);
  size_t unsplit_bits = seq_dyn_bits(blk, n);
  /* One cost-chosen split (top level only, large saving required). The
   * parts are compressed on their own, each with its own trees. */
  if (depth == 0 && n >= 16384) {
    int split = find_best_split(blk, n, unsplit_bits);
    if (split > 0) {
      compress_block_rec(w, blk, split, 0, 1);
      compress_block_rec(w, blk + split, n - split, bfinal, 1);
      return;
    }
  }
  /* Refinement rounds: the first parse's costs came from the greedy seed.
   * Rebuild the cost tables from the trees the best parse so far actually
   * produced, and parse again. Keep the best sequence; stop early when a
   * round stops improving. Up to 2 parses total (a third parse gained
   * only ~2k points for ~4 s, too close to the 60 s wall). */
  size_t best_bits = unsplit_bits;
  for (int round = 0; round < 1; round++) {
    my_memcpy(fw_len_bk, fw_len, (size_t)n * sizeof(uint16_t));
    my_memcpy(fw_dist_bk, fw_dist, (size_t)n * sizeof(uint16_t));
    my_memcpy(freq_ll_bk, freq_ll, sizeof(freq_ll));
    my_memcpy(freq_d_bk, freq_d, sizeof(freq_d));
    size_t saved_bits = best_bits;
    build_cost_tables();
    dp_parse(blk, n);
    dp_backtrack(blk, n);
    size_t bits2 = seq_dyn_bits(blk, n);
    if (bits2 >= saved_bits) {
      my_memcpy(fw_len, fw_len_bk, (size_t)n * sizeof(uint16_t));
      my_memcpy(fw_dist, fw_dist_bk, (size_t)n * sizeof(uint16_t));
      my_memcpy(freq_ll, freq_ll_bk, sizeof(freq_ll));
      my_memcpy(freq_d, freq_d_bk, sizeof(freq_d));
      break;
    }
    best_bits = bits2;
  }
  (void)best_bits;
  build_lengths(freq_ll, NUM_LL, MAX_BITS, len_ll);
  build_lengths(freq_d, NUM_D, MAX_BITS, len_d);
  build_codes(len_ll, NUM_LL, code_ll);
  build_codes(len_d, NUM_D, code_d);

  DynPrep prep;
  prep_dynamic(len_ll, len_d, &prep);
  size_t dyn_bits = prep.header_bits + seq_bits(blk, n, len_ll, len_d);
  size_t fix_bits = 3 + seq_bits(blk, n, FIX_LL, FIX_D);
  size_t sto_bits = stored_bits(bw_total_bits(w), n);

  if (sto_bits <= dyn_bits && sto_bits <= fix_bits) {
    emit_stored(w, bfinal, blk, n);
  } else if (fix_bits < dyn_bits) {
    bw_bits(w, (uint32_t)bfinal, 1);
    bw_bits(w, 1, 2);
    emit_seq(w, blk, n, FIX_LL, fix_code_ll, FIX_D, fix_code_d);
  } else {
    emit_dynamic_header(w, bfinal, &prep);
    emit_seq(w, blk, n, len_ll, code_ll, len_d, code_d);
  }
}

static void compress_block(BitW *w, const uint8_t *blk, int n, int bfinal) {
  compress_block_rec(w, blk, n, bfinal, 0);
}

/* ---------------- top level ---------------- */
static void init_all(void) {
  static int done = 0;
  if (done) return;
  done = 1;
  init_tables();
  build_codes(FIX_LL, NUM_LL, fix_code_ll);
  build_codes(FIX_D, NUM_D, fix_code_d);
}

__attribute__((export_name("input_ptr")))
uint32_t input_ptr(void) { return (uint32_t)(uintptr_t)inbuf; }

__attribute__((export_name("output_ptr")))
uint32_t output_ptr(void) { return (uint32_t)(uintptr_t)outbuf; }

__attribute__((export_name("version")))
int version(void) { return 1; }

/* Deflate the filtered stream in `filt` (flen bytes) into a zlib stream
 * at `out`. Returns the stream length. */
static int compress_filt(size_t flen, uint8_t *out) {
  uint32_t adler = adler32_of(filt, flen);
  BitW bw;
  bw_init(&bw, out);
  bw.out[bw.pos++] = 0x78;
  bw.out[bw.pos++] = 0xDA;
  size_t off = 0;
  while (off < flen) {
    size_t chunk = flen - off;
    if (chunk > BLOCK_LEN) chunk = BLOCK_LEN;
    int last = (off + chunk >= flen) ? 1 : 0;
    compress_block(&bw, filt + off, (int)chunk, last);
    off += chunk;
  }
  bw_align(&bw);
  bw.out[bw.pos++] = (uint8_t)((adler >> 24) & 0xFF);
  bw.out[bw.pos++] = (uint8_t)((adler >> 16) & 0xFF);
  bw.out[bw.pos++] = (uint8_t)((adler >> 8) & 0xFF);
  bw.out[bw.pos++] = (uint8_t)(adler & 0xFF);
  return (int)bw.pos;
}

/* Compress the pixels at inbuf (w*h*bpp bytes) into a zlib stream at
 * outbuf. Returns the stream length, or -1 on bad input.
 * Filter strategies are ranked cheaply first (greedy LZ77 + fixed Huffman,
 * which sees matches, unlike MSAD or literal-cost estimates) and the best
 * two are fully compressed; the smaller deflate output wins. Strategies:
 * uniform filters 0..4, and the per-row MSAD + Huffman-cost search. */
__attribute__((export_name("squeeze")))
int squeeze(int w, int h, int bpp) {
  if (w <= 0 || h <= 0 || bpp < 1 || bpp > 4) return -1;
  if ((size_t)w * (size_t)h * (size_t)bpp > MAX_PIXELS) return -1;
  init_all();
  int strat_id[6];
  size_t strat_score[6];
  int nstrat = 0;
  for (int f = 0; f < 5; f++) {
    size_t fl = choose_filters_uniform(w, h, bpp, f);
    strat_id[nstrat] = f;
    strat_score[nstrat] = fast_score_stream(fl);
    nstrat++;
  }
  {
    size_t fl = choose_filters(w, h, bpp);
    strat_id[nstrat] = 5;
    strat_score[nstrat] = fast_score_stream(fl);
    nstrat++;
  }
  int b1 = 0, b2 = 1;
  if (strat_score[1] < strat_score[0]) { b1 = 1; b2 = 0; }
  for (int s = 2; s < nstrat; s++) {
    if (strat_score[s] < strat_score[b1]) { b2 = b1; b1 = s; }
    else if (strat_score[s] < strat_score[b2]) { b2 = s; }
  }
  int len1 = -1, len2 = -1;
  size_t fl1 = 0, fl2 = 0;
  {
    int s = strat_id[b1];
    size_t fl = (s < 5) ? choose_filters_uniform(w, h, bpp, s)
                         : choose_filters(w, h, bpp);
    fl1 = fl;
    len1 = compress_filt(fl, outbuf);
  }
  {
    int s = strat_id[b2];
    size_t fl = (s < 5) ? choose_filters_uniform(w, h, bpp, s)
                         : choose_filters(w, h, bpp);
    fl2 = fl;
    len2 = compress_filt(fl, outbuf2);
  }
  if (len2 > 0 && len2 < len1) {
    dbg_flen = fl2;
    my_memcpy(outbuf, outbuf2, (size_t)len2);
    return len2;
  }
  dbg_flen = fl1;
  return len1;
}

/* ---- temporary debug: dump last block's freq/length tables ---- */
static uint8_t dbgbuf[4096];
__attribute__((export_name("dbg_ptr")))
uint32_t dbg_ptr(void) { return (uint32_t)(uintptr_t)dbgbuf; }
__attribute__((export_name("dbg_dump")))
void dbg_dump(void) {
  dbg_flen = 0; /* filled by caller via dbg_flen_set */
  (void)dbg_flen;
  uint8_t *p = dbgbuf;
  for (int i = 0; i < NUM_LL; i++) { p[0]=(uint8_t)(freq_ll[i]&0xFF); p[1]=(uint8_t)((freq_ll[i]>>8)&0xFF); p[2]=(uint8_t)((freq_ll[i]>>16)&0xFF); p[3]=(uint8_t)((freq_ll[i]>>24)&0xFF); p+=4; }
  for (int i = 0; i < NUM_LL; i++) *p++ = len_ll[i];
  for (int i = 0; i < NUM_D; i++) { p[0]=(uint8_t)(freq_d[i]&0xFF); p[1]=(uint8_t)((freq_d[i]>>8)&0xFF); p[2]=(uint8_t)((freq_d[i]>>16)&0xFF); p[3]=(uint8_t)((freq_d[i]>>24)&0xFF); p+=4; }
  for (int i = 0; i < NUM_D; i++) *p++ = len_d[i];
  /* append: len_sym[0..258] at 2600, dist_sym[1..8] at 2860, len_eb[258], dist_eb[1] */
  for (int i = 0; i < 259; i++) dbgbuf[2600 + i] = len_sym[i];
  for (int i = 1; i <= 8; i++) dbgbuf[2860 + i] = dist_sym[i];
  dbgbuf[2870] = len_eb[258];
  dbgbuf[2871] = dist_eb[1];
  /* append: flen (8 bytes LE) at 2048, then first 512 filt bytes at 2056 */
  uint8_t *q = dbgbuf + 2048;
  size_t fl = dbg_flen;
  for (int i = 0; i < 8; i++) { q[i] = (uint8_t)(fl & 0xFF); fl >>= 8; }
  size_t nf = dbg_flen < 512 ? dbg_flen : 512;
  for (size_t i = 0; i < nf; i++) q[8 + i] = filt[i];
}
