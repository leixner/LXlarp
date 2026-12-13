// BCPack decoder: C++ port of bcpack.rs (see the header for the format).
//
// PORTING NOTES (differences from / hazards in the Rust reference):
//
//  * Every Rust `Error("...")` is `err(Errc::Malformed)`; the message is kept
//    as a comment at the return.
//
//  * Rust panic site (the only one found reachable from input data):
//    bc7_pack(), p-bit section: `field(.., prec[0])` computes
//    `rows >> (16 - prec[0])` on a u16. If the BC7 control word (from the
//    table file's ctrl7[]) has mode 0, 1 or 3, rotation == 1 and >= 1 subset,
//    then prec[0] == 0 and Rust shifts a u16 by 16: a panic with overflow
//    checks on (debug); with overflow checks off (default release) the shift
//    amount is masked to 0 and the p-bit is bit 0 of the row value. Such
//    control words presumably do not occur in the shipped tables (rotation
//    belongs to modes 4/5) but parse() accepts them. Here: Errc::Malformed,
//    returned before the block is written (blocks before it are written, as
//    they would be before the Rust panic). See "RUST PANIC SITE" below.
//
//  * Everything else that indexes or shifts was checked against the Rust:
//    lane model < 128 (lane widths >= 3), bucket search bounded by the 65536
//    sentinels, dictionary index r - i - 1 <= 254, ctrl7 index <= 511, anchor
//    tables indexed below 64, index widths >= 2 where 1 is subtracted, Reader
//    never runs past the size-checked table file. No panic there.
//
//  * Allocation failure: Rust aborts; here Errc::OutOfMemory (nothrow new).
#include "larp/formats/bcpack.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <utility>

#include "larp/core/cpu.h"

#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#define LARP_BCPACK_AVX2 1
#if defined(_MSC_VER)
#define LARP_AVX2_TARGET
#else
#define LARP_AVX2_TARGET __attribute__((target("avx2")))
#endif
#endif

extern "C" const unsigned char larp_bcpack_tables[];
extern "C" const larp::usize larp_bcpack_tables_size;

namespace larp::bcpack {

inline constexpr usize kModels = 128;
inline constexpr usize kBuckets = 9;
inline constexpr usize kHistory = 256;
inline constexpr usize kDictionary = 255;

static_assert(kTablesSize == kModels * kBuckets * 2 + 256 + 64 + 256 + 64 + 64 + 512 * 2 +
                                 kDictionary * 290);

// Endpoints and indices of BC1, BC3, BC4 and BC5: small unsigned values,
// summed per element modulo the element's width.
struct Plain {
  u8 ep[8];
  u8 ix[32];
};

struct Bc6Ep {
  // Endpoint 0 R G B, then endpoints 1-3, left-aligned and biased.
  u16 e[4][3];
};

struct Bc6Ix {
  u8 mode;
  i16 ix[16];
};

struct Bc7Ep {
  u16 ctrl;
  // Per subset: R0 R1 G0 G1 B0 B1 A0 A1, left-aligned.
  u16 rows[3][8];
};

struct Bc7Ix {
  u8 bits[2];
  i16 ix[2][16];
};

struct Bc6Entry {
  Bc6Ep ep;
  Bc6Ix ix;
};

struct Bc7Entry {
  Bc7Ep ep;
  Bc7Ix ix;
};

// The format's constant tables.
struct Tables {
  u32 freq[kModels][kBuckets];
  // Each bucket's first slot; 65536 past the model's last, and one more
  // 65536 at the end so a bucket always has a next start.
  u32 start[kModels][kBuckets + 1];
  // Per model, the bucket of the first slot of each 256-slot window: the
  // search for a slot's bucket starts there and seldom moves on.
  u8 bucket[kModels][256];
  // ceil(2^32 / freq): exact division for the offsets inside a bucket.
  u64 recip[kModels][kBuckets];
#if defined(LARP_BCPACK_AVX2)
  // The same for the lanes decoded together (run_lanes_avx2). Per model, start[1..9] less one with the
  // sign bit flipped: sixteen slots are compared with them as signed 16-bit numbers.
  u16 wide_start[kModels][8];
  // By model * 16 + bucket: the start in the low half and the frequency in the high half, with bucket
  // 0's as its one symbol needs them (start 1, frequency freq[0] - 1).
  u32 wide_start_freq[kModels * 16];
  // By model * 16 + bucket: the reciprocal's low 32 bits; 1 where the frequency is 1 (its reciprocal is
  // 2^32; every other is 2^31 at most and above 65537), 0 for bucket 0.
  u32 wide_recip[kModels * 16];
#endif
  u8 rank1[256];
  // BC1's four 2-bit codes per quad in raster position, and the initial
  // history for references before block zero.
  u32 quad1[256];
  std::array<u64, kHistory> ep1{};
  std::array<u32, kHistory> ix1{};
  u8 rank3a[64];
  u8 rank3c[256];
  u8 rank4[64];
  u8 rank5[64];
  u16 ctrl7[512];
  Plain bc1[kDictionary];
  Plain bc3[kDictionary];
  Plain bc4[kDictionary];
  Plain bc5[kDictionary];
  Bc6Entry bc6[kDictionary];
  Bc7Entry bc7[kDictionary];
};

namespace {

// rANS: decode while the state is above this, read while below.
constexpr u32 kLow = u32{1} << 24;
// Input bytes per schedule round.
constexpr u32 kRoundBytes = 8;

template <class T>
std::unique_ptr<T[]> alloc_zeroed(usize n) noexcept {
  return std::unique_ptr<T[]>(new (std::nothrow) T[n]());
}

// Sequential little-endian reader; the caller has checked the total size.
struct Reader {
  const u8* p;

  u8 get8() noexcept { return *p++; }
  u16 get16() noexcept {
    const u16 v = static_cast<u16>(static_cast<u32>(p[0]) | (static_cast<u32>(p[1]) << 8));
    p += 2;
    return v;
  }
  void bytes(u8* out, usize n) noexcept {
    std::memcpy(out, p, n);
    p += n;
  }
};

void read_plain(Reader& r, Plain* out, usize ep, usize ix) noexcept {
  for (usize n = 0; n < kDictionary; ++n) {
    Plain v{};
    for (usize k = 0; k < ep; ++k) v.ep[k] = r.get8();
    for (usize k = 0; k < ix; ++k) v.ix[k] = r.get8();
    out[n] = v;
  }
}

void store_le16(u8* out, u32 v) noexcept {
  out[0] = static_cast<u8>(v & 0xffu);
  out[1] = static_cast<u8>((v >> 8) & 0xffu);
}

void store_le32(u8* out, u32 v) noexcept {
  for (u32 k = 0; k < 4; ++k) out[k] = static_cast<u8>((v >> (8 * k)) & 0xffu);
}

void store_le64(u8* out, u64 v) noexcept {
  for (u32 k = 0; k < 8; ++k) out[k] = static_cast<u8>((v >> (8 * k)) & 0xffu);
}

// ---------------------------------------------------------------------------
// Lanes.

struct Lane {
  // Symbol bits - 1 at the full alphabet.
  u8 width;
  // 0 header, 1 length (low byte), 2 length high byte, 3 payload.
  u8 phase;
  bool lng;
  bool reset;
  u8 model;
  bool need;
  bool has_latch;  // latch: Option<u8>
  u8 latch;
  bool has_out;  // out: Option<u8>
  u8 out;
  bool stalled;
  u32 x;
  u32 left;
};

// The bucket holding `slot` (below 65536): the last whose start is at or
// below it. The window table gives the bucket of the window's first slot;
// later buckets that start inside the window are stepped over.
// (Bounded: start[m][used..=9] is 65536 > slot, and bucket[][] <= used - 1.)
inline usize bucket_of(const Tables& t, u8 model, u32 slot) noexcept {
  const u32* start = t.start[model];
  usize b = t.bucket[model][slot >> 8];
  while (start[b + 1] <= slot) ++b;
  return b;
}

// One step: take the latched byte (header, length or payload) and
// decode at most one symbol. Inlined into the schedule's loop, which calls
// it for every lane of every round (a call each time cost about a tenth of
// the decoding).
#if defined(_MSC_VER)
__forceinline
#else
[[gnu::always_inline]] inline
#endif
void lane_step(Lane& l, const Tables& t) noexcept {
  if (l.phase != 3) {
    if (!l.has_latch) return;
    const u32 b = l.latch;
    l.has_latch = false;
    l.need = true;
    switch (l.phase) {
      case 0: {
        // The top two bits shrink the alphabet; width >= 3.
        const u32 group = static_cast<u32>(l.width) - (b >> 6);
        l.model = static_cast<u8>(group * 16 + (b & 15u));  // <= 7 * 16 + 15
        l.reset = (b & 0x10u) != 0;
        l.lng = (b & 0x20u) != 0;
        l.left = 0;
        l.phase = 1;
        break;
      }
      case 1:
        if (l.lng) {
          l.left = b;
          l.phase = 2;
        } else {
          l.left = b + 1u;
          l.phase = 3;
        }
        break;
      default:
        l.left = ((b << 8) | l.left) + 257u;
        l.phase = 3;
        break;
    }
    return;
  }
  u32 x = l.x;
  if (x < kLow && l.has_latch) {
    l.has_latch = false;
    l.left -= 1u;  // wrapping_sub
    x = (x << 8) | static_cast<u32>(l.latch);
  }
  l.need = l.left != 0 && !l.has_latch;
  if (x > kLow) {
    const u32* freq = t.freq[l.model];
    const u32* start = t.start[l.model];
    const u32 slot = x & 0xffffu;
    // The bucket: starts are ascending, and 65536 past the model's last.
    const usize b = bucket_of(t, l.model, slot);
    // Bucket 0 holds symbol 0, which owns slots 1 .. f[0] - 1 (slot 0
    // is never used). Bucket b > 0 holds 2^(b-1) symbols of frequency
    // f[b] from start[b] on; offset and frequency are below 2^16, where
    // the reciprocal divides exactly.
    u32 sym = 0;
    u32 f = 0;
    u32 rem = 0;
    if (b == 0) {
      sym = 0;
      f = freq[0] - 1u;  // freq[0] >= 1 (parse)
      rem = slot - 1u;   // wrapping_sub
    } else {
      const u32 offset = slot - start[b];
      const u32 q = static_cast<u32>((static_cast<u64>(offset) * t.recip[l.model][b]) >> 32);
      sym = (u32{1} << (b - 1)) + q;
      f = freq[b];
      rem = offset - q * f;
    }
    l.x = (x >> 16) * f + rem;  // wrapping_mul, wrapping_add
    l.out = static_cast<u8>(sym & 0xffu);
    l.has_out = true;
  } else if (l.left != 0) {
    // At exactly 2^24 the lane neither reads nor decodes again; only a
    // lane that has delivered its symbols may end up there.
    l.x = x;
  } else {
    // The fragment ends; a byte read in this step does not reach the carried state.
    l.phase = 0;
    l.need = !l.has_latch;
    if (l.reset) l.x = 0;
  }
}

// Decodes `per` symbols per block on every lane into `records` (one record
// of `widths.size() * per` symbols per block), taking input from `src` in
// the order of the schedule: each round the lanes step in order and take at
// most 8 bytes between them.
Result<void> run_lanes(const Tables& t, std::span<const u8> lane_widths, usize per, usize blocks,
                       std::span<const u8> src, u8* records) noexcept {
  Lane lanes[16] = {};
  const usize n = lane_widths.size();
  for (usize j = 0; j < n; ++j) {
    lanes[j].width = lane_widths[j];
    lanes[j].need = true;
  }
  const usize stride = n * per;
  const u32 full = (u32{1} << n) - 1u;
  const usize total = blocks * per;
  const u8* in = src.data();
  const u8* const in_end = in + src.size();
  usize pos = 0;
  u32 done = 0;
  u32 idle = 0;
  // Where symbol `pos` of lane 0 goes; lane j's is `per * j` further on.
  usize at = 0;
  // How many symbols of the block at `pos` are left (counted down: no division per symbol).
  usize left_in_block = per;
  while (pos < total) {
    u32 taken = 0;
    bool moved = false;
    for (usize j = 0; j < n; ++j) {
      Lane& lane = lanes[j];
      const u32 bit = u32{1} << j;
      const u32 before = taken;
      if (!lane.stalled) lane_step(lane, t);
      const bool waiting = lane.has_out && (done & bit) != 0;
      if (lane.need && !waiting && taken < kRoundBytes) {
        // Past the end nothing arrives; in a valid stream only finished lanes ask there.
        if (in != in_end) {
          lane.latch = *in++;
          lane.has_latch = true;
          ++taken;
        }
      }
      lane.stalled = (lane.need && before >= kRoundBytes) || waiting;
      if (!lane.stalled && lane.has_out) {
        lane.has_out = false;
        records[at + j * per] = lane.out;
        done |= bit;
        moved = true;
      }
    }
    if (done == full) {
      ++pos;
      if (--left_in_block == 0) {
        left_in_block = per;
        at += stride - per + 1;
      } else {
        ++at;
      }
      done = 0;
      moved = true;
    }
    // Nothing read and nothing delivered for a few rounds: no lane can go on.
    idle = (taken > 0 || moved) ? 0u : idle + 1u;
    if (idle > 3) {
      return err(Errc::Malformed);  // "the stream ends early or is corrupt"
    }
  }
  return {};
}

#if defined(LARP_BCPACK_AVX2)
// ---------------------------------------------------------------------------
// Lanes, all of them at once (AVX2).
//
// The schedule cannot be undone beforehand (whether a lane reads depends on
// its state after its own step), but within a round the lanes do not depend
// on each other, except for the order in which they take the round's bytes.
// So a round is: every lane's step on two vectors of eight states, then the
// bytes handed out lowest lane first. What a lane has (a latched byte, a
// symbol to deliver, a need, a stall) is one bit per lane. It makes the
// records run_lanes makes and fails where it fails (the tests decode random,
// cut and damaged streams both ways). After upstream's pull request 1881.

// For a mask of eight lanes: the place in a run of packed bytes of each lane
// with its bit set (0x80, which pshufb turns into zero, for the others).
constexpr std::array<u64, 256> kExpandShuffle = [] {
  std::array<u64, 256> table{};
  for (u32 m = 0; m < 256; ++m) {
    u64 v = 0, index = 0;
    for (u32 i = 0; i < 8; ++i) v |= (((m >> i) & 1) != 0 ? index++ : u64{0x80}) << (8 * i);
    table[m] = v;
  }
  return table;
}();
// For a mask of eight lanes: 0xff in the byte of each lane with its bit set.
constexpr std::array<u64, 256> kExpandBlend = [] {
  std::array<u64, 256> table{};
  for (u32 m = 0; m < 256; ++m)
    for (u32 i = 0; i < 8; ++i)
      if (((m >> i) & 1) != 0) table[m] |= u64{0xff} << (8 * i);
  return table;
}();

// Sixteen bytes, 0xff for each lane in `mask`.
LARP_AVX2_TARGET inline __m128i lane_bytes(u32 mask) noexcept {
  return _mm_set_epi64x(static_cast<long long>(kExpandBlend[mask >> 8]),
                        static_cast<long long>(kExpandBlend[mask & 0xff]));
}

// Two vectors of eight words, all ones for each lane in `mask`.
struct LaneWords {
  __m256i lo, hi;
};
LARP_AVX2_TARGET inline LaneWords lane_words(u32 mask) noexcept {
  const __m128i b = lane_bytes(mask);
  return {_mm256_cvtepi8_epi32(b), _mm256_cvtepi8_epi32(_mm_srli_si128(b, 8))};
}

// The symbol step of eight lanes: the new states and each symbol's place in its bucket.
struct Stepped {
  __m256i x, q;
};
LARP_AVX2_TARGET inline Stepped decode_eight(__m256i x, __m256i bucket, __m256i model_shl4, const Tables& t) noexcept {
  const __m256i low16 = _mm256_set1_epi32(0xffff);
  const __m256i index = _mm256_or_si256(model_shl4, bucket);
  const __m256i sf = _mm256_i32gather_epi32(reinterpret_cast<const int*>(t.wide_start_freq), index, 4);
  const __m256i rc = _mm256_i32gather_epi32(reinterpret_cast<const int*>(t.wide_recip), index, 4);
  const __m256i slot = _mm256_and_si256(x, low16);
  const __m256i start = _mm256_and_si256(sf, low16);
  const __m256i freq = _mm256_srli_epi32(sf, 16);
  const __m256i offset = _mm256_sub_epi32(slot, start);
  // q = offset / freq, by the reciprocal (32 x 32 -> 64 on the even and the odd lanes); a frequency of 1,
  // whose reciprocal does not fit, is marked by 1 and gives the offset itself.
  const __m256i even = _mm256_srli_epi64(_mm256_mul_epu32(offset, rc), 32);
  const __m256i odd = _mm256_mul_epu32(_mm256_srli_epi64(offset, 32), _mm256_srli_epi64(rc, 32));
  const __m256i by_recip = _mm256_blend_epi32(even, odd, 0xAA);
  const __m256i q = _mm256_blendv_epi8(by_recip, offset, _mm256_cmpeq_epi32(rc, _mm256_set1_epi32(1)));
  // (x >> 16) * f + (offset - q * f), as ((x >> 16) - q) * f + offset: the same modulo 2^32.
  const __m256i next =
      _mm256_add_epi32(_mm256_mullo_epi32(_mm256_sub_epi32(_mm256_srli_epi32(x, 16), q), freq), offset);
  return {next, q};
}

// The mask of the lanes whose word in (lo, hi) has its top bit set.
LARP_AVX2_TARGET inline u32 lanes_of(__m256i lo, __m256i hi) noexcept {
  return static_cast<u32>(_mm256_movemask_ps(_mm256_castsi256_ps(lo))) |
         static_cast<u32>(_mm256_movemask_ps(_mm256_castsi256_ps(hi))) << 8;
}

LARP_AVX2_TARGET Result<void> run_lanes_avx2(const Tables& t, std::span<const u8> lane_widths, usize per,
                                            usize blocks, std::span<const u8> src, u8* records) noexcept {
  const usize n = lane_widths.size();  // 12 or 16
  const usize stride = n * per;
  const u32 active = (u32{1} << n) - 1u;

  u8 phase[16] = {};
  // Per lane, its model's bucket starts (less one, sign bit flipped) for the compare below.
  alignas(32) u16 starts[8][16] = {};
  u32 stalled = 0, need = active, has_latch = 0, has_out = 0, in_payload = 0, reset = 0, lng = 0;
  __m256i x_lo = _mm256_setzero_si256(), x_hi = _mm256_setzero_si256();
  __m256i left_lo = _mm256_setzero_si256(), left_hi = _mm256_setzero_si256();
  __m256i model_lo = _mm256_setzero_si256(), model_hi = _mm256_setzero_si256();  // model << 4
  __m128i latch = _mm_setzero_si128(), out = _mm_setzero_si128();
  __m128i row = _mm_setzero_si128(), row_before = _mm_setzero_si128();

  const __m256i zero = _mm256_setzero_si256();
  const __m256i sign = _mm256_set1_epi32(static_cast<int>(0x8000'0000u));
  const __m256i low_biased = _mm256_set1_epi32(static_cast<int>(kLow ^ 0x8000'0000u));
  const __m256i low16 = _mm256_set1_epi32(0xffff);
  const __m256i sign16 = _mm256_set1_epi16(static_cast<short>(0x8000u));
  // The first symbol of each bucket: 0, then 2^(b-1).
  const __m128i first_symbol = _mm_setr_epi8(0, 1, 2, 4, 8, 16, 32, 64, static_cast<char>(128), 0, 0, 0, 0, 0, 0, 0);

  const usize total = blocks * per;
  usize pos = 0;
  usize at = 0;  // of the source
  u32 done = 0;
  u32 idle = 0;
  while (pos < total) {
    const u32 stepping = active & ~stalled;
    const u32 payload = stepping & in_payload;

    // Headers and lengths (seldom): a lane at a time.
    if (u32 m = stepping & ~in_payload & has_latch; m != 0) {
      alignas(32) u8 latch_of[16];
      alignas(32) u32 left_of[16], model_of[16];
      _mm_store_si128(reinterpret_cast<__m128i*>(latch_of), latch);
      _mm256_store_si256(reinterpret_cast<__m256i*>(left_of), left_lo);
      _mm256_store_si256(reinterpret_cast<__m256i*>(left_of + 8), left_hi);
      _mm256_store_si256(reinterpret_cast<__m256i*>(model_of), model_lo);
      _mm256_store_si256(reinterpret_cast<__m256i*>(model_of + 8), model_hi);
      for (; m != 0; m &= m - 1) {
        const usize j = static_cast<usize>(std::countr_zero(m));
        const u32 bit = u32{1} << j;
        const u32 b = latch_of[j];
        has_latch &= ~bit;
        need |= bit;
        switch (phase[j]) {
          case 0: {
            const u32 group = static_cast<u32>(lane_widths[j]) - (b >> 6);
            const usize model = static_cast<u8>(group * 16 + (b & 15u));
            model_of[j] = static_cast<u32>(model) << 4;
            for (usize k = 0; k < 8; ++k) starts[k][j] = t.wide_start[model][k];
            reset = (b & 0x10u) != 0 ? reset | bit : reset & ~bit;
            lng = (b & 0x20u) != 0 ? lng | bit : lng & ~bit;
            left_of[j] = 0;
            phase[j] = 1;
            break;
          }
          case 1:
            if ((lng & bit) != 0) {
              left_of[j] = b;
              phase[j] = 2;
            } else {
              left_of[j] = b + 1u;
              phase[j] = 3;
              in_payload |= bit;
            }
            break;
          default:
            left_of[j] = ((b << 8) | left_of[j]) + 257u;
            phase[j] = 3;
            in_payload |= bit;
            break;
        }
      }
      left_lo = _mm256_load_si256(reinterpret_cast<const __m256i*>(left_of));
      left_hi = _mm256_load_si256(reinterpret_cast<const __m256i*>(left_of + 8));
      model_lo = _mm256_load_si256(reinterpret_cast<const __m256i*>(model_of));
      model_hi = _mm256_load_si256(reinterpret_cast<const __m256i*>(model_of + 8));
    }

    // The payload step of every lane that takes one.
    if (payload != 0) {
      // Below the bound with a byte latched: the byte goes into the state.
      const u32 below = lanes_of(_mm256_cmpgt_epi32(low_biased, _mm256_xor_si256(x_lo, sign)),
                                 _mm256_cmpgt_epi32(low_biased, _mm256_xor_si256(x_hi, sign)));
      const u32 consume = payload & below & has_latch;
      __m256i now_lo = x_lo, now_hi = x_hi;
      if (consume != 0) {
        const LaneWords c = lane_words(consume);
        left_lo = _mm256_add_epi32(left_lo, c.lo);  // all ones: one less
        left_hi = _mm256_add_epi32(left_hi, c.hi);
        const __m256i with_lo = _mm256_or_si256(_mm256_slli_epi32(x_lo, 8), _mm256_cvtepu8_epi32(latch));
        const __m256i with_hi =
            _mm256_or_si256(_mm256_slli_epi32(x_hi, 8), _mm256_cvtepu8_epi32(_mm_srli_si128(latch, 8)));
        now_lo = _mm256_blendv_epi8(x_lo, with_lo, c.lo);
        now_hi = _mm256_blendv_epi8(x_hi, with_hi, c.hi);
        has_latch &= ~consume;
      }
      const u32 left_zero = lanes_of(_mm256_cmpeq_epi32(left_lo, zero), _mm256_cmpeq_epi32(left_hi, zero));
      const u32 above = lanes_of(_mm256_cmpgt_epi32(_mm256_xor_si256(now_lo, sign), low_biased),
                                 _mm256_cmpgt_epi32(_mm256_xor_si256(now_hi, sign), low_biased));
      const u32 decoding = payload & above;
      const u32 carrying = payload & ~above & ~left_zero;  // the state as it is now, no symbol
      const u32 ending = payload & ~above & left_zero;     // the fragment ends
      need = (need & ~payload) | (payload & (~left_zero | ending) & ~has_latch);

      if (decoding != 0) {
        // Each lane's bucket: how many of its model's starts are at or below its slot.
        const __m256i slots = _mm256_permute4x64_epi64(
            _mm256_packus_epi32(_mm256_and_si256(now_lo, low16), _mm256_and_si256(now_hi, low16)), 0xD8);
        const __m256i biased = _mm256_xor_si256(slots, sign16);
        __m256i count = zero;
        for (usize k = 0; k < 8; ++k)
          count = _mm256_sub_epi16(
              count, _mm256_cmpgt_epi16(biased, _mm256_load_si256(reinterpret_cast<const __m256i*>(starts[k]))));
        const Stepped lo =
            decode_eight(now_lo, _mm256_cvtepu16_epi32(_mm256_castsi256_si128(count)), model_lo, t);
        const Stepped hi =
            decode_eight(now_hi, _mm256_cvtepu16_epi32(_mm256_extracti128_si256(count, 1)), model_hi, t);
        // The symbols: the bucket's first plus the place in it, a byte per lane.
        const __m256i q16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(lo.q, hi.q), 0xD8);
        const __m128i q8 = _mm_packus_epi16(_mm256_castsi256_si128(q16), _mm256_extracti128_si256(q16, 1));
        const __m128i b8 = _mm_packus_epi16(_mm256_castsi256_si128(count), _mm256_extracti128_si256(count, 1));
        const __m128i symbols = _mm_add_epi8(_mm_shuffle_epi8(first_symbol, b8), q8);
        if (decoding == active) {
          out = symbols;
          has_out = active;
          x_lo = lo.x;
          x_hi = hi.x;
        } else {
          out = _mm_blendv_epi8(out, symbols, lane_bytes(decoding));
          has_out |= decoding;
          if (carrying != 0) {
            const LaneWords c = lane_words(carrying);
            x_lo = _mm256_blendv_epi8(x_lo, now_lo, c.lo);
            x_hi = _mm256_blendv_epi8(x_hi, now_hi, c.hi);
          }
          const LaneWords d = lane_words(decoding);
          x_lo = _mm256_blendv_epi8(x_lo, lo.x, d.lo);
          x_hi = _mm256_blendv_epi8(x_hi, hi.x, d.hi);
        }
      } else if (carrying != 0) {
        const LaneWords c = lane_words(carrying);
        x_lo = _mm256_blendv_epi8(x_lo, now_lo, c.lo);
        x_hi = _mm256_blendv_epi8(x_hi, now_hi, c.hi);
      }
      if (ending != 0) {
        // A byte read in this step does not reach the carried state.
        if (const u32 cleared = ending & reset; cleared != 0) {
          const LaneWords c = lane_words(cleared);
          x_lo = _mm256_andnot_si256(c.lo, x_lo);
          x_hi = _mm256_andnot_si256(c.hi, x_hi);
        }
        in_payload &= ~ending;
        for (u32 m = ending; m != 0; m &= m - 1) phase[std::countr_zero(m)] = 0;
      }
    }

    // The round's bytes: to the lowest lanes that ask, eight at most, and no more than are left.
    const u32 waiting = has_out & done;
    const u32 want = need & ~waiting;
    const usize wants = static_cast<usize>(std::popcount(want));
    const usize left = src.size() - at;
    usize taken = wants;
    u32 take = want, over = 0;
    if (wants > kRoundBytes || wants > left) {
      taken = std::min({wants, usize{kRoundBytes}, left});
      take = 0;
      u32 rest = want;
      for (usize k = 0; k < taken; ++k) {
        const u32 lowest = rest & (0u - rest);
        take |= lowest;
        rest ^= lowest;
      }
      if (taken == kRoundBytes && wants > kRoundBytes) over = want ^ take;
    }
    if (taken > 0) {
      u64 raw = 0;
      std::memcpy(&raw, src.data() + at, std::min<usize>(8, left));
      const u32 lo_mask = take & 0xff, hi_mask = take >> 8;
      const u32 lo_count = static_cast<u32>(std::popcount(lo_mask));
      const u64 raw_hi = lo_count >= 8 ? 0 : raw >> (lo_count * 8);
      const __m128i bytes = _mm_set_epi64x(static_cast<long long>(raw_hi), static_cast<long long>(raw));
      const __m128i places =
          _mm_set_epi64x(static_cast<long long>(kExpandShuffle[hi_mask] | 0x0808'0808'0808'0808ULL),
                         static_cast<long long>(kExpandShuffle[lo_mask]));
      latch = _mm_blendv_epi8(latch, _mm_shuffle_epi8(bytes, places), lane_bytes(take));
      has_latch |= take;
      at += taken;
    }
    stalled = waiting | over;

    // Symbols go to the row; a row every lane has given goes to the records.
    const u32 deliver = has_out & ~stalled;
    if (deliver != 0) {
      row = _mm_blendv_epi8(row, out, lane_bytes(deliver));
      has_out &= ~deliver;
      done |= deliver;
      if (done == active) {
        if (per == 1) {
          // Twelve lanes, a symbol each: the block's twelve bytes.
          u8* const to = records + pos * stride;
          _mm_storel_epi64(reinterpret_cast<__m128i*>(to), row);
          const u32 last = static_cast<u32>(_mm_extract_epi32(row, 2));
          std::memcpy(to + 8, &last, 4);
        } else if ((pos & 1) == 0) {
          row_before = row;
        } else {
          // Two symbols a lane: lane j's are bytes 2j and 2j + 1 of the block's record.
          u8* const to = records + (pos >> 1) * stride;
          _mm_storeu_si128(reinterpret_cast<__m128i*>(to), _mm_unpacklo_epi8(row_before, row));
          const __m128i rest = _mm_unpackhi_epi8(row_before, row);
          if (n == 16) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(to + 16), rest);
          } else {
            _mm_storel_epi64(reinterpret_cast<__m128i*>(to + 16), rest);
          }
        }
        ++pos;
        done = 0;
      }
      idle = 0;
    } else if (taken > 0) {
      idle = 0;
    } else if (++idle > 3) {
      // Nothing read and nothing delivered for a few rounds: no lane can go on.
      _mm256_zeroupper();
      return err(Errc::Malformed);  // "the stream ends early or is corrupt"
    }
  }
  _mm256_zeroupper();
  return {};
}
#endif  // LARP_BCPACK_AVX2

// ---------------------------------------------------------------------------
// Blocks.

// Two 4-bit symbols, the first on the even bits.
u8 interleave(u8 a, u8 b) noexcept {
  u32 acc = 0;
  for (u32 k = 0; k < 4; ++k) {
    acc |= ((static_cast<u32>(a) >> k) & 1u) << (2 * k);
    acc |= ((static_cast<u32>(b) >> k) & 1u) << (2 * k + 1);
  }
  return static_cast<u8>(acc);
}

struct Refs {
  usize ep;
  usize ix;
};

// The record's endpoint and index references.
Refs references(const u8* s, bool paired) noexcept {
  u32 d = 0;
  u32 ix = 0;
  if (paired) {
    d = interleave(s[0], s[1]);
    ix = interleave(s[2], s[3]);
  } else {
    d = s[0];
    ix = s[1];
  }
  const u32 delta = ((d >> 1) ^ (0u - (d & 1u))) & 0xffu;
  return Refs{static_cast<usize>((ix + delta) & 0xffu), static_cast<usize>(ix)};
}

// Block `i`'s reference `r`: 0 none, else `r` blocks back, before the first
// block into the dictionary. (r <= 255, so r - i - 1 <= 254.)
template <class T>
const T& pick(usize i, usize r, const T* history, const T* dictionary, const T& zero) noexcept {
  if (r == 0) return zero;
  if (r <= i) return history[(i - r) % kHistory];
  return dictionary[r - i - 1];
}

// Zigzag residual (0, -1, 1, -2, ...) modulo 2^bits.
u8 zz(u8 v, u32 bits) noexcept {
  const u32 mask = ((u32{1} << bits) - 1u) & 0xffu;
  const u32 x = (static_cast<u32>(v) >> 1) ^ ((v & 1u) != 0 ? mask : 0u);
  return static_cast<u8>(x & mask);
}

// Element widths of the plain formats' endpoints and indices.
struct PlainWidths {
  u8 ep[8];
  u8 ix[32];
  bool paired;
};

constexpr PlainWidths make_widths(std::array<u8, 8> ep, usize ix3, usize ix2,
                                  bool paired) noexcept {
  PlainWidths w{};
  for (usize k = 0; k < 8; ++k) w.ep[k] = ep[k];
  for (usize k = 0; k < ix3 + ix2; ++k) w.ix[k] = static_cast<u8>(k < ix3 ? 3 : 2);
  w.paired = paired;
  return w;
}

constexpr PlainWidths kBc1 = make_widths({5, 6, 5, 5, 6, 5, 0, 0}, 0, 16, false);
constexpr PlainWidths kBc3 = make_widths({5, 6, 5, 5, 6, 5, 8, 8}, 16, 16, true);
constexpr PlainWidths kBc4 = make_widths({8, 8, 0, 0, 0, 0, 0, 0}, 16, 0, false);
constexpr PlainWidths kBc5 = make_widths({8, 8, 8, 8, 0, 0, 0, 0}, 32, 0, true);

// 2-bit index residuals: one symbol per 2x2 quad (4 symbols, 16 indices).
void quads(const u8* rank, const u8* s, u8* ix) noexcept {
  static constexpr usize kQuad[4] = {0, 1, 4, 5};
  for (usize q = 0; q < 4; ++q) {
    const u32 v = rank[s[q]];
    const usize base = (q >> 1) * 8 + (q & 1) * 2;
    for (u32 k = 0; k < 4; ++k) {
      ix[base + kQuad[k]] = static_cast<u8>((v >> (2 * k)) & 3u);
    }
  }
}

// 3-bit index residuals: one symbol per two pixels in raster order.
void pairs(const u8* rank, const u8* s, usize count, u8* ix) noexcept {
  for (usize k = 0; k < count; ++k) {
    const u32 v = rank[s[k] & 63u];
    ix[2 * k] = static_cast<u8>(v & 7u);
    ix[2 * k + 1] = static_cast<u8>((v >> 4) & 7u);
  }
}

Plain bc1_residual(const Tables& t, const u8* s) noexcept {
  static constexpr u32 kEpBits[6] = {5, 6, 5, 5, 6, 5};
  Plain v{};
  for (usize k = 0; k < 6; ++k) v.ep[k] = zz(s[2 + k], kEpBits[k]);
  quads(t.rank1, s + 8, v.ix);
  return v;
}

Plain bc3_residual(const Tables& t, const u8* s) noexcept {
  // Colour lanes carry each channel's two endpoints together.
  Plain v{};
  v.ep[0] = zz(s[14], 5);
  v.ep[1] = zz(s[16], 6);
  v.ep[2] = zz(s[18], 5);
  v.ep[3] = zz(s[15], 5);
  v.ep[4] = zz(s[17], 6);
  v.ep[5] = zz(s[19], 5);
  v.ep[6] = zz(s[4], 8);
  v.ep[7] = zz(s[5], 8);
  pairs(t.rank3a, s + 6, 8, v.ix);
  quads(t.rank3c, s + 20, v.ix + 16);
  return v;
}

Plain bc4_residual(const Tables& t, const u8* s) noexcept {
  Plain v{};
  v.ep[0] = zz(s[2], 8);
  v.ep[1] = zz(s[3], 8);
  pairs(t.rank4, s + 4, 8, v.ix);
  return v;
}

Plain bc5_residual(const Tables& t, const u8* s) noexcept {
  Plain v{};
  for (usize k = 0; k < 4; ++k) v.ep[k] = zz(s[4 + k], 8);
  pairs(t.rank5, s + 8, 16, v.ix);
  return v;
}

// Indices along the endpoint line -> BC1 and BC4 codes.
constexpr u32 kBc1Code[4] = {0, 2, 3, 1};
constexpr u64 kBc4Code[8] = {0, 2, 3, 4, 5, 6, 7, 1};

// ep: 6 values, ix: 16 values, out: 8 bytes.
void bc1_color(const u8* ep, const u8* ix, u8* out) noexcept {
  const u32 c0 = ((static_cast<u32>(ep[0]) << 11) | (static_cast<u32>(ep[1]) << 5) |
                  static_cast<u32>(ep[2])) & 0xffffu;
  const u32 c1 = ((static_cast<u32>(ep[3]) << 11) | (static_cast<u32>(ep[4]) << 5) |
                  static_cast<u32>(ep[5])) & 0xffffu;
  u32 codes = 0;
  for (u32 p = 0; p < 16; ++p) codes |= kBc1Code[ix[p] & 3u] << (2 * p);
  store_le16(out, c0);
  store_le16(out + 2, c1);
  store_le32(out + 4, codes);
}

// BC4 half: endpoints are kept 128 below their stored value.
// ix: 16 values, out: 8 bytes.
void bc4_alpha(u8 e0, u8 e1, const u8* ix, u8* out) noexcept {
  u64 codes = 0;
  for (u32 p = 0; p < 16; ++p) codes |= kBc4Code[ix[p] & 7u] << (16 + 3 * p);
  const u64 v = static_cast<u64>(e0 ^ 0x80u) | (static_cast<u64>(e1 ^ 0x80u) << 8) | codes;
  store_le64(out, v);
}

void bc1_pack(const Plain& v, u8* out) noexcept { bc1_color(v.ep, v.ix, out); }

void bc3_pack(const Plain& v, u8* out) noexcept {
  bc4_alpha(v.ep[6], v.ep[7], v.ix, out);
  bc1_color(v.ep, v.ix + 16, out + 8);
}

void bc4_pack(const Plain& v, u8* out) noexcept { bc4_alpha(v.ep[0], v.ep[1], v.ix, out); }

void bc5_pack(const Plain& v, u8* out) noexcept {
  bc4_alpha(v.ep[0], v.ep[1], v.ix, out);
  bc4_alpha(v.ep[2], v.ep[3], v.ix + 16, out + 8);
}

using ResidualFn = Plain (*)(const Tables&, const u8*) noexcept;
using PackFn = void (*)(const Plain&, u8*) noexcept;

Result<void> decode_plain(const u8* records, usize stride, u8* out, usize block_size,
                          usize blocks, const Plain* dictionary, const PlainWidths& w,
                          ResidualFn residual, PackFn pack, const Tables& t) noexcept {
  const auto history = alloc_zeroed<Plain>(kHistory);
  if (!history) return err(Errc::OutOfMemory);
  const Plain zero{};
  for (usize i = 0; i < blocks; ++i) {
    const u8* s = records + i * stride;
    const Refs refs = references(s, w.paired);
    const Plain& ep_ref = pick(i, refs.ep, history.get(), dictionary, zero);
    const Plain& ix_ref = pick(i, refs.ix, history.get(), dictionary, zero);
    Plain v = residual(t, s);
    for (usize k = 0; k < 8; ++k) {
      const u32 mask = ((u32{1} << w.ep[k]) - 1u) & 0xffu;
      v.ep[k] = static_cast<u8>((static_cast<u32>(v.ep[k]) + ep_ref.ep[k]) & mask);
    }
    for (usize k = 0; k < 32; ++k) {
      const u32 mask = (u32{1} << w.ix[k]) - 1u;
      v.ix[k] = static_cast<u8>((static_cast<u32>(v.ix[k]) + ix_ref.ix[k]) & mask);
    }
    history[i % kHistory] = v;
    pack(v, out + i * block_size);
  }
  return {};
}

// Six byte lanes hold RGB565 twice. Mask both operands before adding:
// even the widest lane sums to at most 126, so carries stay inside it.
constexpr u64 kRgb565Pair = 0x1f3f1f1f3f1full;

void prepare_bc1(Tables& t) noexcept {
  for (usize i = 0; i < 256; ++i) {
    const u32 v = t.rank1[i];
    t.quad1[i] = (v & 15u) | ((v & 240u) << 4);
  }
  for (usize i = 0; i < kDictionary; ++i) {
    const Plain& p = t.bc1[i];
    const usize slot = kHistory - 1 - i;
    u64 ep = 0;
    u32 ix = 0;
    for (usize j = 0; j < 6; ++j) ep |= u64{p.ep[j]} << (8 * j);
    for (usize j = 0; j < 16; ++j) ix |= u32{p.ix[j] & 3u} << (2 * j);
    t.ep1[slot] = ep & kRgb565Pair;
    t.ix1[slot] = ix;
  }
}

// Same reconstruction as decode_plain for BC1. Dictionary entry 0
// precedes the first block, then each new block replaces the oldest
// slot. The byte distance can only address the preceding 255 slots.
void decode_packed_bc1(const u8* records, u8* out, usize blocks, const Tables& t) noexcept {
  auto eps = t.ep1;
  auto indices = t.ix1;
  for (usize i = 0; i < blocks; ++i, records += 12, out += 8) {
    const Refs refs = references(records, false);
    const u64 ep_ref = refs.ep ? eps[(i - refs.ep) % kHistory] : 0;
    const u32 ix_ref = refs.ix ? indices[(i - refs.ix) % kHistory] : 0;

    // Bytes 8 and 9 are inside the record and disappear under the mask.
    u64 raw;
    std::memcpy(&raw, records + 2, sizeof raw);
    const u64 sign = (raw & 0x010101010101ull) * 255u;
    const u64 residual = ((raw >> 1) ^ sign) & kRgb565Pair;
    const u64 ep = (ep_ref + residual) & kRgb565Pair;
    eps[i % kHistory] = ep;
    const auto rgb = [](u64 x) {
      return static_cast<u32>(((x & 31u) << 11) | ((x >> 3) & 0x7e0u) | ((x >> 16) & 31u));
    };
    store_le32(out, rgb(ep) | (rgb(ep >> 24) << 16));

    const u32 ix = t.quad1[records[8]] | (t.quad1[records[9]] << 4) |
                   (t.quad1[records[10]] << 16) | (t.quad1[records[11]] << 20);
    // Sixteen independent additions modulo four. Only low bits can
    // generate a carry. Map 0,1,2,3 to 0,2,3,1 for the final BC1 codes.
    constexpr u32 low = 0x55555555u;
    const u32 v = ix ^ ix_ref ^ ((ix & ix_ref & low) << 1);
    indices[i % kHistory] = v;
    const u32 hi = (v >> 1) & low;
    store_le32(out + 4, hi | (((v & low) ^ hi) << 1));
  }
}

// 4-bit zigzag (0, -1, 1, -2, ...) as i16.
constexpr i16 zigzag4(u32 u) noexcept {
  const i32 h = static_cast<i32>(u >> 1);
  return static_cast<i16>((u & 1u) != 0 ? ~h : h);
}

struct NibblePair {
  i16 v[2];
};

// A byte's even and odd bits as two zigzag-coded 4-bit residuals.
constexpr NibblePair nibbles(u8 b, bool odd_first) noexcept {
  u32 even = 0;
  u32 odd = 0;
  for (u32 k = 0; k < 4; ++k) {
    even |= ((static_cast<u32>(b) >> (2 * k)) & 1u) << k;
    odd |= ((static_cast<u32>(b) >> (2 * k + 1)) & 1u) << k;
  }
  const i16 e = zigzag4(even);
  const i16 o = zigzag4(odd);
  return odd_first ? NibblePair{{o, e}} : NibblePair{{e, o}};
}

u32 up16(i16 v, u32 b) noexcept {
  if (b == 0 || b > 16) return 0;
  return (static_cast<u32>(static_cast<u16>(v)) << (16u - b)) & 0xffffu;
}

// Index residual plus reference, both left-aligned to 16 bits at their own
// widths, back to `bits` bits (signed). `bits` is 0 or 2..4 at every call.
i16 add_index(i16 cur, u32 bits, i16 refv, u32 ref_bits) noexcept {
  const u16 sum = static_cast<u16>((up16(cur, bits) + up16(refv, ref_bits)) & 0xffffu);
  if (bits == 0) return 0;
  // Arithmetic shift of the i16 (well-defined since C++20).
  return static_cast<i16>(static_cast<i32>(static_cast<i16>(sum)) >> (16u - bits));
}

// Little-endian bit writer for one 128-bit block.
struct Bits {
  u64 lo = 0;
  u64 hi = 0;
  u32 at = 0;

  void put(u64 value, u32 n) noexcept {
    if (n > 0 && at < 128) {
      const u64 v = n >= 64 ? value : (value & ((u64{1} << n) - 1u));
      if (at < 64) {
        lo |= v << at;
        if (at != 0) hi |= v >> (64u - at);
      } else {
        hi |= v << (at - 64u);
      }
    }
    at += n;
  }

  void store(u8* out) const noexcept {
    store_le64(out, lo);
    store_le64(out + 8, hi);
  }
};

// ---------------------------------------------------------------------------
// BC7.

// Public BC7 anchor indices: second subset of two; second and third of three.
constexpr u8 kAnchor2[64] = {
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 2,  8,  2, 2, 8,
    8,  15, 2,  8,  2,  2,  8,  8,  2,  2,  15, 15, 6,  8,  2,  8,  15, 15, 2,  8, 2, 2,
    2,  15, 15, 6,  6,  2,  6,  8,  15, 15, 2,  2,  15, 15, 15, 15, 15, 2,  2,  15,
};
constexpr u8 kAnchor3A[64] = {
    3,  3,  15, 15, 8,  3, 15, 15, 8,  8, 6,  6, 6,  5,  3,  3,  3,  3,  8, 15, 3, 3,
    6,  10, 5,  8,  8,  6, 8,  5,  15, 15, 8, 15, 3, 5,  6,  10, 8,  15, 15, 3, 15, 5,
    15, 15, 15, 15, 3,  15, 5, 5,  5,  8, 5,  10, 5, 10, 8,  13, 15, 12, 3, 3,
};
constexpr u8 kAnchor3B[64] = {
    15, 8,  8, 3,  15, 15, 3,  8,  15, 15, 15, 15, 15, 15, 15, 8, 15, 8,  15, 3,  15, 8,
    15, 8,  3, 15, 6,  10, 15, 15, 10, 8,  15, 3,  15, 10, 10, 8, 9,  10, 6,  15, 8,  15,
    3,  6,  6, 8,  15, 3,  15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 3, 15, 15, 8,
};

// Endpoint bits of R G B A per mode (public), before p-bits and rotation.
constexpr u8 kBc7Bits[8][4] = {
    {4, 4, 4, 0}, {6, 6, 6, 0}, {5, 5, 5, 0}, {7, 7, 7, 0},
    {5, 5, 5, 6}, {7, 7, 7, 8}, {7, 7, 7, 7}, {5, 5, 5, 5},
};
// Index bits of the primary and secondary sets per mode.
constexpr u8 kBc7Index[8][2] = {
    {3, 0}, {3, 0}, {2, 0}, {2, 0}, {3, 2}, {2, 2}, {4, 0}, {2, 0},
};

constexpr bool pbits(u32 mode) noexcept {
  return mode == 0 || mode == 1 || mode == 3 || mode == 6 || mode == 7;
}

// Channel precisions: the p-bit is red's lowest bit; rotation swaps alpha
// with the rotated channel.
std::array<u8, 4> bc7_precision(u16 ctrl) noexcept {
  const u32 mode = ctrl & 7u;
  const usize rot = (static_cast<u32>(ctrl) >> 3) & 3u;
  std::array<u8, 4> p = {kBc7Bits[mode][0], kBc7Bits[mode][1], kBc7Bits[mode][2],
                         kBc7Bits[mode][3]};
  if (rot != 0) {
    std::swap(p[3], p[rot - 1]);
  } else if (pbits(mode)) {
    p[0] = static_cast<u8>(p[0] + 1u);
  }
  return p;
}

// Returns false where the Rust would panic (see RUST PANIC SITE); nothing is
// written to `out` then.
[[nodiscard]] bool bc7_pack(const Bc7Ep& ep, const Bc7Ix& ix, const std::array<u8, 4>& prec,
                            u8* out) noexcept {
  const u32 ctrl = ep.ctrl;
  const u32 mode = ctrl & 7u;
  const usize subsets = (ctrl & 0xffu) >> 6;
  const usize part = (ctrl >> 8) & 63u;
  const usize rot = (ctrl >> 3) & 3u;
  Bits w;
  w.put(u64{1} << mode, mode + 1u);
  switch (mode) {
    case 0:
      w.put(static_cast<u64>(part), 4);
      break;
    case 1:
    case 2:
    case 3:
    case 7:
      w.put(static_cast<u64>(part), 6);
      break;
    case 4:
      w.put(static_cast<u64>(rot), 2);
      w.put(static_cast<u64>((ctrl >> 5) & 1u), 1);
      break;
    case 5:
      w.put(static_cast<u64>(rot), 2);
      break;
    default:
      break;
  }
  const usize ends = 2 * subsets;
  // Requires 1 <= p <= 16.
  const auto field = [&ep](usize row, usize col, u32 p) noexcept -> u64 {
    return static_cast<u64>(static_cast<u32>(ep.rows[row][col]) >> (16u - p));
  };
  usize order[4] = {0, 1, 2, 3};
  if (rot != 0) std::swap(order[3], order[rot - 1]);
  for (const usize ch : order) {
    const u32 p = prec[ch];
    if (p == 0) continue;
    const u32 drop = (ch == 0 && pbits(mode)) ? 1u : 0u;
    for (usize e = 0; e < ends; ++e) {
      w.put(field(e / 2, 2 * ch + e % 2, p) >> drop, p - drop);
    }
  }
  const u32 p0 = prec[0];
  if (mode == 1) {
    // RUST PANIC SITE: `rows >> (16 - prec[0])` with prec[0] == 0 (mode 0/1/3
    // with rotation 1) shifts a u16 by 16: panic with overflow checks; without
    // them Rust masks the shift to 0 and takes bit 0 of the row (to mirror
    // that instead, use `ep.rows[row][col] & 1` when p0 == 0).
    if (subsets > 0 && p0 == 0) return false;
    for (usize row = 0; row < subsets; ++row) w.put(field(row, 0, p0) & 1u, 1);
  } else if (pbits(mode)) {
    // RUST PANIC SITE: as above.
    if (ends > 0 && p0 == 0) return false;
    for (usize e = 0; e < ends; ++e) w.put(field(e / 2, e % 2, p0) & 1u, 1);
  }
  u8 anchors[3] = {0, 0, 0};
  usize anchor_count = 1;
  if (subsets == 2) {
    anchors[1] = kAnchor2[part];
    anchor_count = 2;
  } else if (subsets == 3) {
    anchors[1] = kAnchor3A[part];
    anchors[2] = kAnchor3B[part];
    anchor_count = 3;
  }
  const auto indices = [&](usize set) noexcept {
    const u32 nb = ix.bits[set];  // >= 2 for every set written
    for (usize p = 0; p < 16; ++p) {
      bool is_anchor = false;
      for (usize a = 0; a < anchor_count; ++a) {
        if (anchors[a] == p) is_anchor = true;
      }
      w.put(static_cast<u64>(static_cast<u16>(ix.ix[set][p])), nb - (is_anchor ? 1u : 0u));
    }
  };
  switch (mode) {
    case 4:
      indices(1);
      indices(0);
      break;
    case 5:
      indices(0);
      indices(1);
      break;
    default:
      indices(0);
      break;
  }
  w.store(out);
  return true;
}

// Mode 4 has a single anchor at pixel zero. Keep the signed indices
// in history for cross-mode references, packing only the output bits.
template <unsigned Width>
u64 mode4_indices(const u8* s, const Bc7Ix& ref, Bc7Ix& ix) noexcept {
  constexpr usize set = Width == 3 ? 0 : 1;
  constexpr unsigned mask = (1u << Width) - 1;
  static constexpr auto pairs = [] {
    std::array<NibblePair, 256> table{};
    for (usize i = 0; i < table.size(); ++i) table[i] = nibbles(static_cast<u8>(i), true);
    return table;
  }();
  ix.bits[set] = Width;
  u64 full = 0;
  for (usize i = 0; i < 8; ++i) {
    // Secondary indices skip bytes 18 and 19. The last pair of
    // bytes in both streams stores even bits first.
    const usize offset = set == 0 ? 22 : (i < 6 ? 12 : 14);
    const auto pair = pairs[s[offset + i]];
    for (usize h = 0; h < 2; ++h) {
      const usize p = 2 * i + h;
      const i16 v = add_index(pair.v[i < 6 ? h : 1 - h], Width, ref.ix[set][p], ref.bits[set]);
      ix.ix[set][p] = v;
      full |= (static_cast<u64>(v) & mask) << (Width * p);
    }
  }
  return (full & (mask >> 1)) | ((full & ~u64{mask}) >> 1);
}

void decode_mode4(const u8* s, u16 ctrl, const Bc7Ep& ref, const Bc7Ix& rx,
                  Bc7Entry& entry, u8* out) noexcept {
  entry = {};
  entry.ep.ctrl = ctrl;
  const usize rot = (ctrl >> 3) & 3u;
  usize order[4] = {0, 1, 2, 3};
  if (rot) std::swap(order[3], order[rot - 1]);
  u64 lo = 16u | ((ctrl & 56u) << 2);
  for (usize ch = 0; ch < 4; ++ch) {
    const unsigned width = ch == 3 ? 6 : 5;
    const unsigned shift = 16 - width;
    for (usize e = 0; e < 2; ++e) {
      const usize c = 2 * order[ch] + e;
      const u32 v = s[4 + c];
      const u32 delta = (v >> 1) ^ (0u - (v & 1u));
      const u32 field = ((ref.rows[0][c] >> shift) + delta) & ((1u << width) - 1);
      entry.ep.rows[0][c] = static_cast<u16>(field << shift);
      lo |= u64{field} << (8 + 10 * ch + width * e);
    }
  }
  // 8 header + 42 endpoint bits, then 31 secondary and 47 primary bits.
  const u64 secondary = mode4_indices<2>(s, rx, entry.ix);
  const u64 primary = mode4_indices<3>(s, rx, entry.ix);
  store_le64(out, lo | (secondary << 50));
  store_le64(out + 8, (secondary >> 14) | (primary << 17));
}

Result<void> decode_bc7(const u8* records, usize stride, u8* out, usize blocks,
                        const Tables& t, bool packed) noexcept {
  static constexpr usize kOffsets[2][4] = {{22, 24, 26, 28}, {12, 14, 16, 20}};
  const auto history = alloc_zeroed<Bc7Entry>(kHistory);
  if (!history) return err(Errc::OutOfMemory);
  const Bc7Entry zero{};
  for (usize i = 0; i < blocks; ++i) {
    const u8* s = records + i * stride;
    const Refs refs = references(s, true);
    const usize code = (static_cast<usize>(s[31] & 15u) << 5) | static_cast<usize>(s[30] & 31u);
    const u16 ctrl = t.ctrl7[code];
    if (ctrl == 0) {
      return err(Errc::Malformed);  // "unused BC7 control code"
    }
    if (packed && (ctrl & ~56u) == 0x44u) {
      // Neither byte distance can alias the current slot in the 256-entry ring.
      const auto& base = pick(i, refs.ep, history.get(), t.bc7, zero).ep;
      const auto& indices = pick(i, refs.ix, history.get(), t.bc7, zero).ix;
      decode_mode4(s, ctrl, base, indices, history[i % kHistory], out + i * 16);
      continue;
    }
    const usize mode = ctrl & 7u;
    const usize subsets = (ctrl & 0xffu) >> 6;
    const std::array<u8, 4> prec = bc7_precision(ctrl);
    const bool three = subsets == 3;
    const u8 zero8 = 0;
    const u8 stored[3][8] = {
        {s[4], s[5], s[6], s[7], s[8], s[9], three ? zero8 : s[10], three ? zero8 : s[11]},
        {s[12], s[13], s[14], s[15], s[16], s[17], three ? zero8 : s[18], three ? zero8 : s[19]},
        {s[20], s[21], three ? s[10] : zero8, three ? s[11] : zero8, three ? s[18] : zero8,
         three ? s[19] : zero8, zero8, zero8},
    };
    const Bc7Ep& r = pick(i, refs.ep, history.get(), t.bc7, zero).ep;
    Bc7Ep ep{};
    ep.ctrl = ctrl;
    // Rows the reference lacks build on its first row.
    const usize ref_subsets = (r.ctrl & 0xffu) >> 6;
    const usize common = subsets < ref_subsets ? subsets : ref_subsets;
    const usize columns = prec[3] > 0 ? 8 : 6;
    for (usize c = 0; c < columns; ++c) {
      const u32 p = prec[c / 2];
      if (p == 0) continue;
      const u32 sh = 16u - p;  // p <= 8
      const u32 mask = (0xffffu << sh) & 0xffffu;
      for (usize row = 0; row < subsets; ++row) {
        const u32 v = stored[row][c];
        const u32 residual = (((v >> 1) ^ ((v & 1u) != 0 ? 0xffffu : 0u)) << sh) & 0xffffu;
        const u32 base = static_cast<u32>(r.rows[row < common ? row : 0][c]) & mask;
        ep.rows[row][c] = static_cast<u16>((base + residual) & 0xffffu);
      }
    }
    const Bc7Ix& rx = pick(i, refs.ix, history.get(), t.bc7, zero).ix;
    Bc7Ix ix{};
    ix.bits[0] = kBc7Index[mode][0];
    ix.bits[1] = kBc7Index[mode][1];
    for (usize set = 0; set < 2; ++set) {
      if (ix.bits[set] == 0) continue;
      for (usize k = 0; k < 4; ++k) {
        const usize o = kOffsets[set][k];
        for (usize b = 0; b < 2; ++b) {
          const NibblePair pair = nibbles(s[o + b], k < 3);
          for (usize h = 0; h < 2; ++h) {
            const usize p = 4 * k + 2 * b + h;
            ix.ix[set][p] = add_index(pair.v[h], ix.bits[set], rx.ix[set][p], rx.bits[set]);
          }
        }
      }
    }
    history[i % kHistory] = Bc7Entry{ep, ix};
    if (!bc7_pack(ep, ix, prec, out + i * 16)) {
      return err(Errc::Malformed);  // Rust: shift-overflow panic (see top of file)
    }
  }
  return {};
}

// ---------------------------------------------------------------------------
// BC6H.

// Bits of endpoint 0, then of the other endpoints' R, G, B, per mode 1-14.
constexpr u8 kBc6Bits[15][4] = {
    {0, 0, 0, 0},     {10, 5, 5, 5}, {7, 6, 6, 6},  {11, 5, 4, 4}, {11, 4, 5, 4},
    {11, 4, 4, 5},    {9, 5, 5, 5},  {8, 6, 5, 5},  {8, 5, 6, 5},  {8, 5, 5, 6},
    {6, 6, 6, 6},     {10, 10, 10, 10}, {11, 9, 9, 9}, {12, 8, 8, 8}, {16, 4, 4, 4},
};

// Mode code and its width, modes 1-14.
struct Bc6Code {
  u64 code;
  u32 n;
};
constexpr Bc6Code kBc6Code[15] = {
    {0, 0},  {0, 2},  {1, 2},  {2, 5},  {6, 5}, {10, 5}, {14, 5}, {18, 5},
    {22, 5}, {26, 5}, {30, 5}, {3, 5},  {7, 5}, {11, 5}, {15, 5},
};

// A run of the public BC6H layout: `len` bits of channel `ch` (0-2; 3 is
// the partition) of endpoint `ep`, from bit `first` up.
struct Run {
  u8 ch;
  u8 ep;
  u8 first;
  u8 len;
};

constexpr Run rn(u8 ch, u8 ep, u8 first, u8 len) noexcept { return Run{ch, ep, first, len}; }

constexpr u8 R = 0;
constexpr u8 G = 1;
constexpr u8 B = 2;
constexpr Run D = rn(3, 0, 0, 5);

// The header after the mode bits, per mode 1-14. Modes 13 and 14 write the
// high base bits in ascending order (what the console's packer does).
// clang-format off
constexpr Run kLayout1[] = {
    rn(G, 2, 4, 1), rn(B, 2, 4, 1), rn(B, 3, 4, 1), rn(R, 0, 0, 10), rn(G, 0, 0, 10), rn(B, 0, 0, 10),
    rn(R, 1, 0, 5), rn(G, 3, 4, 1), rn(G, 2, 0, 4), rn(G, 1, 0, 5), rn(B, 3, 0, 1), rn(G, 3, 0, 4),
    rn(B, 1, 0, 5), rn(B, 3, 1, 1), rn(B, 2, 0, 4), rn(R, 2, 0, 5), rn(B, 3, 2, 1), rn(R, 3, 0, 5),
    rn(B, 3, 3, 1), D,
};
constexpr Run kLayout2[] = {
    rn(G, 2, 5, 1), rn(G, 3, 4, 1), rn(G, 3, 5, 1), rn(R, 0, 0, 7), rn(B, 3, 0, 1), rn(B, 3, 1, 1),
    rn(B, 2, 4, 1), rn(G, 0, 0, 7), rn(B, 2, 5, 1), rn(B, 3, 2, 1), rn(G, 2, 4, 1), rn(B, 0, 0, 7),
    rn(B, 3, 3, 1), rn(B, 3, 5, 1), rn(B, 3, 4, 1), rn(R, 1, 0, 6), rn(G, 2, 0, 4), rn(G, 1, 0, 6),
    rn(G, 3, 0, 4), rn(B, 1, 0, 6), rn(B, 2, 0, 4), rn(R, 2, 0, 6), rn(R, 3, 0, 6), D,
};
constexpr Run kLayout3[] = {
    rn(R, 0, 0, 10), rn(G, 0, 0, 10), rn(B, 0, 0, 10), rn(R, 1, 0, 5), rn(R, 0, 10, 1), rn(G, 2, 0, 4),
    rn(G, 1, 0, 4), rn(G, 0, 10, 1), rn(B, 3, 0, 1), rn(G, 3, 0, 4), rn(B, 1, 0, 4), rn(B, 0, 10, 1),
    rn(B, 3, 1, 1), rn(B, 2, 0, 4), rn(R, 2, 0, 5), rn(B, 3, 2, 1), rn(R, 3, 0, 5), rn(B, 3, 3, 1), D,
};
constexpr Run kLayout4[] = {
    rn(R, 0, 0, 10), rn(G, 0, 0, 10), rn(B, 0, 0, 10), rn(R, 1, 0, 4), rn(R, 0, 10, 1), rn(G, 3, 4, 1),
    rn(G, 2, 0, 4), rn(G, 1, 0, 5), rn(G, 0, 10, 1), rn(G, 3, 0, 4), rn(B, 1, 0, 4), rn(B, 0, 10, 1),
    rn(B, 3, 1, 1), rn(B, 2, 0, 4), rn(R, 2, 0, 4), rn(B, 3, 0, 1), rn(B, 3, 2, 1), rn(R, 3, 0, 4),
    rn(G, 2, 4, 1), rn(B, 3, 3, 1), D,
};
constexpr Run kLayout5[] = {
    rn(R, 0, 0, 10), rn(G, 0, 0, 10), rn(B, 0, 0, 10), rn(R, 1, 0, 4), rn(R, 0, 10, 1), rn(B, 2, 4, 1),
    rn(G, 2, 0, 4), rn(G, 1, 0, 4), rn(G, 0, 10, 1), rn(B, 3, 0, 1), rn(G, 3, 0, 4), rn(B, 1, 0, 5),
    rn(B, 0, 10, 1), rn(B, 2, 0, 4), rn(R, 2, 0, 4), rn(B, 3, 1, 1), rn(B, 3, 2, 1), rn(R, 3, 0, 4),
    rn(B, 3, 4, 1), rn(B, 3, 3, 1), D,
};
constexpr Run kLayout6[] = {
    rn(R, 0, 0, 9), rn(B, 2, 4, 1), rn(G, 0, 0, 9), rn(G, 2, 4, 1), rn(B, 0, 0, 9), rn(B, 3, 4, 1),
    rn(R, 1, 0, 5), rn(G, 3, 4, 1), rn(G, 2, 0, 4), rn(G, 1, 0, 5), rn(B, 3, 0, 1), rn(G, 3, 0, 4),
    rn(B, 1, 0, 5), rn(B, 3, 1, 1), rn(B, 2, 0, 4), rn(R, 2, 0, 5), rn(B, 3, 2, 1), rn(R, 3, 0, 5),
    rn(B, 3, 3, 1), D,
};
constexpr Run kLayout7[] = {
    rn(R, 0, 0, 8), rn(G, 3, 4, 1), rn(B, 2, 4, 1), rn(G, 0, 0, 8), rn(B, 3, 2, 1), rn(G, 2, 4, 1),
    rn(B, 0, 0, 8), rn(B, 3, 3, 1), rn(B, 3, 4, 1), rn(R, 1, 0, 6), rn(G, 2, 0, 4), rn(G, 1, 0, 5),
    rn(B, 3, 0, 1), rn(G, 3, 0, 4), rn(B, 1, 0, 5), rn(B, 3, 1, 1), rn(B, 2, 0, 4), rn(R, 2, 0, 6),
    rn(R, 3, 0, 6), D,
};
constexpr Run kLayout8[] = {
    rn(R, 0, 0, 8), rn(B, 3, 0, 1), rn(B, 2, 4, 1), rn(G, 0, 0, 8), rn(G, 2, 5, 1), rn(G, 2, 4, 1),
    rn(B, 0, 0, 8), rn(G, 3, 5, 1), rn(B, 3, 4, 1), rn(R, 1, 0, 5), rn(G, 3, 4, 1), rn(G, 2, 0, 4),
    rn(G, 1, 0, 6), rn(G, 3, 0, 4), rn(B, 1, 0, 5), rn(B, 3, 1, 1), rn(B, 2, 0, 4), rn(R, 2, 0, 5),
    rn(B, 3, 2, 1), rn(R, 3, 0, 5), rn(B, 3, 3, 1), D,
};
constexpr Run kLayout9[] = {
    rn(R, 0, 0, 8), rn(B, 3, 1, 1), rn(B, 2, 4, 1), rn(G, 0, 0, 8), rn(B, 2, 5, 1), rn(G, 2, 4, 1),
    rn(B, 0, 0, 8), rn(B, 3, 5, 1), rn(B, 3, 4, 1), rn(R, 1, 0, 5), rn(G, 3, 4, 1), rn(G, 2, 0, 4),
    rn(G, 1, 0, 5), rn(B, 3, 0, 1), rn(G, 3, 0, 4), rn(B, 1, 0, 6), rn(B, 2, 0, 4), rn(R, 2, 0, 5),
    rn(B, 3, 2, 1), rn(R, 3, 0, 5), rn(B, 3, 3, 1), D,
};
constexpr Run kLayout10[] = {
    rn(R, 0, 0, 6), rn(G, 3, 4, 1), rn(B, 3, 0, 1), rn(B, 3, 1, 1), rn(B, 2, 4, 1), rn(G, 0, 0, 6),
    rn(G, 2, 5, 1), rn(B, 2, 5, 1), rn(B, 3, 2, 1), rn(G, 2, 4, 1), rn(B, 0, 0, 6), rn(G, 3, 5, 1),
    rn(B, 3, 3, 1), rn(B, 3, 5, 1), rn(B, 3, 4, 1), rn(R, 1, 0, 6), rn(G, 2, 0, 4), rn(G, 1, 0, 6),
    rn(G, 3, 0, 4), rn(B, 1, 0, 6), rn(B, 2, 0, 4), rn(R, 2, 0, 6), rn(R, 3, 0, 6), D,
};
constexpr Run kLayout11[] = {
    rn(R, 0, 0, 10), rn(G, 0, 0, 10), rn(B, 0, 0, 10), rn(R, 1, 0, 10), rn(G, 1, 0, 10), rn(B, 1, 0, 10),
};
constexpr Run kLayout12[] = {
    rn(R, 0, 0, 10), rn(G, 0, 0, 10), rn(B, 0, 0, 10), rn(R, 1, 0, 9), rn(R, 0, 10, 1), rn(G, 1, 0, 9),
    rn(G, 0, 10, 1), rn(B, 1, 0, 9), rn(B, 0, 10, 1),
};
constexpr Run kLayout13[] = {
    rn(R, 0, 0, 10), rn(G, 0, 0, 10), rn(B, 0, 0, 10), rn(R, 1, 0, 8), rn(R, 0, 10, 2), rn(G, 1, 0, 8),
    rn(G, 0, 10, 2), rn(B, 1, 0, 8), rn(B, 0, 10, 2),
};
constexpr Run kLayout14[] = {
    rn(R, 0, 0, 10), rn(G, 0, 0, 10), rn(B, 0, 0, 10), rn(R, 1, 0, 4), rn(R, 0, 10, 6), rn(G, 1, 0, 4),
    rn(G, 0, 10, 6), rn(B, 1, 0, 4), rn(B, 0, 10, 6),
};
// clang-format on

constexpr std::span<const Run> kBc6Layout[15] = {
    std::span<const Run>{}, kLayout1,  kLayout2,  kLayout3,  kLayout4,
    kLayout5,               kLayout6,  kLayout7,  kLayout8,  kLayout9,
    kLayout10,              kLayout11, kLayout12, kLayout13, kLayout14,
};

constexpr u32 bc6_index_bits(u32 mode) noexcept {
  if (mode >= 1 && mode <= 10) return 3;
  if (mode >= 11 && mode <= 14) return 4;
  return 0;
}

// 16-bit zigzag: (v >> 1) ^ (v & 1).wrapping_neg().
constexpr u16 zigzag16(u32 v) noexcept {
  return static_cast<u16>(((v >> 1) ^ (0u - (v & 1u))) & 0xffffu);
}

// Two bytes interleaved bit by bit, the first on the even bits.
constexpr u32 wide(u8 a, u8 b) noexcept {
  u32 acc = 0;
  for (u32 k = 0; k < 8; ++k) {
    acc |= ((static_cast<u32>(a) >> k) & 1u) << (2 * k);
    acc |= ((static_cast<u32>(b) >> k) & 1u) << (2 * k + 1);
  }
  return acc;
}

Result<void> decode_bc6(const u8* records, usize stride, u8* out, usize blocks,
                        const Bc6Entry* dictionary) noexcept {
  const auto history = alloc_zeroed<Bc6Entry>(kHistory);
  if (!history) return err(Errc::OutOfMemory);
  Bc6Entry zero{};
  zero.ix.mode = 11;
  for (usize i = 0; i < blocks; ++i) {
    const u8* s = records + i * stride;
    const Refs refs = references(s, true);
    const u32 mode = (static_cast<u32>(s[30]) + 1u) & 0xffu;
    if (mode < 1 || mode > 14) {
      return err(Errc::Malformed);  // "BC6H mode out of range"
    }
    const bool two = mode < 11;
    u32 shift[4] = {};
    for (usize k = 0; k < 4; ++k) shift[k] = 16u - kBc6Bits[mode][k];
    // res[0] = e0, res[1..3] = e1, e2, e3.
    u16 res[4][3] = {};
    res[0][0] = zigzag16(wide(s[4], s[5]));
    res[0][1] = zigzag16(wide(s[6], s[7]));
    res[0][2] = zigzag16(wide(s[8], s[9]));
    res[1][0] = zigzag16(wide(s[10], s[11]));
    res[1][1] = zigzag16(wide(s[12], s[13]));
    res[1][2] = zigzag16(wide(s[14], s[15]));
    if (two) {
      res[2][0] = zigzag16(s[16]);
      res[2][1] = zigzag16(s[18]);
      res[2][2] = zigzag16(s[20]);
      res[3][0] = zigzag16(s[17]);
      res[3][1] = zigzag16(s[19]);
      res[3][2] = zigzag16(s[21]);
    } else {
      for (usize c = 0; c < 3; ++c) {
        res[2][c] = res[0][c];
        res[3][c] = res[1][c];
      }
    }
    const Bc6Ep& r = pick(i, refs.ep, history.get(), dictionary, zero).ep;
    Bc6Ep ep{};
    // Endpoint 0 at the base precision, the others per channel; the
    // reference is cut by the mask after the sum.
    for (usize c = 0; c < 3; ++c) {
      const u32 sum = static_cast<u32>(r.e[0][c]) + (static_cast<u32>(res[0][c]) << shift[0]);
      ep.e[0][c] = static_cast<u16>(sum & (0xffffu << shift[0]) & 0xffffu);
    }
    const usize others = two ? 3 : 1;
    for (usize k = 0; k < others; ++k) {
      for (usize c = 0; c < 3; ++c) {
        const u32 sh = shift[1 + c];
        const u32 sum = static_cast<u32>(r.e[k + 1][c]) + (static_cast<u32>(res[k + 1][c]) << sh);
        ep.e[k + 1][c] = static_cast<u16>(sum & (0xffffu << sh) & 0xffffu);
      }
    }
    if (!two) {
      for (usize c = 0; c < 3; ++c) {
        ep.e[2][c] =
            static_cast<u16>(((static_cast<u32>(ep.e[0][c]) >> shift[0]) << shift[1]) & 0xffffu);
        ep.e[3][c] = ep.e[1][c];
      }
    }
    const Bc6Ix& rx = pick(i, refs.ix, history.get(), dictionary, zero).ix;
    const u32 bits = bc6_index_bits(mode);  // 3 or 4
    const u32 ref_bits = bc6_index_bits(rx.mode);
    Bc6Ix ix{};
    ix.mode = static_cast<u8>(mode);
    for (usize k = 0; k < 8; ++k) {
      const NibblePair pair = nibbles(s[22 + k], k < 6);
      for (usize h = 0; h < 2; ++h) {
        const usize p = 2 * k + h;
        ix.ix[p] = add_index(pair.v[h], bits, rx.ix[p], ref_bits);
      }
    }
    history[i % kHistory] = Bc6Entry{ep, ix};
    // Fields: the working value has its top bit flipped.
    const auto field = [&ep, &shift](usize k, usize c) noexcept -> u64 {
      const u32 sh = k == 0 ? shift[0] : shift[1 + c];
      return static_cast<u64>((static_cast<u32>(ep.e[k][c]) ^ 0x8000u) >> sh);
    };
    Bits w;
    w.put(kBc6Code[mode].code, kBc6Code[mode].n);
    const u32 part = s[31] & 31u;
    for (const Run& run : kBc6Layout[mode]) {
      if (run.ch == 3) {
        w.put(part, 5);
      } else {
        w.put(field(run.ep, run.ch) >> run.first, run.len);
      }
    }
    const usize anchor = two ? kAnchor2[part] : 0;
    for (usize p = 0; p < 16; ++p) {
      const bool is_short = p == 0 || p == anchor;
      const u32 v = (static_cast<u32>(static_cast<u16>(ix.ix[p])) + (u32{1} << (bits - 1u))) &
                    0xffffu;
      w.put(v, bits - (is_short ? 1u : 0u));
    }
    w.store(out + i * 16);
  }
  return {};
}

// Lane widths per format (symbol bits - 1); `per` symbols per block per lane.
constexpr u8 kLanes1[12] = {7, 7, 4, 5, 4, 4, 5, 4, 7, 7, 7, 7};
constexpr u8 kLanes3[12] = {3, 3, 7, 5, 5, 5, 5, 4, 5, 4, 7, 7};
constexpr u8 kLanes4[12] = {7, 7, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5};
constexpr u8 kLanes5[12] = {3, 3, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5};
constexpr u8 kLanes6[16] = {3, 3, 7, 7, 7, 4, 4, 4, 5, 5, 5, 7, 7, 7, 7, 4};
constexpr u8 kLanes7[16] = {3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4};

// The records of one decode() call, kept per thread.
inline constexpr usize kMaxRetainedRecords = usize{8} << 20;
struct Scratch {
  std::unique_ptr<u8[]> bytes;
  usize cap = 0;
};
// After a call: memory past the retained size is given back.
struct ScratchTrim {
  Scratch& s;
  ~ScratchTrim() {
    if (s.cap > kMaxRetainedRecords) {
      s.bytes.reset();
      s.cap = 0;
    }
  }
};

}  // namespace

// ---------------------------------------------------------------------------
// Tables.

bool old_bc7_reading() noexcept {
  const char* v = std::getenv("LARP_BCPACK_OLD_BC7");
  return v != nullptr && v[0] == '1' && v[1] == 0;
}

Result<Tables*> parse(std::span<const u8> blob) noexcept { return parse_with(blob, old_bc7_reading()); }

Result<Tables*> parse_with(std::span<const u8> blob, bool old_bc7) noexcept {
  if (blob.size() != kTablesSize) {
    return err(Errc::Malformed);  // "table file has the wrong size"
  }
  std::unique_ptr<Tables> t(new (std::nothrow) Tables());
  if (!t) return err(Errc::OutOfMemory);
  Reader r{blob.data()};
  for (usize m = 0; m < kModels; ++m) {
    for (usize b = 0; b < kBuckets; ++b) t->freq[m][b] = r.get16();
    // Model 16 g + shape has g + 2 buckets; bucket b > 0 holds 2^(b-1) symbols.
    const usize used = m / 16 + 2;
    u32 at = 0;
    for (usize b = 0; b < used; ++b) {
      const u32 f = t->freq[m][b];
      if (f == 0) {
        return err(Errc::Malformed);  // "a model has an empty bucket"
      }
      t->start[m][b] = at;
      t->recip[m][b] = ((u64{1} << 32) + f - 1u) / f;  // div_ceil
      at += f << (b == 0 ? 0u : static_cast<u32>(b - 1));  // < 2^24 in total
    }
    if (at != (u32{1} << 16)) {
      return err(Errc::Malformed);  // "a model does not tile 65536"
    }
    for (usize b = used; b <= kBuckets; ++b) t->start[m][b] = u32{1} << 16;
    for (usize window = 0; window < 256; ++window) {
      const u32 first = static_cast<u32>(window) << 8;
      u32 count = 0;
      for (usize k = 1; k <= kBuckets; ++k) {
        if (t->start[m][k] <= first) ++count;
      }
      t->bucket[m][window] = static_cast<u8>(count);
    }
#if defined(LARP_BCPACK_AVX2)
    for (usize k = 0; k < 8; ++k)
      t->wide_start[m][k] = static_cast<u16>(static_cast<u16>(t->start[m][k + 1] - 1u) ^ 0x8000u);
    t->wide_start_freq[m * 16] = 1u | ((t->freq[m][0] - 1u) << 16);
    for (usize b = 1; b < used; ++b) {
      t->wide_start_freq[m * 16 + b] = t->start[m][b] | (t->freq[m][b] << 16);
      t->wide_recip[m * 16 + b] = t->freq[m][b] == 1 ? 1u : static_cast<u32>(t->recip[m][b]);
    }
#endif
  }
  r.bytes(t->rank1, sizeof t->rank1);
  r.bytes(t->rank3a, sizeof t->rank3a);
  r.bytes(t->rank3c, sizeof t->rank3c);
  r.bytes(t->rank4, sizeof t->rank4);
  r.bytes(t->rank5, sizeof t->rank5);
  for (usize k = 0; k < 512; ++k) t->ctrl7[k] = r.get16();
  read_plain(r, t->bc1, 6, 16);
  prepare_bc1(*t);
  read_plain(r, t->bc3, 8, 32);
  read_plain(r, t->bc4, 2, 16);
  read_plain(r, t->bc5, 4, 32);
  for (usize n = 0; n < kDictionary; ++n) {
    Bc6Entry& e = t->bc6[n];
    // The endpoint entry's mode byte plays no part in decoding.
    (void)r.get8();
    for (usize k = 0; k < 4; ++k) {
      for (usize c = 0; c < 3; ++c) e.ep.e[k][c] = r.get16();
    }
    e.ix.mode = r.get8();
    for (usize k = 0; k < 16; ++k) e.ix.ix[k] = static_cast<i16>(r.get16());
  }
  for (usize n = 0; n < kDictionary; ++n) {
    Bc7Entry& e = t->bc7[n];
    e.ep.ctrl = r.get16();
    for (usize row = 0; row < 3; ++row) {
      for (usize c = 0; c < 8; ++c) e.ep.rows[row][c] = r.get16();
    }
    e.ix.bits[0] = r.get8();
    e.ix.bits[1] = r.get8();
    // The 32 index slots follow the widths. The first word holds the widths
    // again in all entries but the first, yet the console's decoder (GDK
    // BCPack.dll, compared byte for byte on the title's streams) takes it as
    // pixel 0's index: read the old way, the stored indices land one pixel
    // early and BC7 blocks built from the dictionary come out wrong. The last
    // word spills into set 1, which no entry uses (0 bits).
    if (old_bc7) {
      // The reading before the fix: skip the word, 31 indices.
      (void)r.get16();
      for (usize k = 0; k < 31; ++k) e.ix.ix[k / 16][k % 16] = static_cast<i16>(r.get16());
    } else {
      for (usize k = 0; k < 32; ++k) e.ix.ix[k / 16][k % 16] = static_cast<i16>(r.get16());
    }
  }
  LARP_ASSERT(r.p == blob.data() + blob.size());
  return t.release();
}

void destroy(Tables* t) noexcept { delete t; }

std::span<const u8> builtin_blob() noexcept { return {larp_bcpack_tables, larp_bcpack_tables_size}; }

Result<const Tables*> builtin() noexcept {
  // Parsed once; lives until process exit.
  static const Result<Tables*> parsed =
      parse(std::span<const u8>(larp_bcpack_tables, larp_bcpack_tables_size));
  if (!parsed) return std::unexpected(parsed.error());
  return static_cast<const Tables*>(*parsed);
}

// ---------------------------------------------------------------------------
// Decode.

namespace {
// 0: the lanes one at a time even where the processor has AVX2 (the tests compare the two).
std::atomic<int> g_lanes{-1};
}  // namespace

namespace detail {
void lanes_for_tests(int which) noexcept { g_lanes.store(which, std::memory_order_relaxed); }
}  // namespace detail

Result<void> decode(u8 bc, std::span<const u8> src, std::span<u8> dst,
                    const Tables& t) noexcept {
  usize block_size = 0;
  std::span<const u8> lane_widths;
  usize per = 0;
  switch (bc) {
    case 1:
      block_size = 8;
      lane_widths = kLanes1;
      per = 1;
      break;
    case 3:
      block_size = 16;
      lane_widths = kLanes3;
      per = 2;
      break;
    case 4:
      block_size = 8;
      lane_widths = kLanes4;
      per = 1;
      break;
    case 5:
      block_size = 16;
      lane_widths = kLanes5;
      per = 2;
      break;
    case 6:
      block_size = 16;
      lane_widths = kLanes6;
      per = 2;
      break;
    case 7:
      block_size = 16;
      lane_widths = kLanes7;
      per = 2;
      break;
    default:
      return err(Errc::Malformed);  // "unsupported BC format"
  }
  if (dst.empty() || dst.size() % block_size != 0) {
    return err(Errc::Malformed);  // "destination is not a whole number of blocks"
  }
  const usize blocks = dst.size() / block_size;
  const usize stride = lane_widths.size() * per;
  // Rust aborts when the allocation is impossible; here an error.
  if (blocks > std::numeric_limits<usize>::max() / stride) return err(Errc::OutOfMemory);
  // The records' memory is kept per thread from one call to the next (the
  // Rust's RECORDS), up to kMaxRetainedRecords.
  thread_local Scratch scratch;
  const usize need = blocks * stride;
  if (scratch.cap < need) {
    scratch.bytes.reset(new (std::nothrow) u8[need]);
    scratch.cap = scratch.bytes ? need : 0;
    if (!scratch.bytes) return err(Errc::OutOfMemory);
  }
  std::memset(scratch.bytes.get(), 0, need);
  const ScratchTrim trim{scratch};
  // All lanes are decoded before any block is written: a lane failure
  // leaves dst untouched.
  const int lane_mode = g_lanes.load(std::memory_order_relaxed);
  bool wide = false;
#if defined(LARP_BCPACK_AVX2)
  static const bool avx2 = cpu::features().avx2;
  wide = avx2 && lane_mode != 0;
#endif
  const Result<void> lanes_r =
#if defined(LARP_BCPACK_AVX2)
      wide ? run_lanes_avx2(t, lane_widths, per, blocks, src, scratch.bytes.get()) :
#endif
           run_lanes(t, lane_widths, per, blocks, src, scratch.bytes.get());
  (void)wide;
  if (!lanes_r) return std::unexpected(lanes_r.error());
  const u8* rec = scratch.bytes.get();
  u8* out = dst.data();
  static const bool enabled = [] {
    const char* v = std::getenv("LARP_BCPACK_PACKED");
    return v && v[0] == '1' && v[1] == 0;
  }();
  const bool packed = std::endian::native == std::endian::little &&
                      (lane_mode > 0 || (lane_mode != 0 && enabled));
  switch (bc) {
    case 1:
      if (packed) {
        decode_packed_bc1(rec, out, blocks, t);
        return {};
      }
      return decode_plain(rec, stride, out, block_size, blocks, t.bc1, kBc1, bc1_residual,
                          bc1_pack, t);
    case 3:
      return decode_plain(rec, stride, out, block_size, blocks, t.bc3, kBc3, bc3_residual,
                          bc3_pack, t);
    case 4:
      return decode_plain(rec, stride, out, block_size, blocks, t.bc4, kBc4, bc4_residual,
                          bc4_pack, t);
    case 5:
      return decode_plain(rec, stride, out, block_size, blocks, t.bc5, kBc5, bc5_residual,
                          bc5_pack, t);
    case 6:
      return decode_bc6(rec, stride, out, blocks, t.bc6);
    default:
      return decode_bc7(rec, stride, out, blocks, t, packed);
  }
}

}  // namespace larp::bcpack
