// XMA against the Rust decoder: the first 200 refdiff cases, recorded from
// crates/larp-formats. Each line is the exact text the Rust harness printed.
// Then the Rust module's own tests of the public API (below).
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/core/hash.h"
#include "larp/formats/xma.h"

using namespace larp;

namespace {
const char* kGolden[] = {
#include "formats_xma_golden.inc"
};
}  // namespace

TEST(xma_matches_rust_decoder) {
  u64 s = 0x0a0a;
  auto next = [&] { s += 0x9e3779b97f4a7c15ULL; return mix64(s); };
  usize i = 0;
  for (const char* want : kGolden) {
    const usize channels = 1 + static_cast<usize>(next() % 2);
    const usize len = static_cast<usize>(next() % 3000);
    std::vector<u8> data(len);
    for (auto& b : data) b = static_cast<u8>(next());
    usize bits = len == 0 ? 0 : static_cast<usize>(next()) % (len * 8 + 1);
    const usize start = len == 0 ? 0 : static_cast<usize>(next()) % (len * 8);
    auto fr = xma::read_frame(data, start);
    std::string frame = "-";
    if (fr) {
      frame = std::to_string(fr->start) + "/" + std::to_string(fr->bits) + "/" +
              (fr->next ? "Some(" + std::to_string(*fr->next) + ")" : std::string("None")) + "/" +
              std::to_string(fr->data.size());
      data = fr->data;
      bits = fr->bits;
    }
    xma::Decoder d(channels, 48000);
    std::vector<i16> out;
    auto r = d.decode(data, bits, out);
    d.flush(out);
    const auto h = to_hex(blake3_128(std::span<const u8>(reinterpret_cast<const u8*>(out.data()), out.size() * 2)));
    char line[256];
    std::snprintf(line, sizeof line, "%zu ch%zu %zu %zu frame=%s %s n=%zu %.32s", i, channels, len, bits, frame.c_str(),
                  r ? "ok" : "err", out.size(), h.data());
    if (std::string(line) != want) std::printf("  case %zu:\n    got  %s\n    want %s\n", i, line, want);
    CHECK(std::string(line) == want);
    ++i;
  }
  CHECK(i == 200);
}

// ---- Ported from crates/larp-formats xma.rs's tests (those of its public
// API: the IMDCT, VLC and channel-state tests read the decoder's internals,
// which are not exposed here).

namespace {

constexpr usize kPacketBits = xma::kPacketBytes * 8;
constexpr usize kHeaderBits = 32;
constexpr u32 kLengthBits = 15;

// Writes `value` as `n` bits, MSB first, at bit `pos`, over what is there.
void set_bits(std::span<u8> data, usize pos, u32 n, u32 value) {
  for (u32 i = 0; i < n; ++i) {
    const usize p = pos + i;
    const u8 bit = static_cast<u8>((value >> (n - 1 - i)) & 1);
    data[p / 8] = static_cast<u8>((data[p / 8] & ~(0x80 >> (p % 8))) | (bit << (7 - p % 8)));
  }
}

u32 header(u32 frames, u32 first) { return frames << 26 | first << 11; }

// Deterministic noise: xorshift64, as in BCPack's noise test.
struct Noise {
  u64 s;
  u64 next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
  }
  // A number below `n`.
  usize below(usize n) { return static_cast<usize>(next() % n); }
  // `len` bytes of even noise, or of mostly zeros (`density` 1) or mostly
  // ones (2), which take other paths through a frame.
  std::vector<u8> bytes(usize len, usize density) {
    std::vector<u8> v(len);
    for (auto& b : v) {
      const u64 r = next();
      const u8 a = static_cast<u8>(r), c1 = static_cast<u8>(r >> 8), c2 = static_cast<u8>(r >> 16);
      b = density == 0 ? a : density == 1 ? static_cast<u8>(a & c1 & c2) : static_cast<u8>(a | c1 | c2);
    }
    return v;
  }
};

// `packets` packets of one stream: back-to-back frames of noise after their
// length fields, 300 to 4299 bits long, then padding of ones. The headers
// count the frames that begin in each packet. Also gives the number of
// frames.
std::pair<std::vector<u8>, usize> noise_stream(Noise& noise, usize packets, usize density) {
  constexpr usize kPayload = kPacketBits - kHeaderBits;
  auto data = noise.bytes(packets * xma::kPacketBytes, density);
  const auto at = [](usize q) { return q / kPayload * kPacketBits + kHeaderBits + q % kPayload; };
  std::vector<std::pair<u32, u32>> headers(packets);
  usize q = 0, frames = 0;
  for (;;) {
    const usize len = 300 + noise.below(4000);
    if (q + len > packets * kPayload) break;
    auto& h = headers[q / kPayload];
    if (h.first == 0) h.second = static_cast<u32>(q % kPayload);
    ++h.first;
    for (u32 i = 0; i < kLengthBits; ++i) set_bits(data, at(q + i), 1, static_cast<u32>(len >> (kLengthBits - 1 - i)) & 1);
    q += len;
    ++frames;
  }
  for (usize padding = q; padding < packets * kPayload; ++padding) set_bits(data, at(padding), 1, 1);
  for (usize p = 0; p < packets; ++p) set_bits(data, p * kPacketBits, 32, header(headers[p].first, headers[p].second));
  return {std::move(data), frames};
}

}  // namespace

// A damaged packet whose first frame says it is 0 bits long: finding the
// frame after a later one gives up, not walks in place forever.
TEST(xma_a_zero_length_frame_before_the_start_ends_the_search) {
  std::vector<u8> data(xma::kPacketBytes);
  // Two frames, the first at payload bit 0; its 15-bit length stays 0.
  set_bits(data, 0, 32, 2u << 26);
  const usize start = kHeaderBits + 100;
  set_bits(data, start, kLengthBits, 200);
  const auto frame = xma::read_frame(data, start);
  REQUIRE(frame.has_value());
  CHECK(frame->bits == 200 && !frame->next);
}

// A frame that crosses a packet where no frame begins and ends in another
// such packet, followed by padding: the next frame is the first one of the
// next packet that has frames, not the padding the frame ended in.
TEST(xma_the_frame_after_continuation_packets_starts_in_the_next_packet_with_frames) {
  std::vector<u8> data(4 * xma::kPacketBytes);
  set_bits(data, 0, 32, header(2, 0));
  // Packet 1 is all of one frame; packet 2 holds only its last 64 bits.
  set_bits(data, kPacketBits, 32, header(0, 0x7fff));
  set_bits(data, 2 * kPacketBits, 32, header(0, 64));
  set_bits(data, 3 * kPacketBits, 32, header(1, 0));
  // A first frame of 16000 bits, then one from the end of its payload
  // through packets 1 and 2.
  const usize second = kHeaderBits + 16000;
  set_bits(data, kHeaderBits, kLengthBits, 16000);
  const usize bits = (kPacketBits - second) + (kPacketBits - kHeaderBits) + 64;
  set_bits(data, second, kLengthBits, static_cast<u32>(bits));
  set_bits(data, 3 * kPacketBits + kHeaderBits, kLengthBits, 100);
  const auto first = xma::read_frame(data, kHeaderBits);
  REQUIRE(first.has_value());
  CHECK(first->next == std::optional<usize>(second));
  const auto frame = xma::read_frame(data, second);
  REQUIRE(frame.has_value());
  CHECK(frame->bits == bits && frame->next == std::optional<usize>(3 * kPacketBits + kHeaderBits));
  const auto last = xma::read_frame(data, 3 * kPacketBits + kHeaderBits);
  REQUIRE(last.has_value());
  CHECK(!last->next);
}

TEST(xma_packet_rejects_out_of_range_indices_and_partial_headers) {
  const u8 four[4]{};
  CHECK(!xma::packet(four, SIZE_MAX / xma::kPacketBytes + 1));
  CHECK(!xma::packet(std::span<const u8>(four, 3), 0));
}

TEST(xma_packet_headers_and_frame_walk) {
  // Two packets: frame A (100 bits) and B (16300 bits, crossing into
  // packet 1 by 48 bits), then C (60 bits) in packet 1; the rest padding.
  std::vector<u8> data(2 * xma::kPacketBytes, 0xff);
  set_bits(data, 0, 32, header(2, 0));
  set_bits(data, kPacketBits, 32, header(1, 48));
  set_bits(data, 32, 15, 100);
  set_bits(data, 132, 15, 16300);
  const usize c_start = kPacketBits + 32 + 48;
  set_bits(data, c_start, 15, 60);
  const auto a = xma::read_frame(data, 32);
  REQUIRE(a.has_value());
  CHECK(a->bits == 100 && a->next == std::optional<usize>(132));
  const auto b = xma::read_frame(data, 132);
  REQUIRE(b.has_value());
  CHECK(b->bits == 16300 && b->next == std::optional<usize>(c_start));
  // Its last bits come from after packet 1's header; unused bits stay zero.
  CHECK(b->data.size() == (16300 + 7) / 8 && b->data.back() == 0xf0);
  const auto c = xma::read_frame(data, c_start);
  REQUIRE(c.has_value());
  // C was packet 1's only frame: the next would be in packet 2.
  CHECK(c->bits == 60 && !c->next);
}

// Packets of noise, streams of frames of noise, and such streams with
// headers and bits damaged: walking the frames from the first packet and
// decoding each, mono and stereo, gives a frame of samples per frame and
// ends within the frames the buffer can hold.
TEST(xma_noise_packets_walk_and_decode) {
  Noise noise{0x2545'f491'4f6c'dd1d};
  for (usize round = 0; round < 60; ++round) {
    const usize packets = 1 + round % 4;
    const usize density = std::array<usize, 4>{0, 0, 1, 2}[round / 3 % 4];
    std::vector<u8> data;
    usize written = 0;
    if (round % 3 == 0) {
      data = noise.bytes(packets * xma::kPacketBytes, density);
    } else {
      std::tie(data, written) = noise_stream(noise, packets, density);
    }
    if (round % 3 == 2) {
      for (usize k = 0, n = 1 + noise.below(3); k < n; ++k) {
        const usize p = noise.below(packets);
        set_bits(data, p * kPacketBits, 32, static_cast<u32>(noise.next()));
      }
      for (usize k = 0, n = noise.below(16); k < n; ++k) {
        const usize bit = noise.below(data.size() * 8);
        data[bit / 8] ^= static_cast<u8>(0x80 >> (bit % 8));
      }
    }
    const usize budget = data.size() * 8 / 16;
    for (const usize channels : {usize{1}, usize{2}}) {
      xma::Decoder decoder(channels, 48'000);
      const usize per_frame = xma::kFrameSamples * channels;
      std::vector<i16> pcm;
      usize frames = 0;
      bool ok = true;
      const auto first = xma::packet(data, 0);
      std::optional<usize> at;
      if (first) at = kHeaderBits + first->first_frame_bit;
      while (at) {
        const auto frame = xma::read_frame(data, *at);
        if (!frame) break;
        ++frames;
        const bool moves_on = !frame->next || *frame->next > frame->start;
        ok = ok && frames <= budget && moves_on;
        if (!ok) break;
        (void)decoder.decode(frame->data, frame->bits, pcm);
        ok = ok && pcm.size() == frames * per_frame;
        at = frame->next;
      }
      if (!ok) std::printf("  round %zu, %zu channels\n", round, channels);
      CHECK(ok);
      // A clean stream: every frame is walked.
      if (round % 3 == 1) CHECK(frames == written);
      decoder.flush(pcm);
      CHECK(pcm.size() == frames * per_frame + per_frame / 2);
    }
  }
}

// Frames of noise, mono and stereo at each sample rate, with bit counts up
// to the end of the data: every decode gives one frame of samples.
TEST(xma_noise_frames_decode_to_a_frame_of_samples) {
  Noise noise{0x9e37'79b9'7f4a'7c15};
  for (const usize channels : {usize{1}, usize{2}}) {
    for (const u32 rate : {24'000u, 32'000u, 44'100u, 48'000u}) {
      xma::Decoder decoder(channels, rate);
      std::vector<i16> pcm;
      bool ok = true;
      for (usize round = 0; round < 48; ++round) {
        const auto data = noise.bytes(round * 89 % 4096, std::array<usize, 4>{0, 0, 1, 2}[round % 4]);
        const usize bits = round % 2 == 0 ? data.size() * 8 : noise.below(data.size() * 8 + 1);
        pcm.clear();
        (void)decoder.decode(data, bits, pcm);
        ok = ok && pcm.size() == xma::kFrameSamples * channels;
        if (round % 16 == 15) decoder.reset();
      }
      CHECK(ok);
      pcm.clear();
      decoder.flush(pcm);
      CHECK(pcm.size() == xma::kFrameSamples / 2 * channels);
    }
  }
}

// Bit counts past the end of a frame's data, up to SIZE_MAX: the decoding
// ends, with a frame of samples. A stereo tile header that ran out of data
// once looped on the zeros past it for good.
TEST(xma_noise_frames_with_bit_counts_past_the_data) {
  Noise noise{0xd1b5'4a32'd192'ed03};
  for (const usize channels : {usize{1}, usize{2}}) {
    xma::Decoder decoder(channels, 48'000);
    std::vector<i16> pcm;
    bool ok = true;
    for (usize round = 0; round < 48; ++round) {
      const usize len = std::array<usize, 8>{0, 1, 2, 3, 5, 8, 40, 300}[round % 8];
      const auto data = noise.bytes(len, std::array<usize, 4>{0, 0, 1, 2}[round / 8 % 4]);
      usize bits = SIZE_MAX;
      if (round % 3 == 0) bits = data.size() * 8 + 1 + noise.below(usize{1} << 16);
      if (round % 3 == 1) bits = SIZE_MAX / 2 + noise.below(usize{1} << 20);
      pcm.clear();
      (void)decoder.decode(data, bits, pcm);
      ok = ok && pcm.size() == xma::kFrameSamples * channels;
    }
    CHECK(ok);
  }
}

// read_frame from any bit of a buffer of noise and past it, and packet at
// any index: a frame read stays inside its limits.
TEST(xma_noise_offsets_read_a_frame_or_nothing) {
  Noise noise{0x6a09'e667'f3bc'c908};
  for (usize round = 0; round < 24; ++round) {
    const usize packets = 1 + round % 3;
    const auto data = noise.bytes(packets * xma::kPacketBytes, std::array<usize, 4>{0, 0, 1, 2}[round % 4]);
    const usize all = data.size() * 8;
    std::vector<usize> starts{0,
                              1,
                              kHeaderBits - 1,
                              kHeaderBits,
                              kPacketBits - kLengthBits,
                              kPacketBits - 1,
                              kPacketBits,
                              all - 1,
                              all,
                              all + 1,
                              SIZE_MAX / 2,
                              SIZE_MAX - kPacketBits + 1,
                              SIZE_MAX};
    for (usize k = 0; k < 32; ++k) starts.push_back(noise.below(all));
    bool ok = true;
    for (const usize start : starts) {
      const auto frame = xma::read_frame(data, start);
      if (!frame) continue;
      ok = ok && frame->bits > kLengthBits && frame->bits < 0x7fff;
      ok = ok && frame->data.size() == (frame->bits + 7) / 8;
      if (frame->next) ok = ok && *frame->next > start && *frame->next / 8 < data.size();
      if (!ok) {
        std::printf("  round %zu, start %zu\n", round, start);
        break;
      }
    }
    CHECK(ok);
    for (const usize index : {usize{0}, packets - 1, packets, SIZE_MAX / xma::kPacketBytes, SIZE_MAX})
      CHECK(xma::packet(data, index).has_value() == (index < packets));
  }
}

// read_frame_into gives what read_frame does, into a buffer it reuses: its
// capacity, once enough, stays. (The Rust checks the capacity a first read
// left; a Vec<u8> starts at 8 bytes, a std::vector at what it reserved, so
// here the buffer starts with room for both frames.)
TEST(xma_read_frame_into_reuses_buffer_and_matches_read_frame) {
  std::vector<u8> data(2 * xma::kPacketBytes);
  set_bits(data, 0, 32, 2u << 26);
  set_bits(data, kPacketBits, 32, 1u << 26);
  // Two simple frames in packet 0 at bit 32 (40 bits) and bit 72 (48 bits).
  set_bits(data, 32, 15, 40);
  data[6] = 0xAB;
  set_bits(data, 72, 15, 48);
  data[12] = 0xCD;
  std::vector<u8> scratch;
  scratch.reserve(16);
  const usize cap = scratch.capacity();
  const auto m0 = xma::read_frame_into(data, 32, scratch);
  const auto f0 = xma::read_frame(data, 32);
  REQUIRE(m0.has_value() && f0.has_value());
  CHECK(m0->bits == f0->bits && m0->start == f0->start && m0->next == f0->next && scratch == f0->data);
  REQUIRE(m0->next.has_value() && f0->next.has_value());
  const auto m1 = xma::read_frame_into(data, *m0->next, scratch);
  const auto f1 = xma::read_frame(data, *f0->next);
  REQUIRE(m1.has_value() && f1.has_value());
  CHECK(m1->bits == f1->bits && m1->start == f1->start && m1->next == f1->next && scratch == f1->data);
  CHECK(scratch.capacity() == cap);
}

// read_frame_into reserves a frame's bytes before reading them: a
// truncated buffer leaves the buffer empty with room for the frame.
TEST(xma_read_frame_into_reserves_need_before_reading_bytes) {
  std::vector<u8> truncated(8);
  set_bits(truncated, kHeaderBits, kLengthBits, 512);
  const usize need = 512 / 8;
  std::vector<u8> scratch(40, 0x5A);
  CHECK(!xma::read_frame_into(truncated, kHeaderBits, scratch));
  CHECK(scratch.empty() && scratch.capacity() >= need);

  std::vector<u8> data(xma::kPacketBytes);
  set_bits(data, 0, 32, 1u << 26);
  set_bits(data, kHeaderBits, kLengthBits, 512);
  std::fill(data.begin() + 6, data.begin() + 68, u8{0x5A});
  std::vector<u8> small;
  small.reserve(40);
  const auto meta = xma::read_frame_into(data, kHeaderBits, small);
  const auto frame = xma::read_frame(data, kHeaderBits);
  REQUIRE(meta.has_value() && frame.has_value());
  CHECK(meta->bits == frame->bits && meta->start == frame->start && meta->next == frame->next);
  CHECK(small == frame->data && small.capacity() >= need);
}

// resume refuses a carry with a block length that is not one, and leaves
// what the decoder carried as it was.
TEST(xma_resume_rejects_invalid_block_len_without_clobbering_state) {
  xma::Decoder dec(2, 48'000);
  xma::Carry initial;
  initial.block_len = {128, 256};
  for (usize i = 0; i < xma::kFrameSamples; ++i) initial.samples.push_back(static_cast<i16>((i % 100) * 100));
  CHECK(dec.resume(initial));
  const auto before = dec.carry();
  xma::Carry bad;
  bad.block_len = {256, 100};
  bad.samples.assign(xma::kFrameSamples, 4096);
  CHECK(!dec.resume(bad));
  CHECK(dec.carry() == before);
  // Another channel count is not taken either.
  CHECK(!xma::Decoder(1, 48'000).resume(initial));
}

// A frame whose next would be past an end sentinel (a length of 0x7fff)
// before it has no next.
TEST(xma_next_frame_stops_on_end_sentinel_before_start) {
  std::vector<u8> data(2 * xma::kPacketBytes);
  set_bits(data, 0, 32, 3u << 26);
  set_bits(data, kPacketBits, 32, 1u << 26);
  set_bits(data, kHeaderBits, kLengthBits, 0x7fff);
  set_bits(data, kHeaderBits + 64, kLengthBits, 40);
  const auto frame = xma::read_frame(data, kHeaderBits + 64);
  REQUIRE(frame.has_value());
  CHECK(!frame->next);
}
