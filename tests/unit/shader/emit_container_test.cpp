// The container hash D3D12 checks (port of larp-shader emit/container.rs's
// test): emit::container::hash against a plain MD5 with the hash's own last
// block (the bit length first, then the data's tail, and the length again,
// shifted, at the end), the constants taken from sin() as RFC 1321 does, at
// every tail-padding boundary up to 200 bytes and on larger blobs.
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <span>
#include <vector>

#include "check.h"
#include "larp/shader/emit/container.h"

using namespace larp;

namespace {

std::array<u8, 16> hash_reference(std::span<const u8> data) {
  static constexpr u32 S[16] = {7, 12, 17, 22, 5, 9, 14, 20, 4, 11, 16, 23, 6, 10, 15, 21};
  const usize len = data.size();
  const usize left = len % 64;
  const auto put32 = [](std::vector<u8>& v, u32 x) {
    for (u32 i = 0; i < 4; ++i) v.push_back(static_cast<u8>(x >> (8 * i)));
  };
  std::vector<u8> tail;
  if (left < 56) {
    put32(tail, static_cast<u32>(len) << 3);
    tail.insert(tail.end(), data.end() - static_cast<std::ptrdiff_t>(left), data.end());
    tail.push_back(0x80);
    tail.resize(60, 0);
  } else {
    tail.insert(tail.end(), data.end() - static_cast<std::ptrdiff_t>(left), data.end());
    tail.push_back(0x80);
    tail.resize(64, 0);
    put32(tail, static_cast<u32>(len) << 3);
    tail.resize(124, 0);
  }
  put32(tail, static_cast<u32>(len) << 1 | 1);
  std::array<u32, 4> state = {0x6745'2301, 0xefcd'ab89, 0x98ba'dcfe, 0x1032'5476};
  const auto block = [&](const u8* at) {
    u32 x[16];
    std::memcpy(x, at, 64);
    auto [a, b, c, d] = state;
    for (u32 i = 0; i < 64; ++i) {
      u32 f = 0, g = 0;
      switch (i / 16) {
        case 0: f = (b & c) | (~b & d), g = i; break;
        case 1: f = (d & b) | (~d & c), g = (5 * i + 1) % 16; break;
        case 2: f = b ^ c ^ d, g = (3 * i + 5) % 16; break;
        default: f = c ^ (b | ~d), g = (7 * i) % 16; break;
      }
      const auto k = static_cast<u32>(std::fabs(std::sin(static_cast<double>(i) + 1.0)) * 4'294'967'296.0);
      const u32 rotated = std::rotl(a + f + k + x[g], static_cast<int>(S[(i / 16) * 4 + i % 4]));
      a = d;
      d = c;
      c = b;
      b = b + rotated;
    }
    state[0] += a, state[1] += b, state[2] += c, state[3] += d;
  };
  for (usize at = 0; at + 64 <= len - left; at += 64) block(data.data() + at);
  for (usize at = 0; at + 64 <= tail.size(); at += 64) block(tail.data() + at);
  std::array<u8, 16> out{};
  std::memcpy(out.data(), state.data(), 16);
  return out;
}

}  // namespace

TEST(emit_container_md5_and_container_hash_are_bit_exact) {
  std::vector<u8> buf(4096);
  for (usize i = 0; i < buf.size(); ++i) buf[i] = static_cast<u8>((i * 131 + 17) & 0xff);
  std::vector<usize> lens;
  for (usize n = 0; n <= 200; ++n) lens.push_back(n);
  for (const usize n : {511, 512, 1023, 1024, 4096}) lens.push_back(n);
  usize wrong = 0;
  for (const usize n : lens) {
    const std::span<const u8> d(buf.data(), n);
    if (larp::shader::emit::container::hash(d) != hash_reference(d) && wrong++ < 8) std::printf("  len %zu differs\n", n);
  }
  CHECK(wrong == 0);
}
