#include "larp/loader/prepare.h"

#include <cstring>
#include <optional>

namespace larp::loader {

namespace {

// Offsets in the PE headers (larp-pe layout.rs).
constexpr usize kDosLfanew = 0x3C;
constexpr usize kNtSignatureSize = 4;
constexpr usize kFileHeaderSize = 20;
constexpr usize kFileHeaderCharacteristics = 18;
constexpr usize kOptEntryPoint = 16;
constexpr usize kOptChecksum = 64;
constexpr usize kOptDllCharacteristics = 70;
constexpr usize kOptNumberOfRvaAndSizes = 108;
constexpr usize kOptDataDirectory = 112;
constexpr usize kDataDirectorySize = 8;
constexpr usize kTls64AddressOfCallbacks = 24;
constexpr usize kDirImport = 1, kDirBaseReloc = 5, kDirBoundImport = 11;
constexpr u16 kFileDll = 0x2000;
constexpr u16 kDllForceIntegrity = 0x0080;
constexpr u32 kImportDescriptorSize = 20;

std::optional<u32> read_u32(std::span<const u8> d, usize at) {
  if (at > d.size() || d.size() - at < 4) return std::nullopt;
  u32 v;
  std::memcpy(&v, d.data() + at, 4);
  return v;
}

}  // namespace

namespace detail {

// The file header: after a "PE\0\0" signature at e_lfanew, the signature and the header inside the file (upstream
// #5710).
std::optional<usize> file_header_offset(std::span<const u8> d) {
  auto l = read_u32(d, kDosLfanew);
  if (!l) return std::nullopt;
  const usize lfanew = *l;
  const auto sig = read_u32(d, lfanew);
  if (!sig || *sig != 0x00004550u) return std::nullopt;
  const usize file = lfanew + kNtSignatureSize;
  if (file > d.size() || d.size() - file < kFileHeaderSize) return std::nullopt;
  return file;
}

// The optional header: after the file header, and its SizeOfOptionalHeader bytes inside the file (upstream #5710).
std::optional<usize> optional_header_offset(std::span<const u8> d) {
  const auto file = file_header_offset(d);
  if (!file) return std::nullopt;
  const usize size = usize{d[*file + 16]} | usize{d[*file + 17]} << 8;
  const usize opt = *file + kFileHeaderSize;
  if (opt > d.size() || d.size() - opt < size) return std::nullopt;
  return opt;
}

// The RVA an IMAGE_REL_BASED_DIR64 entry of the block at `page` patches; none for another type or past 4 GiB
// (upstream #5663).
std::optional<u32> dir64_target(u32 page, u16 entry) noexcept {
  constexpr u16 kDir64 = 10;
  if ((entry >> 12) != kDir64) return std::nullopt;
  const u32 off = entry & 0xFFFu;
  if (page > 0xFFFFFFFFu - off) return std::nullopt;
  return page + off;
}

// The RVA of a TLS directory's AddressOfCallbacks; none past 4 GiB (upstream #5663).
std::optional<u32> tls_callbacks_rva(u32 directory_rva) noexcept {
  constexpr u32 at = static_cast<u32>(kTls64AddressOfCallbacks);
  if (directory_rva > 0xFFFFFFFFu - at) return std::nullopt;
  return directory_rva + at;
}

}  // namespace detail

namespace {

using detail::file_header_offset;
using detail::optional_header_offset;

std::optional<usize> data_directory_offset(std::span<const u8> d, usize index) {
  auto opt = optional_header_offset(d);
  if (!opt) return std::nullopt;
  // SizeOfOptionalHeader (u16 at 16 of the file header): the entry has to lie
  // inside the optional header and inside the file.
  const usize file = *opt - kFileHeaderSize;
  if (file + 18 < file || file + 18 > d.size()) return std::nullopt;
  const usize size_of_opt = usize{d[file + 16]} | usize{d[file + 17]} << 8;
  auto count = read_u32(d, *opt + kOptNumberOfRvaAndSizes);
  if (!count || index >= *count) return std::nullopt;
  const usize rel = kOptDataDirectory + index * kDataDirectorySize;
  if (rel + kDataDirectorySize > size_of_opt) return std::nullopt;
  const usize at = *opt + rel;
  if (at + kDataDirectorySize > d.size()) return std::nullopt;
  return at;
}

Result<void> write(std::vector<u8>& b, usize at, const void* v, usize n) {
  if (at > b.size() || b.size() - at < n) return err(Errc::OutOfRange);  // "header field outside of file"
  std::memcpy(b.data() + at, v, n);
  return {};
}
template <class T>
Result<void> write_le(std::vector<u8>& b, usize at, T v) {
  return write(b, at, &v, sizeof v);
}

// Every IMAGE_REL_BASED_DIR64 relocation: (file offset of its entry, RVA it
// patches). Empty when the table is unreadable (as Rust: stop, no error).
std::vector<std::pair<usize, u32>> dir64_relocations(std::span<const u8> bytes, const pe::ImageInfo& info) {
  std::vector<std::pair<usize, u32>> out;
  auto d = data_directory_offset(bytes, kDirBaseReloc);
  if (!d) return out;
  auto rva = read_u32(bytes, *d);
  auto size = read_u32(bytes, *d + 4);
  if (!rva || !size || *size == 0) return out;
  auto start = info.rva_to_file_offset(*rva);
  if (!start) return out;
  usize at = *start;
  const usize end = usize{*start} + *size;
  while (at + 8 <= end) {
    auto page = read_u32(bytes, at);
    auto block_r = read_u32(bytes, at + 4);
    if (!page || !block_r) break;
    const usize block = *block_r;
    if (block < 8 || at + block > end) break;
    for (usize entry = at + 8; entry < at + block; entry += 2) {
      if (entry + 2 > bytes.size()) break;
      u16 e;
      std::memcpy(&e, bytes.data() + entry, 2);
      if (const auto target = detail::dir64_target(*page, e)) out.emplace_back(entry, *target);
    }
    at += block;
  }
  return out;
}

}  // namespace

std::string PreparedImage::file_name() const {
  static constexpr char kDigits[] = "0123456789abcdef";
  std::string s = "larp-image-";
  for (int i = 0; i < 8; ++i) {
    s += kDigits[original_hash[i] >> 4];
    s += kDigits[original_hash[i] & 15];
  }
  s += ".dll";
  return s;
}

Result<PreparedImage> prepare(std::span<const u8> original, Arena& arena) noexcept {
  LARP_TRY_LET(info, pe::ImageInfo::parse(original, arena));
  PreparedImage out{info, std::vector<u8>(original.begin(), original.end()), blake3_256(original)};
  std::vector<u8>& b = out.bytes;

  auto fh = file_header_offset(b);
  if (!fh) return err(Errc::Malformed);  // "no file header"
  auto opt = optional_header_offset(b);
  if (!opt) return err(Errc::Malformed);  // "no optional header"

  LARP_TRY(write_le<u16>(b, *fh + kFileHeaderCharacteristics, static_cast<u16>(info.characteristics | kFileDll)));
  LARP_TRY(write_le<u32>(b, *opt + kOptEntryPoint, 0));
  LARP_TRY(write_le<u32>(b, *opt + kOptChecksum, 0));
  LARP_TRY(write_le<u16>(b, *opt + kOptDllCharacteristics,
                         static_cast<u16>(info.dll_characteristics & ~kDllForceIntegrity)));

  // Windows 10 assigns static TLS to the prepared DLL when its empty import
  // table is present: point the directory at the null terminator, which
  // follows one descriptor per (regular, not delay-load) module.
  if (auto at = data_directory_offset(b, kDirImport)) {
    auto rva = read_u32(b, *at);
    if (!rva) return err(Errc::Malformed);  // "no import RVA"
    if (*rva != 0) {
      u64 modules = 0;
      for (const auto& m : info.imports) modules += m.delay ? 0 : 1;
      const u64 terminator = u64{*rva} + modules * kImportDescriptorSize;
      if (modules > 0xFFFFFFFFull / kImportDescriptorSize || terminator > 0xFFFFFFFFull)
        return err(Errc::Overflow);  // "import terminator RVA overflow"
      LARP_TRY(write_le<u32>(b, *at, static_cast<u32>(terminator)));
      LARP_TRY(write_le<u32>(b, *at + 4, kImportDescriptorSize));
    }
  }
  if (auto at = data_directory_offset(b, kDirBoundImport)) {
    const u8 zero[kDataDirectorySize] = {};
    LARP_TRY(write(b, *at, zero, sizeof zero));
  }

  if (info.tls && info.tls->callbacks_va != 0) {
    auto at = info.rva_to_file_offset(info.tls->directory_rva);
    if (!at) return err(Errc::Malformed);  // "TLS directory is not file-backed"
    LARP_TRY(write_le<u64>(b, *at + kTls64AddressOfCallbacks, 0));
    // Its base relocation would turn the 0 into `delta` whenever the copy is
    // mapped away from its preferred base (Wine always does for DYNAMIC_BASE
    // images). Make that entry a no-op (IMAGE_REL_BASED_ABSOLUTE).
    const auto field_rva = detail::tls_callbacks_rva(info.tls->directory_rva);
    if (!field_rva) return err(Errc::Overflow);  // "TLS callback RVA overflow"
    for (const auto& [entry, target] : dir64_relocations(b, info))
      if (target == *field_rva) LARP_TRY(write_le<u16>(b, entry, 0));
  }
  return out;
}

}  // namespace larp::loader
