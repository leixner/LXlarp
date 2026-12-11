// Stubs for imports nobody implements yet (port of larp-loader thunks.rs).
//
// Each unresolved import gets 32 bytes of generated code:
//
//   mov rcx, <ImportSite*>            ; 48 B9 imm64
//   mov rax, <unimplemented_import>   ; 48 B8 imm64
//   jmp rax                           ; FF E0
//
// The jump keeps the title's return address on the stack, so the handler
// returns straight to the caller. Bring-up then shows exactly which API to
// implement next, rather than failing at load time.
//
// Errors are the module's own (as detour.h does): three kinds, each with
// the message the loader printed, and the OS error where there is one.
#pragma once

#include <atomic>
#include <expected>
#include <string>
#include <string_view>

#include "larp/core/base.h"

namespace larp::thunks {

// What an unimplemented import does when called.
enum class UnimplementedPolicy : u8 {
  // Log, break into an attached debugger, then abort. The default: silently
  // continuing usually crashes later and further from the cause.
  Trap,
  // Log once per import and return 0. Useful to push through bring-up.
  ReturnZero,
};

// Identifies one unresolved import. Must live as long as the process (the
// stubs hold its address).
struct ImportSite {
  std::string dll;
  std::string symbol;
  UnimplementedPolicy policy = UnimplementedPolicy::Trap;
  std::atomic<u64> calls{0};
};

inline constexpr usize kThunkSize = 32;

enum class Errc : u8 { Alloc, Full, Protect, Flush };
struct Error {
  Errc code;
  u32 os = 0;  // GetLastError where there is one
};
template <class T = void>
using Res = std::expected<T, Error>;
[[nodiscard]] std::string_view errc_text(Errc code) noexcept;

namespace detail {
// FlushInstructionCache's result for the sealed block: 0 is an error (upstream larp #5676), `os` its GetLastError.
[[nodiscard]] inline Res<> check_instruction_cache_flush(i32 result, u32 os) noexcept {
  if (result == 0) return std::unexpected(Error{Errc::Flush, os});
  return {};
}
}  // namespace detail

// Executable memory holding one stub per unresolved import.
class ThunkBlock {
 public:
  // Reserves room for `count` stubs (writable until seal). Rust's `new`.
  [[nodiscard]] static Res<ThunkBlock> create(usize count) noexcept;
  // Emits a stub for `site` and returns its address.
  [[nodiscard]] Res<uptr> emit(ImportSite& site) noexcept;
  // Makes the block read+execute. The block is intentionally leaked: title
  // code may hold these addresses for the life of the process.
  [[nodiscard]] Res<> seal() && noexcept;

  ThunkBlock(ThunkBlock&&) noexcept = default;
  ThunkBlock& operator=(ThunkBlock&&) noexcept = default;
  ThunkBlock(const ThunkBlock&) = delete;
  ThunkBlock& operator=(const ThunkBlock&) = delete;

 private:
  ThunkBlock() noexcept = default;
  u8* base_ = nullptr;
  usize len_ = 0;
  usize used_ = 0;
};

}  // namespace larp::thunks

// What every stub jumps to (Microsoft x64 ABI: the site in RCX, the result
// in RAX, the title's return address on the stack).
extern "C" larp::u64 unimplemented_import(larp::thunks::ImportSite* site) noexcept;
