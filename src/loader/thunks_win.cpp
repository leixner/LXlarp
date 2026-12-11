#include "larp/loader/thunks.h"

#include <windows.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <format>
#include <utility>

#include "larp/core/log.h"
#include "larp/loader/crash.h"

extern "C" larp::u64 unimplemented_import(larp::thunks::ImportSite* site) noexcept {
  using larp::thunks::UnimplementedPolicy;
  const larp::u64 previous = site->calls.fetch_add(1, std::memory_order_relaxed);
  if (site->policy == UnimplementedPolicy::ReturnZero) {
    if (previous == 0) {
      // Once per import (the count above), so the site itself is not limited.
      LARP_LOG_RATE(Warn, 1, 0, "loader", "unimplemented import: called, returning 0",
                    ::larp::log_arg("dll", std::string_view(site->dll)),
                    ::larp::log_arg("symbol", std::string_view(site->symbol)));
    }
    return 0;
  }
  LARP_LOG_RATE(Error, 1, 0, "loader", "unimplemented import: called",
                ::larp::log_arg("dll", std::string_view(site->dll)),
                ::larp::log_arg("symbol", std::string_view(site->symbol)));
  // Into the crash log too: `abort` ends the process without running the
  // handlers that write it.
  larp::crash::log_crash(std::format("larp: unimplemented import {}!{} called", site->dll, site->symbol));
  // The log is queued: written out before the process ends.
  larp::log_flush();
  if (IsDebuggerPresent() != 0) DebugBreak();
  std::abort();
}

namespace larp::thunks {

std::string_view errc_text(Errc code) noexcept {
  switch (code) {
    case Errc::Alloc: return "VirtualAlloc for import stubs failed";
    case Errc::Full: return "import stub block is full";
    case Errc::Protect: return "VirtualProtect for import stubs failed";
    case Errc::Flush: return "FlushInstructionCache for import stubs failed";
  }
  return "?";
}

Res<ThunkBlock> ThunkBlock::create(usize count) noexcept {
  const usize len = static_cast<usize>(align_up(std::max<usize>(count, 1) * kThunkSize, 4096));
  // A fresh anonymous allocation; no existing memory is touched.
  void* base = VirtualAlloc(nullptr, len, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
  if (base == nullptr) return std::unexpected(Error{Errc::Alloc, static_cast<u32>(GetLastError())});
  ThunkBlock block;
  block.base_ = static_cast<u8*>(base);
  block.len_ = len;
  block.used_ = 0;
  return block;
}

Res<uptr> ThunkBlock::emit(ImportSite& site) noexcept {
  if (used_ + kThunkSize > len_) return std::unexpected(Error{Errc::Full});
  std::array<u8, kThunkSize> code;
  code.fill(0xCC);  // int3 padding
  code[0] = 0x48;
  code[1] = 0xB9;
  const u64 site_address = reinterpret_cast<uptr>(&site);
  std::memcpy(&code[2], &site_address, 8);
  code[10] = 0x48;
  code[11] = 0xB8;
  const u64 handler = reinterpret_cast<uptr>(&unimplemented_import);
  std::memcpy(&code[12], &handler, 8);
  code[20] = 0xFF;
  code[21] = 0xE0;
  // `used + kThunkSize <= len`, and the block is still writable.
  u8* at = base_ + used_;
  std::memcpy(at, code.data(), kThunkSize);
  used_ += kThunkSize;
  return reinterpret_cast<uptr>(at);
}

Res<> ThunkBlock::seal() && noexcept {
  DWORD old = 0;
  if (VirtualProtect(base_, len_, PAGE_EXECUTE_READ, &old) == 0) {
    return std::unexpected(Error{Errc::Protect, static_cast<u32>(GetLastError())});
  }
  const BOOL flushed = FlushInstructionCache(GetCurrentProcess(), base_, len_);
  return detail::check_instruction_cache_flush(flushed, flushed == 0 ? static_cast<u32>(GetLastError()) : 0);
}

}  // namespace larp::thunks
