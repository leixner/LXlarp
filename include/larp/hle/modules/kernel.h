// Overrides of shared Windows APIs whose console meaning differs (port of
// larp-hle modules/kernel.rs).
//
// Only the differences live here; everything else passes through to the
// host (see HostPolicy).
#pragma once

#include <span>
#include <string>

#include "larp/core/base.h"
#include "larp/core/platform.h"
#include "larp/hle/registry.h"

namespace larp::hle::kernel {

// `GetModuleHandleW(NULL)` must return the title's image, not our exe; title
// images and our console modules are found by name.
void* GetModuleHandleW(const wchar_t* name);
void* GetModuleHandleA(const char* name);

// A title image's path is its original file, not our cache copy; `NULL`
// means the title's exe.
u32 GetModuleFileNameW(void* handle, wchar_t* out, u32 size);
u32 GetModuleFileNameA(void* handle, char* out, u32 size);

// Console-only DLLs we implement load as a pseudo handle (titles load
// `xgameruntime.dll` this way), the title's DLLs as the images we map (on
// first use if nothing imports them); anything else loads on the host.
void* LoadLibraryExA(const char* name, void* file, u32 flags);
void* LoadLibraryExW(const wchar_t* name, void* file, u32 flags);
void* LoadLibraryA(const char* name);
void* LoadLibraryW(const wchar_t* name);

// Looks up our implementations behind a pseudo handle; real modules go to
// the host (after our overrides of them).
void* GetProcAddress(void* handle, const char* name);

// Our pseudo modules and the title's images stay loaded: `LoadLibrary` took
// no reference on them, so the host's count must not drop.
i32 FreeLibrary(void* handle);

// Title images hear of thread starts and ends from us, not from the Windows
// loader (threads::disable_thread_calls).
i32 DisableThreadLibraryCalls(void* handle);

// Title debug output goes to our log (no debugger needs to be attached).
void OutputDebugStringA(const char* text);
void OutputDebugStringW(const wchar_t* text);

// The CRT's `exit`, through which the title's entry point returns: logs the
// code and the caller, then exits on the host.
[[noreturn]] void exit(i32 code);
// The CRT's `abort` (also reached from `terminate`): logged like exit.
[[noreturn]] void abort();
// The CRT's `terminate` and the STL's invalid-argument exit: logged, then
// the host's `abort`.
[[noreturn]] void terminate();
[[noreturn]] void _invalid_parameter_noinfo_noreturn();

// See exit; only the current process is logged.
i32 TerminateProcess(void* process, u32 code);

// The title's unhandled-exception filter. Ours stands in front of it and
// reports the crash first; the title still gets its own back.
uptr SetUnhandledExceptionFilter(uptr filter);

// `int* __p___argc()` / `char*** __p___argv()`: the title's arguments
// (set_title_args), else the host C runtime's.
int* __p___argc();
char*** __p___argv();

// `_register_thread_local_exe_atexit_callback`: taken here and not handed to
// the host's C runtime, which keeps a single callback for the process and
// ends the process at a second. The title's is not called: it would run at
// the title's return from `main`, where the process ends.
void _register_thread_local_exe_atexit_callback(uptr callback);

// Logs where the host C runtime's `abort` was called from: an exit with code
// 3 that the title's own hooks above never see, from inside a host DLL the
// title passes through to or from ours. The handler returns, and the abort
// goes on.
void report_host_aborts();

// The title's executable and the arguments given for it. Set once, before
// the title starts; without it the title reads ours from the host's C
// runtime, where its first argument is our subcommand.
void set_title_args(const Path& exe, std::span<const std::string> args);

#if defined(LARP_DIAGNOSTICS)
// The return addresses above the caller, as `module+rva`, for logs.
[[nodiscard]] std::string callers();
#endif

[[nodiscard]] HleModule module();

namespace detail {
// A path for an `A` API in `code_page` (the ANSI one for GetModuleFileNameA, upstream larp #5648); empty when it
// cannot be converted.
[[nodiscard]] std::string wide_to_code_page(std::wstring_view text, u32 code_page);
}  // namespace detail

}  // namespace larp::hle::kernel
