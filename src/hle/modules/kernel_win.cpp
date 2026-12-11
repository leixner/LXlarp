// Overrides of shared Windows APIs whose console meaning differs (port of
// larp-hle modules/kernel.rs).
#include "larp/hle/modules/kernel.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <format>
#include <initializer_list>
#include <mutex>
#include <optional>
#include <string_view>
#include <vector>

#include <windows.h>

#include "larp/core/log.h"
#include "larp/hle/host.h"
#include "larp/hle/runtime.h"
#include "larp/hle/modules/gameinput.h"
#include "larp/loader/crash.h"
#include "larp/loader/threads.h"

#if defined(_MSC_VER)
#define LARP_HLE_NOINLINE __declspec(noinline)
#else
#define LARP_HLE_NOINLINE [[gnu::noinline]]
#endif

// Host functions are always called as `::Name`: inside this namespace the
// bare names are the title's overrides.
namespace larp::hle::kernel {

namespace {

constexpr u32 kErrorInsufficientBuffer = 122;
constexpr u32 kErrorModNotFound = 126;
constexpr u32 kErrorProcNotFound = 127;

bool is_space(char c) noexcept {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

std::string_view trim_end(std::string_view text) noexcept {
  while (!text.empty() && is_space(text.back())) text.remove_suffix(1);
  return text;
}

std::string_view trim(std::string_view text) noexcept {
  text = trim_end(text);
  while (!text.empty() && is_space(text.front())) text.remove_prefix(1);
  return text;
}

// A NUL-terminated wide string from the title, as UTF-8.
std::string wide_text(const wchar_t* text) { return crash::detail::utf8(std::wstring_view(text)); }

// One record of `site`: `head`, then `text` under `name`. A text argument
// holds kMaxText bytes, so a longer text goes over several arguments
// (continuations are named "+"). Returns what did not fit the record.
std::string_view emit_text(LogSite& site, std::initializer_list<LogArg> head, const char* name,
                           std::string_view text) noexcept {
  if (!log_pass(site)) return {};
  std::array<LogArg, kMaxArgs> args;
  usize n = 0;
  for (const LogArg& a : head) {
    if (n + 1 < args.size()) args[n++] = a;
  }
  const char* piece_name = name;
  do {
    const std::string_view piece = text.substr(0, kMaxText);
    text.remove_prefix(piece.size());
    args[n++] = log_arg(piece_name, piece);
    piece_name = "+";
  } while (!text.empty() && n < args.size());
  log_emit(site, std::span<const LogArg>(args.data(), n));
  return text;
}

// A line of the title's debug output, whole (over several records if long).
void log_title_output(std::string_view text) noexcept {
  static LogSite site{"title", "debug output", Level::Info, 20, 0};
  do {
    text = emit_text(site, {}, "text", text);
  } while (!text.empty());
}

// The return addresses from frame `skip` up, as `module+rva`.
LARP_HLE_NOINLINE std::string callers_from(u32 skip) {
  void* frames[12] = {};
  const USHORT n = ::RtlCaptureStackBackTrace(skip, static_cast<DWORD>(std::size(frames)), frames, nullptr);
  std::string out;
  for (usize i = 0; i < n; ++i) {
    if (i != 0) out += " < ";
    out += crash::locate(reinterpret_cast<uptr>(frames[i]));
  }
  return out;
}

// Frames 0 and 1 are callers_from and the export that asked: the title's
// frames start at 2.
constexpr u32 kAboveExport = 2;

// The pseudo handle of one of our modules: its address, never a real image.
void* handle_of(const HleModule& m) noexcept { return const_cast<void*>(static_cast<const void*>(&m)); }

const HleModule* pseudo_module(const void* handle) noexcept {
  for (const HleModule& m : registry()) {
    if (static_cast<const void*>(&m) == handle) return &m;
  }
  return nullptr;
}

void* main_image_handle() noexcept { return reinterpret_cast<void*>(runtime::main_image().value_or(0)); }

std::optional<Path> title_path(void* handle) {
  uptr base = reinterpret_cast<uptr>(handle);
  if (handle == nullptr) {
    const std::optional<uptr> main = runtime::main_image();
    if (!main) return std::nullopt;
    base = *main;
  }
  return runtime::image_path(base);
}

// `GetModuleFileName`'s contract: copy with a NUL; if it does not fit,
// truncate to the buffer, report `ERROR_INSUFFICIENT_BUFFER` and return the
// buffer size.
template <class T>
u32 copy_truncated(std::basic_string_view<T> text, T* out, u32 size) noexcept {
  if (size == 0) {
    ::SetLastError(kErrorInsufficientBuffer);
    return 0;
  }
  const usize room = size - 1;
  const usize n = std::min(text.size(), room);
  if (n != 0) std::memcpy(out, text.data(), n * sizeof(T));
  out[n] = T{};
  if (n < text.size()) {
    ::SetLastError(kErrorInsufficientBuffer);
    return size;
  }
  return static_cast<u32>(n);
}

// False for loads as data or resources (`DONT_RESOLVE_DLL_REFERENCES`,
// `LOAD_LIBRARY_AS_DATAFILE(_EXCLUSIVE)`, `AS_IMAGE_RESOURCE`): those run no
// code, so a title DLL we have not mapped can go to the host.
bool runs_code(u32 flags) noexcept { return (flags & (0x1 | 0x2 | 0x20 | 0x40)) == 0; }

// Logs a DLL name the title is refused, once.
void refuse(std::string_view file) {
  struct Refused {
    std::mutex lock;
    std::vector<std::string> names;
  };
  static Refused* const refused = new Refused;
  const std::string lower = hle::detail::ascii_lower(file);
  const std::scoped_lock lock(refused->lock);
  if (std::find(refused->names.begin(), refused->names.end(), lower) != refused->names.end()) return;
  LARP_LOG(Warn, "hle.kernel", "host DLL: outside the host policy, refused", log_arg("dll", lower));
  refused->names.push_back(lower);
}

// The title's images and our console modules by name; nullopt leaves the
// name to the host, which only DLLs HostPolicy passes through get (as at
// import binding); others fail (a null handle). With `load`, a title DLL
// not mapped yet is mapped now.
std::optional<void*> find_module(std::string_view path, bool load) {
  const usize slash = path.find_last_of("\\/");
  std::string file(slash == std::string_view::npos ? path : path.substr(slash + 1));
  // As the Windows loader does, a name without extension means a DLL.
  if (file.find('.') == std::string::npos) file += ".dll";
  // Loads go through the title DLL loader first: it waits for a DLL that
  // another thread is still initialising, as the Windows loader lock does.
  if (load) {
    const runtime::TitleDllResult mapped = runtime::load_title_dll(file);
    if (!mapped) {
      // Not the host: it would load the unpatched DLL from the title's folder.
      LARP_LOG(Error, "hle.kernel", "title DLL: mapping failed", log_arg("dll", file),
               log_arg("error", mapped.error()));
      ::SetLastError(kErrorModNotFound);
      return std::optional<void*>(nullptr);
    }
    if (*mapped) return reinterpret_cast<void*>(**mapped);
  }
  if (const std::optional<uptr> base = runtime::image_named(file)) return reinterpret_cast<void*>(*base);
  // DLLs the host has too are real host modules, whatever `--strict` says.
  static const HostPolicy* const policy = new HostPolicy;
  const bool host_dll = policy->allows(file);
  if (!host_dll) {
    for (const HleModule& m : registry()) {
      if (!m.serves(file)) continue;
      if (load) LARP_LOG(Debug, "hle.kernel", "pseudo module: loaded", log_arg("dll", file));
      return handle_of(m);
    }
  }
  if (host_dll) return std::nullopt;
  // Any other host DLL (wininet, urlmon, ...) is beyond what we guard, and
  // the console does not have it.
  refuse(file);
  ::SetLastError(kErrorModNotFound);
  return std::optional<void*>(nullptr);
}

// What a host module's `name` (or ordinal) is bound to at import binding
// when we override it: a title that looks a function up by name must not get
// past our overrides (the network guard, path rewriting).
std::optional<void*> host_override(void* handle, const char* name) {
  if (handle == nullptr || runtime::image_path(reinterpret_cast<uptr>(handle))) return std::nullopt;
  const uptr raw = reinterpret_cast<uptr>(name);
  const std::string symbol = raw < 0x1'0000 ? std::format("#{}", raw) : std::string(name);
  wchar_t wide[260] = {};
  const usize len = ::GetModuleFileNameW(static_cast<HMODULE>(handle), wide, static_cast<DWORD>(std::size(wide)));
  const std::string path = crash::detail::utf8(std::wstring_view(wide, std::min(len, std::size(wide))));
  const usize slash = path.rfind('\\');
  const std::string_view file =
      slash == std::string::npos ? std::string_view(path) : std::string_view(path).substr(slash + 1);
  const std::optional<uptr> address = lookup(file, symbol);
  if (!address) return std::nullopt;
  return reinterpret_cast<void*>(*address);
}

std::atomic<uptr> g_title_filter{0};

LONG WINAPI report_unhandled(EXCEPTION_POINTERS* info) {
  crash::report_unhandled(info);
  const uptr filter = g_title_filter.load(std::memory_order_acquire);
  if (filter == 0) return EXCEPTION_CONTINUE_SEARCH;
  // The title registered this filter.
  return reinterpret_cast<LPTOP_LEVEL_EXCEPTION_FILTER>(filter)(info);
}

// The calling thread's description, if it has one.
std::string thread_name() {
  using Describe = HRESULT(WINAPI*)(HANDLE, PWSTR*);
  const HMODULE kernel32 = ::GetModuleHandleW(L"kernel32.dll");
  const Describe describe =
      kernel32 ? reinterpret_cast<Describe>(::GetProcAddress(kernel32, "GetThreadDescription")) : nullptr;
  std::string name;
  PWSTR wide = nullptr;
  if (describe != nullptr && SUCCEEDED(describe(::GetCurrentThread(), &wide)) && wide != nullptr) {
    name = crash::detail::utf8(std::wstring_view(wide));
    ::LocalFree(wide);
  }
  if (name.empty()) name = "unnamed";
  return name;
}

void __cdecl on_abort(int) {
  void* frames[40] = {};
  const USHORT n = ::RtlCaptureStackBackTrace(0, static_cast<DWORD>(std::size(frames)), frames, nullptr);
  std::string stack;
  for (usize i = 0; i < n; ++i) {
    if (i != 0) stack += " < ";
    stack += crash::locate(reinterpret_cast<uptr>(frames[i]));
  }
  crash::log_crash(std::format("host abort (the process exits with code 3) on thread {} ({}): {}",
                               ::GetCurrentThreadId(), thread_name(), stack));
}

// The title's `main` arguments: the count and the vector the C runtime's
// `__argc` and `__argv` would hold in a process of the title's own.
struct TitleArgs {
  int* argc;
  char*** argv;
};

std::atomic<const TitleArgs*> g_title_args{nullptr};

}  // namespace

void* GetModuleHandleW(const wchar_t* name) {
  if (name == nullptr) return main_image_handle();
  if (const std::optional<void*> found = find_module(wide_text(name), false)) return *found;
  return ::GetModuleHandleW(name);
}

void* GetModuleHandleA(const char* name) {
  if (name == nullptr) return main_image_handle();
  if (const std::optional<void*> found = find_module(name, false)) return *found;
  return ::GetModuleHandleA(name);
}

u32 GetModuleFileNameW(void* handle, wchar_t* out, u32 size) {
  const std::optional<Path> path = title_path(handle);
  if (!path) return ::GetModuleFileNameW(static_cast<HMODULE>(handle), out, size);
  return copy_truncated(std::wstring_view(path->native()), out, size);
}

u32 GetModuleFileNameA(void* handle, char* out, u32 size) {
  const std::optional<Path> path = title_path(handle);
  if (!path) return ::GetModuleFileNameA(static_cast<HMODULE>(handle), out, size);
  // In the ANSI code page, as Windows gives an `A` API (upstream #5648).
  const std::string text = detail::wide_to_code_page(path->native(), CP_ACP);
  return copy_truncated(std::string_view(text), out, size);
}

void* LoadLibraryExA(const char* name, void* file, u32 flags) {
  if (name != nullptr) {
    if (const std::optional<void*> found = find_module(name, runs_code(flags))) return *found;
  }
  return ::LoadLibraryExA(name, static_cast<HANDLE>(file), flags);
}

void* LoadLibraryExW(const wchar_t* name, void* file, u32 flags) {
  if (name != nullptr) {
    if (const std::optional<void*> found = find_module(wide_text(name), runs_code(flags))) return *found;
  }
  return ::LoadLibraryExW(name, static_cast<HANDLE>(file), flags);
}

void* LoadLibraryA(const char* name) { return LoadLibraryExA(name, nullptr, 0); }

void* LoadLibraryW(const wchar_t* name) { return LoadLibraryExW(name, nullptr, 0); }

void* GetProcAddress(void* handle, const char* name) {
  // `NULL` is the process's exe, which for the title is its own image.
  if (handle == nullptr) handle = main_image_handle();
  const HleModule* const m = pseudo_module(handle);
  if (m == nullptr) {
    if (const std::optional<void*> ours = host_override(handle, name)) return *ours;
    return reinterpret_cast<void*>(::GetProcAddress(static_cast<HMODULE>(handle), name));
  }
  // Values below 0x10000 are ordinals; we export by name only. A miss fails
  // as the host's does, with the last error set.
  const uptr raw = reinterpret_cast<uptr>(name);
  if (raw < 0x1'0000) {
    LARP_LOG(Warn, "hle.kernel", "GetProcAddress: by ordinal, not supported", log_arg("module", m->name),
             log_arg("ordinal", raw));
    ::SetLastError(kErrorProcNotFound);
    return nullptr;
  }
  const std::string_view wanted(name);
  for (const HleExport& e : m->exports) {
    if (e.name == wanted) return reinterpret_cast<void*>(e.address);
  }
  LARP_LOG(Warn, "hle.kernel", "GetProcAddress: not implemented", log_arg("module", m->name),
           log_arg("name", wanted));
  ::SetLastError(kErrorProcNotFound);
  return nullptr;
}

i32 FreeLibrary(void* handle) {
  if (pseudo_module(handle) != nullptr || runtime::image_path(reinterpret_cast<uptr>(handle))) return 1;
  return ::FreeLibrary(static_cast<HMODULE>(handle));
}

i32 DisableThreadLibraryCalls(void* handle) {
  if (const std::optional<bool> done = threads::disable_thread_calls(reinterpret_cast<uptr>(handle))) {
    return *done ? 1 : 0;
  }
  return ::DisableThreadLibraryCalls(static_cast<HMODULE>(handle));
}

void OutputDebugStringA(const char* text) {
  if (text == nullptr) return;
  const std::string_view line(text);
  crash::note_title_output(trim(line));
  log_title_output(trim_end(line));
}

void OutputDebugStringW(const wchar_t* text) {
  if (text == nullptr) return;
  const std::string line = wide_text(text);
  crash::note_title_output(trim(line));
  log_title_output(trim_end(line));
}

void exit(i32 code) {
  {
    static LogSite site{"hle.kernel", "title: exits", Level::Info, 20, 5};
    const std::string from = callers_from(kAboveExport);
    emit_text(site, {log_arg("code", code)}, "from", from);
  }
  gameinput::shutdown();
  ::exit(code);
}

void abort() {
  {
    static LogSite site{"hle.kernel", "title: aborts", Level::Error, 20, 5};
    const std::string from = callers_from(kAboveExport);
    emit_text(site, {}, "from", from);
  }
  gameinput::shutdown();
  ::abort();
}

void terminate() {
  {
    static LogSite site{"hle.kernel", "title: calls terminate", Level::Error, 20, 5};
    const std::string from = callers_from(kAboveExport);
    emit_text(site, {}, "from", from);
  }
  gameinput::shutdown();
  ::abort();
}

void _invalid_parameter_noinfo_noreturn() {
  {
    static LogSite site{"hle.kernel", "title: passed an invalid parameter", Level::Error, 20, 5};
    const std::string from = callers_from(kAboveExport);
    emit_text(site, {}, "from", from);
  }
  ::abort();
}

i32 TerminateProcess(void* process, u32 code) {
  if (reinterpret_cast<uptr>(process) == ~uptr{0}) {
    static LogSite site{"hle.kernel", "title: terminates the process", Level::Info, 20, 5};
    const std::string from = callers_from(kAboveExport);
    emit_text(site, {log_arg("code", code)}, "from", from);
    gameinput::shutdown();
  }
  return ::TerminateProcess(static_cast<HANDLE>(process), code);
}

uptr SetUnhandledExceptionFilter(uptr filter) {
  ::SetUnhandledExceptionFilter(&report_unhandled);
  return g_title_filter.exchange(filter, std::memory_order_acq_rel);
}

void report_host_aborts() { ::signal(SIGABRT, &on_abort); }

void set_title_args(const Path& exe, std::span<const std::string> args) {
  // Everything here lives for the rest of the process, as the C runtime's does.
  std::vector<char*> strings;
  const auto keep = [&strings](const std::string& arg) {
    if (arg.find('\0') != std::string::npos) return;  // cannot be a C string
    char* const copy = new char[arg.size() + 1];
    std::memcpy(copy, arg.c_str(), arg.size() + 1);
    strings.push_back(copy);
  };
  keep(crash::detail::utf8(exe.native()));
  for (const std::string& arg : args) keep(arg);

  int* const argc = new int(static_cast<int>(strings.size()));
  // The vector ends with a null pointer, as the C runtime's does.
  char** const vector = new char*[strings.size() + 1];
  for (usize i = 0; i < strings.size(); ++i) vector[i] = strings[i];
  vector[strings.size()] = nullptr;
  char*** const argv = new char**(vector);

  const TitleArgs* const mine = new TitleArgs{argc, argv};
  const TitleArgs* expected = nullptr;
  // Set once; a later call's are left unused.
  (void)g_title_args.compare_exchange_strong(expected, mine, std::memory_order_acq_rel);
}

int* __p___argc() {
  if (const TitleArgs* const args = g_title_args.load(std::memory_order_acquire)) return args->argc;
  return LARP_HLE_HOST("ucrtbase.dll", "__p___argc", int*())();
}

char*** __p___argv() {
  if (const TitleArgs* const args = g_title_args.load(std::memory_order_acquire)) return args->argv;
  return LARP_HLE_HOST("ucrtbase.dll", "__p___argv", char***())();
}

void _register_thread_local_exe_atexit_callback(uptr) {}

#if defined(LARP_DIAGNOSTICS)
LARP_HLE_NOINLINE std::string callers() {
  // One frame more than the exports skip: this function's own.
  return callers_from(kAboveExport + 1);
}
#endif

HleModule module() {
  static constexpr std::string_view kDlls[] = {
      "kernel32.dll",
      "kernelbase.dll",
      "api-ms-win-core-libraryloader-*",
      "api-ms-win-core-processthreads-*",
      "api-ms-win-core-debug-*",
      "api-ms-win-core-errorhandling-*",
      "api-ms-win-crt-runtime-*",
  };
  return HleModule{
      "kernel",
      kDlls,
      {
          LARP_HLE_EXPORT(GetModuleHandleW),
          LARP_HLE_EXPORT(GetModuleHandleA),
          LARP_HLE_EXPORT(GetModuleFileNameW),
          LARP_HLE_EXPORT(GetModuleFileNameA),
          LARP_HLE_EXPORT(LoadLibraryExA),
          LARP_HLE_EXPORT(LoadLibraryExW),
          LARP_HLE_EXPORT(LoadLibraryA),
          LARP_HLE_EXPORT(LoadLibraryW),
          LARP_HLE_EXPORT(GetProcAddress),
          LARP_HLE_EXPORT(FreeLibrary),
          LARP_HLE_EXPORT(DisableThreadLibraryCalls),
          LARP_HLE_EXPORT(OutputDebugStringA),
          LARP_HLE_EXPORT(OutputDebugStringW),
          LARP_HLE_EXPORT(exit),
          LARP_HLE_EXPORT(abort),
          LARP_HLE_EXPORT(terminate),
          LARP_HLE_EXPORT(_invalid_parameter_noinfo_noreturn),
          LARP_HLE_EXPORT(TerminateProcess),
          LARP_HLE_EXPORT(SetUnhandledExceptionFilter),
          LARP_HLE_EXPORT(__p___argc),
          LARP_HLE_EXPORT(__p___argv),
          LARP_HLE_EXPORT(_register_thread_local_exe_atexit_callback),
      },
  };
}

namespace detail {

std::string wide_to_code_page(std::wstring_view text, u32 code_page) {
  if (text.empty() || text.size() > static_cast<usize>(INT_MAX)) return {};
  const int wide_len = static_cast<int>(text.size());
  const int len = ::WideCharToMultiByte(code_page, 0, text.data(), wide_len, nullptr, 0, nullptr, nullptr);
  if (len <= 0) return {};
  std::string bytes(static_cast<usize>(len), '\0');
  const int written = ::WideCharToMultiByte(code_page, 0, text.data(), wide_len, bytes.data(), len, nullptr, nullptr);
  return written == len ? bytes : std::string{};
}

}  // namespace detail

}  // namespace larp::hle::kernel
