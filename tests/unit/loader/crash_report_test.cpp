// crash_report.h: what a crash leaves behind. The pure parts are checked
// here; the crash file is checked on a child process (this program started
// again with LARP_TEST_CRASH set) that fails in a known way.
#include <windows.h>

#include <intrin.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "../../../apps/larp/crash_sites.h"
#include "check.h"
#include "larp/core/log.h"
#include "larp/core/log_ring.h"
#include "larp/ffi/rust_gpu.h"
#include "larp/loader/crash.h"
#include "larp/loader/crash_report.h"

using namespace larp;
namespace cd = larp::crash::detail;

namespace {

constexpr std::string_view kBuild = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

bool has(std::string_view text, std::string_view needle) { return text.find(needle) != std::string_view::npos; }

std::string read_all(const Path& p) {
  std::ifstream f(p, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

std::string rva_text(std::string_view module, u64 rva, usize room = 128) {
  std::string out(room, '\0');
  out.resize(crash::format_module_rva(out, module, rva));
  return out;
}

// An address inside the function that calls this.
__declspec(noinline) uptr address_in_caller() { return reinterpret_cast<uptr>(_ReturnAddress()); }
__declspec(noinline) uptr known_function() {
  volatile int keep = 1;  // a frame of its own, so the image has unwind data for it
  const uptr inside = address_in_caller();
  return keep != 0 ? inside : 0;
}

// The start of the function `address` is in, as an offset in this program.
std::optional<u32> start_of(uptr address) {
  DWORD64 image = 0;
  const PRUNTIME_FUNCTION entry = RtlLookupFunctionEntry(address, &image, nullptr);
  if (entry == nullptr || image != reinterpret_cast<uptr>(GetModuleHandleW(nullptr))) return std::nullopt;
  return entry->BeginAddress;
}

// An exception as the system hands one to the handler, raised nowhere:
// `code` at `address`, with this thread's registers.
struct Fake {
  EXCEPTION_RECORD record{};
  CONTEXT context{};
  EXCEPTION_POINTERS pointers{};

  Fake(u32 code, uptr address) {
    RtlCaptureContext(&context);
    context.Rip = address;
    // `address` belongs to another function than the captured stack frame: leaving Rsp inside this thread's stack
    // makes RtlVirtualUnwind mis-unwind into the caller's locals (e.g. picking up `here` on Debug stacks as a fake
    // return address and matching `tests.trap` in `past_trap`). Zeroing Rsp stops the walk after frame #0.
    context.Rsp = 0;
    record.ExceptionCode = code;
    record.ExceptionAddress = reinterpret_cast<void*>(address);
    pointers.ExceptionRecord = &record;
    pointers.ContextRecord = &context;
  }
};

// What the handler prints for `fake`.
std::string handled(Fake& fake) {
  std::string out;
  cd::capture_reports(&out);
  const long r = cd::handler(&fake.pointers);
  cd::capture_reports(nullptr);
  CHECK(r == EXCEPTION_CONTINUE_SEARCH);
  return out;
}

// This program's file name (`larp_unit.exe`).
std::string exe_name() {
  wchar_t path[1024];
  const DWORD n = GetModuleFileNameW(nullptr, path, static_cast<DWORD>(std::size(path)));
  return cd::utf8(Path(std::wstring(path, n)).filename().native());
}

Path fresh_dir(std::string_view name) {
  const Path dir = check::work_dir() / name;  // in the build folder
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  std::filesystem::create_directories(dir, ec);
  return dir;
}

// The one `crash-*.txt` of `dir`.
std::optional<Path> crash_file_in(const Path& dir) {
  std::optional<Path> found;
  std::error_code ec;
  for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
    const std::wstring name = entry.path().filename().native();
    if (name.starts_with(L"crash-") && name.ends_with(L".txt")) {
      if (found) return std::nullopt;  // more than one
      found = entry.path();
    }
  }
  return found;
}

// Starts this program again as the child that fails as `kind` says, its
// stderr in `dir`\stderr.txt; returns its exit code.
std::optional<u32> run_child(const wchar_t* kind, const Path& dir, bool minidump) {
  wchar_t exe[1024];
  const DWORD n = GetModuleFileNameW(nullptr, exe, static_cast<DWORD>(std::size(exe)));
  if (n == 0 || n >= std::size(exe)) return std::nullopt;
  SetEnvironmentVariableW(L"LARP_TEST_CRASH", kind);
  SetEnvironmentVariableW(L"LARP_TEST_CRASH_DIR", dir.c_str());
  SetEnvironmentVariableW(L"LARP_MINIDUMP", minidump ? L"1" : nullptr);
  SECURITY_ATTRIBUTES inherit{sizeof inherit, nullptr, TRUE};
  const HANDLE err = CreateFileW((dir / "stderr.txt").c_str(), GENERIC_WRITE, FILE_SHARE_READ, &inherit, CREATE_ALWAYS,
                                 FILE_ATTRIBUTE_NORMAL, nullptr);
  const HANDLE nul = CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &inherit, OPEN_EXISTING, 0,
                                 nullptr);
  STARTUPINFOW start{};
  start.cb = sizeof start;
  start.dwFlags = STARTF_USESTDHANDLES;
  start.hStdOutput = nul;
  start.hStdError = err;
  std::wstring command = L"\"" + std::wstring(exe, n) + L"\" crash_child_process";
  PROCESS_INFORMATION child{};
  const BOOL made =
      CreateProcessW(exe, command.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, nullptr, &start, &child);
  SetEnvironmentVariableW(L"LARP_TEST_CRASH", nullptr);
  SetEnvironmentVariableW(L"LARP_TEST_CRASH_DIR", nullptr);
  SetEnvironmentVariableW(L"LARP_MINIDUMP", nullptr);
  CloseHandle(err);
  CloseHandle(nul);
  if (made == 0) return std::nullopt;
  DWORD code = 0;
  const bool ended = WaitForSingleObject(child.hProcess, 60'000) == WAIT_OBJECT_0;
  if (!ended) TerminateProcess(child.hProcess, 99);
  GetExitCodeProcess(child.hProcess, &code);
  CloseHandle(child.hThread);
  CloseHandle(child.hProcess);
  if (!ended) return std::nullopt;
  return code;
}

// A breakpoint a handler of the title's own takes to end the process with,
// as its crash reporter may: the unhandled-exception filter is never asked.
int end_with(DWORD code) {
  TerminateProcess(GetCurrentProcess(), code);
  return EXCEPTION_EXECUTE_HANDLER;
}
__declspec(noinline) void breakpoint_taken_by_a_handler() {
  __try {
    DebugBreak();
  } __except (end_with(GetExceptionCode())) {
  }
}

__declspec(noinline) void write_to_nothing() { *reinterpret_cast<volatile int*>(uptr{0x10}) = 1; }

// Code without unwind data that calls `rcx` from a frame of its own, as a
// hook's thunk does: `sub rsp, 28h; xor eax, eax; mov [rsp..rsp+20h], rax;
// call rcx; add rsp, 28h; ret`.
using Through = void (*)(void (*)());
Through code_without_unwind_data() {
  static constexpr u8 kCode[] = {0x48, 0x83, 0xEC, 0x28, 0x31, 0xC0, 0x48, 0x89, 0x04, 0x24, 0x48, 0x89, 0x44,
                                 0x24, 0x08, 0x48, 0x89, 0x44, 0x24, 0x10, 0x48, 0x89, 0x44, 0x24, 0x18, 0x48,
                                 0x89, 0x44, 0x24, 0x20, 0xFF, 0xD1, 0x48, 0x83, 0xC4, 0x28, 0xC3};
  void* const page = VirtualAlloc(nullptr, 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
  if (page == nullptr) return nullptr;
  std::memcpy(page, kCode, sizeof kCode);
  DWORD was = 0;
  VirtualProtect(page, 4096, PAGE_EXECUTE_READ, &was);
  FlushInstructionCache(GetCurrentProcess(), page, sizeof kCode);
  return reinterpret_cast<Through>(page);
}

// The child's stand-in for the console's `T:` drive: LARP_TEST_CRASH_DIR\temp.
std::optional<std::wstring> test_translate(std::wstring_view path) {
  if (path.size() < 3 || (path[0] != L't' && path[0] != L'T') || path[1] != L':') return std::nullopt;
  wchar_t dir[1024];
  const DWORD n = GetEnvironmentVariableW(L"LARP_TEST_CRASH_DIR", dir, static_cast<DWORD>(std::size(dir)));
  if (n == 0 || n >= std::size(dir)) return std::nullopt;
  return std::wstring(dir, n) + L"\\temp" + std::wstring(path.substr(2));
}

}  // namespace

TEST(crash_report_exception_classification) {
  using crash::Severity;
  // crash.rs's FATAL list: printed as they happen.
  for (const u32 code : {0xC0000005u, 0xC000001Du, 0xC0000096u, 0xC0000094u, 0xC00000FDu, 0x80000003u})
    CHECK(crash::classify(code) == Severity::FirstChance);
  // The process ends without the unhandled filter.
  for (const u32 code : {0xC0000374u, 0xC0000409u, 0xC0000602u}) CHECK(crash::classify(code) == Severity::Fatal);
  // Raised on purpose and handled: debug output (narrow, wide), a C++
  // throw, a guard page, a thread's name, a single step, Ctrl+C.
  for (const u32 code : {0x40010006u, 0x4001000Au, 0xE06D7363u, 0x80000001u, 0x406D1388u, 0x80000004u, 0x40010005u, 0u})
    CHECK(crash::classify(code) == Severity::Quiet);

  CHECK(crash::code_name(0xC0000005) == "EXCEPTION_ACCESS_VIOLATION");
  CHECK(crash::code_name(0x80000003) == "EXCEPTION_BREAKPOINT");
  CHECK(crash::code_name(0xC00000FD) == "EXCEPTION_STACK_OVERFLOW");
  CHECK(crash::code_name(0xC0000374) == "STATUS_HEAP_CORRUPTION");
  CHECK(crash::code_name(0xC0000409) == "STATUS_STACK_BUFFER_OVERRUN");
  CHECK(crash::code_name(0x887A0005) == "DXGI_ERROR_DEVICE_REMOVED");
  CHECK(crash::code_name(0x12345678).empty());
}

TEST(crash_report_handler_prints_only_what_may_be_fatal) {
  const uptr here = known_function();
  // Debug output and a C++ throw pass without a word.
  for (const u32 code : {0x40010006u, 0x4001000Au, 0xE06D7363u, 0x80000001u}) {
    Fake fake(code, here);
    CHECK(handled(fake).empty());
  }
  // A breakpoint is printed as it happens, in the release's form, with the
  // code's name and the thread.
  Fake fake(0x80000003, here);
  const std::string out = handled(fake);
  CHECK(out.starts_with("larp: first-chance exception 0x80000003 at "));
  CHECK(has(out, "  EXCEPTION_BREAKPOINT (a breakpoint"));
  CHECK(has(out, std::string("thread ") + std::to_string(GetCurrentThreadId())));
  CHECK(has(out, "  rax 0x"));
  CHECK(has(out, " r15 0x"));
  CHECK(has(out, "\n  #0  "));
}

TEST(crash_report_first_chance_written_early) {
  const uptr here = known_function();
  // A breakpoint is written in full as it is raised: nothing may ask us again.
  cd::reset_for_test();
  Fake fake(0x80000003, here);
  const std::string out = handled(fake);
  CHECK(out.starts_with("larp: first-chance exception 0x80000003 at "));
  CHECK(has(out, "\n  written in full as it was raised: a breakpoint is a title's assertion"));
  CHECK(has(out, "\nlarp crashed: EXCEPTION_BREAKPOINT in "));
  // No more than kEarlyReports of them a run.
  for (u32 i = 1; i < crash::detail::kEarlyReports; ++i) CHECK(cd::take_early_report());
  CHECK(!cd::take_early_report());
  Fake later(0x80000003, here);
  const std::string plain = handled(later);
  CHECK(plain.starts_with("larp: first-chance exception 0x80000003 at "));
  CHECK(!has(plain, "larp crashed:"));
  CHECK(!has(plain, "written in full"));
  cd::reset_for_test();
  CHECK(cd::take_early_report());
  cd::reset_for_test();

  // This thread's own stack has unwind data all the way: the search is whole.
  CONTEXT own{};
  RtlCaptureContext(&own);
  ULONG_PTR low = 0, high = 0;
  GetCurrentThreadStackLimits(&low, &high);
  CHECK(!cd::search_cut(own, low, high));
  CHECK(cd::early_reason(0xC0000005, own, low, high) == nullptr);
  CHECK(cd::early_reason(0x80000003, own, low, high) != nullptr);
  // A stack overflow is written at once too (and never walked).
  const char* const overflow = cd::early_reason(0xC00000FD, own, low, high);
  REQUIRE(overflow != nullptr);
  CHECK(has(overflow, "a stack overflow"));

  // A stack of our making: the top frame is in code without unwind data.
  const uptr bare = reinterpret_cast<uptr>(code_without_unwind_data());
  REQUIRE(bare != 0);
  alignas(16) u64 stack[8] = {};
  const uptr lo = reinterpret_cast<uptr>(&stack[0]), hi = reinterpret_cast<uptr>(&stack[8]);
  CONTEXT made{};
  made.Rip = bare;
  made.Rsp = lo;
  // It returns to nothing: a thread's start, the search is whole.
  CHECK(!cd::search_cut(made, lo, hi));
  // It returns into code without unwind data: a caller's frame the system cannot pass.
  stack[0] = bare + 30;
  CHECK(cd::search_cut(made, lo, hi));
  const char* const why = cd::early_reason(0xC0000005, made, lo, hi);
  REQUIRE(why != nullptr);
  CHECK(has(why, "has no unwind data"));
  // A stack pointer outside the stack ends the walk as not cut.
  made.Rsp = hi;
  CHECK(!cd::search_cut(made, lo, hi));

  // A panic's message from the Rust layer's log is told from its other lines.
  static_assert(ffi::rust_gpu::is_panic_line(0, "larp_gpu_ffi", "panic in the Rust GPU layer: panicked at x.rs:1:1"));
  static_assert(!ffi::rust_gpu::is_panic_line(1, "larp_gpu_ffi", "panic in the Rust GPU layer: x"));
  static_assert(!ffi::rust_gpu::is_panic_line(0, "larp_gpu::host", "panic in the Rust GPU layer: x"));
  static_assert(!ffi::rust_gpu::is_panic_line(0, "larp_gpu_ffi", "a panic in the Rust GPU layer: x"));
}

TEST(crash_report_module_and_rva) {
  CHECK(rva_text("ntdll.dll", 0xc9c5c) == "ntdll.dll+0xc9c5c");
  CHECK(rva_text("larp-image-b99f876b74d4a77f.dll", 0x247af2d) == "larp-image-b99f876b74d4a77f.dll+0x247af2d");
  CHECK(rva_text("a.exe", 0) == "a.exe+0x0");
  // No module: the bare address.
  CHECK(rva_text("", 0x7ffc12462305) == "0x7ffc12462305");
  CHECK(rva_text("m", 0xFFFF'FFFF'FFFF'FFFFull) == "m+0xffffffffffffffff");
  // Cut, never written past the buffer.
  CHECK(rva_text("kernel32.dll", 0x2dda7, 10) == "kernel32.d");
  CHECK(rva_text("x", 1, 0).empty());

  // An address of this program, and one of a system DLL.
  const uptr here = known_function();
  const uptr base = reinterpret_cast<uptr>(GetModuleHandleW(nullptr));
  wchar_t path[1024];
  const DWORD n = GetModuleFileNameW(nullptr, path, static_cast<DWORD>(std::size(path)));
  const std::string exe = cd::utf8(Path(std::wstring(path, n)).filename().native());
  CHECK(crash::locate(here) == rva_text(exe, here - base));
  const uptr sleep = reinterpret_cast<uptr>(GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "Sleep"));
  REQUIRE(sleep != 0);
  CHECK(has(crash::locate(sleep), ".dll+0x") || has(crash::locate(sleep), ".DLL+0x"));
  // Memory of no module.
  int local = 0;
  const uptr stack = reinterpret_cast<uptr>(&local);
  CHECK(crash::locate(stack) == rva_text("", stack));
}

TEST(crash_report_names_from_the_tables) {
  // The game tables give names: functions, and instructions inside them.
  const std::vector<crash::Site> sites = app::crash_sites::of_build(kBuild);
  CHECK(sites.size() > 100);
  usize functions = 0, inside = 0, traps = 0;
  for (const crash::Site& s : sites) {
    CHECK(s.rva != 0);
    if (s.kind == crash::SiteKind::Trap) {
      CHECK(s.name.starts_with("known cause: "));
      ++traps;
      continue;
    }
    CHECK(s.name.starts_with("hooks.") || s.name.starts_with("mips.") || s.name.starts_with("subrender."));
    functions += s.kind == crash::SiteKind::Function ? 1 : 0;
    inside += s.kind == crash::SiteKind::Site ? 1 : 0;
  }
  CHECK(functions > 40);
  CHECK(inside > 0);
  // The title's traps with a known cause, the UI pool's check among them.
  CHECK(traps == std::size(app::crash_sites::kKnownTraps));
  CHECK(std::ranges::any_of(sites, [](const crash::Site& s) {
    return s.rva == 0x247af2d && s.kind == crash::SiteKind::Trap && has(s.name, "UI pool");
  }));
  CHECK(app::crash_sites::of_build("00").empty());

  // A report names the function an address of the title's image is in.
  // This program stands in for the title's image.
  const uptr base = reinterpret_cast<uptr>(GetModuleHandleW(nullptr));
  const uptr here = known_function();
  const std::optional<u32> start = start_of(here);
  REQUIRE(start.has_value());
  crash::set_title_image(base);
  crash::set_known_sites({
      {*start, crash::SiteKind::Function, "tests.known_function"},
      // A number that is no function's start is dropped.
      {*start + 1, crash::SiteKind::Value, "tests.not_a_function"},
  });
  Fake fake(0x80000003, here);
  const std::string out = handled(fake);
  Fake elsewhere(0x80000003,
                 reinterpret_cast<uptr>(GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "BaseThreadInitThunk")));
  const std::string system = handled(elsewhere);
  // A trap names its own address, and no address after it.
  crash::set_known_sites({
      {*start, crash::SiteKind::Function, "tests.known_function"},
      {static_cast<u32>(here - base), crash::SiteKind::Trap, "known cause: tests.trap"},
  });
  const std::string at_trap = handled(fake);
  Fake past(0x80000003, here + 1);
  const std::string past_trap = handled(past);
  crash::set_known_sites({});
  crash::set_title_image(0);
  CHECK(has(at_trap, "  [title]  known cause: tests.trap\n"));
  CHECK(!has(past_trap, "tests.trap"));
  CHECK(has(past_trap, "  [title]  tests.known_function+0x"));
  CHECK(has(out, "  [title]  tests.known_function+0x"));
  CHECK(!has(out, "tests.not_a_function"));
  // A system DLL's frame gets the export its function starts at.
  CHECK(has(system, "  [system]  BaseThreadInitThunk+0x0\n"));
}

TEST(crash_report_title_reporter_lines) {
  constexpr std::string_view kParameter =
      "BacktraceBreakpad:c:\\code\\xbox\\breakpad\\src\\src\\common\\windows\\http_upload.cc:488:parameter `Game "
      "SKU`, value: `ROW`";
  constexpr std::string_view kContext =
      "BacktraceBreakpad:c:\\code\\xbox\\breakpad\\src\\src\\common\\windows\\http_upload.cc:505:Added file "
      "'crashcontext.log' (t:\\game_master-20261208-225132-72412.crash.log)";
  constexpr std::string_view kDump =
      "BacktraceBreakpad:c:\\code\\xbox\\breakpad\\src\\src\\common\\windows\\http_upload.cc:505:Added file "
      "'upload_file_minidump' (T:\\00000000-0000-0000-0000-000000000000.dmp)";
  CHECK(crash::is_title_reporter_line(kParameter));
  CHECK(crash::is_title_reporter_line(kContext));
  CHECK(crash::is_title_reporter_line("BacktraceBreakpad:"));
  // Anything else costs the one comparison and is no reporter line.
  CHECK(!crash::is_title_reporter_line(""));
  CHECK(!crash::is_title_reporter_line("BacktraceBreakpa"));
  CHECK(!crash::is_title_reporter_line("backtracebreakpad:x"));
  CHECK(!crash::is_title_reporter_line(" BacktraceBreakpad:x"));
  CHECK(!crash::is_title_reporter_line("[streaming] request of BacktraceBreakpad: none"));

  CHECK(!crash::title_reporter_file(kParameter).has_value());
  CHECK((crash::title_reporter_file(kContext) ==
        (crash::ReporterFile{"crashcontext.log", "t:\\game_master-20261208-225132-72412.crash.log"})));
  CHECK((crash::title_reporter_file(kDump) ==
        (crash::ReporterFile{"upload_file_minidump", "T:\\00000000-0000-0000-0000-000000000000.dmp"})));
  // Not a reporter line, or no whole name and path.
  CHECK(!crash::title_reporter_file("Added file 'a' (t:\\b)").has_value());
  CHECK(!crash::title_reporter_file("BacktraceBreakpad:x:1:Added file 'a").has_value());
  CHECK(!crash::title_reporter_file("BacktraceBreakpad:x:1:Added file 'a' (").has_value());
  // A path with brackets of its own ends at the last one.
  CHECK((crash::title_reporter_file("BacktraceBreakpad:x:1:Added file 'a' (t:\\b (1).log)") ==
        (crash::ReporterFile{"a", "t:\\b (1).log"})));
}

TEST(crash_report_gpu_lost_lines) {
  CHECK(crash::gpu_lost_line("larp: host GPU failure: host GPU device removed after a submission of 3 lists"));
  CHECK(crash::gpu_lost_line("... WARN larp_gpu::host: present failed hr=0x887A0005"));
  CHECK(crash::gpu_lost_line("ERROR larp_gpu::host: DXGI_ERROR_DEVICE_HUNG"));
  CHECK(crash::gpu_lost_line("the Device Reset by the driver"));
  // The start's lines about the same subject are not a loss.
  CHECK(!crash::gpu_lost_line("INFO larp_gpu::tdr: GPU timeout detection (TdrLevel, TdrDelay, TdrDdiDelay) level=default"));
  CHECK(!crash::gpu_lost_line("INFO larp_gpu::host: device-removed data on (LARP_D3D12_DRED): breadcrumbs and page faults"));
  CHECK(!crash::gpu_lost_line("INFO larp_gpu::host: host device: D3D12 device made"));
  CHECK(!crash::gpu_lost_line(""));
}

TEST(crash_report_file_name) {
  CHECK(crash::crash_file_name(2026, 12, 8, 22, 51, 32) == "crash-20261208-225132.txt");
  CHECK(crash::crash_file_name(2027, 1, 2, 3, 4, 5) == "crash-20270102-030405.txt");
}

// The child's part of the tests below: nothing in an ordinary run.
TEST(crash_child_process) {
  wchar_t kind_text[32] = {};
  const DWORD n = GetEnvironmentVariableW(L"LARP_TEST_CRASH", kind_text, static_cast<DWORD>(std::size(kind_text)));
  if (n == 0 || n >= std::size(kind_text)) return;
  const std::wstring_view kind(kind_text, n);
  wchar_t dir_text[1024];
  const DWORD dn = GetEnvironmentVariableW(L"LARP_TEST_CRASH_DIR", dir_text, static_cast<DWORD>(std::size(dir_text)));
  if (dn == 0 || dn >= std::size(dir_text)) ExitProcess(98);
  const Path dir(std::wstring(dir_text, dn));
  // No dialog of the system's when this process dies.
  SetErrorMode(SEM_NOGPFAULTERRORBOX | SEM_FAILCRITICALERRORS | SEM_NOOPENFILEERRORBOX);
  _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);

  crash::set_crash_dir(dir / "logs");
  crash::set_summary("build", "neo-test (abc1234), LarpCity Neo");
  crash::set_summary("resolution", "3440x1440");
  crash::set_summary("settings", "language=en, upscaler=dlss");
  crash::set_summary("resolution", "2560x1440");  // set again: the new value
  crash::set_path_translator(&test_translate);
  crash::log_crashes_to(dir / "crashes.log");
  crash::report_crashes();
  thread::set_name("title-main");

  // More lines than the ring holds, a card loss among the last ones.
  for (int i = 0; i < 400; ++i) log_text(Level::Info, "unit", "child line " + std::to_string(i));
  log_text(Level::Warn, "larp_gpu::host", "present failed: DXGI_ERROR_DEVICE_REMOVED (0x887A0005)");
  crash::note_title_output("[assert] the list's head is null");

  if (kind == L"av") {
    *reinterpret_cast<volatile int*>(uptr{0x10}) = 1;
  } else if (kind == L"breakpoint") {
    DebugBreak();
  } else if (kind == L"breakpoint-taken") {
    breakpoint_taken_by_a_handler();
  } else if (kind == L"av-cut") {
    if (const Through through = code_without_unwind_data()) through(&write_to_nothing);
  } else if (kind == L"gpu") {
    crash::log_crash("larp: host GPU failure: host GPU device removed while present waited for the card");
    TerminateProcess(GetCurrentProcess(), 0x887A0005);
  } else if (kind == L"reporter") {
    // The title's reporter runs without an exception having come by us.
    crash::note_title_output(
        "BacktraceBreakpad:c:\\code\\http_upload.cc:488:parameter `platform`, value: `scarlett`");
    crash::note_title_output(
        "BacktraceBreakpad:c:\\code\\http_upload.cc:505:Added file 'crashcontext.log' (t:\\game-1.crash.log)");
    crash::note_title_output(
        "BacktraceBreakpad:c:\\code\\http_upload.cc:505:Added file 'upload_file_minidump' (T:\\0.dmp)");
    log_flush();
    TerminateProcess(GetCurrentProcess(), 0x80000003);
  }
  ExitProcess(97);
}

TEST(crash_report_file_of_an_access_violation) {
  const std::string exe = exe_name();
  const Path dir = fresh_dir("crash-av");
  const std::optional<u32> code = run_child(L"av", dir, false);
  REQUIRE(code.has_value());
  CHECK(*code == 0xC0000005u);
  const std::optional<Path> file = crash_file_in(dir / "logs");
  REQUIRE(file.has_value());
  const std::string text = read_all(*file);
  const std::string name = cd::utf8(file->filename().native());

  // The first line is the one a launcher shows.
  const std::string first = text.substr(0, text.find('\n'));
  CHECK(first.starts_with("larp crashed: EXCEPTION_ACCESS_VIOLATION in " + exe + "+0x"));
  CHECK(first.ends_with(" - see logs\\" + name));
  CHECK(has(text, "\ntime        20"));
  // The exception, where the address is and what is there.
  CHECK(has(text, "\nlarp: unhandled exception 0xc0000005 at " + exe + "+0x"));
  CHECK(has(text, " (write 0x10: nothing mapped there)\n"));
  CHECK(has(text, "\n  EXCEPTION_ACCESS_VIOLATION, thread "));
  CHECK(has(text, " \"title-main\"\n"));
  // Registers and the stack as module+rva, whose code each frame is.
  CHECK(has(text, "\n  rax 0x"));
  CHECK(has(text, "\n  rip 0x"));
  CHECK(has(text, "\n  #0  " + exe + "+0x"));
  CHECK(has(text, "  [larp]"));
  CHECK(has(text, "  [system]  BaseThreadInitThunk+0x"));
  // The card's loss, from the log's last lines, and the title's last words.
  CHECK(has(text, "\n  the graphics card was lost before this: "));
  CHECK(has(text, "present failed: DXGI_ERROR_DEVICE_REMOVED (0x887A0005)\n"));
  CHECK(has(text, "\n  title said: [assert] the list's head is null\n"));
  // The run.
  CHECK(has(text, "\n---- this run ----\n"));
  CHECK(has(text, "\nbuild       neo-test (abc1234), LarpCity Neo\n"));
  CHECK(has(text, "\nresolution  2560x1440\n"));
  CHECK(!has(text, "3440x1440"));
  CHECK(has(text, "\nsettings    language=en, upscaler=dlss\n"));
  CHECK(has(text, "\nwindows     10."));
  CHECK(has(text, "\nmemory      "));
  CHECK(has(text, "\nminidump    none (LARP_MINIDUMP=1 writes one beside this file)\n"));
  // The log's last 256 lines, the newest ones, in order.
  CHECK(has(text, "\n---- the log's last lines (256 of 401) ----\n"));
  CHECK(!has(text, "child line 144\n"));
  CHECK(has(text, "unit: child line 145\n"));
  CHECK(has(text, "unit: child line 399\n"));
  CHECK(text.find("child line 398\n") < text.find("child line 399\n"));
  // No dump unless asked for.
  Path dump = *file;
  dump.replace_extension(".dmp");
  CHECK(!std::filesystem::exists(dump));

  // The play log's part (stderr): the same section, short, and the crash line last.
  const std::string err = read_all(dir / "stderr.txt");
  CHECK(has(err, "larp: first-chance exception 0xc0000005 at " + exe + "+0x"));
  CHECK(has(err, "larp: unhandled exception 0xc0000005 at " + exe + "+0x"));
  CHECK(has(err, "\n" + first + "\n"));
  CHECK(!has(err, "---- this run ----"));
  // The release's crash log still gets the report.
  const std::string log = read_all(dir / "crashes.log");
  CHECK(log.starts_with("unix time "));
  CHECK(has(log, "\nlarp: unhandled exception 0xc0000005 at " + exe + "+0x"));
  CHECK(has(log, "\n  title said: [assert] the list's head is null\n"));
}

TEST(crash_report_file_of_a_breakpoint_with_a_minidump) {
  const Path dir = fresh_dir("crash-breakpoint");
  const std::optional<u32> code = run_child(L"breakpoint", dir, true);
  REQUIRE(code.has_value());
  CHECK(*code == 0x80000003u);
  const std::optional<Path> file = crash_file_in(dir / "logs");
  REQUIRE(file.has_value());
  const std::string text = read_all(*file);
  CHECK(text.starts_with("larp crashed: EXCEPTION_BREAKPOINT in "));
  CHECK(has(text, "\nlarp: unhandled exception 0x80000003 at "));
  CHECK(has(text, "\n  EXCEPTION_BREAKPOINT (a breakpoint: a title asserts with one, fatal without a debugger), thread "));
  // The dump: there, a minidump, and not the whole process.
  Path dump = *file;
  dump.replace_extension(".dmp");
  REQUIRE(std::filesystem::exists(dump));
  const std::string bytes = read_all(dump);
  CHECK(bytes.starts_with("MDMP"));
  CHECK(bytes.size() > 4096);
  CHECK(bytes.size() < (64u << 20));
  CHECK(has(text, "\nminidump    logs\\" + cd::utf8(dump.filename().native()) + " ("));
}

TEST(crash_report_file_of_a_breakpoint_no_filter_sees) {
  const Path dir = fresh_dir("crash-breakpoint-taken");
  const std::optional<u32> code = run_child(L"breakpoint-taken", dir, false);
  REQUIRE(code.has_value());
  CHECK(*code == 0x80000003u);
  // The unhandled-exception filter never ran, and the crash file is there all the same.
  const std::optional<Path> file = crash_file_in(dir / "logs");
  REQUIRE(file.has_value());
  const std::string text = read_all(*file);
  CHECK(text.starts_with("larp crashed: EXCEPTION_BREAKPOINT in "));
  CHECK(has(text, "\nlarp: first-chance exception 0x80000003 at "));
  CHECK(has(text, "\n  written in full as it was raised: a breakpoint is a title's assertion"));
  CHECK(!has(text, "unhandled exception"));
  CHECK(has(text, "\n  #0  "));
  CHECK(has(text, "\n---- this run ----\n"));
  CHECK(has(text, "\n---- the log's last lines (256 of 401) ----\n"));
  CHECK(has(text, "unit: child line 399\n"));
  const std::string log = read_all(dir / "crashes.log");
  CHECK(has(log, "\nlarp: first-chance exception 0x80000003 at "));
}

TEST(crash_report_file_of_a_fault_under_a_frame_without_unwind_data) {
  const std::string exe = exe_name();
  const Path dir = fresh_dir("crash-av-cut");
  const std::optional<u32> code = run_child(L"av-cut", dir, false);
  REQUIRE(code.has_value());
  CHECK(*code == 0xC0000005u);
  // Written as it was raised: the system's search for a handler cannot be relied on to reach the filter.
  const std::optional<Path> file = crash_file_in(dir / "logs");
  REQUIRE(file.has_value());
  const std::string text = read_all(*file);
  CHECK(text.starts_with("larp crashed: EXCEPTION_ACCESS_VIOLATION in " + exe + "+0x"));
  CHECK(has(text, "\nlarp: first-chance exception 0xc0000005 at " + exe + "+0x"));
  CHECK(has(text, "\n  written in full as it was raised: a caller's frame on this thread's stack has no unwind data"));
  CHECK(has(text, "\n---- the log's last lines (256 of 401) ----\n"));
}

TEST(crash_report_file_of_a_gpu_failure) {
  const std::string exe = exe_name();
  const Path dir = fresh_dir("crash-gpu");
  const std::optional<u32> code = run_child(L"gpu", dir, false);
  REQUIRE(code.has_value());
  CHECK(*code == 0x887A0005u);
  const std::optional<Path> file = crash_file_in(dir / "logs");
  REQUIRE(file.has_value());
  const std::string text = read_all(*file);
  const std::string first = text.substr(0, text.find('\n'));
  CHECK(first.starts_with(
      "larp crashed: host GPU failure: host GPU device removed while present waited for the card - see logs\\crash-"));
  CHECK(has(text, "\nlarp: host GPU failure: host GPU device removed while present waited for the card\n"));
  CHECK(has(text, "\n  thread "));
  CHECK(has(text, "\n  #0  " + exe + "+0x"));
  CHECK(has(text, "\n  the graphics card was lost before this: "));
  CHECK(has(text, "\n---- the log's last lines (256 of 401) ----\n"));
  const std::string err = read_all(dir / "stderr.txt");
  CHECK(has(err, "larp: host GPU failure: host GPU device removed while present waited for the card\n"));
  CHECK(has(err, "\n" + first + "\n"));
}

TEST(crash_report_title_reporter_and_its_context_file) {
  const std::string exe = exe_name();
  const Path dir = fresh_dir("crash-reporter");
  std::error_code ec;
  std::filesystem::create_directories(dir / "temp", ec);
  {
    std::ofstream context(dir / "temp" / "game-1.crash.log", std::ios::binary);
    context << "the title's crash context\n";
    std::ofstream dump(dir / "temp" / "0.dmp", std::ios::binary);
    dump << "MDMP";
  }
  const std::optional<u32> code = run_child(L"reporter", dir, false);
  REQUIRE(code.has_value());
  CHECK(*code == 0x80000003u);
  // One clear line in the log, once for the reporter's many lines.
  const std::string err = read_all(dir / "stderr.txt");
  constexpr std::string_view kSaid =
      "ERROR larp::crash: the title reported a crash (its own crash reporter ran) - the cause is just before this";
  CHECK(has(err, kSaid));
  CHECK(err.find(kSaid) == err.rfind(kSaid));
  // Its context file, from the title's drive, is beside our crash file; its dump is only named.
  CHECK(read_all(dir / "logs" / "title-game-1.crash.log") == "the title's crash context\n");
  CHECK(!std::filesystem::exists(dir / "logs" / "title-0.dmp"));
  CHECK(has(err, "the title's crash reporter attached 'crashcontext.log': t:\\game-1.crash.log is "));
  // (The log's own lines end in CR LF on stderr: the C runtime writes them in text mode.)
  CHECK(has(err, ", copied to logs\\title-game-1.crash.log"));
  CHECK(has(err, "the title's crash reporter attached 'upload_file_minidump': T:\\0.dmp is "));
  // No exception came by us, so the reporter's start made the crash file.
  const std::optional<Path> file = crash_file_in(dir / "logs");
  REQUIRE(file.has_value());
  const std::string text = read_all(*file);
  CHECK(text.starts_with("larp crashed: the title reported a crash (its own crash reporter ran); no exception reached"));
  CHECK(has(text, "\n  #0  " + exe + "+0x"));
  CHECK(has(text, ", copied to logs\\title-game-1.crash.log\n"));
}
