// larp-hle, first part: registry, resolver, virtual drives, runtime
// bookkeeping, and exports called directly. No title is loaded.
#include "check.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <windows.h>

#include "larp/hle/gpu_hooks.h"
#include "larp/hle/host.h"
#include "larp/hle/modules/files.h"
#include "larp/hle/modules/kernel.h"
#include "larp/hle/modules/placement.h"
#include "larp/hle/modules/waits.h"
#include "larp/hle/perf_switch.h"
#include "larp/hle/registry.h"
#include "larp/hle/resolver.h"
#include "larp/hle/runtime.h"
#include "larp/loader/resolve.h"
#include "larp/pe/image.h"

namespace {

using larp::u32;
using larp::uptr;
namespace hle = larp::hle;

uptr sleep_address() { return reinterpret_cast<uptr>(&hle::waits::Sleep); }

larp::pe::ImportSymbol by_name(std::string_view name) { return larp::pe::ImportSymbol{false, 0, name}; }

const wchar_t* const kRoot = L"C:\\larp_hle1\\root";

uptr g_sleep_at = 1;
u32 g_sleep_ms = 0;
int g_sleeps = 0;
int g_host_sleeps = 0;

void counting_sleep(u32) { ++g_host_sleeps; }

void fake_title_sleep(uptr at, u32 ms, void (*sleep)(u32 ms)) {
  g_sleep_at = at;
  g_sleep_ms = ms;
  ++g_sleeps;
  sleep(0);
  (void)&counting_sleep;
}

}  // namespace

TEST(hle1_registry_modules_in_order) {
  const auto all = hle::registry();
  // The Rust order (modules/mod.rs all()), restricted to the modules ported so far, by display name (xsystem is "device type").
  const char* const order[] = {"kernel", "xgameruntime", "gameinput", "d3d12x", "audio", "dsp", "xg", "apu", "media", "dstorage", "files", "lifecycle", "net", "placement", "waits", "xmem", "device type"};
  REQUIRE(all.size() == std::size(order));
  for (larp::usize i = 0; i < std::size(order); ++i) CHECK(all[i].name == order[i]);
  // The registry never moves: its addresses are pseudo handles.
  CHECK(hle::registry().data() == all.data());
}

TEST(hle1_registry_lookup) {
  // Case-insensitive DLL names.
  const auto sleep = hle::lookup("kernel32.dll", "Sleep");
  REQUIRE(sleep.has_value());
  CHECK(*sleep == sleep_address());
  CHECK(hle::lookup("KERNEL32.DLL", "Sleep") == sleep);
  CHECK(hle::lookup("KernelBase.dll", "Sleep") == sleep);
  // Symbol names are exact.
  CHECK(!hle::lookup("kernel32.dll", "sleep").has_value());
  // `*` patterns match a prefix, and only a prefix.
  CHECK(hle::lookup("api-ms-win-core-synch-l1-2-0.dll", "Sleep") == sleep);
  CHECK(hle::lookup("API-MS-WIN-CORE-SYNCH-L1-1-0.DLL", "Sleep") == sleep);
  CHECK(!hle::lookup("api-ms-win-core-synch.dll", "Sleep").has_value());
  CHECK(!hle::lookup("api-ms-win-core-file-l1-1-0.dll", "Sleep").has_value());
  CHECK(!hle::lookup("user32.dll", "Sleep").has_value());
  // Several modules serve kernel32; each export is found in its own.
  CHECK(hle::lookup("kernel32.dll", "GetModuleHandleW") ==
        reinterpret_cast<uptr>(&hle::kernel::GetModuleHandleW));
  CHECK(hle::lookup("kernel32.dll", "CreateFileW") == reinterpret_cast<uptr>(&hle::files::CreateFileW));
  CHECK(hle::lookup("api-ms-win-crt-stdio-l1-1-0.dll", "fopen") == reinterpret_cast<uptr>(&hle::files::fopen));
  CHECK(hle::lookup("msvcp140.dll", "?_Fiopen@std@@YAPEAU_iobuf@@PEBDHH@Z").has_value());
  CHECK(hle::lookup("msvcp140.dll", "?_Fiopen@std@@YAPEAU_iobuf@@PEB_WHH@Z").has_value());
  // Ordinal imports are looked up as `#n`; none of these modules has one.
  CHECK(!hle::lookup("kernel32.dll", "#1").has_value());
}

TEST(hle1_registry_patterns_and_ordinals) {
  static constexpr std::string_view kDlls[] = {"exact.dll", "api-ms-win-thing-*"};
  const hle::HleModule m{"made", kDlls, {hle::HleExport{"#3", 0x1234}, hle::HleExport{"Named", 0x5678}}};
  CHECK(m.serves("exact.dll"));
  CHECK(m.serves("EXACT.DLL"));
  CHECK(!m.serves("exact.dll.bak"));
  CHECK(!m.serves("exact"));
  CHECK(m.serves("api-ms-win-thing-l1-1-0.dll"));
  CHECK(m.serves("Api-Ms-Win-Thing-"));
  CHECK(!m.serves("api-ms-win-thing"));
  CHECK(!m.serves("api-ms-win-other-l1-1-0.dll"));

  CHECK(hle::detail::symbol_name(larp::pe::ImportSymbol{true, 3, {}}) == "#3");
  CHECK(hle::detail::symbol_name(larp::pe::ImportSymbol{true, 65535, {}}) == "#65535");
  // By name, the ordinal field is only a hint.
  CHECK(hle::detail::symbol_name(larp::pe::ImportSymbol{false, 9, "Named"}) == "Named");
  CHECK(m.exports[0].name == hle::detail::symbol_name(larp::pe::ImportSymbol{true, 3, {}}));
}

TEST(hle1_host_policy) {
  const hle::HostPolicy standard;
  CHECK(standard.allows("kernel32.dll"));
  CHECK(standard.allows("KERNEL32.DLL"));
  CHECK(standard.allows("api-ms-win-core-file-l1-2-0.dll"));
  CHECK(standard.allows("VCRUNTIME140_1.dll"));
  CHECK(!standard.allows("wininet.dll"));
  CHECK(!standard.allows("xgameruntime.dll"));
  const hle::HostPolicy none = hle::HostPolicy::none();
  CHECK(none.allow.empty());
  CHECK(!none.allows("kernel32.dll"));

  CHECK(hle::host::function("kernel32.dll", "GetTickCount").has_value());
  CHECK(!hle::host::function("kernel32.dll", "larp_no_such_function").has_value());
  CHECK(!hle::host::function("larp_no_such_dll.dll", "GetTickCount").has_value());
}

TEST(hle1_resolver_order) {
  using larp::resolve::Provenance;
  using larp::resolve::Resolution;
  const hle::HleResolver resolver;

  // Ours first, even though the host has the function too.
  const Resolution ours = resolver.resolve("KERNEL32.dll", by_name("Sleep"));
  CHECK(ours.found);
  CHECK(ours.provenance == Provenance::Hle);
  CHECK(ours.address == sleep_address());
  CHECK(resolver.classify("kernel32.dll", by_name("Sleep")) == Provenance::Hle);

  // Then the host, for DLLs the policy passes through.
  const Resolution theirs = resolver.resolve("kernel32.dll", by_name("GetTickCount"));
  CHECK(theirs.found);
  CHECK(theirs.provenance == Provenance::Host);
  const HMODULE kernel32 = ::GetModuleHandleA("kernel32.dll");
  REQUIRE(kernel32 != nullptr);
  CHECK(theirs.address == reinterpret_cast<uptr>(::GetProcAddress(kernel32, "GetTickCount")));
  CHECK(resolver.classify("kernel32.dll", by_name("GetTickCount")) == Provenance::Host);

  // Then Missing: unknown to the host, or a DLL outside the policy.
  CHECK(resolver.resolve("kernel32.dll", by_name("larp_no_such_function")) == Resolution::Missing());
  CHECK(resolver.resolve("user32.dll", by_name("MessageBoxW")) == Resolution::Missing());
  CHECK(!resolver.classify("user32.dll", by_name("MessageBoxW")).has_value());

  // Without pass-through, ours still resolve and the host's do not.
  const hle::HleResolver strict(hle::HostPolicy::none());
  CHECK(strict.classify("kernel32.dll", by_name("Sleep")) == Provenance::Hle);
  CHECK(!strict.classify("kernel32.dll", by_name("GetTickCount")).has_value());
}

TEST(hle1_files_pick_letter) {
  using hle::files::detail::pick_letter;
  CHECK(pick_letter(0, L"") == 'Z');
  CHECK(pick_letter(1u << 25, L"") == 'Y');             // the host has Z:
  CHECK(pick_letter((1u << 25) | (1u << 24), L"") == 'X');
  CHECK(pick_letter(0, L"Z") == 'Y');                   // another mount has Z:
  CHECK(pick_letter(1u << 25, L"YX") == 'W');
  CHECK(pick_letter(0x4, L"") == 'Z');                  // C: does not matter
  // Never below D:, whatever is free there.
  const u32 d_to_z = 0x03FF'FFF8;
  CHECK(!pick_letter(d_to_z, L"").has_value());
  CHECK(!pick_letter(0x03FF'FFFF, L"").has_value());
  CHECK(pick_letter(d_to_z & ~(1u << 3), L"") == 'D');
  CHECK(!pick_letter(d_to_z & ~(1u << 3), L"D").has_value());
}

TEST(hle1_files_mount_skips_host_drives) {
  const auto first = hle::files::mount(L"C:\\larp_hle1\\mount_a");
  REQUIRE(first.has_value());
  CHECK(*first >= 'D' && *first <= 'Z');
  CHECK(((::GetLogicalDrives() >> (*first - 'A')) & 1) == 0);
  // The same folder keeps its letter, however it is written.
  CHECK(hle::files::mount(L"C:\\larp_hle1\\mount_a") == first);
  CHECK(hle::files::mount(L"C:\\larp_hle1\\mount_a\\") == first);
  // Another folder gets another letter, again not a host drive.
  const auto second = hle::files::mount(L"C:\\larp_hle1\\mount_b");
  REQUIRE(second.has_value());
  CHECK(*second != *first);
  CHECK(((::GetLogicalDrives() >> (*second - 'A')) & 1) == 0);

  const std::wstring path = std::wstring(1, static_cast<wchar_t>(*second)) + L":\\x.bin";
  CHECK(hle::files::translate(path) == std::wstring(L"C:\\larp_hle1\\mount_b\\x.bin"));
}

TEST(hle1_files_translate_wide) {
  using hle::files::translate;
  hle::files::mount_at('q', std::wstring(kRoot) + L"\\");  // any case; trailing separator dropped
  const std::wstring root = kRoot;

  CHECK(translate(L"Q:\\dir\\file.bin") == root + L"\\dir\\file.bin");
  CHECK(translate(L"q:\\dir\\file.bin") == root + L"\\dir\\file.bin");
  // `/` is left to the host outside the verbatim form.
  CHECK(translate(L"Q:/dir/file.bin") == root + L"/dir/file.bin");
  // `X:` and `X:name` are relative to the root.
  CHECK(translate(L"Q:") == root + L"\\");
  CHECK(translate(L"Q:name.txt") == root + L"\\name.txt");
  CHECK(translate(L"Q:\\") == root + L"\\");
  // `\\?\X:\..` keeps the prefix, and `/` becomes `\`.
  CHECK(translate(L"\\\\?\\Q:\\dir/file.bin") == L"\\\\?\\" + root + L"\\dir\\file.bin");
  // (A verbatim path is cleaned here: nothing is left to end with.)
  CHECK(translate(L"\\\\?\\q:") == L"\\\\?\\" + root);

  // Not on a virtual drive: left to the host.
  CHECK(!translate(L"A:\\dir\\file.bin").has_value());
  CHECK(!translate(L"relative\\file.bin").has_value());
  CHECK(!translate(L"\\\\server\\share\\file.bin").has_value());
  CHECK(!translate(L"1:\\file.bin").has_value());
  CHECK(!translate(L"Q").has_value());
  CHECK(!translate(L"").has_value());
  CHECK(!translate(L"\\\\?\\A:\\file.bin").has_value());

  // Long host paths take the `\\?\` form, cleaned up here.
  const std::wstring name(240, L'x');
  CHECK(translate(L"Q:\\a\\..\\b/./" + name) == L"\\\\?\\" + root + L"\\b\\" + name);
  CHECK(translate(L"Q:\\..\\..\\" + name) == L"\\\\?\\" + root + L"\\" + name);

  // A fixed letter is replaced by a later mount of it.
  hle::files::mount_at('Q', L"C:\\larp_hle1\\other");
  CHECK(translate(L"Q:\\f") == std::wstring(L"C:\\larp_hle1\\other\\f"));
  hle::files::mount_at('Q', kRoot);
  CHECK(translate(L"Q:\\f") == root + L"\\f");
  // Not a letter: ignored.
  hle::files::mount_at('1', L"C:\\larp_hle1\\digit");
  CHECK(!translate(L"1:\\f").has_value());
}

// The rewriting itself (files.rs at 06c7b857).
TEST(hle1_files_rewrite_with_root) {
  using hle::files::detail::rewrite_with_root;
  const std::wstring root = L"C:\\Games\\Title";
  CHECK(rewrite_with_root(root, false, L"\\data\\foo.rpf") == L"C:\\Games\\Title\\data\\foo.rpf");
  CHECK(rewrite_with_root(root, false, L"foo.rpf") == L"C:\\Games\\Title\\foo.rpf");
  CHECK(rewrite_with_root(root, false, L"") == L"C:\\Games\\Title\\");
  // A bare drive root ends with its separator: not doubled.
  CHECK(rewrite_with_root(L"C:\\", false, L"foo.rpf") == L"C:\\foo.rpf");

  // A root already verbatim gets no second prefix; a UNC root its form.
  CHECK(rewrite_with_root(L"\\\\?\\C:\\Games\\Title", true, L"\\data/sub\\file.bin") ==
        L"\\\\?\\C:\\Games\\Title\\data\\sub\\file.bin");
  CHECK(rewrite_with_root(L"\\\\server\\share\\Title", true, L"\\data\\file.bin") ==
        L"\\\\?\\UNC\\server\\share\\Title\\data\\file.bin");
  // A bare drive root keeps its separator (without it: the volume's device).
  CHECK(rewrite_with_root(L"C:\\", true, L"") == L"\\\\?\\C:\\");
  CHECK(rewrite_with_root(L"C:\\", true, L"\\") == L"\\\\?\\C:\\");
  // `..` stays inside the root.
  CHECK(rewrite_with_root(root, true, L"\\a\\..\\b/./c") == L"\\\\?\\C:\\Games\\Title\\b\\c");
  CHECK(rewrite_with_root(root, true, L"\\..\\..\\escape") == L"\\\\?\\C:\\Games\\Title\\escape");

  // The long-path length counts the separator put in: 248 with it.
  const std::wstring tail(248 - root.size() - 1, L'a');
  CHECK(rewrite_with_root(root, false, tail) == L"\\\\?\\C:\\Games\\Title\\" + tail);
  const std::wstring shorter(248 - root.size() - 2, L'a');
  CHECK(rewrite_with_root(root, false, shorter) == L"C:\\Games\\Title\\" + shorter);
}

TEST(hle1_files_translate_narrow) {
  using hle::files::detail::narrow_host_path;
  hle::files::mount_at('Q', kRoot);
  const std::wstring root = kRoot;

  CHECK(narrow_host_path("Q:\\dir\\file.bin") == root + L"\\dir\\file.bin");
  CHECK(narrow_host_path("q:/dir/file.bin") == root + L"/dir/file.bin");
  CHECK(narrow_host_path("Q:") == root + L"\\");
  CHECK(narrow_host_path("Q:name.txt") == root + L"\\name.txt");
  CHECK(narrow_host_path("\\\\?\\Q:\\dir/file.bin") == L"\\\\?\\" + root + L"\\dir\\file.bin");

  CHECK(!narrow_host_path(nullptr).has_value());
  CHECK(!narrow_host_path("").has_value());
  CHECK(!narrow_host_path("A:\\file.bin").has_value());
  CHECK(!narrow_host_path("\\\\?\\A:\\file.bin").has_value());
  CHECK(!narrow_host_path("relative\\file.bin").has_value());
  CHECK(!narrow_host_path("\\\\server\\share\\file.bin").has_value());
  CHECK(!narrow_host_path("1:\\file.bin").has_value());
}

TEST(hle1_runtime_image_paths) {
  namespace runtime = hle::runtime;
  const uptr exe = 0x7000'0000;
  const uptr dll = 0x7100'0000;

  CHECK(!runtime::image_path(exe).has_value());
  runtime::set_image_path(exe, L"C:\\larp_hle1\\Title\\Game.exe");
  runtime::set_image_path(dll, L"C:\\larp_hle1\\Title\\Engine.dll");

  CHECK(runtime::image_path(exe) == larp::Path(L"C:\\larp_hle1\\Title\\Game.exe"));
  CHECK(runtime::image_named("Game.exe") == exe);
  CHECK(runtime::image_named("game.EXE") == exe);
  CHECK(runtime::image_named("ENGINE.DLL") == dll);
  CHECK(!runtime::image_named("Game").has_value());
  CHECK(!runtime::image_named("Other.dll").has_value());

  // A relative path is recorded absolute.
  runtime::set_image_path(dll, L"larp_hle1_relative.dll");
  const auto recorded = runtime::image_path(dll);
  REQUIRE(recorded.has_value());
  CHECK(recorded->is_absolute());
  CHECK(runtime::image_named("larp_hle1_relative.dll") == dll);
  // The base's earlier file is replaced, not kept beside.
  CHECK(!runtime::image_named("Engine.dll").has_value());

  runtime::forget_image(dll);
  CHECK(!runtime::image_path(dll).has_value());
  CHECK(!runtime::image_named("larp_hle1_relative.dll").has_value());
  CHECK(runtime::image_named("Game.exe") == exe);
  runtime::forget_image(exe);
  CHECK(!runtime::image_named("Game.exe").has_value());
  runtime::forget_image(exe);  // again: nothing to do
}

TEST(hle1_runtime_main_image_and_title) {
  namespace runtime = hle::runtime;
  CHECK(!runtime::main_image().has_value());
  runtime::set_main_image(0x1400'0000);
  CHECK(runtime::main_image() == uptr{0x1400'0000});
  runtime::set_main_image(0);
  CHECK(!runtime::main_image().has_value());

  // No loader set: no file is a title DLL.
  const runtime::TitleDllResult none = runtime::load_title_dll("anything.dll");
  CHECK(none.has_value() && !none->has_value());

  const runtime::Title t = runtime::Title::from_manifest(
      "<?xml version=\"1.0\"?>\n<!-- a <comment> -->\n<Game configVersion=\"1\">\n"
      "  <TitleId> 6A3B01FF </TitleId>\n  <StoreId>9ABC&amp;D</StoreId>\n  <Empty/>\n"
      "  <PersistentLocalStorage><SizeMB>64</SizeMB></PersistentLocalStorage>\n</Game>\n");
  CHECK(t.id == 0x6A3B01FF);
  CHECK(t.store_id == "9ABC&D");
  CHECK(t.storage_bytes == (larp::u64{64} << 20));
  CHECK(t.storage.empty());
  CHECK(runtime::Title::from_manifest("<Game><TitleId>0x12</TitleId></Game>").id == 0);
  CHECK(runtime::Title::from_manifest("not xml") == runtime::Title{});

  runtime::Title placed;
  placed.storage = L"C:\\larp_hle1\\data\\storage";
  CHECK(placed.saves() == larp::Path(L"C:\\larp_hle1\\data\\saves"));
  CHECK(placed.settings_file() == larp::Path(L"C:\\larp_hle1\\data\\settings.ini"));
}

TEST(hle1_waits_sleep_direct) {
  // Without a title there is no place: the sleep is passed on with place 0.
  const hle::GpuHooks before = hle::gpu_hooks();
  hle::GpuHooks hooks = before;
  hooks.title_sleep = &fake_title_sleep;
  hle::set_gpu_hooks(hooks);
  g_sleep_at = 1;
  g_sleeps = 0;
  hle::waits::Sleep(3);
  hle::set_gpu_hooks(before);
  CHECK(g_sleeps == 1);
  CHECK(g_sleep_at == 0);
  CHECK(g_sleep_ms == 3);
  CHECK(g_host_sleeps == 0);

  // With whatever hooks the process has, the call still returns.
  hle::waits::Sleep(1);
}

// The opt-in poll before a wait blocks (waits.rs at 06c7b857).
TEST(hle1_waits_spin_setting_is_off_by_default_and_bounded) {
  namespace waits = hle::waits;
  CHECK(waits::parse_wait_spin_us(std::nullopt) == 0);
  CHECK(waits::parse_wait_spin_us("0") == 0);
  CHECK(waits::parse_wait_spin_us(" 50 ") == 50);
  CHECK(waits::parse_wait_spin_us("200") == 200);
  CHECK(waits::parse_wait_spin_us("201") == waits::kMaxWaitSpinUs);
  CHECK(waits::parse_wait_spin_us("99999999999") == 0);
  CHECK(waits::parse_wait_spin_us("not-a-number") == 0);

  // Timing alone must not enable spin or change the default exports.
  CHECK(waits::module_with(0, true).exports.size() == 3);
  CHECK(waits::module_with(0).exports.size() == 1);
  const hle::HleModule spun = waits::module_with(50);
  REQUIRE(spun.exports.size() == 3);
  CHECK(spun.exports[0].name == "Sleep");
  CHECK(spun.exports[1].name == "WaitForSingleObject");
  CHECK(spun.exports[2].name == "WaitForSingleObjectEx");
}

TEST(hle1_waits_spin_calls) {
  namespace waits = hle::waits;
  // A signaled poll is the caller's wait: no second one.
  std::vector<u32> calls;
  CHECK(waits::wait_with_spin(100, 50, [&](u32 t) { calls.push_back(t); return u32{WAIT_OBJECT_0}; }) == WAIT_OBJECT_0);
  CHECK(calls == std::vector<u32>{0});
  // A wait of zero is not made longer.
  calls.clear();
  CHECK(waits::wait_with_spin(0, 50, [&](u32 t) { calls.push_back(t); return u32{WAIT_TIMEOUT}; }) == WAIT_TIMEOUT);
  CHECK(calls == std::vector<u32>{0});
  // Off: the caller's timeout, once.
  calls.clear();
  CHECK(waits::wait_with_spin(17, 0, [&](u32 t) { calls.push_back(t); return u32{WAIT_TIMEOUT}; }) == WAIT_TIMEOUT);
  CHECK(calls == std::vector<u32>{17});
  // The last wait has the caller's timeout.
  for (const u32 original : {u32{17}, u32{0xFFFF'FFFF}}) {
    calls.clear();
    const u32 result = waits::wait_with_spin(original, 1, [&](u32 t) {
      calls.push_back(t);
      return t == 0 ? u32{WAIT_TIMEOUT} : u32{WAIT_OBJECT_0};
    });
    CHECK(result == WAIT_OBJECT_0);
    CHECK(!calls.empty() && calls.front() == 0 && calls.back() == original);
  }
  // Any other status is returned without another try.
  for (const u32 status : {u32{0x80}, u32{0xFFFF'FFFF}}) {
    int count = 0;
    CHECK(waits::wait_with_spin(17, 50, [&](u32) { ++count; return status; }) == status);
    CHECK(count == 1);
  }
  // Alertable waits are not polled.
  std::vector<std::pair<u32, larp::i32>> ex_calls;
  CHECK(waits::wait_ex_with_spin(17, 50, 1, [&](u32 t, larp::i32 a) {
          ex_calls.emplace_back(t, a);
          return u32{WAIT_TIMEOUT};
        }) == WAIT_TIMEOUT);
  CHECK(ex_calls.size() == 1 && ex_calls[0].first == 17 && ex_calls[0].second == 1);
}

TEST(hle1_waits_spin_on_host_objects) {
  namespace waits = hle::waits;
  // An auto-reset event's signal is taken exactly once.
  {
    const HANDLE event = ::CreateEventW(nullptr, FALSE, FALSE, nullptr);
    REQUIRE(event != nullptr);
    CHECK(::SetEvent(event) != 0);
    const u32 result = waits::wait_ex_with_spin(INFINITE, 50, 0, [&](u32 t, larp::i32 a) -> u32 {
      return ::WaitForSingleObjectEx(event, t, a);
    });
    CHECK(result == WAIT_OBJECT_0);
    CHECK(::WaitForSingleObject(event, 0) == WAIT_TIMEOUT);
    CHECK(::CloseHandle(event) != 0);
  }
  // An abandoned mutex: the status is returned, and ownership given once.
  {
    const HANDLE mutex = ::CreateMutexW(nullptr, FALSE, nullptr);
    REQUIRE(mutex != nullptr);
    std::thread owner([&] { CHECK(::WaitForSingleObject(mutex, INFINITE) == WAIT_OBJECT_0); });
    owner.join();
    std::vector<u32> calls;
    const u32 result = waits::wait_ex_with_spin(1000, 50, 0, [&](u32 t, larp::i32 a) -> u32 {
      calls.push_back(t);
      return ::WaitForSingleObjectEx(mutex, t, a);
    });
    CHECK(result == WAIT_ABANDONED_0);
    CHECK(calls == std::vector<u32>{0});
    CHECK(::ReleaseMutex(mutex) != 0);
    CHECK(::CloseHandle(mutex) != 0);
  }
  // A signal after the window is seen by the final wait.
  {
    const HANDLE event = ::CreateEventW(nullptr, FALSE, FALSE, nullptr);
    REQUIRE(event != nullptr);
    std::thread signaler([&] {
      ::Sleep(5);
      CHECK(::SetEvent(event) != 0);
    });
    const u32 result = waits::wait_ex_with_spin(1000, 50, 0, [&](u32 t, larp::i32 a) -> u32 {
      return ::WaitForSingleObjectEx(event, t, a);
    });
    CHECK(result == WAIT_OBJECT_0);
    signaler.join();
    CHECK(::CloseHandle(event) != 0);
  }
  // The exports themselves pass a wait on.
  {
    const HANDLE event = ::CreateEventW(nullptr, TRUE, TRUE, nullptr);
    REQUIRE(event != nullptr);
    CHECK(waits::WaitForSingleObject(event, 0) == WAIT_OBJECT_0);
    CHECK(waits::WaitForSingleObjectEx(event, 10, 0) == WAIT_OBJECT_0);
    CHECK(::CloseHandle(event) != 0);
  }
}

// Upstream #5672: a title thread whose resume fails is closed and not given out; one the title asked for
// suspended is neither resumed nor closed.
TEST(hle1_placement_failed_resume_closes_the_new_thread) {
  namespace d = hle::placement::detail;
  void* const thread = reinterpret_cast<void*>(uptr{0x1000});
  void* resumed = nullptr;
  void* closed = nullptr;
  CHECK(!d::resume_created_thread(
      thread, 0, [&](void* t) { resumed = t; return ~u32{0}; }, [&](void* t) { closed = t; }));
  CHECK(resumed == thread);
  CHECK(closed == thread);
  closed = nullptr;
  CHECK(d::resume_created_thread(thread, 0, [](void*) { return u32{1}; }, [&](void* t) { closed = t; }));
  CHECK(closed == nullptr);
  bool touched = false;
  CHECK(d::resume_created_thread(
      thread, d::kCreateSuspended, [&](void*) { touched = true; return u32{0}; }, [&](void*) { touched = true; }));
  CHECK(!touched);
}

// LARP_CORES and the better cores (placement.rs at 06c7b857).
TEST(hle1_placement_cores_mode_words) {
  using hle::placement::Mode;
  using hle::placement::parse_mode;
  CHECK(parse_mode(std::nullopt) == Mode::Fast);
  CHECK(parse_mode("fast") == Mode::Fast);
  CHECK(parse_mode("title") == Mode::Title);
  CHECK(parse_mode("free") == Mode::Free);
  CHECK(parse_mode("FREE") == Mode::Free);
  CHECK(parse_mode(" Title\r") == Mode::Title);
  // Empty and other values are fast.
  for (const std::string_view value : {"", " ", "fre", "freely", "1"}) CHECK(parse_mode(value) == Mode::Fast);
  // `ccd` is a word of the AMD flavor alone (placement.rs of the AMD line, 15c6efcd); the build's flavor
  // is what the one-argument form reads.
  CHECK(parse_mode("ccd", true) == Mode::Ccd);
  CHECK(parse_mode(" CCD ", true) == Mode::Ccd);
  CHECK(parse_mode("ccd", false) == Mode::Fast);
  CHECK(parse_mode("ccd") == (larp::flavor::kAmd ? Mode::Ccd : Mode::Fast));
  for (const bool amd : {false, true}) {
    CHECK(parse_mode("title", amd) == Mode::Title && parse_mode("free", amd) == Mode::Free);
    CHECK(parse_mode("fast", amd) == Mode::Fast && parse_mode(std::nullopt, amd) == Mode::Fast);
  }
  // Which modes pick one die of a symmetric processor: all of the NVIDIA flavor, `ccd` of the AMD flavor.
  using hle::placement::one_domain;
  CHECK(one_domain(Mode::Fast, false) && !one_domain(Mode::Fast, true) && one_domain(Mode::Ccd, true));
  CHECK(one_domain(Mode::Fast) == !larp::flavor::kAmd);
}

TEST(hle1_placement_largest_cache_mask) {
  using hle::placement::kConsoleProcessors;
  using hle::placement::largest_cache_mask;
  using Caches = std::vector<std::pair<larp::u64, larp::u64>>;
  using larp::u64;
  // With one die picked (the release's placement; the AMD line's `ccd`).
  const auto mask_of = [](const Caches& caches, u64 fast) { return largest_cache_mask(caches, fast, true); };
  // Without (the AMD line's `fast`): a symmetric processor's cores are all alike.
  const auto alike_of = [](const Caches& caches, u64 fast) { return largest_cache_mask(caches, fast, false); };
  // Equal caches over two dies: one that holds the console's processors, or all of them.
  {
    const u64 first = 0xffff, second = 0xffff'0000;
    CHECK((mask_of(Caches{{32, second}, {32, first}}, first | second) == first));
    CHECK((alike_of(Caches{{32, second}, {32, first}}, first | second) == (first | second)));
  }
  // Smaller than the console: the union stays.
  {
    const u64 first = 0x0fff, second = 0x0fff'0000;
    CHECK((mask_of(Caches{{32, first}, {32, second}}, first | second) == (first | second)));
    CHECK((alike_of(Caches{{32, first}, {32, second}}, first | second) == (first | second)));
  }
  // The threshold is exactly the console's processors.
  {
    const u64 fourteen = (u64{1} << kConsoleProcessors) - 1;
    const u64 second_fourteen = fourteen << 16;
    CHECK((mask_of(Caches{{32, second_fourteen}, {32, fourteen}}, fourteen | second_fourteen) == fourteen));
    const u64 thirteen = (u64{1} << (kConsoleProcessors - 1)) - 1;
    const u64 second_thirteen = thirteen << 16;
    CHECK((mask_of(Caches{{32, second_thirteen}, {32, thirteen}}, thirteen | second_thirteen) ==
          (thirteen | second_thirteen)));
  }
  // Unequal sizes: the largest.
  {
    const u64 first = 0xffff, second = 0xffff'0000;
    CHECK((mask_of(Caches{{32, first}, {96, second}}, first | second) == second));
    const u64 larger = 0x0fff;
    CHECK((mask_of(Caches{{96, larger}, {32, second}}, larger | second) == larger));
    // The same in either mode (a stacked-cache die).
    CHECK((alike_of(Caches{{32, first}, {96, second}}, first | second) == second));
    CHECK((alike_of(Caches{{96, larger}, {32, second}}, larger | second) == larger));
  }
  // Only the fastest class; nothing without caches.
  CHECK((mask_of(Caches{{96, 0xffff}}, 0x00ff) == 0x00ff));
  CHECK((mask_of(Caches{}, ~u64{0}) == 0));
  CHECK((alike_of(Caches{{96, 0xffff}}, 0x00ff) == 0x00ff));
  CHECK((alike_of(Caches{}, ~u64{0}) == 0));
}

// The crate-level pieces of the release (lib.rs, modules/mod.rs, runtime.rs at 06c7b857).
TEST(hle1_hook_return_lost_text_names_the_hook_and_the_thread) {
  namespace runtime = hle::runtime;
  const std::string text = runtime::hook_return_lost_text("the map camera hook", "title 7");
  CHECK(text.starts_with("larp: the map camera hook returned on thread title 7 "));
  CHECK(text == "larp: the map camera hook returned on thread title 7 with no call of it pending (its return "
                "address is lost); ending");
  CHECK(runtime::hook_return_lost_text("x", std::nullopt).find("thread ?") != std::string::npos);
}

TEST(hle1_trainer_switch_ignores_surrounding_white_space) {
  using hle::modules::trainer_said;
  for (const std::string_view on : {"1", "1 ", " 1", "1\r\n"}) CHECK(trainer_said(on));
  for (const std::string_view off : {"0", "", " ", "10", "on"}) CHECK(!trainer_said(off));
  CHECK(!trainer_said(std::nullopt));
}

TEST(hle1_modules_release_hook_only_for_title_memory) {
  const std::vector<hle::HleModule> plain = hle::modules::all_with(false);
  const std::vector<hle::HleModule> told = hle::modules::all_with(true);
  REQUIRE(told.size() == plain.size() + 1);
  for (larp::usize i = 0; i < plain.size(); ++i) CHECK(plain[i].name == told[i].name);
  CHECK(plain.back().name == "device type");
  // xmem's release module comes last and hooks the title's VirtualFree.
  bool frees = false;
  for (const hle::HleExport& e : told.back().exports) frees = frees || e.name == "VirtualFree";
  CHECK(frees);
}

TEST(hle1_runtime_image_size_reads_the_headers) {
  const uptr base = reinterpret_cast<uptr>(::GetModuleHandleW(nullptr));
  const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
  const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + static_cast<uptr>(dos->e_lfanew));
  CHECK(hle::runtime::image_size(base) == nt->OptionalHeader.SizeOfImage);
  CHECK(hle::runtime::image_size(base) != 0);
}

TEST(hle1_kernel_exports_direct) {
  namespace kernel = hle::kernel;
  namespace runtime = hle::runtime;

  // No title: `NULL` names no image.
  CHECK(kernel::GetModuleHandleW(nullptr) == nullptr);
  CHECK(kernel::GetModuleHandleA(nullptr) == nullptr);

  // A DLL the host policy passes through is the host's real module.
  void* const kernel32 = kernel::GetModuleHandleA("kernel32");
  CHECK(kernel32 != nullptr);
  CHECK(kernel32 == static_cast<void*>(::GetModuleHandleA("kernel32.dll")));
  // A host DLL goes to the host as written: a path where it is not loaded finds nothing (as in Rust).
  CHECK(kernel::GetModuleHandleW(L"C:\\somewhere\\KERNEL32.DLL") ==
        static_cast<void*>(::GetModuleHandleW(L"C:\\somewhere\\KERNEL32.DLL")));
  CHECK(kernel::GetModuleHandleW(L"KERNEL32.DLL") == kernel32);
  // Looking a function up by name does not get past our overrides.
  CHECK(kernel::GetProcAddress(kernel32, "Sleep") == reinterpret_cast<void*>(sleep_address()));
  CHECK(kernel::GetProcAddress(kernel32, "GetTickCount") ==
        reinterpret_cast<void*>(::GetProcAddress(static_cast<HMODULE>(kernel32), "GetTickCount")));
  CHECK(kernel::FreeLibrary(kernel32) != 0);

  // A host DLL outside the policy is refused.
  ::SetLastError(0);
  CHECK(kernel::LoadLibraryA("wininet.dll") == nullptr);
  CHECK(::GetLastError() == 126);
  ::SetLastError(0);
  CHECK(kernel::LoadLibraryExW(L"urlmon", nullptr, 0) == nullptr);
  CHECK(::GetLastError() == 126);

  // A title image is found by its file's name and answers with its own path.
  const uptr base = 0x7200'0000;
  void* const image = reinterpret_cast<void*>(base);
  runtime::set_image_path(base, L"C:\\larp_hle1\\Title\\Game.exe");
  CHECK(kernel::GetModuleHandleA("game.exe") == image);
  CHECK(kernel::GetModuleHandleW(L"X:\\elsewhere/GAME.EXE") == image);
  CHECK(kernel::FreeLibrary(image) == 1);

  const char* const expected = "C:\\larp_hle1\\Title\\Game.exe";
  const u32 length = static_cast<u32>(std::strlen(expected));
  char narrow[260] = {};
  ::SetLastError(0);
  CHECK(kernel::GetModuleFileNameA(image, narrow, sizeof narrow) == length);
  CHECK(std::strcmp(narrow, expected) == 0);
  CHECK(::GetLastError() == 0);
  wchar_t wide[260] = {};
  CHECK(kernel::GetModuleFileNameW(image, wide, 260) == length);
  CHECK(std::wstring_view(wide) == L"C:\\larp_hle1\\Title\\Game.exe");

  // Too small a buffer: truncated with a NUL, the size returned, error 122.
  char small[4] = {'#', '#', '#', '#'};
  ::SetLastError(0);
  CHECK(kernel::GetModuleFileNameA(image, small, sizeof small) == 4);
  CHECK(std::strcmp(small, "C:\\") == 0);
  CHECK(::GetLastError() == 122);
  ::SetLastError(0);
  CHECK(kernel::GetModuleFileNameA(image, small, 0) == 0);
  CHECK(::GetLastError() == 122);

  // An `A` path is in the ANSI code page, not UTF-8 (upstream #5648).
  CHECK(kernel::detail::wide_to_code_page(L"C:\\Larp\\caf\u00e9.exe", 1252) == "C:\\Larp\\caf\xe9.exe");

  runtime::forget_image(base);
  CHECK(kernel::GetModuleHandleA("game.exe") == nullptr);  // now a name outside the policy

  // The arguments are the host C runtime's until the title's are set.
  CHECK(kernel::__p___argc() != nullptr);
  CHECK(kernel::__p___argv() != nullptr);
  kernel::_register_thread_local_exe_atexit_callback(0);
}

// larpcity-neo#14: the millisecond timers are winmm's request (counted with
// every other caller's in the process), so another component's
// timeBeginPeriod/timeEndPeriod pair does not end them. With ntdll's request
// alone the pair below took the process back to 15.6 ms ticks (seen when no
// other process on the PC holds a fine timer; with one that does, this test
// cannot tell, and `by_winmm` is the check).
TEST(hle1_console_timers_are_winmm_s_and_outlive_another_caller) {
  const hle::runtime::ConsoleTimers made = hle::runtime::use_console_timers();
  CHECK(made.by_winmm);
  CHECK(!made.by_ntdll);
  CHECK(made.resolution_100ns != 0);
  CHECK(made.resolution_100ns <= 10'500);
  const HMODULE winmm = ::LoadLibraryExW(L"winmm.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  REQUIRE(winmm != nullptr);
  using Period = UINT(WINAPI*)(UINT);
  const auto begin = reinterpret_cast<Period>(::GetProcAddress(winmm, "timeBeginPeriod"));
  const auto end = reinterpret_cast<Period>(::GetProcAddress(winmm, "timeEndPeriod"));
  REQUIRE(begin != nullptr);
  REQUIRE(end != nullptr);
  // Somebody else's use of a fine timer, started and finished.
  CHECK(begin(1) == 0);
  CHECK(end(1) == 0);
  CHECK(begin(2) == 0);
  CHECK(end(2) == 0);
  ::Sleep(20);
  const u32 after = hle::runtime::timer_resolution_100ns();
  CHECK(after != 0);
  CHECK(after <= 10'500);
  // And a 1 ms sleep is one, far from a 15.6 ms tick. Each sleep is timed by
  // itself and the lower quartile is what is held against the bound, not the
  // mean: on a busy machine a sleep ends late by however long the thread
  // waits for a processor, and a few such sleeps took the mean past the
  // bound with the timer as fine as it should be. Load only ever lengthens a
  // sleep, while on a coarse tick every sleep after the first lasts a whole
  // tick (14 ms and more, #14's regression): there no more than one of the
  // 21 samples is short, so the sixth shortest still shows it.
  LARGE_INTEGER f{};
  ::QueryPerformanceFrequency(&f);
  std::array<double, 21> ms{};
  for (double& one : ms) {
    LARGE_INTEGER a{};
    LARGE_INTEGER b{};
    ::QueryPerformanceCounter(&a);
    ::Sleep(1);
    ::QueryPerformanceCounter(&b);
    one = static_cast<double>(b.QuadPart - a.QuadPart) * 1000.0 / static_cast<double>(f.QuadPart);
  }
  std::nth_element(ms.begin(), ms.begin() + 5, ms.end());
  const double lower_quartile_ms = ms[5];
  CHECK(lower_quartile_ms < 12.0);
}

// LARP_CCD_PIN: unset, the flavor's rule (no default changed); set, the one
// answer in both flavors for the modes that bind.
TEST(hle1_placement_ccd_pin_switch) {
  namespace placement = hle::placement;
  using placement::Mode;
  using placement::one_domain;
  // Unset: as before the switch, for every mode and flavor.
  for (const Mode mode : {Mode::Fast, Mode::Ccd}) {
    CHECK(one_domain(mode, false) == true);
    CHECK(one_domain(mode, false, std::nullopt) == one_domain(mode, false));
    CHECK(one_domain(mode, true, std::nullopt) == one_domain(mode, true));
  }
  CHECK(!one_domain(Mode::Fast, true));
  CHECK(one_domain(Mode::Ccd, true));
  // Set: the same in both flavors.
  for (const bool amd : {false, true}) {
    CHECK(one_domain(Mode::Fast, amd, true));
    CHECK(one_domain(Mode::Ccd, amd, true));
    CHECK(!one_domain(Mode::Fast, amd, false));
    CHECK(!one_domain(Mode::Ccd, amd, false));
  }
  using placement::parse_ccd_pin;
  CHECK(!parse_ccd_pin(std::nullopt).has_value());
  CHECK(!parse_ccd_pin("").has_value());
  CHECK(!parse_ccd_pin("  ").has_value());
  CHECK(!parse_ccd_pin("maybe").has_value());
  CHECK(parse_ccd_pin("1") == true);
  CHECK(parse_ccd_pin(" On ") == true);
  CHECK(parse_ccd_pin("0") == false);
  CHECK(parse_ccd_pin("NO") == false);
  // Two dies of 8 with equal caches; one die; a large-cache die beside a small one.
  using Caches = std::vector<std::pair<larp::u64, larp::u64>>;
  const Caches two = {{32 << 20, 0x00FF}, {32 << 20, 0xFF00}};
  const Caches one = {{32 << 20, 0xFFFF}};
  const Caches uneven = {{96 << 20, 0x00FF}, {32 << 20, 0xFF00}};
  CHECK(placement::largest_cache_domains(two, 0xFFFF) == 2);
  CHECK(placement::largest_cache_domains(one, 0xFFFF) == 1);
  CHECK(placement::largest_cache_domains(uneven, 0xFFFF) == 1);
  CHECK(placement::largest_cache_domains(two, 0x00FF) == 1);
  CHECK(placement::largest_cache_domains({}, 0xFFFF) == 0);
  // What the switch decides: one die's processors (a die that holds the
  // console's), or both dies'.
  const Caches large = {{32 << 20, 0x0000FFFF}, {32 << 20, 0xFFFF0000}};
  CHECK(placement::largest_cache_mask(large, 0xFFFFFFFF, one_domain(Mode::Fast, true, true)) == 0x0000FFFF);
  CHECK(placement::largest_cache_mask(large, 0xFFFFFFFF, one_domain(Mode::Fast, false, false)) == 0xFFFFFFFF);
  CHECK(placement::largest_cache_mask(large, 0xFFFFFFFF, one_domain(Mode::Fast, true)) == 0xFFFFFFFF);
  CHECK(placement::largest_cache_mask(large, 0xFFFFFFFF, one_domain(Mode::Fast, false)) == 0x0000FFFF);
}

// larp/hle/perf_switch.h: the words a switch takes, and that a switch says
// its default until it is set or forced.
TEST(hle1_perf_switch_values) {
  using hle::perfsw::switch_value;
  bool unknown = true;
  CHECK(!switch_value(std::nullopt, &unknown).has_value() && !unknown);
  CHECK(!switch_value("", &unknown).has_value() && !unknown);
  CHECK(!switch_value(" \t ", &unknown).has_value() && !unknown);
  for (const char* on : {"1", "on", "ON", "true", "Yes", " 1 ", "1 "}) CHECK(switch_value(on, &unknown) == true && !unknown);
  for (const char* off : {"0", "off", "False", "NO", " 0"}) CHECK(switch_value(off, &unknown) == false && !unknown);
  CHECK(!switch_value("2", &unknown).has_value() && unknown);
  CHECK(!switch_value("enable", &unknown).has_value() && unknown);
  hle::perfsw::Switch off_by_default{"LARP_TEST_SWITCH_NOT_SET_ANYWHERE", "a test's", false};
  hle::perfsw::Switch on_by_default{"LARP_TEST_SWITCH_NOT_SET_ANYWHERE", "a test's", true};
  CHECK(!off_by_default.on());
  CHECK(on_by_default.on());
  off_by_default.force(true);
  CHECK(off_by_default.on());
  off_by_default.force(std::nullopt);
  CHECK(!off_by_default.on());
  // The defaults the release ships with (a change here is a decision to
  // write down in design/HYBRID.md with its measurement).
  CHECK(!hle::perfsw::audio_decode_thread.by_default());
  CHECK(!hle::perfsw::dstorage_worker_handles.by_default());
  CHECK(!hle::perfsw::sound_threads.by_default());
  CHECK(!hle::perfsw::dstorage_store_zlib.by_default());
  CHECK(!hle::perfsw::residency_by_card.by_default());
}
