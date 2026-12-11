// The table of title buffers (gpu/shadow_table.h): shadow.rs has no tests of
// its own for it, so these go through its public functions with stand-ins
// for the hooks, and the refdiff mode gpu-shadow-table runs it against the
// Rust's lines.
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "check.h"
#include "larp/gpu/bufobj.h"
#include "larp/gpu/descriptor_stage.h"
#include "larp/gpu/regions.h"
#include "larp/gpu/shadow_table.h"

using namespace larp;
namespace sh = larp::gpu::shadow;
namespace sd = larp::gpu::shadow::detail;
namespace bo = larp::gpu::bufobj;
namespace rg = larp::gpu::regions;
namespace st = larp::gpu::descriptor::stage;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

std::string g_asked;
sh::Registered g_class;
usize g_windows = 0;

void fresh() {
  sd::reset();
  bo::detail::reset();
  rg::detail::reset();
  g_asked.clear();
  g_class = sh::Registered{};
  g_windows = 0;
  sh::ShadowHooks hooks;
  hooks.registering = [](usize, usize) { return std::exchange(g_class, sh::Registered{}); };
  hooks.stale_entry = [](bool had) { g_asked += had ? " stale1" : " stale0"; };
  hooks.retire = [](sh::ShadowRef copy) { g_asked += " retire" + std::to_string(copy->id); };
  hooks.owned_upload = [](const sh::ShadowRef& copy, sh::Upload why) {
    g_asked += " up" + std::to_string(copy->id) + ":" + std::to_string(static_cast<unsigned>(why));
  };
  hooks.windows_over = [](u64, u64) { return g_windows; };
  sh::set_shadow_hooks(hooks);
}

// A copy for the entry `key`, as the lookup makes one.
sh::ShadowRef copy_for(sd::Key key, u64 id, bool readback = false) {
  const sd::Writing table = sd::buffers_mut();
  sd::Entry& entry = table.map.find(key)->second;
  auto copy = std::make_shared<sh::Shadow>();
  copy->id = id;
  copy->taken = entry.taken;
  copy->readback = readback;
  if (entry.object != nullptr && entry.object->in_class()) copy->uploaded = entry.object;
  entry.shadow = copy;
  return copy;
}

std::string take_asked() { return std::exchange(g_asked, {}); }

// The table's entries, and one of them, read with the table's lock let go
// again (the functions under test take it themselves).
usize entries() { return sd::buffers().map.size(); }
sd::Entry entry_at(sd::Key key) {
  const sd::Reading table = sd::buffers();
  const auto found = table.map.find(key);
  return found != table.map.end() ? found->second : sd::Entry{};
}

}  // namespace

TEST(gpu_shadow_table_registers_tells_the_staged_views_and_answers) {
  fresh();
  const u64 opened = sd::opened();
  const u64 told = st::seq();
  sh::register_buffer(1, 0x1000, 0x1000);
  sh::register_buffer(2, 0x1400, 0x100);
  sh::register_buffer(3, 0x4000, 0x24);
  CK(sd::opened() == opened + 3 && st::seq() == told + 3);
  CK(sh::meets_registered(0x1fff, 1) && !sh::meets_registered(0x2000, 0x2000) && sh::meets_registered(0x3fff, 2));
  CK(sh::meets_registered(0x1800, 0) && !sh::meets_registered(0x4024, 0));
  {
    const sd::Reading table = sd::buffers();
    // The innermost buffer that holds the ask; one that only starts inside does not.
    CK(sd::holding(table.map, 0x1400, 0x1480) == sd::Key{0x1400, 2});
    CK(sd::holding(table.map, 0x1400, 0x1600) == sd::Key{0x1000, 1});
    CK(sd::holding(table.map, 0x1800, 0x2001) == std::nullopt && sd::holding(table.map, 0x800, 0x900) == std::nullopt);
    // The span of asks that find the same holder: from the inner buffer's end to the next buffer's start.
    const auto span = sd::holding_span(table.map, 0x1800, 0x1900);
    REQUIRE(span.has_value());
    CK(span->key == sd::Key{0x1000, 1} && span->from == 0x1500 && span->until == 0x4000);
    const auto inner = sd::holding_span(table.map, 0x1410, 0x1420);
    REQUIRE(inner.has_value());
    CK(inner->key == sd::Key{0x1400, 2} && inner->from == 0x1400 && inner->until == 0x4000);
    const auto last = sd::holding_span(table.map, 0x4000, 0x4010);
    REQUIRE(last.has_value());
    CK(last->from == 0x4000 && last->until == ~u64{0});
    CK(!sd::holding_span(table.map, 0x4000, 0x4025).has_value());
  }
  // A view padded to 16 B is found by the buffer's own size, if its elements end inside it.
  CK(sh::view_extent(0x4000, 0x30, 0x4024) == 0x24 && sh::view_extent(0x4000, 0x30, 0x4028) == 0x30);
  CK(sh::view_extent(0x4000, 0x20, 0x4020) == 0x20 && sh::view_extent(0x4000, 0x40, 0x4010) == 0x40);
  CK(sh::view_extent(0x4000, 0x24, 0x4024) == 0x24 && sh::view_extent(0x4000, 0, 0) == 0);
  CK(sh::view_extent(0x5000, 0x30, 0x5010) == 0x30 && sh::view_extent(~u64{0} - 8, 0x10, 0) == 0x10);
  // The same key again: the longer of the two ranges is told.
  sh::register_buffer(1, 0x1000, 0x800);
  const auto changes = st::changes_in(told + 3, st::seq());
  REQUIRE(changes.has_value() && changes->size() == 1);
  CK((*changes)[0] == std::pair<u64, u64>{0x1000, 0x2000});
  sh::unregister(9, 0x1000);
  CK(st::seq() == told + 4);
  sh::unregister(1, 0x1000);
  CK(st::seq() == told + 5 && !sh::meets_registered(0x1000, 0x400) && sh::meets_registered(0x1400, 1));
  CK(sh::in_null_page(0xffff) && !sh::in_null_page(0x1'0000) && take_asked().empty());
  sd::reset();
}

TEST(gpu_shadow_table_taken_buffers_replace_upload_and_go) {
  fresh();
  sh::register_buffer(1, 0x2000, 0x1000);
  const auto old = copy_for({0x2000, 1}, 7);
  sh::register_buffer(2, 0x2800, 0x100);
  // A taken buffer over both: their entries go, the copy is retired, the windows over it are counted.
  const u64 refused = rg::refused_count(rg::Refused::WindowBefore);
  g_class = sh::Registered{sh::Registered::Kind::Taken, false, nullptr};
  g_windows = 2;
  sh::register_buffer(3, 0x2400, 0x800);
  CK(take_asked() == " stale0 stale1 retire7");
  CK(rg::refused_count(rg::Refused::WindowBefore) == refused + 2);
  CK(entries() == 1 && entry_at({0x2400, 3}).taken && !entry_at({0x2400, 3}).upload);
  // A write lock closed before the copy is made waits for it; after, it goes up.
  CK(sh::taken_written(0x2000) == std::nullopt && sh::taken_written(0x2400) == false);
  CK(entry_at({0x2400, 3}).upload);
  CK(!sh::readback_written(0x2400));
  const auto copy = copy_for({0x2400, 3}, 8, true);
  const u64 opened = sd::opened();
  CK(sh::taken_written(0x2400) == true && sd::opened() == opened && take_asked() == " up8:1");
  CK(sh::readback_written(0x2400) && take_asked() == " up8:2" && !sh::readback_written(0x2000));
  // Taken with initial data: the entry says so.
  g_class = sh::Registered{sh::Registered::Kind::Taken, true, nullptr};
  sh::register_buffer(4, 0x6000, 0x100);
  CK(entry_at({0x6000, 4}).upload && entry_at({0x6000, 4}).taken && take_asked().empty());
  // Released: out with its copy.
  CK(sh::let_go_taken(0x2400) && take_asked() == " retire8" && !sh::let_go_taken(0x2400) && !sh::let_go_taken(0x2000));
  CK(entries() == 1);
  sd::reset();
}

TEST(gpu_shadow_table_buffer_objects_register_write_and_go) {
  fresh();
  sh::register_buffer(1, 0x3000, 0x1000);
  copy_for({0x3000, 1}, 1);
  // An object registered inside its creation takes the place of what lies over its bytes, its own key too.
  const auto a = bo::Object::make(0x3000, 0x200, 1, 0, bo::Heap::WcHeap, true, false);
  (void)bo::created(a);
  g_class = sh::Registered{sh::Registered::Kind::Uploaded, false, a};
  sh::register_buffer(1, 0x3000, 0x200);
  CK(take_asked() == " retire1" && entries() == 1 && entry_at({0x3000, 1}).object == a);
  // One no resource registered: under key 0.
  const auto b = bo::Object::make(0x3400, 0x24, 1, 0, bo::Heap::WcHeap, false, false);
  (void)bo::created(b);
  sh::register_object(b);
  CK(entry_at({0x3400, 0}).object == b);
  CK(sh::view_extent(0x3400, 0x30, 0x3420) == 0x24);
  // Before its first use a close sends nothing; with its copy the whole object goes up.
  CK(sh::object_written(a) == bo::Closed::BeforeUse && take_asked().empty());
  copy_for({0x3000, 1}, 2);
  CK(sh::object_written(a) == bo::Closed::Sent && take_asked() == " up2:1");
  // A mirrored buffer registered over an object of the class is counted.
  sh::register_buffer(5, 0x3100, 0x10);
  CK(bo::detail::counts()[bo::detail::kOverlaid] == 1);
  // Once it has left the class its new copy is a mirrored one: a close sends nothing through here.
  a->leave(bo::Leave::ReadLock);
  copy_for({0x3000, 1}, 3);
  CK(sh::object_written(a) == bo::Closed::BeforeUse);
  sh::register_buffer(6, 0x3180, 0x10);
  CK(bo::detail::counts()[bo::detail::kOverlaid] == 1);
  // Let go: its entries, not the others'.
  const u64 told = st::seq();
  sh::let_go_object(a);
  CK(take_asked() == " retire3" && st::seq() == told + 1 && entries() == 3);
  sh::let_go_object(a);
  CK(st::seq() == told + 1 && take_asked().empty());
  sd::reset();
  bo::detail::reset();
}

TEST(gpu_shadow_table_kept_answers_end_with_the_tables_next_change) {
  fresh();
  sh::register_buffer(1, 0x8000, 0x1000);
  const auto copy = copy_for({0x8000, 1}, 5);
  std::optional<sd::Span> span;
  {
    const sd::Reading table = sd::buffers();
    span = sd::holding_span(table.map, 0x8100, 0x8200);
  }
  REQUIRE(span.has_value());
  sd::keep(sd::Kept{sd::opened(), span->from, span->until, 0x9000, copy});
  CK(sd::kept(0x8100, 0x8200) == copy && sd::kept(0x8000, 0x9000) == copy && sd::kept(0x8000, 0x9001) == nullptr);
  CK(sd::kept(0x7fff, 0x8100) == nullptr && sh::view_extent(0x8000, 0x1010, 0x8010) == 0x1010);
  // Another thread has none of this thread's answers.
  bool other = true;
  std::thread([&] { other = sd::kept(0x8100, 0x8200) != nullptr; }).join();
  CK(!other);
  // Four at a time; a fifth takes the oldest's place.
  for (u64 i = 1; i <= 4; ++i) sd::keep(sd::Kept{sd::opened(), 0x10'0000 * i, 0x10'0000 * i + 0x100, ~u64{0}, copy});
  CK(sd::kept(0x8100, 0x8200) == nullptr && sd::kept(0x10'0000, 0x10'0010) == copy && sd::kept(0x40'0000, 0x40'0001) == copy);
  // The table opened for a change: no answer is given any more.
  sh::unregister(7, 0x1234);
  CK(sd::kept(0x10'0000, 0x10'0010) == nullptr && sd::kept(0x40'0000, 0x40'0001) == nullptr);
  sd::reset();
}

TEST(gpu_shadow_table_heap_buffer_is_the_outermost_of_the_graphics_heap) {
  fresh();
  constexpr usize kHeap = 0x4'0000'0000;
  rg::reserved(kHeap, 0x10'0000, 0x2040'2000, 0x27, 0x2404, false);
  REQUIRE(rg::in_graphics_heap(kHeap, kHeap + 0x10'0000));
  sh::register_buffer(1, kHeap, 0x10'0000);
  sh::register_buffer(2, kHeap, 0x8'0000);
  sh::register_buffer(3, kHeap + 0x1000, 0x100);
  sh::register_buffer(4, 0x9000, 0x100);
  {
    const sd::Reading table = sd::buffers();
    const std::pair<u64, u64> whole{kHeap, kHeap + 0x10'0000};
    CK(sd::heap_buffer(table.map, {kHeap + 0x1000, 3}) == whole && sd::heap_buffer(table.map, {kHeap, 2}) == whole);
    CK(sd::heap_buffer(table.map, {kHeap, 1}) == whole);
    CK(sd::heap_buffer(table.map, {0x9000, 4}) == std::nullopt && sd::heap_buffer(table.map, {0x9000, 5}) == std::nullopt);
  }
  sd::reset();
  rg::detail::reset();
}

// Upstream #5470: the copy of a buffer the title releases, or of an entry registered again under the same key, is
// retired, and only once the table's lock is let go (the hook reads the table, which it could not under the lock).
TEST(gpu_shadow_table_released_and_replaced_copies_are_retired_after_the_lock) {
  fresh();
  sh::ShadowHooks hooks = sh::shadow_hooks();
  hooks.retire = [](sh::ShadowRef copy) {
    g_asked += " retire" + std::to_string(copy->id) + ":" + std::to_string(entries());
  };
  sh::set_shadow_hooks(hooks);
  sh::register_buffer(1, 0x3000, 0x1000);
  sh::register_buffer(2, 0x5000, 0x1000);
  std::weak_ptr<sh::Shadow> released = copy_for({0x3000, 1}, 11);
  sh::unregister(1, 0x3000);
  CK(take_asked() == " retire11:1" && released.expired());
  // Registered again under the same key: the old entry's copy is retired.
  std::weak_ptr<sh::Shadow> replaced = copy_for({0x5000, 2}, 12);
  sh::register_buffer(2, 0x5000, 0x800);
  CK(take_asked() == " retire12:1" && replaced.expired());
  CK(entry_at({0x5000, 2}).end == 0x5800 && entry_at({0x5000, 2}).shadow == nullptr);
  // An entry without a copy retires nothing.
  sh::unregister(2, 0x5000);
  CK(take_asked().empty() && entries() == 0);
  sd::reset();
}
