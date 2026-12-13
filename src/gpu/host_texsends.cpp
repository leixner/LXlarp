// host.rs's texture sends ahead of a submission (gpu-host-15b2; host.rs 8530-8900, 8925-8940). See host_texsends.h.
#include "larp/gpu/host_texsends.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <format>
#include <mutex>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include "larp/gpu/submit_profile.h"
#include <string>
#include <vector>
#include <utility>

#include "larp/core/log.h"
#include "larp/gpu/host_lists.h"
#include "larp/gpu/host_retire.h"
#include "larp/gpu/host_sends.h"
#include "larp/gpu/queues.h"
#include "larp/gpu/shadow_lookup.h"
#include "larp/gpu/submitzones.h"

namespace larp::gpu::host {

namespace {

// D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE.
constexpr u32 kCopyDest = 0x400;
constexpr u32 kCopySource = 0x800;

TexSendCalls g_calls = real_texsend_calls();

const TexSendCalls& t() noexcept { return g_calls; }
const SendCalls& s() noexcept { return send_calls(); }
const ListsCalls& l() noexcept { return lists_calls(); }

// The submitzones::host closure's end: `list` closed and sent to `queue`.
std::expected<void, WinError> close_and_execute(void* queue, ID3D12GraphicsCommandList* list) {
  if (auto closed = l().close(list); !closed) return std::unexpected(closed.error());
  auto cl = l().cast_command_list(list);
  if (!cl) return std::unexpected(cl.error());
  s().execute(queue, *cl);
  l().release(*cl);
  return {};
}

// The list of a send, open (the Rust's `let Some((lease, list)) = self.small_list() else { fail(..) }`); none: said.
std::optional<Small> list_for(Host& host, const char* none) {
  std::optional<Small> got = small_list(host);
  if (!got) s().fail(none);
  return got;
}

// The list's end: layer closed, closed and sent on the graphics queue.
std::expected<void, WinError> send_graphics(Host& host, ID3D12GraphicsCommandList* list) {
  l().layer_close(list);
  return submitzones::host([&] { return close_and_execute(host.queues[queues::kGraphics], list); });
}

// The list kept until `number` has finished, and the card's clock told.
void keep_sent(Host& host, u64 number, ListRef list, std::unique_ptr<list::HeldLease> lease) {
  Small sent;
  sent.list = std::move(list);
  sent.lease = std::move(lease);
  keep_small(number, std::move(sent), {});
  card_sent(host, queues::kGraphics);
}

std::mutex g_ready_mu;
std::optional<bool> g_ready;

bool parallel_mirrors_enabled() noexcept {
  char value[2]{};
  return GetEnvironmentVariableA("LARP_PARALLEL_MIRRORS", value, sizeof value) == 1 && value[0] == '1';
}

struct MirrorBatch {
  const std::vector<u64>& handles;
  void (*fn)(u64) = nullptr;
  bool balance = false;
  std::atomic<usize> next{0};
};

void make_mirror_chunks(MirrorBatch& batch) noexcept {
  constexpr usize kChunk = 4;
  const usize count = batch.handles.size();
  const auto fn = batch.fn;
  for (;;) {
    // Keep bulk claims cheap. Split the final few chunks so one worker
    // need not finish four expensive descriptor writes while others idle.
    const usize chunk = batch.balance && batch.next.load(std::memory_order_relaxed) + 32 >= count ? 1 : kChunk;
    const usize first = batch.next.fetch_add(chunk, std::memory_order_relaxed);
    if (first >= count) return;
    const usize last = std::min(first + chunk, count);
    for (usize i = first; i < last; ++i) fn(batch.handles[i]);
  }
}

void CALLBACK make_mirror_work(PTP_CALLBACK_INSTANCE, void* context, PTP_WORK) noexcept {
  make_mirror_chunks(*static_cast<MirrorBatch*>(context));
}

// The drain owns the handles until every callback has returned. Windows'
// thread pool reuses its workers across drains, avoiding a fresh OS thread
// for every streamed texture batch. The caller also claims chunks.
void run_parallel_handles(const std::vector<u64>& handles, void (*fn)(u64), bool drain) {
  if (handles.empty()) return;
  using Clock = std::chrono::steady_clock;
  const bool measure = submit_profile::enabled();
  const auto start = measure ? Clock::now() : Clock::time_point{};
  const auto record = [&](usize workers, Clock::time_point join) {
    if (!measure) return;
    const auto end = Clock::now();
    using Ns = std::chrono::nanoseconds;
    if (end - start >= std::chrono::milliseconds(8)) {
      log_text(Level::Info, "larp_gpu::host",
               std::format("slow mirror {}: handles={} callbacks={} elapsed_ms={:.3f} join_ms={:.3f}",
                           drain ? "updates" : "slots", handles.size(), workers,
                           std::chrono::duration<double, std::milli>(end - start).count(),
                           workers ? std::chrono::duration<double, std::milli>(end - join).count() : 0.0));
    }
    submit_profile::mirror_batch(drain, handles.size(), workers,
        static_cast<u64>(std::chrono::duration_cast<Ns>(end - start).count()),
        workers ? static_cast<u64>(std::chrono::duration_cast<Ns>(end - join).count()) : 0);
  };
  if (handles.size() < 16 || !parallel_mirrors_enabled()) {
    for (u64 handle : handles) fn(handle);
    record(0, {});
    return;
  }
  static const bool compact = [] {
    char value[2]{};
    return GetEnvironmentVariableA("LARP_MIRROR_COMPACT", value, sizeof value) == 1 && value[0] == '1';
  }();
  static const bool balance = [] {
    char value[2]{};
    return GetEnvironmentVariableA("LARP_MIRROR_BALANCE", value, sizeof value) == 1 && value[0] == '1';
  }();
  MirrorBatch batch{handles, fn, balance};
  std::array<PTP_WORK, 4> work{};
  const usize target = handles.size() >= 32 ? work.size() : usize{2};
  usize submitted = 0;
  for (; submitted < target; ++submitted) {
    const usize slot = compact ? 0 : submitted;
    if (!work[slot]) work[slot] = CreateThreadpoolWork(make_mirror_work, &batch, nullptr);
    if (!work[slot]) break;
    SubmitThreadpoolWork(work[slot]);
  }
  make_mirror_chunks(batch);
  const auto join = measure ? Clock::now() : Clock::time_point{};
  // All chunks have been claimed. Cancel only unstarted callbacks, then
  // join active callbacks before releasing the batch and its handles.
  const usize objects = compact && submitted ? 1 : submitted;
  for (usize i = 0; i < objects; ++i) {
    WaitForThreadpoolWorkCallbacks(work[i], compact ? TRUE : FALSE);
    CloseThreadpoolWork(work[i]);
  }
  record(submitted, join);
  if (drain && submitted) {
    static std::once_flag first;
    std::call_once(first, [&] {
      log_text(Level::Info, "larp_gpu::host",
               std::format("parallel mirror batch: {} handles, {} callbacks, compact={}", handles.size(), submitted, compact));
    });
  }
}

void mirror_drain_handles(const std::vector<u64>& handles) {
  run_parallel_handles(handles, [](u64 handle) { t().mirror_now(handle); }, true);
}
}  // namespace

const TexSendCalls& texsend_calls() noexcept { return g_calls; }

void set_texsend_calls(const TexSendCalls& calls) noexcept {
  const TexSendCalls real = real_texsend_calls();
  g_calls = calls;
  auto fill = [](auto& entry, auto real_entry) {
    if (entry == nullptr) entry = real_entry;
  };
  fill(g_calls.tex_take, real.tex_take);
  fill(g_calls.tex_due, real.tex_due);
  fill(g_calls.tex_tried, real.tex_tried);
  fill(g_calls.flips_took, real.flips_took);
  fill(g_calls.lingered, real.lingered);
  fill(g_calls.linger, real.linger);
  fill(g_calls.tex_nulled, real.tex_nulled);
  fill(g_calls.shader_read, real.shader_read);
  fill(g_calls.take_objects, real.take_objects);
  fill(g_calls.handle_sent, real.handle_sent);
  fill(g_calls.slots_showing, real.slots_showing);
  fill(g_calls.hosted_texture, real.hosted_texture);
  fill(g_calls.hosted_made, real.hosted_made);
  fill(g_calls.hosted_ready, real.hosted_ready);
  fill(g_calls.hosted_rest, real.hosted_rest);
  fill(g_calls.hosted_drained, real.hosted_drained);
  fill(g_calls.hosted_set_sent, real.hosted_set_sent);
  fill(g_calls.upload_copies, real.upload_copies);
  fill(g_calls.mips_submission, real.mips_submission);
  fill(g_calls.mips_take, real.mips_take);
  fill(g_calls.mips_sent, real.mips_sent);
  fill(g_calls.mips_remade, real.mips_remade);
  fill(g_calls.mirror_now, real.mirror_now);
  fill(g_calls.unmake_shown, real.unmake_shown);
  fill(g_calls.remake, real.remake);
  fill(g_calls.slot_nulled, real.slot_nulled);
  fill(g_calls.host_texture, real.host_texture);
  fill(g_calls.bracket, real.bracket);
  fill(g_calls.record_textures, real.record_textures);
  fill(g_calls.transitions, real.transitions);
  fill(g_calls.copy_from_buffer, real.copy_from_buffer);
  fill(g_calls.copy_texture, real.copy_texture);
  fill(g_calls.retire_buffer, real.retire_buffer);
  fill(g_calls.retire_host, real.retire_host);
  fill(g_calls.make_card_work, real.make_card_work);
}

void texture_send(Host& host, u64 number) {
  // The mip handles' first: a handle's slots are made again after its texture's copies, under the same holds.
  using submit_profile::TexturePhase;
  submit_profile::TextureTimer timer;
  mips_send(host, number);
  timer.finish(TexturePhase::Mips);
  auto drained = t().tex_take();
  timer.finish(TexturePhase::Take);
  if (drained) {
    texture_drain(host, number, std::move(*drained));
    timer.reset();
  }
  const std::vector<u64> due = t().tex_due();
  if (!due.empty()) {
    const u64 began = s().now();
    for (const u64 handle : due) {
      t().mirror_now(handle);
      t().tex_tried(handle);
    }
    const u64 now = s().now();
    t().flips_took(now > began ? now - began : 0);
  }
  timer.finish(TexturePhase::Due);
  // Last, so that a slot held on a released texture is flipped first: the slots whose released texture no list reads
  // any more.
  std::vector<std::pair<u64, HostedRef>> lingered = t().lingered(finished());
  for (auto& each : lingered) {
    auto [handle, hosted] = std::move(each);
    // (A slot shows only a texture that was made.)
    ID3D12Resource* const texture = t().hosted_made(hosted);
    if (texture != nullptr && t().unmake_shown(handle, texture)) {
      t().slot_nulled(handle);
      t().tex_nulled();
    }
  }
  timer.finish(TexturePhase::Linger);
}

void texture_drain(Host& host, u64 number, texevents::Drained drained) {
  submit_profile::TextureTimer timer;
  // Slots showing a texture whose memory was released keep it for the lists that may still read them.
  for (auto& each : drained.unbind) {
    auto [handle, hosted] = std::move(each);
    t().linger(handle, std::move(hosted), number);
  }
  drained.unbind.clear();
  if (!drained.uploads.empty()) {
    // (Its textures are the title's streamed ones, named by views in heaps: not tracked per flight.)
    s().graphics_send(host, queues::kSendEventTextures, [](const Touch&) { return false; });
    const u32 read = t().shader_read();
    std::optional<Small> got = list_for(host, "no host list for the texture events' uploads");
    if (!got) return;
    std::unique_ptr<list::HeldLease> lease = std::move(got->lease);
    ListRef list = std::move(got->list);
    got.reset();
    l().layer(list.get(), true, "layer: texture uploads");
    // Each texture moves once to the copy state and once out of it, however many uploads of it the drain has. (Each
    // with its texture, made here if neither the texture thread nor a slot needed it yet; one the host had no memory
    // for has no copy and no state.)
    std::unordered_set<const texevents::Hosted*> seen;
    seen.reserve(drained.uploads.size());
    std::vector<std::pair<const HostedRef*, ID3D12Resource*>> textures;
    textures.reserve(drained.uploads.size());
    for (const texevents::Upload& u : drained.uploads) {
      if (!seen.insert(u.hosted.get()).second) continue;
      if (ID3D12Resource* const texture = t().hosted_texture(u.hosted)) textures.emplace_back(&u.hosted, texture);
    }
    std::vector<Transition> to_copy;
    to_copy.reserve(textures.size());
    for (const auto& [h, texture] : textures) {
      if (t().hosted_ready(*h)) to_copy.push_back(Transition{texture, read, kCopyDest});
    }
    std::vector<Transition> to_read;
    to_read.reserve(textures.size());
    for (const auto& [h, texture] : textures) to_read.push_back(Transition{texture, kCopyDest, read});
    // The list's last submission finished; live textures and upload buffers (retired below, held by the drain until
    // then), footprints inside them.
    auto sent = [&]() -> std::expected<void, WinError> {
      if (!to_copy.empty()) t().transitions(list.get(), to_copy);
      for (const texevents::Upload& upload : drained.uploads) {
        std::optional<std::vector<std::pair<u32, Footprint>>> copies = t().upload_copies(upload);
        if (!copies) continue;
        ID3D12Resource* const texture = t().hosted_made(upload.hosted);
        if (texture == nullptr) continue;
        for (const auto& [subresource, footprint] : *copies) {
          t().copy_from_buffer(list.get(), texture, subresource, upload.buffer(), footprint);
        }
      }
      if (!to_read.empty()) t().transitions(list.get(), to_read);
      return send_graphics(host, list.get());
    }();
    if (!sent) {
      s().fail(std::format("the texture events' uploads could not be sent ({})", error_text(sent.error())));
      return;
    }
    for (const auto& [h, texture] : textures) t().hosted_set_sent(*h, number);
    keep_sent(host, number, std::move(list), std::move(lease));
  }
  // Until this submission has finished (it is counted started). The Rust's Upload: the texture, then the buffer.
  for (texevents::Upload& each : drained.uploads) {
    texevents::Upload upload = std::move(each);
    if (ID3D12Resource* const buffer = upload.buffer()) t().retire_buffer(texevents::ResourceRef::share(buffer));
    upload.hosted.reset();
    upload.from = texevents::ResourceRef();
  }
  drained.uploads.clear();
  timer.finish(submit_profile::TexturePhase::Upload);
  mirror_drain_handles(drained.mirrors);
  timer.finish(submit_profile::TexturePhase::Mirrors);
}

void mips_send(Host& host, u64 number) {
  using Kind = mips::Op::Kind;
  // The kept textures' look at the card's memory, once a submission.
  t().mips_submission();
  std::vector<mips::Op> ops = t().mips_take();
  if (ops.empty()) return;
  struct Seen {
    HostedRef hosted;
    ID3D12Resource* texture;
    u32 state;
  };
  std::vector<Seen> seen;
  // Keep the vector in first-use order for final transitions and resource release.
  std::optional<std::unordered_map<const texevents::Hosted*, usize>> index;
  // (A texture the host had no memory for has no copy and no state.)
  auto find = [&seen, &index](const HostedRef& hosted) -> std::optional<usize> {
    if (!index && seen.size() >= 16) {
      index.emplace().reserve(seen.size() * 2);
      for (usize i = 0; i < seen.size(); ++i) index->emplace(seen[i].hosted.get(), i);
    }
    if (index) {
      if (auto it = index->find(hosted.get()); it != index->end()) return it->second;
    } else {
      for (usize i = 0; i < seen.size(); ++i)
        if (seen[i].hosted.get() == hosted.get()) return i;
    }
    ID3D12Resource* const texture = t().hosted_texture(hosted);
    if (texture == nullptr) return std::nullopt;
    const u32 state = t().hosted_ready(hosted) ? t().hosted_rest(hosted) : kCopyDest;
    if (index) index->emplace(hosted.get(), seen.size());
    seen.push_back(Seen{hosted, texture, state});
    return seen.size() - 1;
  };
  auto move_to = [&seen](usize i, u32 state, std::vector<Transition>& barriers) {
    if (seen[i].state != state) {
      barriers.push_back(Transition{seen[i].texture, seen[i].state, state});
      seen[i].state = state;
    }
  };
  s().graphics_send(host, queues::kSendMipHandles, [](const Touch&) { return false; });
  std::optional<Small> got = list_for(host, "no host list for the mip handles' copies");
  if (!got) return;
  std::unique_ptr<list::HeldLease> lease = std::move(got->lease);
  ListRef list = std::move(got->list);
  got.reset();
  l().layer(list.get(), true, "layer: mip handles' copies");
  struct Show {
    u64 handle;
    HostedRef hosted;
    mips::Promotion promotion;
  };
  std::vector<Show> shows;
  std::vector<texevents::ResourceRef> buffers;
  // The list's last submission finished; live textures and upload buffers (retired below, held until then),
  // footprints and subresources inside them.
  auto sent = [&]() -> std::expected<void, WinError> {
    std::vector<Transition> barriers;
    auto flush = [&] {
      if (!barriers.empty()) t().transitions(list.get(), barriers);
      barriers.clear();
    };
    for (const mips::Op& op : ops) {
      switch (op.kind) {
        case Kind::Upload: {
          buffers.push_back(op.buffer);
          const std::optional<usize> i = find(op.into);
          if (!i) continue;
          move_to(*i, kCopyDest, barriers);
          flush();
          for (const auto& [subresource, footprint] : op.copies) {
            t().copy_from_buffer(list.get(), seen[*i].texture, subresource, op.buffer.get(), footprint);
          }
          break;
        }
        case Kind::Copy: {
          const std::optional<usize> f = find(op.from);
          const std::optional<usize> i = find(op.into);
          if (!f || !i) continue;
          move_to(*f, kCopySource, barriers);
          move_to(*i, kCopyDest, barriers);
          flush();
          for (const auto& [source, destination] : op.subresources) {
            t().copy_texture(list.get(), seen[*i].texture, destination, seen[*f].texture, source);
          }
          break;
        }
        case Kind::Shows: {
          (void)find(op.into);
          shows.push_back({op.handle, op.into, op.promotion});
          break;
        }
      }
    }
    for (usize i = 0; i < seen.size(); ++i) move_to(i, t().hosted_rest(seen[i].hosted), barriers);
    if (!barriers.empty()) t().transitions(list.get(), barriers);
    return send_graphics(host, list.get());
  }();
  if (!sent) {
    s().fail(std::format("the mip handles' copies could not be sent ({})", error_text(sent.error())));
    return;
  }
  for (const Seen& each : seen) t().hosted_drained(each.hosted);
  for (const auto& [handle, hosted, promotion] : shows) {
    t().hosted_set_sent(hosted, number);
    // One exchanged with no drain's copies behind it waited behind the handle's entry: it is the entry from here on,
    // before the handle's slots are made again below.
    t().handle_sent(handle, hosted);
    // A loaded handle's upload is on the queue ahead of anything sent from here on (mips::level_image).
    t().mips_sent(handle, number, promotion);
  }
  keep_sent(host, number, std::move(list), std::move(lease));
  // Until this submission has finished (it is counted started).
  for (texevents::ResourceRef& buffer : buffers) t().retire_buffer(std::move(buffer));
  buffers.clear();
  // drop(seen), drop(ops): in order, each its fields in the Rust's order.
  for (Seen& each : seen) each.hosted.reset();
  seen.clear();
  for (mips::Op& op : ops) {
    switch (op.kind) {
      case Kind::Upload:
        op.into.reset();
        op.buffer = texevents::ResourceRef();
        break;
      case Kind::Copy:
        op.from.reset();
        op.into.reset();
        break;
      case Kind::Shows:
        op.into.reset();
        break;
    }
  }
  ops.clear();
  // Small groups rarely amortize a temporary slot vector. Keep each
  // lookup adjacent to its remakes, including repeated handles. A large
  // individual slot list can still use the parallel worker path.
  const bool parallel = parallel_mirrors_enabled();
  if (!parallel || shows.size() <= 4) {
    for (auto& each : shows) {
      auto [handle, hosted, promotion] = std::move(each);
      const std::vector<u64> slots = t().slots_showing(handle);
      t().mips_remade(slots.size());
      if (parallel)
        run_parallel_handles(slots, [](u64 slot) { t().remake(slot); }, false);
      else
        for (const u64 slot : slots) t().remake(slot);
    }
  } else {
    std::vector<u64> remakes;
    for (auto& each : shows) {
      auto [handle, hosted, promotion] = std::move(each);
      const std::vector<u64> slots = t().slots_showing(handle);
      t().mips_remade(slots.size());
      remakes.insert(remakes.end(), slots.begin(), slots.end());
    }
    if (!remakes.empty()) {
      run_parallel_handles(remakes, [](u64 slot) { t().remake(slot); }, false);
    }
  }
}

void object_send(Host& host, u64 number) {
  std::vector<texevents::ObjectUpload> uploads = t().take_objects();
  if (uploads.empty()) return;
  s().graphics_send(host, queues::kSendObjectTextures, [&uploads](const Touch& touch) {
    for (const texevents::ObjectUpload& u : uploads) {
      if (touch.textures.contains(reinterpret_cast<usize>(u.host.get()))) return true;
    }
    return false;
  });
  // Each texture is taken once to the copy layout and once out of it.
  std::set<usize> seen;
  std::vector<barriers::Texture> to_copy;
  std::vector<barriers::Texture> back;
  for (const texevents::ObjectUpload& u : uploads) {
    if (!seen.insert(reinterpret_cast<usize>(u.host.get())).second) continue;
    auto [there, from] = t().bracket(*u.host);
    to_copy.insert(to_copy.end(), there.begin(), there.end());
    back.insert(back.end(), from.begin(), from.end());
  }
  std::optional<Small> got = list_for(host, "no host list for the texture events' uploads into texture objects");
  if (!got) return;
  std::unique_ptr<list::HeldLease> lease = std::move(got->lease);
  ListRef list = std::move(got->list);
  got.reset();
  l().layer(list.get(), true, "layer: uploads into texture objects");
  // The list's last submission finished; live textures and upload buffers (retired below, held until then),
  // footprints inside them.
  auto sent = [&]() -> std::expected<void, WinError> {
    t().record_textures(list.get(), to_copy);
    for (const texevents::ObjectUpload& u : uploads) {
      for (const auto& [subresource, footprint] : u.copies) {
        t().copy_from_buffer(list.get(), t().host_texture(*u.host), subresource, u.buffer.get(), footprint);
      }
    }
    t().record_textures(list.get(), back);
    return send_graphics(host, list.get());
  }();
  if (!sent) {
    s().fail(std::format("the texture events' uploads into texture objects could not be sent ({})",
                         error_text(sent.error())));
    return;
  }
  keep_sent(host, number, std::move(list), std::move(lease));
  // Until this submission has finished (it is counted started).
  for (texevents::ObjectUpload& each : uploads) {
    texevents::ObjectUpload u = std::move(each);
    t().retire_buffer(std::move(u.buffer));
    t().retire_host(std::move(u.host));
  }
}

bool card_ready(Host& host) {
  std::lock_guard lock(g_ready_mu);
  if (g_ready) return *g_ready;
  std::expected<CardWork, WinError> made = t().make_card_work(host);
  if (made) {
    CardWorkSlot& slot = card_work();
    std::lock_guard work_lock(slot.mu);
    slot.work = std::move(*made);
    g_ready = true;
  } else {
    l().log(Level::Warn, std::format("copies in the card's memory: off; the compare pass could not be made error={}",
                                     error_text(made.error())));
    g_ready = false;
  }
  return *g_ready;
}

void fill_texsends_hooks() {
  shadow::LookupHooks lookup = shadow::lookup_hooks();
  lookup.card_ready = [] {
    Host* const h = host();
    return h != nullptr && card_ready(*h);
  };
  shadow::set_lookup_hooks(lookup);
}

namespace detail {
void reset_card_ready() noexcept {
  std::lock_guard lock(g_ready_mu);
  g_ready.reset();
}
}  // namespace detail

}  // namespace larp::gpu::host
