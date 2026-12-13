// Command allocators and command lists (port of larp-gpu list.rs).
//
// The title's inlined code writes packets into a list only while its put
// pointer is below a limit, and calls the list's method otherwise. Our lists
// keep the pointer and every limit at zero, so every command reaches the
// table as a call.
//
// Each list records onto a host command list as its methods are called; draw
// state lives in draw.rs. Methods not written log once with their caller, so
// a run lists what to do next.
//
// What a list asks of parts not ported yet (the host device and its lists,
// the draw state, descriptor records, barriers, the query recording half,
// shadow copies, regions, pieces, bufobj, heapfeed, rt, rootsize, pipeline,
// texture, cardzones, framewaits) goes through ListHooks. The host's command
// list itself is a real ID3D12GraphicsCommandList, which the copies, clears,
// resolves and legacy barriers are recorded on here. With no `host` hook
// there is no host device: lists have no host side and record nothing, as
// the Rust does without one.
//
// Not ported: what the Rust builds only with its `diagnostics` feature (the
// capture's lines, pass recorder, copy statistics, the DispatchX line, the
// write counts of queues.rs, `host_parts`) and Tracy's thread name.
#pragma once

#include <array>
#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "larp/gpu/object.h"
#include "larp/gpu/pageable.h"
#include "larp/gpu/query.h"
#include "larp/gpu/queue.h"
#include "larp/gpu/resource.h"

struct ID3D12GraphicsCommandList;
struct ID3D12GraphicsCommandList7;
struct ID3D12Resource;
struct D3D12_RENDER_TARGET_VIEW_DESC;
struct D3D12_DEPTH_STENCIL_VIEW_DESC;

namespace larp::gpu::list {

using object::Hresult;
using object::Iid;
using object::This;

inline constexpr std::array<Iid, 4> kAllocatorIids = {
    object::guid(0x6102dee4, 0xaf59, 0x4b09, {0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24}),
    kPageableIids[0],
    kPageableIids[1],
    kPageableIids[2],
};

// The list interfaces up to ID3D12GraphicsCommandList6 (the table has all
// their slots): those whose ids are the same as on PC, the console's own
// List5 and List6 (the title asks for List6), then the device child's.
inline constexpr std::array<Iid, 10> kListIids = {
    object::guid(0x7116d91c, 0xe7e4, 0x47ce, {0xb8, 0xc6, 0xec, 0x81, 0x68, 0xf4, 0x37, 0xe5}),
    object::guid(0x5b160d0f, 0xac1b, 0x4185, {0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55}),
    object::guid(0x553103fb, 0x1fe7, 0x4557, {0xbb, 0x38, 0x94, 0x6d, 0x7d, 0x0e, 0x7c, 0xa7}),
    object::guid(0x38c3e585, 0xff17, 0x412c, {0x91, 0x50, 0x4f, 0xc6, 0xf9, 0xd7, 0x2a, 0x28}),
    object::guid(0x6fda83a7, 0xb84c, 0x4e38, {0x9a, 0xc8, 0xc7, 0xbd, 0x22, 0x01, 0x6b, 0x3d}),
    object::guid(0x8754318e, 0xd3a9, 0x4541, {0x98, 0xcf, 0x64, 0x5b, 0x50, 0xdc, 0x48, 0x74}),
    object::guid(0x55050859, 0x4024, 0x474c, {0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74}),
    object::guid(0xc3827890, 0x4024, 0x474c, {0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74}),
    kPageableIids[1],
    kPageableIids[2],
};

// The console's list creation: type, flags, node mask and barrier batch size
// in a description.
struct ListDesc {
  u32 kind;
  u32 flags;
  u32 nodes;
  u32 barrier_batch;
};

// A resource barrier as titles pass it: type, flags, then a resource and
// either a subresource and two states (transition) or a second resource
// (aliasing). The same layout as the host's.
struct Barrier {
  u32 kind;
  u32 flags;
  This first;
  u64 second;
  u64 last;
};
static_assert(sizeof(Barrier) == 32);

// A copy location as titles pass it, laid out as the host's: a resource,
// then a subresource index (type 0) or a placed footprint (type 1).
struct CopyLocation {
  This resource;
  u32 kind;
  resource::PlacedFootprint footprint;
};
static_assert(sizeof(CopyLocation) == 48 && offsetof(CopyLocation, footprint) == 16);

struct Rect {
  i32 left;
  i32 top;
  i32 right;
  i32 bottom;
};

// D3D12_VIEWPORT.
struct Viewport {
  f32 x, y, width, height, min_depth, max_depth;
};

// The buffer views of draw.rs, as titles pass them.
struct VertexView {
  u64 address;
  u32 size;
  u32 stride;
};
struct IndexView {
  u64 address;
  u32 size;
  u32 format;
};

// A host command list with what it keeps for its commands (host.rs's
// HostList), and a list's draw state (draw.rs's State): the host's and the
// draw module's, opaque here.
struct HostList;
struct RecordState;

// ---- Device methods ----

// Slot 0x48.
Hresult create_allocator(This device, u32 kind, const Iid* iid, This* out);
// Slot 0x60. Lists start open, as in D3D12. `pipeline` is the list's initial
// pipeline (null: none), bound until the title sets another, as after a
// reset.
Hresult create_list(This device, u32 nodes, u32 kind, This allocator, This pipeline, const Iid* iid, This* out);
// Slot 0x248, the console's list creation.
Hresult create_list_x(This device, const ListDesc* desc, This allocator, This pipeline, const Iid* iid, This* out);

// ---- A list's recording, for the layer's other parts ----

// The host list behind a title list, if there is a host GPU.
[[nodiscard]] const HostList* host_list(This self);
// All the host lists a closed title list was recorded into, in order: its
// earlier parts (cut at its value writes and waits), then its current one.
// For a submission that runs them at once, which takes only lists without
// waits.
[[nodiscard]] std::vector<const HostList*> host_lists_of(This self);

// The host list and draw state of a title list, the state's lock held while
// this lives.
struct Recording {
  const HostList* host = nullptr;
  RecordState* state = nullptr;
  std::unique_lock<std::mutex> lock;
};
// with_state: of a title list of ours, if there is a host GPU.
[[nodiscard]] std::optional<Recording> state_of(This self);
// with_recording: of the title's list `self`, if it is one of ours (its
// function table is ours) and has a host list: for work of the layer's that
// a hooked call of the title records in the middle of the list (rt.rs).
[[nodiscard]] std::optional<Recording> recording(This self);

// A command of the title's about to be recorded into the list uses title
// texture `resource` in a way that needs legacy state `state`
// (HostList::uses): nothing for a resource with no host texture.
void uses(const HostList* list, This resource, u32 state);

// The title's copy of a readback item's level, where it states it
// (copyback's `item_copy`): subresource `subresource` of title texture
// `resource` into the item's block `buffer` at `footprint`, recorded in
// title list `self` where it stands, as a read back of the texture copy's.
// False if there is no list or host copy.
bool copy_into_block(This self, This resource, u32 subresource, ID3D12Resource* buffer,
                     const resource::PlacedFootprint& footprint);

// Indirect executions dropped since the last call.
[[nodiscard]] u64 take_indirect() noexcept;

// ---- Submissions (the queue's side; QueueHooks' list entries) ----

// The submission of `lists` has run: each gives its descriptor tables' slots
// back (State::tables_done). A list cut at waits keeps them: its state goes
// with its last part.
void tables_done(std::span<const This> lists);
// Whether list `self` recorded a wait for a memory value (with waits cut
// into lists).
[[nodiscard]] bool cut_list(This self);
// Takes the host sides of submitted lists without waits for memory values
// (each once, however often the submission names it) and leaves each list a
// closed host list for its next reset: what was taken, and which of them run
// in what order. A list cut at its bottom-of-pipe writes gives its parts in
// order, its upload memory and draw state going with the last.
[[nodiscard]] queue::Taken detach(std::span<const This> lists);
// Takes the host sides of the submitted `lists`, part by part, and leaves
// each list a closed host list for its next reset, as detach does. What
// comes back is in the order the queue runs it: a new entry starts at every
// part that has waits; host lists without waits join the entry before them.
// The list's upload memory and draw state (its dynamic descriptor slots) go
// with its last part, which runs last.
// shortcut: a list the submission names a second time runs again only if it
// has no wait and its host lists are in the entry being filled; otherwise
// the second naming is dropped (logged once).
[[nodiscard]] std::vector<queue::Part> detach_parts(std::span<const This> lists);
// The host sides of lists whose submission has run (submissions are waited
// for; the taken lists' order names the ones it ran, by their place): what
// they held is let go, and the host lists are given back (their allocators
// with them) and kept for the lists' next needs.
void recycle(queue::Taken taken);
// The host lists of a submission's taken lists (Detached::host of each), by
// their place: what the host's execution runs in the order the Taken names.
[[nodiscard]] std::vector<const HostList*> hosts_of(const queue::Taken& taken);

// ---- Hooks into parts not ported yet ----

// host.rs's Repeat: what a title's list holds that its host lists do not
// show, told to the first host list a submission takes.
struct Repeat {
  // The title recorded a wait for earlier work (pipeline sync 0x420) into it.
  bool syncs;
  // It is submitted again with no reset since its last submission.
  bool again;
  // Submitted again, and what its first submission took did work besides
  // the title's pipeline syncs.
  bool worked;
};

// host.rs's StepFrom: what made a copy or fill step.
enum class StepFrom : u8 { CopyRegion, CopyResource, FillTable, FillRoot, FillUpload, FillFootprint };

// barriers.rs's Wait: the layer's own waits around a copy on the card.
enum class Wait : u8 { ClampAfter, CopyBefore, CopyBetween, CopyAfter };

// regions.rs's Refused.
enum class Refused : u8 { Rects, ReadBack, Write, Constants, Copy, Window, WindowPart, WindowBefore, CopyPart };

// askwhy.rs's Who, for the asks made here.
enum class Who : u8 { CopySource, CopyDest };

// A title buffer's host copy (shadow.rs's Shadow), shared; opaque here.
using Shadow = std::shared_ptr<const void>;

// Each is named for the Rust function it stands for; null: the part is not
// there. A HostList or RecordState handed out by a hook is let go through the
// `drop` hook that was set when it was made.
struct ListHooks {
  // --- host.rs: the device ---
  bool (*host)() = nullptr;       // host::host().is_some()
  bool (*host_late)() = nullptr;  // host::late
  // Host::new_list: open, on one of this thread's allocators. Null with the error's text.
  HostList* (*host_new_list)(std::string* error) = nullptr;
  HostList* (*host_new_closed_list)() = nullptr;  // Host::new_closed_list (null: failed)
  // HostList::mark_title: the host list is a title list's (not one of the
  // layer's own), on every one made here.
  void (*host_list_mark_title)(HostList* list) = nullptr;
  void (*host_list_drop)(HostList* list) = nullptr;
  // Host::uav_buffer(Pool::Bind, bytes): a reference of the caller's, or null.
  ID3D12Resource* (*host_uav_buffer)(u64 bytes) = nullptr;
  // Host::read_back_buffer(Pool::ReadBack, bytes): a reference of the caller's, or null.
  ID3D12Resource* (*host_read_back_buffer)(u64 bytes) = nullptr;
  // Host::rtv(slot, texture, desc) and Host::dsv(texture, desc): a CPU descriptor handle.
  usize (*host_rtv)(u32 slot, ID3D12Resource* texture, const D3D12_RENDER_TARGET_VIEW_DESC* desc) = nullptr;
  usize (*host_dsv)(ID3D12Resource* texture, const D3D12_DEPTH_STENCIL_VIEW_DESC* desc) = nullptr;
  // --- host.rs: HostList ---
  ID3D12GraphicsCommandList* (*host_list_commands)(const HostList* list) = nullptr;    // HostList::list (borrowed)
  ID3D12GraphicsCommandList7* (*host_list_commands7)(const HostList* list) = nullptr;  // HostList::list7 (borrowed)
  void (*host_list_open)(const HostList* list) = nullptr;
  void (*host_list_close)(const HostList* list) = nullptr;
  void (*host_list_reset)(const HostList* list) = nullptr;
  void (*host_list_release)(const HostList* list) = nullptr;
  bool (*host_list_untouched)(const HostList* list) = nullptr;
  // HostList::noted_barrier: a barrier of the title's was recorded on it.
  void (*host_list_noted_barrier)(const HostList* list) = nullptr;
  // HostList::pix_set_marker / pix_begin_event / pix_end_event: the title's
  // PIX marker and events, where markers are forwarded (gpu/pix.h).
  void (*host_list_pix_set_marker)(const HostList* list, std::string_view name) = nullptr;
  void (*host_list_pix_begin_event)(const HostList* list, std::string_view name) = nullptr;
  void (*host_list_pix_end_event)(const HostList* list) = nullptr;
  u64 (*host_list_scratch_kept)(const HostList* list) = nullptr;
  void (*host_list_end_at_write)(const HostList* list) = nullptr;
  bool (*host_list_ends_at_write)(const HostList* list) = nullptr;
  void (*host_list_mark)(const HostList* list, Repeat repeat) = nullptr;
  bool (*host_list_uses)(const HostList* list, This resource, const std::shared_ptr<resource::HostTexture>& copy,
                         u32 wanted) = nullptr;
  void (*host_list_keep)(const HostList* list, ID3D12Resource* object) = nullptr;
  void (*host_list_defer_copy)(const HostList* list, u8* dst, const u8* src, usize len, StepFrom from) = nullptr;
  void (*host_list_defer_fill)(const HostList* list, u8* dst, const u8* src, usize len, StepFrom from) = nullptr;
  // `buffer`: a reference handed to the list. `rows`: the bytes of a row, the rows, the title's pitch.
  void (*host_list_defer_read_back)(const HostList* list, ID3D12Resource* buffer, u8* dst,
                                    std::array<usize, 3> rows) = nullptr;
  void (*host_list_defer_write)(const HostList* list, u8* dst, queue::Written what, usize bytes) = nullptr;
  void (*host_list_defer)(const HostList* list, std::function<void()> work) = nullptr;
  // HostList::upload(host, size): a mapped upload buffer alive until the list
  // is reset; `buffer` a reference of the caller's. False: none.
  bool (*host_list_upload)(const HostList* list, u64 size, ID3D12Resource** buffer, u8** data) = nullptr;
  // HostList::queries().hold(answers).
  void (*host_list_hold_answers)(const HostList* list, std::shared_ptr<query::Answers> answers) = nullptr;
  // --- draw.rs: State ---
  RecordState* (*draw_state_new)() = nullptr;  // State::default()
  void (*draw_state_drop)(RecordState* state) = nullptr;
  void (*draw_set_pipeline)(RecordState* state, This pipeline) = nullptr;
  void (*draw_tables_done)(RecordState* state) = nullptr;
  void (*draw_clear)(RecordState* state) = nullptr;
  void (*draw_replay)(RecordState* state, const HostList* list) = nullptr;
  void (*draw_reset)(RecordState* state, This pipeline) = nullptr;
  void (*draw_upload_block)(RecordState* state, u64 at, u64 len) = nullptr;
  void (*draw_set_topology)(RecordState* state, const HostList* list, u32 topology) = nullptr;
  void (*draw_set_viewports)(RecordState* state, const HostList* list, std::span<const Viewport> viewports) = nullptr;
  void (*draw_set_scissors)(RecordState* state, const HostList* list, std::span<const Rect> rects) = nullptr;
  void (*draw_set_blend_factor)(RecordState* state, const HostList* list, const std::array<f32, 4>* factor) = nullptr;
  void (*draw_set_stencil_ref)(RecordState* state, const HostList* list, u32 reference) = nullptr;
  void (*draw_set_depth_bounds)(RecordState* state, const HostList* list, f32 min, f32 max) = nullptr;
  void (*draw_set_quad_mask)(RecordState* state, u64 mask) = nullptr;
  void (*draw_set_heaps)(RecordState* state, std::span<const This> heaps) = nullptr;
  void (*draw_set_table)(RecordState* state, bool compute, u32 slot, u64 handle) = nullptr;
  void (*draw_set_constants)(RecordState* state, bool compute, u32 slot, std::span<const u32> values,
                             u32 offset) = nullptr;
  void (*draw_set_view)(RecordState* state, bool compute, u32 slot, u64 address, u64 size) = nullptr;
  void (*draw_set_index_buffer)(RecordState* state, const IndexView* view) = nullptr;
  void (*draw_clear_vertex_buffers)(RecordState* state, u32 start, u32 count) = nullptr;
  void (*draw_set_vertex_buffers)(RecordState* state, u32 start, std::span<const VertexView> views) = nullptr;
  void (*draw_set_targets)(RecordState* state, const HostList* list, std::span<const u64> handles, u64 depth) = nullptr;
  void (*draw_draw)(RecordState* state, const HostList* list, u32 vertices, u32 instances, u32 first,
                    u32 first_instance) = nullptr;
  void (*draw_draw_indexed)(RecordState* state, const HostList* list, u32 indices, u32 instances, u32 first, i32 base,
                            u32 first_instance) = nullptr;
  void (*draw_dispatch)(RecordState* state, const HostList* list, u32 x, u32 y, u32 z, bool threads) = nullptr;
  void (*draw_dispatch_mesh)(RecordState* state, const HostList* list, u32 x) = nullptr;
  // State::execute_indirect(list, (kind, stride, max), arguments, count).
  bool (*draw_execute_indirect)(RecordState* state, const HostList* list, u32 kind, u32 stride, u32 max, u64 arguments,
                                std::optional<u64> count) = nullptr;
  void (*draw_queried)(RecordState* state, const HostList* list, bool ran) = nullptr;
  // --- query.rs, the recording half ---
  void (*query_begin)(const HostList* list, This heap, u32 kind, u32 index) = nullptr;
  void (*query_end)(const HostList* list, This heap, u32 kind, u32 index) = nullptr;
  // hand_over: the title's queries open on `list`, for take_over on the host
  // list that continues it (which takes them over, null included).
  void* (*query_hand_over)(const HostList* list) = nullptr;
  void (*query_take_over)(const HostList* list, void* open) = nullptr;
  // --- barriers.rs ---
  void (*barriers_title_transition)(const HostList* list, usize resource, u32 subresource, u32 before,
                                    u32 after) = nullptr;
  void (*barriers_wait)(const HostList* list, Wait wait) = nullptr;
  void (*barriers_sync_wait)(const HostList* list) = nullptr;
  bool (*barriers_title_groups)(const HostList* list, u32 count, const u8* groups) = nullptr;
  // --- descriptor.rs ---
  // rtv_record / dsv_record: the view recorded at `handle`: its resource, and
  // its host description if it has one (RtvRecord::desc / depth_desc).
  bool (*descriptor_rtv_record)(u64 handle, This* resource, D3D12_RENDER_TARGET_VIEW_DESC* desc,
                                bool* has_desc) = nullptr;
  bool (*descriptor_dsv_record)(u64 handle, This* resource, D3D12_DEPTH_STENCIL_VIEW_DESC* desc,
                                bool* has_desc) = nullptr;
  // --- shadow.rs ---
  Shadow (*shadow_find)(u64 address, u64 len) = nullptr;
  u64 (*shadow_left)(const void* shadow, u64 address) = nullptr;
  u64 (*shadow_offset)(const void* shadow, u64 address) = nullptr;
  ID3D12Resource* (*shadow_buffer)(const void* shadow) = nullptr;  // Shadow::buffer (borrowed)
  // Shadow::refresh(list, address, len, Ask::sized(who, len)).
  void (*shadow_refresh)(const Shadow& shadow, const HostList* list, u64 address, u64 len, Who who) = nullptr;
  void (*shadow_gpu_writes)(const Shadow& shadow, const HostList* list, u64 address, u64 len) = nullptr;
  // --- regions.rs ---
  bool (*regions_owned)(usize at, usize len) = nullptr;
  bool (*regions_touches_owned)(usize at, usize len) = nullptr;
  bool (*regions_touches_taken)(usize at, usize len) = nullptr;
  void (*regions_refused)(Refused kind, usize at, usize len) = nullptr;
  // --- the rest ---
  bool (*heapfeed_holds)(u64 at, u64 len) = nullptr;
  bool (*pieces_holds)(u64 at, u64 len) = nullptr;
  void (*pieces_refused_list_write)(u64 at, u64 len) = nullptr;  // pieces::refused(Refused::ListWrite, ..)
  void (*bufobj_destination)(usize at, usize len) = nullptr;
  bool (*bufobj_in_one)(usize at, usize len) = nullptr;
  bool (*rt_size_copied)(const HostList* list, usize to, usize from, u64 len) = nullptr;
  void (*pipeline_bound)(This pipeline) = nullptr;
  std::optional<u64> (*rootsize_bound)(bool compute, bool uav, u32 slot, u64 address) = nullptr;
  // texture::host_written; without it resource::note_host_written, which it comes down to.
  void (*texture_host_written)(This resource) = nullptr;
  // texture::committed; without it a one-byte read of each page through the kernel.
  bool (*texture_committed)(const u8* at, usize len) = nullptr;
  void (*cardzones_own_start)(const HostList* list) = nullptr;  // cardzones::own(list, cardzones::START)
  void (*framewaits_happened_draw)() = nullptr;                 // framewaits::happened(Then::Draw)
  // dlssfg::discard_recording(list): at the list's reset and at its end.
  void (*dlssfg_discard_recording)(This list) = nullptr;
};
void set_list_hooks(const ListHooks& hooks) noexcept;
[[nodiscard]] const ListHooks& list_hooks() noexcept;
// Fast-path flag: true when host_list_commands/host_list_commands7 are bound
// directly to HostList::list / HostList::list7 (cleared automatically by any
// custom set_list_hooks override).
[[nodiscard]] bool direct_host_list() noexcept;
void register_direct_host_list(ID3D12GraphicsCommandList* (*commands)(const HostList*),
                               ID3D12GraphicsCommandList7* (*commands7)(const HostList*)) noexcept;

// Installs the lists into the queues (QueueHooks' list entries), keeping the
// other hooks.
void install() noexcept;

// ---- The title's recording threads (LARP_OPT_RECORD_PRIORITY, upstream #3751) ----
// The title runs its fourteen job threads at HIGHEST and the threads that record its lists at NORMAL. On a host with
// fewer cores than the title keeps busy, the scheduler lets any ready job thread go first, and the long recording
// tasks at a frame's end wait (upstream measured 2.3 ms less a frame, +-0.45, on an 8-core Ryzen 7 3700X with an RTX
// 3080). At a reset of one of the title's lists: a thread below HIGHEST is raised to it while the setting asks, and
// put back to what it had when it no longer does; a thread at HIGHEST or above (the render thread), or whose
// priority is unreadable, is left as it is; nothing is ever lowered below where it was.
void recording_priority();
// At each frame-rate line: with LARP_OPT_RECORD_PRIORITY=ab, says how the recording threads ran over its frames and
// switches for the next ones (each thread follows at its next list reset).
void record_priority_line();

namespace detail {
// The most host lists kept idle, and the most upload memory they may keep
// between them.
inline constexpr usize kIdleMostLists = 1024;
inline constexpr u64 kIdleMostBytes = u64{256} << 20;
// Tests: the host lists kept idle and the scratch bytes they keep; the
// cleared draw states kept.
[[nodiscard]] std::pair<usize, u64> idle() noexcept;
[[nodiscard]] usize spare_states() noexcept;
// Tests: lets the idle host lists and spare states go, forgets the memory
// value waits have named, and zeroes the counts.
void reset() noexcept;
}  // namespace detail

}  // namespace larp::gpu::list
