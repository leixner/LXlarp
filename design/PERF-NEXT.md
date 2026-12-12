# Performance: what comes after Codex's list

Date: 2026-12-12. A code review of `main` at `f3624b3` (0.2.0), looking for performance work beyond the six items
Codex is doing now. Nothing here is implemented or measured. Read with `design/PERF-ROADMAP.md` and
`design/PERF-RESEARCH.md`: both were written on 2026-12-09, before the C++ layer became the default. Many of their
items say "waits for the port", and the port is done: pager, card memory, heap feed, queues, ray tracing, shadow
copies and the host submission path are all C++ now (`src/gpu`, about 92,000 lines). Everything below can be done
in this tree.

**Codex's list (not repeated here):** elevated rendering-thread priority (`LARP_OPT_RECORD_PRIORITY`), Rust's
direct-mapped heap writes, small buffer and heap upload batching, parallel texture descriptor mirroring, command
recording delays and native fence waits, asynchronous submission.

**What decides everything:** the logs show about 23 to 30 ms of every frame that depends on neither the draw count
nor the resolution (`PERF-RESEARCH.md` F3, F4), on cards from an RTX 2070 SUPER to a 5080. Items that cut GPU queue
time (B1, B2) aim at it directly; items that cut CPU time (A1 to A5) only show on PCs where the CPU chain is the
limit. Run the measurement in section D before ranking B1 against the CPU items.

## A. CPU: build and architecture

### A1. Link-time and profile-guided optimisation (low effort, every module)

- **Now:** no `/GL` or `/LTCG`, no PGO (`CMakeLists.txt`). The layer is about 280 files in static libraries, so
  nothing is inlined across files. Release builds use `/O2 /Ob2` per file only.
- **Change:** `/GL` + `/LTCG` for the release presets and the package build. Then PGO
  (`/GENPROFILE` → `/USEPROFILE`), trained on a driven in-game run or, as a start, on `larp_unit` and the
  `refdiff_*` replays.
- **Expected:** 5 to 15% less CPU across the layer, which is the usual range for large C++ code bases with this
  structure (estimate, not measured here). No change to any output.
- **Effort:** LTCG half a day (link time and memory go up). PGO 2 to 3 days including a repeatable training run.
- **Risk:** low. Watch the deflate miscompile (issue #28) and any other `/O2` file exceptions under LTCG.

### A2. Direct calls in place of the hook tables (structural)

- **Now:** modules call each other through 120 `*Calls`/`*Hooks` tables with **1,915 function-pointer slots**
  (`include/larp/gpu`), filled at `install()`/switch-on time. This was needed while each call could go to Rust or
  C++. The 0.2.0 package links no Rust (`LARP_RUST_GPU=OFF`), so every such call is an indirect branch that no
  compiler can inline, even with LTO. Examples on the per-draw path: `DrawHooks` (`include/larp/gpu/draw.h:178`),
  `list::hooks()` in `src/gpu/list_win.cpp`.
- **Change:** for the native build, bind the hot tables at compile time: a header per table that, under
  `LARP_NATIVE_LAYER`, defines the slot as an inline call to the C++ function; the table stays for the Rust-linked
  build and the tests. Start with the per-draw and per-submission tables (draw, list, descriptor, tablefill, host
  list, defer); leave the rare ones alone.
- **Expected:** less CPU per draw and per submission, and A1 then inlines across the boundaries. Unknown size
  until profiled; the CPU-chain-limited PCs (an RTX 5080 idle 40% of the frame, `PERF-RESEARCH.md` R6) are where
  it shows.
- **Effort:** 1 to 2 weeks for the hot tables, done mechanically per table. **Risk:** low to medium (the refdiff
  tests exercise the same functions).

### A3. mimalloc for the layer's own allocations (low effort)

- **Now:** mimalloc serves only the title's `XMemAlloc` blocks (`apps/larp/native_runtime.cpp`). The layer's own
  `new`/`std::vector`/`std::string` go to the process heap: there is no global `operator new` outside the test guard
  (`include/larp/core/arena.h`), and `src/gpu` alone has 1,292 `std::vector` uses. The Rust release ran its whole
  layer on mimalloc, and its own profile put heap allocation at 6% of the recording threads' samples *with*
  mimalloc (`PERF-ROADMAP.md` item 5).
- **Change:** replace global `operator new`/`delete` (all forms, including aligned and nothrow) with
  `mi_new`/`mi_free` in `larp.exe`, behind a switch (`LARP_SYSTEM_HEAP=1` keeps the process heap, as the Rust's
  did). `malloc` in the static CRT can stay.
- **Expected:** a few percent of recording CPU, more on contended threads. Measure with `LARP_PERF_LOG=1`.
- **Effort:** 1 day. **Risk:** low (watch for memory freed across the `operator new`/`free` boundary in C APIs).

### A4. No mutex on every title list call

- **Now:** every call the title makes on a command list goes through `recording()` → `state_of()`, which locks
  that list's `state_mu` (`src/gpu/list_win.cpp:2086-2101`), although one thread records a list at a time.
  `list_win.cpp` has 28 lock sites, `descriptor_stage_win.cpp` 35 and `texevents_registry_win.cpp` 60.
  `PERF-ROADMAP.md` item 5 flagged the same pattern in the Rust.
- **Change:** owner-thread recording: the list records its owner at reset; calls from the owner skip the lock, and
  any other thread takes the slow path (and is counted, to find the cases). Then review the per-draw lock sites in
  the other two files the same way.
- **Expected:** part of `PERF-ROADMAP.md` item 5's 20-40% of recording CPU (estimate). **Effort:** 3 to 5 days.
  **Risk:** medium (any real cross-thread use must be found first; the counter tells).

### A5. Transient table lists by content

- **Now:** a tester's `tablefill` counts show 21,654 fills building 19,967 transient lists (159,160 entries) a
  frame: almost nothing is reused. The shaders already index the heap directly (SM 6.6, `createHandleFromHeap`);
  the cost is the CPU's per-draw walk from the title's table to a list of host slots, with residency (`stand`) and
  variant views (twins, byte views, format views) on the way (`include/larp/gpu/draw_tables.h`).
- **Change:** first count distinct list contents per frame (a hash of the resolved words). If many repeat, key the
  lists by content and reuse their offset in `t<SLOT_TABLES>` (`design/ARCHITECTURE.md` 6.3 "Tables"). A full
  "1:1 native descriptor ABI" is not possible on D3D12: texture views cannot be made from raw console descriptor
  bits in a shader.
- **Effort:** counter 1 day; cache 5 to 8 days if the counter says yes. **Risk:** low to medium.

## B. GPU queue time (the 23-30 ms block)

### B1. A real async compute queue

- **Now:** the title's four compute queues run on host queue `kCompute`, which is a **second DIRECT queue**
  (`include/larp/gpu/queues.h:22-23`; the Rust's reason in `queues.rs:75-82`: the host lists are all made as
  direct lists, and the layer moves textures to graphics states on them). Two direct queues share the graphics
  engine, so the title's compute work cannot overlap its graphics work the way it does on the console. On top of
  that, a send goes behind every compute flight wherever a shader may read through a heap-indexed view
  (`queues.rs:40-62`).
- **Change:** make `kCompute` a `D3D12_COMMAND_LIST_TYPE_COMPUTE` queue: compute-typed host lists and preludes for
  the title's compute submissions, and the layer's graphics-state moves taken to the graphics queue (enhanced
  barriers have compute-queue layouts for the rest). Then narrow the "behind every flight" waits by tracking which
  resources heap-indexed views can reach.
- **Expected:** on cards that are the limit (most 8 GB testers), up to the share of the frame the title runs as
  async compute. Unknown until measured: `LARP_ONE_QUEUE=1` is the free check (if fps does not drop with one queue,
  the two queues are already serialised and this item is the reason why).
- **Effort:** 2 to 4 weeks. **Risk:** high (ordering mistakes show as flicker or device removal). The largest
  possible gain on this list.

### B2. Ray-tracing rehydrates as full builds

- **Now:** every `RehydrateRaytracingAccelerationStructureBatched2X` becomes a full GPU build from the geometry
  (`src/gpu/rt_jobs.cpp:163-193`), including a rehydrate onto a place where a structure already stands
  (`kCRehydrateOver`). The dehydrated blob that identifies the structure is ignored (`(void)cpu`).
- **Change:** cache built bottom-level structures by a hash of the dehydrated blob and its geometry; a repeat
  becomes a clone copy (`CopyRaytracingAccelerationStructure`) or nothing when the same structure already stands
  there. Spread first-time builds over frames only as an opt-in (it can change pixels for a frame).
- **Expected:** GPU time on streaming-heavy frames; size unknown. The counters `kCRehydrates` and
  `kCRehydrateOver` with `LARP_CARD_TIMES=1` give it. **Effort:** 4 to 6 days. **Risk:** medium.

### B3. Turn on the upstream fixes that are already ported

These are in the C++ tree, ported from upstream and the Neo patches, and **off by default** until their gate was
run. None needs code; each needs an A/B run:

| Switch | What | Evidence |
|---|---|---|
| `LARP_NEO_PAGER_PARK=1` | the streaming thread parks instead of spinning on a full pool (`src/gpu/pager_win.cpp:822`) | spins in every 8 GB log; upstream: frame p95 66.65 → 56.85 ms |
| `LARP_NEO_RT_COUNTS_ON_CARD=1` | ray-tracing bookkeeping on the card (`src/gpu/rt_ready_win.cpp:111`) | upstream: graphics-queue time 40.20 → 35.59 ms |
| `LARP_NEO_CARD_RESERVE=1`, `LARP_NEO_CARD_TRIM=1` | video-memory reservation and cache trim (`src/gpu/neo_card_win.cpp`) | the RX 6600 log is over budget 97% of the time |
| `LARP_NEO_PIPELINES_AHEAD=1`, `LARP_NEO_PIPELINE_MISS_WORKER=1` | pipelines made ahead; a miss made by a worker | multi-second first-use stalls in 5 of 32 runs |
| `LARP_NEO_SPLIT_LATE_SUBMISSIONS=1` | large late submissions sent in two closed groups (upstream #3326, `src/gpu/host_sendprep.cpp:220`) | upstream's |
| `LARP_NEO_STREAM_SMALL_RESERVE=1` | upstream's small-stream reserve (#4097, `src/gpu/pager_win.cpp:57`) | upstream's |

Run them one at a time against the 0.2.0 default, then together. The pager park and RT counts are the two with
upstream numbers.

## C. Memory and stutter

- **C1. Budget-change notification.** Nothing registers
  `IDXGIAdapter3::RegisterVideoMemoryBudgetChangeNotificationEvent`, and there is no `MakeResident`/`Evict`. The
  system's budget falls 350 to 800 MB during every logged run. React to the event by trimming the layer's caches at
  once (`PERF-ROADMAP.md` item 2). 2 days, plus the live stream budget later.
- **C2. Start-up pipeline loads.** One blob file per pipeline, each read whole and hashed, and a fixed 3 s
  `kHoldEmptyMs` wait (`src/gpu/pipeline_make_win.cpp:210`): 24-36 s to the menu with a full cache. A pack file
  with an index, and releasing the hold after the tier the last runs drew (`PERF-ROADMAP.md` item 7). 4 to 6 days.
- **C3. RAM.** Shader containers and translations for all ~84,000 pipelines are kept for the whole run
  (`PERF-ROADMAP.md` item 8). 3 to 5 days; matters on 16 GB PCs.

## D. Measure before ranking

One driven in-world run on a free PC with `LARP_CARD_TIMES=1`, `LARP_PERF_LOG=1` and
`LARP_LOG=info,larp_gpu::host=debug`, then a second leg with `LARP_ONE_QUEUE=1`
(`python -I tools/neo_perf_report.py play.log` reads both). It answers:

- whether the frame is card-limited or CPU-chain-limited on that PC (which half of this document applies);
- how much queue time is cross-queue waits (B1) and ray-tracing builds (B2);
- the copy queue line Codex's upload batching changes;
- which threads are busiest (A2 to A4).

A sampling profile of one in-world minute (Tracy or ETW/WPA) on a CPU-limited PC is the next step after that: no
log line splits the CPU side between the title, the layer's recording and the runtime's services.

## Suggested order

1. A1 (LTCG) and A3 (mimalloc): small, safe, every PC.
2. B3: the measurement runs for the switches that are already written.
3. Section D's measurement, which ranks B1, B2 and A5.
4. A4 and A2 for CPU-limited PCs, B1 for card-limited ones: the two larger projects.
