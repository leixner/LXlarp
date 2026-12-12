# Performance roadmap: structural wins for fps, 1% lows and smoothness

> **Status, 2026-12-12 (LXlarp++ 0.2.0):** the port this document waits for is done. Since Neo Test 7 the C++
> layer is the default, and the 0.2.0 package links no Rust. Every "Where" below that says "waits for the port" or
> names a Rust file now means the C++ module of the same name in `src/gpu` (`pager_win.cpp`, `cardmem_win.cpp`,
> `mips_win.cpp`, `queues.cpp`, `rt_*.cpp`, `shadow*.cpp`, `host_*.cpp`, `draw*.cpp`). Items 1, 2 and 6 exist there
> as switches that are still off by default (`LARP_NEO_PIPELINES_AHEAD`, `LARP_NEO_PIPELINE_MISS_WORKER`,
> `LARP_NEO_CARD_RESERVE`, `LARP_NEO_CARD_TRIM`, `LARP_NEO_PAGER_PARK`). The current list of what to do next is
> `design/PERF-NEXT.md`; the Rust line numbers below are kept as they were written.

Date: 2026-12-09. Analysis and research only; nothing here is implemented. Individual hot functions are being
tuned by the benchmark work; this document is about the larger, structural items.

**Continued in `design/PERF-RESEARCH.md`** (the same day, later): ten testers' logs across card classes, one
ranked list over this roadmap's items, the carried switches and new candidates, and the measurements that
decide it. Three things there change how this document reads: finding 1 below holds for this card only (the
"busy" share counts a host queue standing at a wait, and an RTX 5060 shows 95% busy with no thread waiting
for the card in 93% of its windows); item 6 moves to the front (the pager spins in every 8 GB log, and its patch exists);
and quick win Q1 also has to read the copy queue's line (every submission goes behind a fence of the copy
queue).

Sources read: the released Rust layer at 06c7b857 (`<build root>\rel-src`, paths below are relative to
`crates\larp-gpu\src` unless they start with `C:` for this repo), 32 driven-run logs
(`<dev machine>\larp-e2e\v125final\shots-*\play.log`, `<run notes>\pkg\shots-rel*\play.log`),
`<run notes>\VISUAL-TEST-2.md`, `<dev machine>\larp-v125\rc126rc2\notes.md`, `<dev machine>\larp-v125\second\stall-measure.md`,
`cpu-regress.md`, and `design/ARCHITECTURE.md`. No new run was made (see "Measured and estimated").

## 1. Where the time goes (from the existing logs)

All figures: RTX 3070 Ti 8 GB, 12 logical processors, 31 GiB RAM, in-world 5 s windows (1,500 draws a frame
or more), 1,809 windows from 32 runs.

| Figure | 10th pct | median | 90th pct |
|---|---|---|---|
| fps | 18.7 | 23.5 | 30.2 |
| frame time, ms | 33.2 | 42.5 | 53.5 |
| "preparing" (submit thread), ms a frame | 5.9 | 9.4 | 14.0 |
| submit thread waiting for the card, ms a frame | 0.0 | 0.0 | 1.4 |
| draws a frame | 3,226 | 6,169 | 9,137 |
| card busy (a host queue has our work), % | 77 | 93 | 99 |
| 99th-percentile time between presents, ms | 44.3 | 61.8 | 94.0 |

Five findings decide the ranking below.

1. **At 1440p this card is limited by the GPU queues, not by the submit thread.** In the sixteen 1440p runs
   (DLSS quality, 1712x960 rendered) the median is 19-22 fps, the card has our work queued 91-97% of the time,
   the submit thread waits for the card 0.0-0.3 ms a frame, and Reflex holds the title's update thread 2-19 ms
   before each tick (it only does that when the card is the limit). "Preparing" is 9-14 ms of a 45-52 ms
   frame (22%), on a thread that is not the limiter here.
2. **Most of the frame does not depend on resolution or on draws.**
   - Same route, about 7,200 draws: 848x480 rendered (720p output, 2x frame generation) gives 40-43 ms a
     frame; 1712x960 rendered gives 47-50 ms. Four times the pixels cost about 8 ms.
   - Over all windows, frame ms = 32.6 + 0.0020 x draws, r = 0.09. Windows with 1,500-3,000 draws still
     take 33 ms (30 fps) with the card 81% busy. Preparing = 3.8 + 0.00094 x draws, r = 0.65.
   - So roughly 30 ms of every frame is spent with the host queues occupied by work that is neither pixel
     shading nor per-draw. **No existing log says what that work is.** The candidates are in item 3.
3. **The 1% low is 40% below the average, and worse where the card's memory is full.** 1440p runs: average
   20-23 fps, 1% low 11.6-14.7 fps (p99 68-86 ms). 720p runs, which leave 0.7-1.0 GB under the budget: average
   24-33, 1% low 17-23. In 7 of the 16 1440p runs the card's use reached or passed the lowest budget the
   system gave during the run (e.g. 6,654 MB used, budget down to 6,541 MB); the budget starts at 7,249 MB
   and falls to 6,430-6,900 MB while the run goes on.
4. **The longest stalls are single pipeline creations from a cached blob.** Five of 32 runs have a stall of
   1.8-8.7 s whose log line is "a draw or dispatch waited for its pipeline in play": four with
   `made_by_this_thread=true` and `from_blob_longest_ms` 1,802-7,689 (the time is inside the driver's
   creation call, with a valid blob; the others created in the same runs took about 9 ms each), one waiting
   8.6 s for a worker. `created_in_play_compiled=0` in all: nothing was compiled.
5. **Other stalls over 1 s** (60 gaps in 32 runs): start-up at t+15 s (ray-tracing set-up, 1.0-1.6 s),
   world entry at t+70-120 s (1.2-2.8 s, every run), and late gaps of 1.2-10 s with no log line, all with
   the card's use within 200-700 MB of its budget (`drive1`: 8.0 s and 10.1 s at 5,549/6,499 and 5,695/6,652
   MB).

What this means for other cards: on a faster card the GPU part shrinks and the limiter becomes the CPU chain
(the title's recording threads, then the one submit thread). That is consistent with the reports of 20-60 fps
on high-end cards. Items 4 and 5 are for that case; items 1-3 are for this card and for the tails everywhere.

### What the layer already does (not candidates)

Checked in the source, so they do not appear as items: enhanced barriers only, one host `Barrier` call per
title call (`barriers.rs:997-1019`, device refused without them `host.rs:3340-3368`); bindless shaders, root
signatures with `CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED` (`pipeline/host.rs:1376-1377`), no `CopyDescriptors` per
draw (only at heap creation, `descriptor/host.rs:618`); host lists recorded at once on the title's own
threads, one per title list (`list.rs:7-9`); state calls deduplicated (`draw.rs:2438-2840`); GPU upload heaps
(log: `card memory the CPU maps supported=true way="GPU_UPLOAD"`); late submission with a landing thread
(`host.rs:5019-5045`); residency priorities (`residency.rs`); Reflex (`reflex.rs`); thread placement, process
power throttling off, 1 ms timer (`C:src/hle/runtime_win.cpp:298`); a warm manifest and a drawn-pipelines list
(`pipeline/manifest.rs`, `pipeline/created.rs`); decoded-texture store for DirectStorage
(`C:src/hle/modules/dstorage/store_win.cpp`).

## 2. Ranked items (best expected gain per effort first)

Baseline for the ranges: 1440p DLSS quality on this card, about 21 fps, 1% low about 13 fps, longest stall
1-9 s. "Port" means the part of the Rust layer that must be in C++ before the change can be made there
(`design/GPU-PORT-ORDER.md`); the released Rust source is read-only.

### 1. Take every pipeline creation off the title's threads in play, and make the likely ones ahead

- **What.** By default a graphics pipeline made before any draw asked for it is released at once, and "the
  first draw with it makes it again from that blob, in milliseconds, on the thread that asks"
  (`pipeline/make.rs:16-20`, `claim` -> `make_here` at `make.rs:877-882`). Only pipelines that an earlier
  run drew stay resident (`drawn-pipelines.txt`, 3,2xx of 84,184 here). A first use therefore does shader
  cache reads, a whole-file blob read with a BLAKE3 check (`pipeline/blobs.rs:557-566`) and
  `CreatePipelineState` on a recording thread, with no time limit (`wait_for`, `make.rs:857-947`).
  Proposal: (a) after the menu's hold, idle workers create in the background, in tiers, the pipelines most
  likely to be drawn (drawn in any of the last runs, then those the title created at the world's load:
  `LARP_KEEP_WORLD_LOAD` is the opt-in form of this, `make.rs:1316-1333`), bounded by commit headroom;
  (b) a miss in play is always made by a worker at normal priority, with the blob and shader files read
  ahead; (c) the commit guard that stops retention below 4 GiB of headroom (`make.rs:419`) is made
  non-sticky and logged (today it never clears for the run, `make.rs:446-449`). This is
  `design/ARCHITECTURE.md` section 5.4's tier plan.
- **Evidence.** Finding 4. Also `make.rs:8-10` ("1,050 first uses in 19 minutes of driving, 809 made by
  title threads", before the drawn list) and `make.rs:1316-1320` ("139 in the first second of one run, a
  1.6 s frame" at world entry).
- **Expected gain.** Removes the 1.8-8.7 s class of stall (seen in 5 of 32 three-minute runs) and part of
  the 1.2-2.8 s world-entry gap. No change to average fps. RAM: about 0.1 MB per kept pipeline by the
  source's own figure (11.7 GB for 95,000, `make.rs:20-23`), so 5,000 more kept is about 0.6 GB.
  (b) alone does not shorten a wait, since the draw still waits; only (a) removes it.
- **Quality.** None: the same pipelines, made earlier.
- **Effort.** 4-6 days. **Risk.** Medium: commit on 16 GB PCs (keep the guard), and the multi-second
  driver call itself is unexplained (quick win Q2 tests one cause).
- **Where.** The C++ `pipeline` module is already ported (`design/GPU-PORT-ORDER.md`, "pipeline"); do it
  there, effective when that slot is flipped. `LARP_KEEP_WORLD_LOAD` can be set by the C++ program now.
- **Measure.** In-game ABBA gate: count of "waited for its pipeline in play" lines and longest gap;
  startup bench for the RAM figure at the menu.

### 2. Hold the card's memory under the budget the system actually gives

- **What.** The layer aims at the budget less a sixteenth (`cardmem.rs:117-120`) and asks the figures once a
  frame, but: the title's stream budget is set once, to a third of the start-up budget (`pager.rs:180-188`:
  2,416 MB here) and never moved (`cardmem.rs:31-35` says why: the title retried refused loads tens of
  thousands of times a frame); nothing reserves memory with the system (`video_memory_groups`,
  `host.rs:17660-17663`: "the layer reserves none"); there is no `MakeResident`/`Evict` and no reaction to a
  budget change. Proposal, in this order: `SetVideoMemoryReservation` for the fixed pools at device
  creation; a budget-change event that trims the layer's own caches at once (the kept mip textures,
  spare heaps, idle sparse chunks) and moves placeable copies of title memory to the PC's memory; only
  then a stream budget that follows the budget downwards with the 85%/75% starve watermarks of
  `design/ARCHITECTURE.md` section 4.4.
- **Evidence.** Finding 3 and the late stalls of finding 5. `cardmem.rs:5-9` states the mechanism (the
  system moves the excess to the PC's memory and frames take seconds). Microsoft: over budget "the process
  will be intermittently frozen" (https://learn.microsoft.com/en-us/windows/win32/direct3d12/residency).
- **Expected gain.** 1% low at 1440p from about 13 fps towards the 720p runs' ratio (p99 1.3 times the
  median instead of 1.6): +15-30% on the 1% low, 0-5% on the average; the late 1.2-10 s gaps gone or
  shorter. This is an inference from a comparison that also differs in resolution and frame generation,
  so the range is wide.
- **Quality.** The reservation, the cache trims and the moves to PC memory: none. A lower stream budget makes
  the title stream coarser textures sooner: **opt-in**, or automatic only as far as today's fixed third
  already goes.
- **Effort.** 2 days for reservation, event and trims; 5-8 more for the live stream budget with the
  refusal path of item 6. **Risk.** Medium (the retry storm the comment records).
- **Where.** C++ now: `src/gpu/cardmem_win.cpp`, `pager_win.cpp`, `mips_win.cpp`, `neo_card_win.cpp` (reservation
  and trim exist behind `LARP_NEO_CARD_RESERVE` / `LARP_NEO_CARD_TRIM`, off). Not yet done: a reaction to the
  budget-change event (`design/PERF-NEXT.md` C1).
- **Measure.** In-game ABBA gate with the card memory lines; a run with `--card-budget` set 500 MB lower as
  the cheap first test (quick win Q3).

### 3. Find and cut the 30 ms of queue time that is neither pixels nor draws

- **What.** A measurement first, then one or more of three changes. The layer already has the tools:
  `LARP_CARD_TIMES=1` prints the card's time by what ran with every frame line (`cardzones.rs:1-70`,
  report at `cardzones.rs:1036`), and `LARP_LOG=info,larp_gpu::host=debug` prints the card clock's split:
  queues idle behind the submit thread, both queues running, each queue standing at a wait for the other
  (`host.rs:2238-2253`), and the waits by reason (`host.rs:7379-7393`). Candidates the source points at:
  - **(a) Waits between the two host queues.** The title has one graphics and four compute queues, run on two
    host queues that are ordered by `ID3D12CommandQueue::Wait` wherever the layer cannot tell what a flight
    reads (`queues.rs:26-64`, `Host::order` at `host.rs:10186-10210`): a send on the graphics queue goes
    "behind every compute flight the card may still run", compute lists behind every send before them. On
    the console that work overlaps. Fix: track what views picked by computed index can reach, so the
    "behind every flight" cases become "behind the flights that touch it".
  - **(b) Ray-tracing structures.** A rehydrate of a prebuilt structure, which the console only maps, is "a
    full build from the call's geometry descriptions" on the host (`rt.rs:22-24`), plus a pass that copies
    positions into a 512 MB pool (`rt.rs:71-76`); a top level is built every frame (`rt.rs:4155-4159`).
    Fix: spread rehydrate builds over frames behind an instance mask, batch builds, drop the positions copy
    where no replacement shader reads it. NVIDIA's guidance: spread rebuilds, own scratch per build
    (https://developer.nvidia.com/blog/best-practices-using-nvidia-rtx-ray-tracing/).
  - **(c) The layer's own passes on the graphics queue**: the compare of card copies and the fetch of what
    shaders wrote (`host.rs:4553-4579`), texture and copy sends ahead of every submission's lists
    (`host.rs:11186-11222`), tile mappings on the graphics queue under the submission lock
    (`host.rs:10465`, `10514`). NVIDIA advises tile mapping updates off the direct queue and no explicit
    null unmaps (https://developer.nvidia.com/blog/advanced-api-performance-memory-and-resources/).
- **Evidence.** Finding 2. Nothing more: this is the largest block of frame time and the least known.
- **Expected gain.** If a third of the 30 ms is waits or the layer's own work: +10-25% fps on this card
  (21 -> 23-26). If it is the title's own compute and ray tracing at console cost: nothing. Speculative
  until the run is made.
- **Quality.** (a) and (c): none (order only where nothing is shared). (b): a structure that appears one or
  two frames later would change pixels for those frames, so spreading is **opt-in** unless shown identical.
- **Effort.** 0.5 day for the measurement; 5-15 days for a fix, depending on which. **Risk.** High for (a):
  wrong ordering shows as flicker or a removed device.
- **Where.** C++ now: `src/gpu/host_order_win.cpp`, `queues.cpp`, `rt_*.cpp`. The measurement needs no code. The
  second host queue is a direct queue (`include/larp/gpu/queues.h`); see `design/PERF-NEXT.md` B1 and B2.
- **Measure.** One driven run with the two switches above (the launch script must pass them; the
  package's `launch.ps1` clears `LARP_*`), then the in-game ABBA gate. `LARP_ONE_QUEUE=1`
  (`queues.rs:91-107`) is a free cross-check: if fps does not fall with one queue, the two queues are
  already serialised.

### 4. Preparing: off the single thread, and less of it

- **What.** Every draw's reads of title memory (vertex and index buffers, root views, table constants)
  become deferred steps (`host.rs:12788-12793`), run one after another at the submission on the one thread
  that holds the submission lock (`host.rs:10887`, `run_deferred` at `host.rs:13357`): "most steps are
  refreshes and shader-write declarations, 14,000 a frame" (`host.rs:13419-13422`). Refreshes of four or
  more copies are already spread over threads (`host.rs:13596-13609`). Remaining structure:
  - steps of different lists processed in parallel, merged per copy (`design/ARCHITECTURE.md` 3.5);
  - the epoch dirty map of section 4.1 there, so a refresh of unwritten pages costs no step at all;
  - `ExecuteCommandLists` returning to the title's thread after the hand-over, with preparing on a submit
    thread of the layer's;
  - narrower ranges: an unaligned root view is taken as 64 KiB (`draw.rs:1896-1907`), a sizeless root view
    to the end of its buffer (`rootsize.rs:3-5`), and the input-buffer key includes a global change counter
    and the frame (`draw.rs:3101-3103`), so unrelated registrations ask for the refreshes again.
- **Evidence.** Preparing = 3.8 ms + 0.94 us x draws (r = 0.65) while only 0.3 MB a frame is copied
  ("copies 0.1 ms 0.3 MB"): the time is bookkeeping, about 1 us a step. Median 9.4 ms, 12-14 ms in the
  1440p gate runs.
- **Expected gain.** On this card at 1440p: 0-5% fps (not the limiter), less frame-to-frame variation. On a
  card that is not the limit: up to the preparing share, +10-25% fps. Estimate, not measured.
- **Quality.** Parallel steps and the dirty map: none. Narrower ranges: none only if no shader reads past
  the true size, which is why the source keeps them wide; needs the size from the title's own setter.
- **Effort.** 10-15 days. **Risk.** Medium-high: this is where wrong bytes reach shaders.
- **Where.** C++ now: `src/gpu/host_defer_win.cpp`, `host_sendprep.cpp`, `shadow*.cpp`. Codex's asynchronous
  submission work (2026-12) covers part of it.
- **Measure.** Micro-benchmark of a recorded step stream (14,000 steps, 60 copies); the frame line's
  "ms preparing" in the ABBA gate.

### 5. The recording path: no shared writes, no locks a single-threaded list does not need

- **What.** Per draw the layer makes about 2-8 host calls and no descriptor copies; the structure costs
  are around them:
  - shared cache lines written by every recording thread on every draw: `DRAWN.fetch_add`
    (`draw.rs:6464`, `6764`), `CONSTANTS_IN_PLACE` (`draw.rs:1495`), and reference counts on the one fed
    heap copy and on shared copies (`draw.rs:632`, `673`, `3143`, `3168`, `host.rs:12793`);
  - a mutex on the list's state for every title call (`list.rs:177`), on its deferred steps for every
    `keep`/`defer` (`host.rs:12788`, `13277`), and a set of pipeline names compared as strings on each
    pipeline change (`host.rs:12595-12597`), on lists only one thread records;
  - "a transient table is filled anew for nearly every draw" (`draw.rs:918`): each fill compares every
    32-byte record and rewrites the whole index list at 256-byte granularity when one word changed
    (`draw.rs:5586-5648`), which moves its offset and costs a root-constants call; key lists by content or
    by the title's fill serial instead (`design/ARCHITECTURE.md` 6.3 "Tables");
  - sampler table entries checked again at every bind through a striped lock and a global mutex
    (`draw.rs:5153-5169`, `descriptor/host.rs:1698`, `descriptor.rs:1431-1436`).
- **Evidence.** Code reading only; the source's own profiles name the pattern ("heap allocation 6% of the
  recording threads' samples", `draw.rs:759-760`; "the clock was 4%", `host.rs:1097-1098`). No per-draw
  timing exists in any log.
- **Expected gain.** Estimated 20-40% less recording CPU (of an estimated 5-30 ms summed over the title's
  threads). fps only where recording is the limit: 0% here, perhaps +5-15% on a fast card.
- **Quality.** None: the shader sees the same indices and bytes.
- **Effort.** 5-8 days inside the `draw.rs` port. **Risk.** Low-medium.
- **Where.** C++ now: `include/larp/gpu/draw*.h`, `src/gpu/draw*.cpp`, `list_win.cpp`. The port kept the
  per-call list lock (`list_win.cpp` `state_of`); see `design/PERF-NEXT.md` A4 and A5.
- **Measure.** Micro-benchmark replaying a recorded list (draws a second per thread, 1 and 8 threads, to
  show the shared-line cost); `LARP_PERF_LOG=1` CPU per thread in the gate.

### 6. The pager's refusals: no lock, and a parked streaming thread

- **What.** A refused request takes the title's pager lock (`pager.rs:821-845`); the title retries at once.
  Lock-free refusal by counters, and a 2 ms `WaitOnAddress` park of the streaming thread until something
  is freed (`design/ARCHITECTURE.md` 4.4, points 3-4).
- **Evidence.** 5-28 million refusals a minute, 60k-480k a second, in every run once the pool is full
  (`<dev machine>\larp-v125\second\stall-measure.md`; `rel1`: 7.81M a minute). One of the title's threads spins on a
  lock its frees and evictions also need.
- **Expected gain.** One core's worth of CPU back; 1% low +0-10% (the spin competes with recording on a
  12-thread CPU); the world-entry gap possibly shorter. Estimate.
- **Quality.** None by itself (the same requests are refused). Parking delays a retry by at most 2 ms.
- **Effort.** 2-3 days. **Risk.** Low-medium. Prerequisite for item 2's live budget.
- **Where.** C++ now: `src/gpu/pager_win.cpp`; the park exists behind `LARP_NEO_PAGER_PARK=1` (off until gated).
- **Measure.** ABBA gate: refusals a minute, the stall watcher, CPU of the streaming thread
  (`LARP_PERF_LOG=1`).

### 7. Start-up: 24-36 s of "Compiling pipelines" with a full cache

- **What.** With every blob on disk the start still: reads and keys 83,664 creation records on one thread
  (1.7 s, log `ms=1741`), asks the file system once per pipeline whether its blob exists
  (`pipeline/blobs.rs:184-186`), creates 5,9xx kept pipelines at below-normal priority, each from its own
  file read whole and hashed, and then waits a fixed 3 s for the queue to stay empty (`HOLD_EMPTY`,
  `make.rs:1563`). Proposal: one index or pack file for the blobs (`design/ARCHITECTURE.md` 5.5; not a
  pipeline library, see section 4), the hold released after the tier that the menu and the last runs drew,
  the rest behind it, and no fixed tail when the manifest matched.
- **Evidence.** `rc2gate-rc126rc2-2`: queued 16:12:28.6, all made 16:12:53.1 (24.5 s), `translating_s=61.8
  workers_making_s=267.7` thread-seconds for `loaded_with_blob=5911`, i.e. 45 ms of worker time per loaded
  pipeline against about 9 ms for the same call in play. VISUAL-TEST-2: 24-36 s.
- **Expected gain.** 24-36 s -> 8-15 s to the menu. No fps change.
- **Quality.** None. **Effort.** 4-6 days. **Risk.** Low (cache format change: keep the old folder
  readable).
- **Where.** C++ `pipeline` module (`src/gpu/pipeline_make_win.cpp`, `pipeline_blobs_win.cpp`); still one blob file
  per pipeline and a fixed `kHoldEmptyMs`.
- **Measure.** No-input startup benchmark (`<dev machine>\larp-v125\neo-bench\startup-bench.sh`).

### 8. RAM on 16 GB PCs

- **What.** The process is 8.3-10.7 GB private in the world (31 runs). Reducible, by the source's own
  account: shader containers and translations for all 84,000 pipelines, of which "none ... is ever let go"
  (`pipeline.rs:78-80`) while 78,273 pipelines are skipped at a warm start; by-address copies of up to
  1,023 x 4 MiB whose release is off by default (`memory.rs:32-34`, `156-159`); windows of title memory
  left in the PC's memory when an 8 GB card has no room (`shadow.rs:322-344`); two 256 MiB queues
  (`pieces.rs:142`, `C:src/hle/modules/dstorage/store_win.cpp:40`); pipeline workers at about 0.5 GB each
  after the hold.
- **Evidence.** "host copies of title memory 6135 alive 1017 MB" in the memory line; the container and
  translation bytes are logged only at debug (`copystat.rs:707-711`) and have not been read.
- **Expected gain.** 0.5-2 GB less private memory; fewer page-file stalls on 16 GB. Unmeasured: read the
  debug line first.
- **Quality.** None. **Effort.** 3-5 days. **Risk.** Low-medium (a dropped translation must be re-read
  before a late create).
- **Where.** All C++ now: `pipeline`, the dstorage queue, `memory`, `shadow`.
- **Measure.** Startup benchmark (private bytes at the menu) and the gate's memory line.

## 3. Quick wins (under a day each)

- **Q1. Make the measurement of item 3.** One driven leg with `LARP_CARD_TIMES=1` and
  `LARP_LOG=info,larp_gpu::host=debug`, plus `LARP_ONE_QUEUE=1` in a second leg. No code. Needs the free
  PC (driven run). Everything about fps on this card depends on its answer.
- **Q2. Test the driver's shader heap against the multi-second blob creations.** Every log has
  "NVIDIA shader heap is at default 512 MiB"; `larp nv-profile --mb 1024` (administrator, once, the
  user's action) and then compare `from_blob_longest_ms` over three drives. Speculative cause; the test is
  free.
- **Q3. Test the memory hypothesis of item 2.** One gate leg with `larp run --card-budget` 500 MB under
  the system's figure (`cardmem.rs:95-101`). It changes what the layer keeps, so it is a test, not a
  default.
- **Q4. An advisor line when the budget falls.** The budget drops 350-800 MB during every run (other
  programs on the card). The C++ program can say so at exit from the lines the layer already writes.
- **Q5. `LARP_KEEP_WORLD_LOAD=1` from the C++ start** for PCs with commit headroom: keeps up to 256
  pipelines the title creates at the world's load ("a 1.6 s frame at world entry" without it,
  docs `environment-variables.md`). Bit-identical. Gate first.
- **Q6. Wire `keep_graphics_pipelines`** (exported, not wired: VISUAL-TEST-2 "Open") so 64 GB PCs can have
  no first-use creations at all.
- **Q7. Add to the gate's score**: the count and longest of "waited for its pipeline in play", the lowest
  budget and highest use of card memory, and the median frame-to-frame step (the present line has it:
  median 4-11 ms at 1440p). They are the figures items 1-3 move.

## 4. What not to do

| Idea | Why not here |
|---|---|
| Enhanced barriers | Already the only kind used; one host call per title call. No published measurement of a gain either (https://microsoft.github.io/DirectX-Specs/d3d/D3D12EnhancedBarriers.html). |
| Bindless / SM 6.6 heap indexing to avoid descriptor copies | Already done; there are no per-draw descriptor copies to remove. |
| GPU upload heaps for more data | Already used; they count against the card's budget, which is the problem on 8 GB (https://microsoft.github.io/DirectX-Specs/d3d/D3D12GPUUploadHeaps.html). |
| Bundles, or ExecuteIndirect to batch the title's draws | Bundles cannot hold barriers or target changes and no modern measurement shows a gain (https://learn.microsoft.com/en-us/windows/win32/direct3d12/recording-command-lists-and-bundles). Batching needs draws that share state, which the layer cannot know without changing what is drawn. |
| More recording threads | The title already records on its own threads (8 by a source comment); the layer adds none and should not reorder lists. |
| `ID3D12PipelineLibrary` | Tried and replaced: "written whole at every save: 5.35 GB ... over 79 s" (`pipeline/blobs.rs:10-14`). NVIDIA also warns against serialising very many pipelines at once (https://developer.nvidia.com/blog/advanced-api-performance-pipeline-state-objects/). |
| Shipping compiled pipeline blobs | Tied to adapter and driver version; refused elsewhere. Only a list of what to make is portable, and the cache already keeps one. |
| "Ubershader" fallbacks while a pipeline is made | The title's shaders are arbitrary machine code; there is no general shader that is equivalent. Any stand-in changes pixels (the existing `LARP_PIPELINE_WAIT_MS` drops the draw instead: opt-in only). |
| Advanced Shader Delivery | Store-distributed, vendor roll-out still in progress; no path for a sideloaded layer (https://devblogs.microsoft.com/directx/advanced-shader-delivery-whats-new-at-gdc-2026/). Speculative. |
| DirectStorage GPU decompression (GDeflate, Zstd) | The assets are zlib then BCPack; the built-in GPU paths need rebuilt assets. It would also take card time and two staging buffers of card memory on a card that is short of both; tests on faster cards show worse 1% lows with it (https://www.tomshardware.com/pc-components/gpus/testing-directstorage-with-gpu-decompression-do-blackwell-gpus-have-the-upper-hand). Decoded textures are already stored on disk. |
| Waitable swap chain, lower frame latency, Reflex boost, Anti-Lag | Latency only. Reflex is on already; these do not raise fps and can cost a little. |
| Large pages for the title's heaps | Need a privilege most users lack, are not pageable (bad at 9 GB on a 16 GB PC), and no measurement for this kind of program was found (https://learn.microsoft.com/en-us/windows/win32/memory/large-page-support). |
| Hard thread affinity | Placement already binds what the console binds; Intel advises against more (https://www.intel.com/content/www/us/en/developer/articles/technical/optimizing-threading-for-gaming-performance.html). |
| Importing title memory as a heap (`OpenExistingHeapFromAddress`) | Documented as diagnostic only, system memory with cross-adapter properties: the card would read everything over the bus. |
| Opacity micromaps, shader execution reordering | Need content or shader source the layer does not have. |
| Wave intrinsics / more DXIL passes for speed | The translator has its own exact passes (`larp-shader` `emit/bitcode/opt.rs`) and wave lowering; no source shows driver gains from more. Measure pipeline creation time against DXIL size before spending anything. |
| Tuning single per-draw functions to raise fps on this card | The submit thread waits for the card 0.0 ms a frame and the card is 93% busy: at 1440p the CPU path is not the limit. Do it for fast cards (item 5), not for these numbers. |

## 5. Quality-affecting options (separate; never defaults)

These change the picture and are listed only so they are not confused with the items above: the upscaler's
mode and preset (the logs: DLSS quality, preset M, 1712x960 for 1440p); frame generation (2x in the 720p
runs; it adds frames, not title fps, and costs card time and memory); the title's own ray-tracing rows in
the settings menu (`C:src/hle/settings_texts.inc:251-252`, `333-339`); `texture_drop`, `stream_budget`,
`lod_scale`; `LARP_PIPELINE_WAIT_MS` (drops a draw once); a stream budget that follows the card (item 2,
last step); spreading structure builds over frames (item 3b).

## 6. Measured and estimated

What other PCs show, and which of the estimates below their logs support or weaken, is in
`design/PERF-RESEARCH.md` section 1; `tools/neo_perf_report.py` prints the same figures for any `play.log`.

- **Measured** (from existing logs, by scripts over 32 runs): every figure in section 1, the stall table
  behind findings 4-5, the start-up times in item 7, the memory figures. Not measured again: no run was
  made for this document. The build lock was held by another task, the PC was marked in use (driven runs
  are not allowed), and the no-input script clears `LARP_*`, so it cannot set the switches item 3 needs; a
  title-screen run (1-16 draws a frame) would not have shown the in-world costs.
- **Read in the source**: every `file:line` statement, including the source's own measured figures in
  comments (quoted as such).
- **Estimated**: every "expected gain" range, the per-draw cost in item 5, the split of the 30 ms in
  item 3, the RAM in item 8. The largest unknown is item 3; Q1 settles it in one run.
- **External sources** are linked where used. Marked speculative there: item 3's causes, Q2's cause,
  Advanced Shader Delivery, DXIL-size effects.
