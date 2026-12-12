# Performance research: where the frame time goes on players' PCs, and what to do first

> **Status, 2026-12-12 (LXlarp++ 0.2.0):** written while most of the layer was Rust. The port is done: the C++
> layer is the default since Neo Test 7, and "port" in the "When" column below now means "C++, in `src/gpu`".
> C2, C4, C5, C6 and C9 exist in C++ as switches still off by default (`LARP_NEO_PAGER_PARK`,
> `LARP_NEO_RT_COUNTS_ON_CARD`, `LARP_NEO_CARD_RESERVE`/`_TRIM`, `LARP_NEO_PIPELINES_AHEAD`,
> `LARP_OPT_RECORD_PRIORITY`). C3 is done (`apps/larp/nvprofile.cpp`, `larp nv-profile`). The current list of
> what to do next is `design/PERF-NEXT.md`.

Date: 2026-12-09. Evidence, research and a ranking. One tool was written (`tools/neo_perf_report.py`); no
optimisation was implemented and nothing was run in game (the PC was in use, and this task was not allowed
game runs).

This document adds to `design/PERF-ROADMAP.md` and does not repeat it. The roadmap measured one PC (RTX 3070 Ti,
32 driven runs) and described the structural items 1 to 8; `design/LESSONS-FROM-LARP.md` has upstream's
method and open changes; `design/HYBRID.md` lists the switches that already exist. Here: what ten testers'
logs say across card classes (section 1), one tester's hint checked against the code (section 2), outside
techniques mapped to this code (section 3), one ranked list over all of it (section 4), and the measurements
that decide it (section 5). "Item N" always means the roadmap's item N.

How to read the claims: **measured** is a figure computed from a log; **read** is a statement about the
source with its file and line (the released layer at `06c7b857`, paths relative to `crates\larp-gpu\src`);
**upstream's figure** is a number a larp pull request published, not repeated here; **estimate** is a guess.

## 1. Evidence from players' logs

Ten `play.log` files from testers, read as data. Windows are the layer's 5 s lines with 1,500 draws a frame
or more ("in the world"). The script that produced every figure is `tools/neo_perf_report.py` (verdicts) and
the scratch scripts in `<build root>\scratch\perf-research` (regressions, buckets).

| Log | Build | Card, CPU | Settings that matter | Windows | fps median / p10 | ms a frame | Draws | Preparing ms | Stood for the card ms | Reflex hold ms (median / p90) | Card busy % | Present p99 ms | Change to next p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| N1 | Neo Test 1 | RTX 2070 SUPER 8 GB, 16 threads | defaults, empty cache | 17 | 10.8 / 8.5 | 92.7 | 3,815 | 20.6 | 22.3 | 0.5 / 8.3 | 98 | 157 | 67.5 |
| N2 | Neo Test 2 | same PC | 1080p, quality, FSR generation 2x | 347 | 18.9 / 16.2 | 52.8 | 5,880 | 8.1 | 0.7 | 0.2 / 35.7 | 98 | 65.9 | 13.6 |
| N3 | Neo Test 2 AMD | RX 6600 8 GB, 16 threads | defaults | 86 | 20.2 / 18.4 | 49.6 | 6,502 | 7.3 | 8.1 | none | 99 | 70.3 | 16.9 |
| N4 | Neo Test 1 | RTX 3080 10 GB, 20 threads | 3440x1440 | 0 | ended at the start (the ultrawide fault): no frame line | | | | | | | | |
| R1 | regular | not in the log, 12 threads | 1440p, DLSS, generation 2x | 804 | 26.8 / 21.5 | 37.4 | 4,870 | 4.3 | 0.1 | none | none | 52.9 | 14.0 |
| R2 | v1.2.4-amd | RTX 4090 | quality, Reflex off | 34 | 22.4 / 21.6 | 44.8 | 7,774 | 5.7 | 13.9 | none | 100 | 48.6 | 2.6 |
| R3 | v1.2.6-linux-rc.1 | RTX 5060 Ti 16 GB, 12 threads | **30 fps cap**, generation 3x | 1,724 | 27.7 / 22.7 | 36.2 | 5,631 | 5.2 | 0.1 | 2.5 / 16.0 | 96 | 47.4 | 8.6 |
| R4 | v1.2.6-rc.2 | RTX 5060 8 GB, Ryzen 5 5600 | quality, DLSS generation 2x | 640 | 26.6 / 22.0 | 37.6 | 4,708 | 6.9 | 0.0 | 0.0 / 0.0 | 95 | 47.0 | 7.2 |
| R5 | v1.3.0 | same PC as R4 | the same | 646 | 27.6 / 21.9 | 36.2 | 4,297 | 7.2 | 0.0 | 0.0 / 0.0 | 95 | 45.5 | 7.3 |
| R6 | dev | RTX 5080 16 GB, Ryzen 7 5800X3D | ultra quality, generation 2x | 36 | 29.1 / 16.5 | 34.4 | 8,734 | 8.3 | 0.0 | 0.0 / 0.0 | 60 | 43.1 | 6.2 |

Neo Test 2 (`d14fdd0`) is the released layer with **no** patch queue, the timer fix in, and the Rust layer
still on the process heap (mimalloc came after it). N2 and N3 are the only Neo logs with a session in the
world; there is no Neo log from a card above 8 GB, and no pair of a Neo and a regular run on one PC.

### 1.1 Findings

**F1. The frame line's "busy" share does not say that the card is the limit.** Read: it is `1 - idle / frame`,
where idle is the time no host queue holds work of ours (`host.rs:2238-2253`); a queue standing at a `Wait`
for the other queue or for the copy queue counts as busy. Measured: R4 and R5 show 95% busy while the
submitting thread stood 0.0 ms for the card at the median (2.7 at the 90th percentile) and Reflex held the
update thread under 1 ms in every one of 1,286 windows. The roadmap's finding 1 ("limited by the GPU queues") rests on this share and on Reflex holds of
2 to 19 ms on the 3070 Ti; it holds for that card at 1440p and should not be carried to others. The only
counters that show a thread actually waiting for the card are "ms on the GPU" and the Reflex line.

**F2. By those two counters, three classes.**

| Class | Logs | What the counters say | Windows where a thread stood 10% of the frame or more for the card |
|---|---|---|---|
| The card is the limit | N1, N3 (8 GB, defaults), R2 | the submitting thread stands 8 to 22 ms a frame | 76%, 77%, 100% |
| Mixed | N2 | Reflex holds 5 ms or more in 41% of the windows (p90 35.7 ms), nothing in 53% | 50% |
| Not shown to be the card | R1, R4, R5 | nothing stands; busy 95% where the log has it | 7%, 6%, 7% |
| The CPU chain is the limit | R6 | the card has nothing of ours queued 40% of the frame | 0% |

R6 is the one clean case of the roadmap's prediction for fast cards: an RTX 5080 idle 40% of the frame at
29 fps, with "preparing" 8.3 ms (23% of the frame). What remains is the title's own threads and the layer's
recording on them, which no log line measures. R3 is capped at 30 fps and is left out.

**F3. Cards twice as fast give the same frame time; resolution does not move it.** Measured: 36.2 to 37.6 ms
on an RTX 5060 (R4, R5), 36.2 ms on a 5060 Ti (capped), 37.4 ms at 1440p on R1, 34.4 ms on a 5080 with twice
the draws. A tester on the N2 PC reports the same 16 to 20 fps at every upscaler mode. This repeats the
roadmap's finding 2 on other PCs (848x480 against 1712x960 rendered: 8 ms apart). Whatever fills the frame
on 8 GB cards is neither pixels nor, on the faster cards, the card at all.

**F4. Frame time against draws.** Measured, in-world windows:

| Draws a frame | N2 (2070 SUPER, Neo) ms | R4 (5060, rc.2) ms | R5 (5060, 1.3.0) ms | N2 / R4 |
|---|---|---|---|---|
| 1,500 to 3,000 | 39.5 | 31.2 | 30.2 | 1.27 |
| 3,000 to 4,500 | 45.5 | 36.0 | 34.3 | 1.26 |
| 4,500 to 6,000 | 50.5 | 38.6 | 38.2 | 1.31 |
| 6,000 to 8,000 | 56.5 | 41.4 | 43.9 | 1.36 |
| 8,000 and more | 61.5 | 49.7 | 52.1 | 1.24 |

Fits: R4 `26.3 + 2.42 us x draws` (r 0.78), R5 `22.9 + 3.12` (r 0.84), N3 `29.4 + 3.06` (r 0.83), N2
`37.4 + 3.00` (r 0.20). So a draw costs 2.4 to 3.1 us of frame time and 23 to 30 ms do not depend on draws:
the roadmap's "30 ms" again, on four more PCs. The ratio N2 / R4 is a steady 1.24 to 1.36, about what the
two cards differ by (from memory, not checked: a 5060 is a quarter to a third faster than a 2070 SUPER), so
**this pair does not show a Neo deficit, and cannot exclude one of a few percent**: different cards and
frame generators.

**F5. The submitting thread costs the same in Neo and the regular builds.** Measured "preparing" against
draws: N2 `2.6 + 1.06 us x draws`, N3 `1.3 + 1.23`, R1 `0.4 + 0.94`, R3 `1.2 + 0.90`, R4 `2.2 + 1.09`,
R5 `1.8 + 1.33`, the roadmap's PC `3.8 + 0.94`. Same code, same cost: 15 to 23% of the frame everywhere.
Neo's reported 1 to 7% is therefore not there. On a card-limited PC it cannot be CPU time at all; the
suspects that remain are in section 1.2.

**F6. The pager spins in every 8 GB log, Neo and regular.** Measured refusals a minute once the stream pool
is full: N2 median 19.6 million (most 64.7), N3 26.0 (37.3), R4 17.5 (56.9), R5 8.6 (26.6), N1 43.8; the pool
is at 99% or more of its budget in 48 to 78% of the minutes. That is 0.1 to 1 million lock round trips a
second on a title thread (read: `pager.rs:821-845`, item 6). Upstream's figure for parking that thread
(#3746): 41.9 million to 71 a minute, process CPU 71.4 to 59.6%, frame p95 66.65 to 56.85 ms on an 8 GB card.

**F7. The RX 6600 is over its budget for the whole session.** Measured (N3): the system's budget starts at
7,378 MB and falls to 6,647; the use is 6,750 to 7,041 MB; the use is at or over the budget in 97% of the
in-world windows, and the submitting thread stands 8.1 ms a frame. No NVIDIA 8 GB log is over at any
line (budget 6,762 to 7,221, use up to 6,985, never both at once). The stream budget is fixed at a third of the first budget
(2,459 MB) and does not follow the fall (item 2). A tester with a 6 GB laptop card reports 0.7 GB of the
card's memory spilled to the PC's and the page file in use on 16 GB of RAM (no log of it here); upstream's
figures for 6 GB are in `LESSONS-FROM-LARP.md` problems 4 to 6 (18.35 to 21.64 fps with residency
priorities off).

**F8. Pipeline waits in play are on Neo's side of the table.** Measured: N2 has 17 draws that waited 250 ms
or more in 29 minutes in the world (median 452 ms, longest 1,948 ms, 9.2 s in all), every one `made_by_this_thread=true`
from a valid blob with nothing compiled; R4 has 1 in 53 minutes, R5 none in 54. The same PC's warm start took
**116 s** for the queued pipelines with 6,221 loaded from blobs at 217 ms of worker time each; R4 and R5 took
32 s and 21 s at 50 and 30 ms each; the development PC's Neo starts took 25 to 28 s at 46 to 51 ms
(`<run notes>\pkg\shots-rel2`, `shots-settings-fix-1`), the same as rc.2 there. So this is that PC's
driver or drive, not Neo's code, **but Neo cannot say which**: the regular builds print
`nvidia shader heap: N MiB` (R5: 1,024, R6: 2,048) and Neo neither reads nor sets the driver's shader heap
(`apps/larp/main.cpp:136`, `HYBRID.md` "not ported"; since ported: `apps/larp/nvprofile.cpp`). The profile names the program by file name
(`nvprofile.rs:106-114`), so a tester who once ran `larp nv-profile` with a regular build has it for Neo
too; a tester who has only Neo cannot get it. This is the roadmap's Q2 with a first data point, and the
likeliest source of the "tiny stutters" testers describe.

**F9. Pacing.** The change from one present to the next (p95) is 13.6 and 16.9 ms in the two Neo logs against
6.2 to 8.6 in four regular logs (R1: 14.0). The Neo logs are also the two slowest cards and one uses another
frame generator, so this is a lead, not a result. Test 2 had the timer fix and not the allocator: gate H
(`PLAN-perf1.md`) is the test.

### 1.2 What can still make Neo slower than the regular build

In the order the evidence points, none measured:

1. **Nothing, on a card-limited PC.** Testers compare Neo with v1.3.0 or "the latest test release"; Neo's
   layer is `06c7b857` (rc.2). R4 against R5 on one PC, rc.2 against 1.3.0: 26.6 against 27.6 fps median at
   4,708 against 4,297 draws, which is the same within the draws. Several testers also note that Neo
   draws lights that the regular build leaves out. Only the ABBA gate against rc.2 on one PC answers this.
2. **The driver's shader heap and first uses** (F8): felt as stutter, not as fps.
3. **The allocator** (Test 2 had the process heap; default now mimalloc, unmeasured: gate H).
4. **What `HYBRID.md` lists as left**: the input poll threads' `sleep_for`, a boxed guard a title-memory
   read in the bridge, no link-time optimisation across the C boundary.

## 2. The copy-queue hint

A tester wrote: "most of what the copy queue sends goes into one big heap that nearly every submission reads,
since the same transient data feeds the whole frame".

**As a description of the code it is right.** Read:

- The title's graphics heap (transient pool, frame heaps, material and record pools) is one buffer in the
  card's memory (`heapfeed.rs:1-17`). Each range the title announces as written is taken into upload memory at
  once and a copy queued.
- Ahead of **every** host submission the queued copies go to the copy queue as a list of their own
  (`host.rs:11224-11242`; with `LARP_OPT_COPY_BATCH`, on by default, together with buffer objects', taken
  buffers' and pieces' bytes: `small_and_heap_send`, `host.rs:8070`), the copy queue's fence is signalled
  (`signal_copies`, `host.rs:8451`), and the submission's queue goes behind it: "the lists may read what any
  of them copies" (`host.rs:11307-11311`, `behind_copies`, `host.rs:8472-8492`).
- The wait is skipped where the copy queue has already reached the value (`host.rs:8482`), and the signal is
  made early so that it mostly has. What is paid in every case is one more `ExecuteCommandLists`, one
  `Signal` and, where the copy queue is behind, one cross-queue `Wait` for each submission that has anything
  to feed.

**What it costs is in no log.** The frame line's "copies 0.1 ms 0.3 MB" is title-memory copies in the
preparing, not this. The layer counts it: `the copy queue per frame: copies sent (MB) of the fed graphics heap
..., N lists, N fence signals; host submissions put behind it N, of them N it had not reached`
(`host.rs:1047-1080`), an info line with `LARP_CARD_TIMES=1`, and the card clock names the time a queue stood
"behind a wait for the copy queue" (`cardzones.rs:585`). Both are in the prepared switch set `card-times`
(gate C). No log on this PC or from a tester has either line.

**Why it may matter.** It is one of the candidates for F3's draw-independent block: the time a host queue
stands at such a wait counts as "busy". NVIDIA's guidance (fetched for this document): "Wait and signal the
absolute minimum of semaphores/fences", "Each additional queue adds processing overhead", "The OS takes 50-80
microseconds to schedule command lists after the previous ExecuteCommandList call", "Try to aim for 5-10
ExecuteCommandList calls per frame"
(https://developer.nvidia.com/blog/advanced-api-performance-synchronization,
https://developer.nvidia.com/blog/advanced-api-performance-command-buffers/). The layer makes a copy list, the
title's lists in groups, a signal and often a tile-mapping call per submission; how many submissions a frame
is the first figure the measurement gives.

**What could be done, after the measurement** (candidates C7 below; none is safe to write blind):

- small feeds recorded at the head of the submission's own queue (no second queue, no fence): the bytes then
  reach the card in queue order, where today they run ahead of earlier lists still in flight, which is the
  console's behaviour; a change of timing, so a switch and a visual check;
- the fed heap in card memory the CPU maps (a GPU upload heap, already used for windows and scratch,
  `shadow.rs:321-344`, `host.rs:4195-4226`): an announcement becomes a write and nothing is sent. The heap has
  ranges the card writes (frame heaps 4 and 5) and those stay as they are; it needs the large BAR and counts
  against the card's budget;
- upstream's #936 (carried, off: `LARP_HEAP_COALESCE`), which only makes the copies fewer: "preparing" 10.85
  to 6.55 ms by upstream's figure.

## 3. Research: outside techniques against this code

Sources: two NVIDIA pages fetched (above), search results read for the rest, and otherwise my own knowledge,
marked "from memory". The roadmap's section 4 already rules out enhanced barriers, bindless descriptors, GPU
upload heaps for more data, bundles, `ExecuteIndirect` batching, pipeline libraries, shipped blobs,
stand-in shaders, GPU decompression, large pages and hard affinity; those are not repeated.

| Technique, where it is proven | Does the release do it? | Where it would go | Expected gain here |
|---|---|---|---|
| Fewer submissions and fences a frame (NVIDIA, above; vkd3d-proton runs one submission thread a queue and batches signals, from memory) | No: a copy list, a signal and a possible wait per submission (section 2); waits between the two host queues wherever a read cannot be told (item 3a) | `host.rs`, `queues.rs`: patch queue now, C++ `host` port later | Unknown until gate C. The largest unexplained block (F3) is where it would show |
| Compute overlap needs hardware scheduling: "Multiple asynchronous compute queues will not overlap, due to the OS scheduler, unless hardware scheduling is enabled" (NVIDIA, above) | The layer maps the title's one graphics and four compute queues to two host queues (`queues.rs:26-64`) and never says whether hardware scheduling is on | A start line in C++ (`apps/larp`): read the system's setting and say it | Diagnosis only; with it off the second queue buys nothing and `LARP_ONE_QUEUE=1` is the simpler path |
| A translation thread between the title and the host API (DXVK's command stream thread; "backend multithreading" in console emulators, from memory) | Partly: late submission with a landing thread (`host.rs:5019-5045`); preparing still runs on the title's submitting thread under one lock (item 4). Upstream's deferred list translation (#3863): +12% to +136% on several many-core PCs, slower on others | `host.rs`, `list.rs`: with the port (item 4) | Only where the CPU chain is the limit (F2: the 5080; 0% on 8 GB cards). Up to the preparing share, 15 to 23% |
| Pipelines made before they are needed (DXVK compiles at shader load with graphics pipeline libraries; emulators cache per-title pipeline lists) | The list and the blobs, yes; the kept set is only what earlier runs drew, and a first use is made on the title's thread (item 1) | patch `0001` (exists, off) | Stutter, not fps: N2's 17 waits, 9.2 s in 29 minutes |
| Asynchronous creation with the draw skipped (the "async" forks of DXVK, emulators' asynchronous shaders) | Carried as `0208`, off: it changes the picture | never a default | - |
| The driver's shader cache sized for the title (NVIDIA profile setting; upstream's `nv-profile`) | The regular program does; **Neo does not** (F8) | C++ now: `apps/larp` (lessons action 2) | Fewer and shorter from-blob creations, fewer device removals; no average fps |
| Residency: stay under the budget, reserve, priorities (Microsoft: over budget "may incur stuttering or performance penalties"; NVIDIA: priorities by what the card writes; Dawn keeps to 95% of the budget and evicts before it makes resident, from the search) | Priorities yes; target a sixteenth under the budget; no reservation, no evict, a fixed stream budget (item 2) | patch `0002` (exists, off); the live budget waits for item 6 | N3: over budget 97% of the time. 1% low, and the 8 ms a frame the submitting thread stands |
| Do not spin on a full pool: park and wake (any allocator with back-pressure) | No (F6) | patch `0202` (exists, open-extra build) | One core back on 6 to 8 core PCs; upstream p95 66.65 to 56.85 ms |
| Untiling and block decoding on the card (compute-shader texture decode in console emulators, from memory) | No: on CPU workers, then kept in the decoded store on disk (`src/hle/modules/dstorage/store_win.cpp`) | C++ now, in principle | Low: after the first visit the store serves it; it would cost card time on cards that are the limit. Not ranked |
| Background work off the performance cores (Intel: thread director with `SetThreadInformation` power throttling rather than affinity, from memory; the roadmap cites the guide) | Process throttling off; storage workers below normal; no worker is marked as background for hybrid CPUs (upstream #2256 not in the build) | C++ now for the storage workers; Rust workers by patch | Unknown; only hybrid Intel. Two testers have such CPUs |
| One die of a two-die processor for the title (reviews disagree by title, from the search: similar on one or both, or faster unparked) | `LARP_CCD_PIN` exists, default the flavor's rule | - | Upstream has one PC each way. A tester has a two-die processor and the fastest card: gate H5 there |
| Recording threads ahead of background threads (upstream #3751) | Carried as `0207`, off | - | Upstream: 3.6 ms a frame on 8 cores, 6.1 on 6. Most testers have 6 or 8 cores |
| Ray-tracing bookkeeping on the card, not in CPU-mapped memory (upstream #2335) | Carried as `0201`, off | - | Upstream: graphics-queue time 40.20 to 35.59 ms. The one carried change that cuts card time |

## 4. Ranked candidates

Order: expected gain x confidence / risk, by judgement from the evidence above; the columns say what the
judgement rests on. "Now" means possible in the hybrid build today (C++ side, or the patch queue of
`patches/rust`); "port" means it waits for the C++ port of that Rust module. Every switch is off until its
gate passes; the oracle is the path with the switch off unless another is named.

| # | Candidate | Switch | Code | Evidence | Expected gain | Confidence | Risk | When | Measure: bench, then gate |
|---|---|---|---|---|---|---|---|---|---|
| C1 | **Say where the frame goes** (not an optimisation; everything below is ordered by guess without it) | `LARP_CARD_TIMES=1`, `LARP_LOG=info,larp_gpu::host=debug`, `LARP_ONE_QUEUE=1`, `LARP_PERF_LOG=1` (all exist) | none | F1, F3, section 2 | decides C7, C8, C12 | - | none | now, needs the free PC or a tester | gate C; section 5 |
| C2 | Park the streaming thread while the pool is full | `LARP_NEO_PAGER_PARK` (patch `0202`, exists) | `pager.rs` | F6: every 8 GB log | 1% low and p95 (upstream: p95 -15%); a core back | high that it spins, medium for fps | low to medium; the patch changes the default path's bookkeeping, so it is in the open-extra build | now | cargo tests of the patch; gate G `up-pager-park`, with the process's CPU |
| C3 | Read, set and print the driver's shader heap; the start's advisor | none (parity with the release); the command `larp nv-profile` | `apps/larp` (new `nvprofile.cpp`), `src/gpu/nvapi_win.cpp` | F8 | stutter: from-blob creations of 0.3 to 1.9 s; start 116 s against 21 to 32; device removals (lessons problem 1) | medium (one PC, cause not shown) | low | now, C++ | unit test of the structures' sizes; a tester's N2-style log before and after; roadmap Q2 |
| C4 | Ray-tracing counts on the card | `LARP_NEO_RT_COUNTS_ON_CARD` (patch `0201`, exists) | `rt.rs` | F2: most testers' cards are the limit; upstream -11.5% of graphics-queue time | 0 to 10% fps on card-limited PCs | medium (measured upstream on a 16 GB card) | low: exactly the release while off | now | gate G `up-rt-counts`, with screenshots |
| C5 | Card memory: reservation and the kept-texture trim; then the budget followed | `LARP_NEO_CARD_RESERVE`, `LARP_NEO_CARD_TRIM` (patch `0002`, exist); `LARP_NEO_CARD_BUDGET_MB` as the test | `cardmem.rs`, `mips.rs` | F7 | AMD 8 GB and all 6 GB: 1% low, and the 8 ms stood | medium for AMD (one log), low for what the reservation is granted | low; the followed budget changes texture detail and stays opt-in | now | gates B and D on an AMD 8 GB card (a tester's) |
| C6 | Pipelines made ahead; a miss made by a worker | `LARP_NEO_PIPELINES_AHEAD`, `LARP_NEO_PIPELINE_MISS_WORKER` (patch `0001`, exist) | `pipeline/make.rs` | F8; item 1 | the 0.3 to 9 s class of stall | medium | medium (commit on 16 GB PCs) | now | gate A |
| C7 | Feed the graphics heap without a second queue | new: `LARP_NEO_HEAP_FEED=queue` (small feeds on the submission's queue) or `=mapped` (card memory the CPU maps); `LARP_HEAP_COALESCE` (patch `0206`, exists) | `heapfeed.rs`, `host.rs:8047-8492` | section 2: read, not measured | unknown; upstream's coalescing alone: preparing -40% | low until C1 | medium to high: order of bytes against lists in flight | now by patch, after C1 | the copy line and the card clock of gate C first; `LARP_HEAP_CHECK=1` in a diagnostics build as the oracle; gate G `up-heap-coalesce` |
| C8 | Fewer waits between the two host queues | new, after C1 | `queues.rs`, `host.rs:10186-10210` | item 3a; F3 | up to +10 to 25% if the block is waits, nothing if it is the title's own compute | low | high | port (or a narrow patch) | gate C's `one-queue` leg is the free cross-check |
| C9 | Recording threads ahead of background threads | `LARP_OPT_RECORD_PRIORITY` (patch `0207`, exists) | layer | upstream: 3.6 to 6.1 ms a frame on 6 to 8 cores; most testers have such CPUs | where the CPU chain is the limit | medium | low | now | gate G `up-record-priority`; a tester with a fast card |
| C10 | Residency priorities by card size or budget | `LARP_RESIDENCY_BY_CARD` (exists, C++) | `apps/larp/start.cpp` | upstream: 6 GB 18.35 to 21.64 fps; F7 for AMD 8 GB with a budget under 7 GiB | +18% on 6 GB by upstream's figure | medium | low | now | gate H4 on a tester's 6 GB card |
| C11 | The runtime's own switches: audio decode off the mixer thread, a handle a storage read, zlib results kept, the sound threads' class | `LARP_AUDIO_DECODE_THREAD`, `LARP_DSTORAGE_WORKER_HANDLES`, `LARP_DSTORAGE_STORE_ZLIB`, `LARP_SOUND_THREADS` (exist) | `src/hle` | bench figures in `HYBRID.md`; no in-game figure | sound and stream-in; fps only on 6 cores | high for the bench, unknown in game | low | now | `larp_hle_bench`; gates H1 to H3, H6 |
| C12 | Preparing off the submitting thread; the recording path's shared writes | new, with the port | `host.rs`, `draw.rs` | F2 (R6), F5; items 4 and 5 | fast cards only: up to 15 to 23% | medium | medium to high | port | the port's replay benchmark; the frame line's "ms preparing" |
| C13 | Storage workers marked as background on hybrid CPUs | new: `LARP_WORKERS_ECO` | `src/hle/modules/dstorage_win.cpp` | none here (no such log); research only | unknown | low | low | now, C++; cannot be measured on this PC | `larp_hle_bench` for no loss on one kind of core; a tester's gate |
| C14 | One die of two | `LARP_CCD_PIN` (exists) | `src/hle/modules/placement_win.cpp` | upstream: one PC each way | unknown sign | low | low | now | gate H5 on a tester's two-die PC |

Not ranked: everything in the roadmap's section 4, card-side texture decoding (section 3), and any tuning of
single per-draw functions for 8 GB cards (F2: the CPU is not their limit).

**What this changes in the roadmap's order.** Item 6 (the pager, C2) moves to the front: it is the one cost
seen in every 8 GB log, and its patch exists. Item 3's measurement (C1) stays the gate for the largest block
and now also carries the copy-queue question. Items 4 and 5 (C12) are confirmed as fast-card items only. C3
is new to the performance list (it was a stability item).

## 5. Measurements needed

### When the PC is free (driven legs, `<dev machine>\larp-v125\neo-bench`)

1. **Gate H** (allocator) and **H0** (timers): is Neo at parity with rc.2 at all, and is F9 real.
2. **Gate C** with three readings added to its plan: the `the copy queue per frame` line (lists, signals,
   submissions put behind it and those "it had not reached"); the card clock's "behind a wait for the copy
   queue"; and one leg at 720p output, where this card is not the limit, with `LARP_PERF_LOG=1` for the
   busiest threads. That leg is this PC's stand-in for R6.
3. **Gate G** for `up-pager-park` (C2), `up-rt-counts` (C4), `up-record-priority` (C9), in that order.
4. Gates A, B, D as planned.
5. For every leg: `python -I tools/neo_perf_report.py <play.log>` beside `neo-gate-metrics.py`, so that a
   verdict of "card-limited" rests on a thread that stood, not on the busy share.

### From testers (no development PC needed)

A leg is a file `neo-switches.txt` beside `larp.exe` (`HYBRID.md`; every line taken is said in the log), the
same five minutes in the same place with and without it, and both `play.log` files. Worth asking for:

| Tester's PC | Lines of `neo-switches.txt` | Question |
|---|---|---|
| any, once | `LARP_PERF_LOG=1` | which thread is busiest where the card is not the limit (R6's class) |
| any NVIDIA, once | `LARP_CARD_TIMES=1` | the copy queue's line and the card's time by what ran (not scored: it costs time) |
| AMD 8 GB | `LARP_NEO_CARD_RESERVE=1` and `LARP_NEO_CARD_TRIM=1`; then `LARP_NEO_CARD_BUDGET_MB=6100` | F7 |
| 6 GB | `LARP_RESIDENCY_BY_CARD=1` | C10 |
| two-die Ryzen, fast card | `LARP_CCD_PIN=1`, then `=0` | C14 |
| 6 to 8 cores, fast card | `LARP_OPT_RECORD_PRIORITY=1` | C9 |
| the N2 PC | a regular build's `larp nv-profile --mb 1024` once, then a Neo start | F8: the start's 116 s and the waits in play |

### Not possible from logs at all

The split of the draw-independent 23 to 30 ms between the title's own code, the layer's recording and the
runtime's services on the title's threads. It needs a sampling profile of one in-world minute on a PC that is
not card-limited: the layer has profiler zones for the whole submit path (`submitzones.rs`, the `tracy`
feature of `larp-tracy`), which the bridge does not build yet (`ffi/larp-gpu-ffi/Cargo.toml` has no such
feature); adding that feature to a measurement build is half a day and belongs before any work on C12.

## 6. The tool

`tools/neo_perf_report.py <play.log> [...] [--json] [--draws N]` prints section 1's figures for a log and
its findings: `CARD_LIMITED`, `CPU_CHAIN_LIMITED` or `UNDECIDED` (F1's rule), `OVER_CARD_BUDGET`,
`PAGER_SPIN`, `PIPELINE_WAITS`, `SLOW_PIPELINE_LOADS`. It reads Neo's and the regular builds' logs (colour
codes removed). Tests: `python tests/test_neo_perf_report.py` (11, on written lines of each kind). It
complements `neo-gate-metrics.py`, which scores a gate's legs; this one says what limits a single run.
