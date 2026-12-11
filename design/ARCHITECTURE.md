# LarpCity C++ rewrite: design document

> **Status note (LXlarp++):** This document is LarpCity Neo's original target-architecture specification, written before the project pivoted to the hybrid strangler-fig layout. For the current module tree, build presets (`MSVC` + `Ninja`, vendored `third_party/`), and C++/Rust boundary, see `design/HYBRID.md`. Fork-specific architecture and process decisions live under `design/decisions/`.

Target tree: this repository. Reference: `ref/structure-compact.md` (Rust, ~196k lines, 11 crates).

## 0. Decisions at a glance, and assumptions

| Pain point | Root cause (as read from the map) | Design answer | Section |
|---|---|---|---|
| 1. Pager refusal storms and the world-entry stall | Static budget; refusal takes the pager lock; reclaim happens synchronously when the budget first fills | Budget derived from the live OS budget; lock-free O(1) fast-fail plus parking; background reclaimer holding headroom; frees quarantined by submit sequence, never waited for | 4.4 |
| 2. Device removed under pressure | Pools grow independently; unchecked creates; transient spikes over budget | One VRAM governor that every allocation reserves through; fixed pools committed early; an eviction ladder; checked creates with a fallback; residency priorities | 4.3, 4.5 |
| 3. Cache invalidation and rebuild time | Shader cache key includes a hash of all translator sources; one blob file per pipeline; persisted bytes depend on thread timing | Verifying-trace cache with per-rule versions; a separate analysis artifact; early cutoff on DXIL bytes; canonical root signatures; pack files; usage-ordered warm manifest | 5 |
| 4. CPU "preparing" cost and lock contention | Per-range write-watch syscalls; global mutexes (`JOURNAL`, `GUARDS`, `FEED`, `STATE`, `RETIRED`…); serial refresh on the submit path | Epoch-based dirty map, lock-free to read, filled by one batched scan per frame; class-based mirroring; a submit thread that owns queue state; parallel preparation | 3, 4.1, 4.2 |
| 5. Hot-path size and per-draw allocations | `draw.rs` 7.1k and `host.rs` 13.3k lines; `Vec`s per draw | Dirty-bit draw state; a bind plan precompiled per pipeline; per-list arenas; zero allocations enforced by a debug guard | 6 |

**Assumptions** (the map gives signatures, not behaviour):

- **A1.** The title retries a refused pager request in a tight loop on its streaming thread, and today's refusal path takes the pager lock (`Locked::take`).
- **A2.** The 1.5–8 s stall is synchronous reclaim at first fill: waiting on in-flight ranges (`IN_FLIGHT`), mass frees, and heap creation.
- **A3.** The "static-sampler slot race" means sampler registers or root-signature slots are assigned first-come across threads, so root-signature bytes, and therefore blob names, differ between runs.
- **A4.** As on the console, where the GPU reads memory at execution, the title keeps non-ring buffer bytes stable from submission until it observes the fence. The known exceptions are the two rings with open write locks (`bufobj/rings`).
- **A5.** Programs are single-function GFX10 code; unique shader containers number in the tens of thousands (84k pipelines).
- **A6.** Removal at 6.5 of 6.8 GB is a transient overshoot, a budget drop, or an unchecked failed create, not a logic fault.
- **A7.** The title's pager exposes starve and budget signals we can drive (`starve`, `lower_budget`, `CATEGORIES`).

Numeric targets and thresholds in this document are design starting points to be tuned with the A/B harness, not measurements.

---

## 1. Goals, toolchain, dependencies, coding rules

### 1.1 Goals and non-goals

**Goals**
- Behavioural parity with the Rust build at a pinned commit, then fix the five pain points.
- Design budgets:
  - zero heap allocations per draw or dispatch;
  - no title-thread lock held across a syscall on the record and submit paths;
  - warm start to menu input in 8 s or less;
  - after a translator change, retranslate only affected programs (minutes, not ~50);
  - never exceed the OS VRAM budget.
- One codebase for native Windows D3D12 (NVIDIA, AMD, Intel) and Wine with vkd3d-proton.

**Non-goals**
- A native Linux runtime. The product stays a Windows PE; Linux builds exist only for pure libraries and tests.
- Other titles or builds beyond the table-driven `game` module.
- Shipping any game-derived data (rule #1 stays: `ensure_outside_repo`).
- Re-architecting title hooks. Those are ported 1:1.
- An LLVM dependency. DXIL bitcode stays hand-written.

### 1.2 Language and toolchain

- **C++23**, restricted to features present in both MSVC 19.40+ and clang 18+:
  - allowed: `std::expected`, deducing `this`, `std::span`, concepts, `std::bit_cast`, `<bit>`, `std::atomic::wait`, `consteval`, `[[assume]]`;
  - not used: modules, coroutines, `<ranges>` views, iostreams, `std::regex`, `std::function` in libraries.
- **Release compiler: clang-cl** (LLVM 18+) with lld-link and the MSVC STL. **MSVC** is the second CI compiler (`/W4 /analyze`). Both must build warning-free.
- Flags: `/EHs-c-`, `_HAS_EXCEPTIONS=0`, `/GR-`, `-fno-strict-aliasing`, `-ffp-contract=off` (bit-exact floats against Rust), `/Zc:preprocessor`, `/guard:cf-`. The last is because we generate thunks.
- **Assembly**: the thunks (`after`, `replay`, `safecopy`, the subrender shadows) are MASM-syntax `.asm`, built by `ml64` or `llvm-ml`. No inline assembly.
- **CMake 3.28+ with Ninja** and `CMakePresets.json`:
  - `win-clang-release`, `win-clang-relwithdebinfo`, `win-clang-diagnostics` (the Rust `diagnostics` feature becomes `LARP_DIAGNOSTICS=ON`), `win-clang-tracy`;
  - `win-msvc-debug`, `win-clang-asan` (tools and tests only);
  - `linux-clang-tsan` and `linux-clang-ubsan` (pure libraries only).
- **vcpkg manifest mode**, pinned baseline, static triplet `x64-windows-static-md`. It is used for third-party sources only. The Agility SDK redistributables are fetched by a CMake script from NuGet and copied to `D3D12\` beside the executable.

### 1.3 Dependency policy

Dependencies are pinned, statically linked and minimal. A new one needs an owner and a removal plan.

| Dependency | Use | Notes |
|---|---|---|
| D3D12 Agility SDK (same 1.620.x as Rust) | `ID3D12Device15::TryCreateShaderResourceView`, enhanced barriers, GPU upload heaps | `D3D12SDKVersion` and `D3D12SDKPath` exported from the exe (`agility.cpp`) |
| DirectX-Headers | D3D12 and DXGI declarations | No WRL, WIL or ATL |
| D3D12MemoryAllocator | Texture heaps, placed buffers, `VirtualBlock` (TLSF) | Its own budget logic is disabled; ours governs |
| DXC | Build time only: replacement shaders and the layer's own HLSL (clamp, planes, NIS), embedded as byte arrays | Runtime never loads `dxcompiler.dll`; no runtime `D3DCompile` |
| `dxil.dll` | Validator in tools and tests only | Runtime containers carry our own hash (`container::hash`) |
| Tracy | On-demand, localhost, behind `LARP_TRACY` | Macros compile to nothing otherwise |
| BLAKE3, xxHash (XXH3) | Content keys; dirty and integrity hashing | |
| libdeflate | SGD5, XBCH, dstorage zlib | |
| Zydis | x86 decode (`console_insn`, `relocate`, `replay`) | Replaces iced-x86 |
| libopus | `xapu` | |
| fmt, doctest, `ankerl::unordered_dense` | Formatting, tests, flat maps with insertion-ordered iteration | Header-only, vendored |
| Runtime-loaded only (never linked) | SDL3, Streamline, NGX, FidelityFX, NVAPI, Aftermath, PIX | As today |

### 1.4 Coding rules

**Errors**
- No exceptions anywhere in our code.
- `Result<T> = std::expected<T, Error>`, where `Error{u16 code; i32 hr; u16 site}` is trivially copyable and never allocates.
- Hot paths return `bool`, an enum or `HRESULT` directly, marked `[[nodiscard]]`. `LARP_TRY(expr)` propagates.
- Unrecoverable states call `larp::fatal(site, fmt, …)`, which writes the crash log and DRED and then terminates.
- SEH and VEH are used explicitly, and only in `loader/fault` and `titlemem`.

**Ownership**
- Value types and `std::unique_ptr` by default.
- `Ref<T>` (intrusive, atomic) only for objects whose lifetime is tied to GPU flights. `std::shared_ptr` is banned in `gpu/`.
- No owning raw pointers. Non-owning pointers are `T*` or `T&`; views are `std::span`.
- Global state lives in explicit context structs (`GpuContext`, `HleContext`) created in `run`. The Rust `static Mutex<Option<…>>` pattern is not ported.

**COM**
- `ComPtr<T>` is ours: move-only, explicit `.clone()`, `put()` for out-parameters. Raw `AddRef` and `Release` appear only in `gpu/x`.

**Title-facing objects (D3D12.X, XGameRuntime)**
- Layout-exact PODs with explicit vtable arrays (`constexpr` tables of function pointers), not C++ virtual classes.
- Every offset the title's inlined code relies on gets a `static_assert(offsetof…)`, as in the Rust.
- Title ABI entry points are `extern "C"` and `noexcept`.

**No UB**
- Title memory is read and written only through `tm::load<T>(addr)`, `tm::store` and `tm::copy` (`memcpy`-based, no aliasing casts).
- Racy reads of memory the title may be writing go through one non-inlined, no-sanitize `tm::racy_copy`.
- Integer conversions go through `narrow<T>()` (checked in debug).
- Every `reinterpret_cast` sits behind a named helper.

**Hot-path discipline**
- Functions marked `LARP_HOT` and all files in `gpu/replay/hot/` may not allocate.
- Debug and diagnostics builds install a thread-local `AllocGuard`. Any `operator new` or `malloc` under an active `NoAllocScope` is fatal.
- Those translation units include `core/hot_poison.h` last, which poisons `malloc`, `make_unique` and `make_shared`.
- Containers there are `SmallVec<T,N>`, `FixedVec<T,N>` and arena spans only.

**Determinism**
- No persisted byte (cache key, blob, manifest) may depend on a pointer value, a global counter, thread timing or unordered-map iteration order. CI enforces this (§8.3).

**Locks**
- `larp::Mutex` (SRWLOCK) with a mandatory name, lock-rank checking in debug, Tracy lockable, and the `stall` note taken only on contention.
- Lock-free structures are used only where §3 lists them.

**Static analysis**
- clang-tidy is a CI gate: `bugprone-*`, `cert-*`, `clang-analyzer-*`, `concurrency-*`, `performance-*`, `misc-const-correctness`, a selected `cppcoreguidelines-*` set (pro-type, slicing, narrowing), and `readability-function-size`.
- Function size is capped at 150 statements in `gpu/replay/hot`. This rule alone forces the decomposition of `draw.rs`.
- clang-format is enforced.

**Sanitizers**
- ASan and UBSan on all tools and tests, and on the replay harness (Windows clang-cl).
- TSan on Linux for `core`, `jobs`, `cas`, `shader` and the lock-free containers.
- libFuzzer targets: `pe`, `dxbc`/`native`, `gfx10::decode`, `bcpack`, `xma`, `sgd5`, and the cache index readers.
- The in-process title run is not sanitized (address-space conflicts with the title's fixed reservations).

---

## 2. Modules

### 2.1 Libraries

All are static libraries; there is one executable, `larp.exe`. During migration `larp_gpu` is also buildable as a DLL (§9).

| Library | Responsibility | Public interface (headers under `include/larp/<lib>/`) |
|---|---|---|
| `core` | Types, `Result`, asserts; arenas, slabs, `SmallVec`; flat maps, bitsets, rings, interval and page maps; hashing; config and policy; logging; counters; profiling macros; platform VM and thread wrappers | `base.h`, `arena.h`, `containers/*.h`, `hash.h`, `config.h`, `policy.h`, `log.h`, `counters.h`, `prof.h`, `platform.h` |
| `jobs` | Job system, lanes, groups, MPSC/SPSC/MPMC queues, parking | `jobs.h`, `queues.h` |
| `cas` | Content-addressed stores: loose (atomic rename) and pack + index (mmap, append-only). Successor of `larp-pipeline` | `cas.h`, `pack.h` |
| `pe` | Read-only PE32+ and import-library parsing | `image.h`, `implib.h`, `layout.h` |
| `formats` | BCPack, console texture layout and (de)tiling, XMA2 | `bcpack.h`, `texture.h`, `xma.h` |
| `game` | Per-build constant tables (hooks, mips, settings, subrender), SGD5 | `builds.h`, `hooks.h`, … |
| `loader` | Prepare, map and bind images; detours, call hooks, relocation, replay thunks; TLS; thread notices; crash handling; console instructions | `prepare.h`, `image.h`, `patch.h`, `fault.h` |
| `shader` | Container → GFX10 → SSA → structure → DXIL; rules; trace cache. No D3D dependency | `translate.h` (one entry), `host_shader.h`, `cache.h`, `inspect.h` |
| `titlemem` | Region registry with console labels, views and aliases, dirty tracking (epochs), finals, safe in-place reads | `regions.h`, `dirty.h`, `finals.h`, `read.h` |
| `vram` | Governor, accounts, heaps, sub-allocators, staging rings, sparse buffers, the alias pool, the pager core | `governor.h`, `alloc.h`, `staging.h`, `pager.h` |
| `gpu` | D3D12.X surface (`x/`), host device, submit and landing (`host/`), replay (`replay/`), mirroring (`mirror/`), textures (`tex/`), pipelines (`pso/`), ray tracing (`rt/`), upscalers and frame generation (`fx/`), present and overlay (`present/`), diagnostics (`diag/`, `diagx/`) | `gpu_api.h`: the only header `hle` and `titleglue` see; it is also the C ABI for the DLL form |
| `hle` | Console OS services, one module per DLL area, resolver, registry, settings menu | `resolver.h`, `runtime.h`, `settings.h` |
| `titleglue` | Title-specific detours that call `gpu`, `hle` and `loader` (ex `apps/larp/{hooks,heap_events,mips,pieces,copyback,subrender}`) | `install.h` |
| `tools/larp` | CLI: `run`, `inspect`, `census`, `shader`, `translate`, `cache`, `replay` | none |

### 2.2 Dependency graph (acyclic, arrows mean "depends on")

```
core ◄── jobs ◄── cas
core ◄── pe ◄── loader
core ◄── formats
core ◄── game
core,cas,jobs ◄── shader
core ◄── titlemem
core,jobs ◄── vram
shader,titlemem,vram,formats,cas,jobs ◄── gpu
gpu,loader,formats,game,titlemem,jobs,cas ◄── hle
hle,gpu,loader,game ◄── titleglue ◄── tools/larp
```

Improvements over the Rust graph:

- `xmem` (in `hle`) and `gpu` both talk to `titlemem` directly. The `title_memory_view`, `title_memory_remapped` and `regions` callback web disappears.
- Budget and heaps (`vram`) are separated from replay, so they can be unit-tested with a fake device.
- `shader` loses its D3D12 dependency. `emit/host.rs` and the validator move to tools.
- The shader cache moves from `gpu` into `shader`.
- Diagnostics-only modules are quarantined in `gpu/diagx` and compiled only with `LARP_DIAGNOSTICS`.

CMake enforces the graph: each target lists its allowed dependencies, and a `cmake/CheckLayers.cmake` script fails on a forbidden include.

### 2.3 Mapping table

| Rust crate / module | C++ module | Change |
|---|---|---|
| `larp-core` config, policy, logging | `core/config`, `core/policy`, `core/log` | Structured and rate-limited logging |
| `larp-tracy` | `core/prof.h` | Macros only |
| `larp-pipeline` (Cache, Converter) | `cas/` | Adds the pack + index store |
| `larp-pe` image, implib, layout | `pe/` | Own parser (no `object` crate) |
| `larp-formats` bcpack, texture, xma | `formats/` | 1:1; SIMD detile is added later |
| `larp-game` hooks, mips, settings, sgd5, subrender(+table) | `game/` | `constexpr` tables, keyed by build hash |
| `larp-loader` prepare, windows, resolve, thunks, tls, threads | `loader/image/` | 1:1 |
| `larp-loader` detour, callhook, after, replay, relocate | `loader/patch/` | One near-page allocator, one patch journal |
| `larp-loader` crash, stacks, console_insn | `loader/fault/` | One VEH dispatcher with ordered handlers |
| `larp-loader` tls_watch, hooks | Dropped (self-described as temporary) / `game` | |
| `larp-shader` dxbc, dxil, native | `shader/container/` | |
| `larp-shader` gfx10/* | `shader/gfx10/` | Opcode tables as generated `.inc` |
| `larp-shader` ir, spill | `shader/ir/` | SoA, arena |
| `larp-shader` structure, resource, io | `shader/analysis/` | Produces the cached analysis artifact |
| `emit/lower` + intersect, rayquery, halves, wave, alike, made, own_bits, counted, threading, rect, sampler | `shader/lower/` | Split into rule-family files, each with rule ids |
| `emit/bitcode` + opt, pairs; container; shader | `shader/dxil/` | |
| `emit/by_hash/*`, `emit/sites/*` | `shader/rules/` | Data as `.inc` |
| `emit/host`, `emit/validator` | `tools/shadercheck` | Out of the library |
| `gpu/shader_cache` | `shader/cache` | Trace cache (§5.3) |
| `gpu/` object, device, dxgi, fence, queue, list, resource, root, query, signature, sampler, console, frame, title half of `pipeline` | `gpu/x/` | ABI surface only; no host logic |
| `gpu/` host, queues, allocators, fillclose | `gpu/host/` (`device`, `submit`, `landing`, `lists`, `timeline`) | `host.rs` (13k) split; submit thread |
| `gpu/` draw, descriptor(+host, stage), tablefill, rootsize, barriers, indirect, primitive, halves, formatviews, byteviews, slotfree | `gpu/replay/` (with `hot/`) | Bind plans, dirty bits |
| `gpu/` shadow, heapfeed, bufobj, pieces, memory, copyback/*, wcheap, wcdemand | `gpu/mirror/` | Class-based |
| `gpu/` watch, regions, titleviews, finals, streamed, safecopy | `titlemem/` | Epoch dirty map |
| `gpu/` cardmem, hostmem, heaps, texheap, sparse, poolheap, staging, made | `vram/` | The governor owns everything |
| `gpu/pager` | `vram/pager` (core) + `gpu/tex/pager_title` (title ABI) | Redesigned (§4.4) |
| `gpu/` texevents, mips, texture | `gpu/tex/` | Residency by mip |
| `gpu/pipeline/` host, make, blobs, created; shader_replace | `gpu/pso/` | Keys, pack, manifest (§5) |
| `gpu/` bvh, rt | `gpu/rt/` | |
| `gpu/` dlss, fsr, ffx, dlssfg, fsrfg, streamline, reflex, sharpen, nvprofile | `gpu/fx/` | |
| `gpu/` planes, overlay/*, capture | `gpu/present/` | |
| `gpu/` aftermath, pix, stall, cardzones, submitzones, framewaits | `gpu/diag/` | Always built; cheap |
| `gpu/` askwhy, copystat, constcheck, writers, passes, passrec, pickwatch, nullviews, shows, skinstat, tableslots, texlevels, vmcalls, loopreport, bufobj/{seen,rings} | `gpu/diagx/` | Ported on demand, not up front |
| `larp-hle` host, registry, runtime, modules/* (28), settings/*, mapmouse, mousehook, inputnames, rainrange (the release retired mouselook: the mouse is `modules/gameinput/mouse`, the map's `mapmouse`, the direct camera `mousehook`) | `hle/` 1:1 | `dstorage` on `jobs` and IOCP; `xmem` → `titlemem` |
| `apps/larp` hooks, heap_events, mips, pieces, copyback, subrender | `titleglue/` | 1:1 transcriptions |
| `apps/larp` main, run, census, inspect, shader, translate, agility | `tools/larp/` | |
| `apps/larp/build.rs`, `larp-gpu/build.rs` | `cmake/CompileShaders.cmake`, vcpkg D3D12MA | |

---

## 3. Threading and scheduling

### 3.1 Thread inventory

| Thread(s) | Count | Owns | May block on |
|---|---|---|---|
| Title threads (update, render, submit, 5–8 recorders, streaming, jobs) | Title's | Their D3D12.X lists while recording; a per-thread `RecordCtx` | Back-pressure points only (§3.5) |
| **Submit thread** | 1 | All host queue state: the three `ID3D12CommandQueue`s, submission order, retire-ring producers, copy and upload batching | Job groups (preparation), host calls |
| **Landing thread** | 1 | Completed clocks, retire-ring consumers, readbacks into title memory, title fence values, card-zone harvest | Fence events |
| Frame workers (job pool) | 4–6 on the "better" cores (`placement`) | Nothing persistent | Never (run-to-completion jobs) |
| Compile workers | 1 … logical−2, dynamic | A PSO job each | The driver (seconds) |
| IO threads (dstorage) | 2 on an IOCP | File reads | Kernel |
| Relay threads | Present/pacing (Streamline or FSR-FG as today), input poll, audio (XMA), SDL, stall watchdog, cache writer | Their own state | Timers and events |

Rule: only the submit thread calls `ExecuteCommandLists`, `Signal`, `Wait`, `UpdateTileMappings` and `Present` on host queues. This removes every lock around queue ordering (`RELEASING`, `COPY_LISTS`, `SMALL_LISTS`, `RETIRED`, `STANDS_AT_VALUE`).

### 3.2 Job system (`jobs`)

- A fixed pool with four lanes in strict priority, with ageing so Background cannot starve indefinitely:
  - **Frame**: submit preparation fan-out;
  - **Urgent**: translation or analysis for a pipeline a draw is waiting on;
  - **Stream**: BCPack and zlib decode, detile, upload preparation, translation for tier 0/1;
  - **Background**: tier 2/3 translation, cache maintenance.
- Queues: one bounded MPMC ring (Vyukov) per lane for injection, plus one Chase–Lev deque per worker for `parallel_for` children.
- `JobGroup::wait()` helps with jobs of the same or a higher lane only. A title thread that waits never runs Stream or Background work.
- Parking uses `WaitOnAddress`/`WakeByAddress` (works under Wine). There are no fibers and no allocation per job: a `Job` is `{fn, arg, group}` (24 bytes) and closures live in the caller's arena.
- **The compile pool is separate.** Driver compiles block for seconds and must not occupy frame workers.
  - Its queue is an indexed binary heap keyed `(tier, predicted first-use ordinal)`, with an O(log n) `boost(key)`.
  - Concurrency is set by a `CompileGovernor`: logical−2 while the title is held at its menu; in the world, 1–4 depending on frame-time headroom.
  - Threads run at below-normal priority, off the better cores.
  - A boosted job (a draw needs it now) is taken by a frame worker at normal priority.

### 3.3 Queues, lock-free where justified

| Queue | Kind | Why |
|---|---|---|
| Title → submit (`Submission` packets: lists, signals, waits, presents) | Bounded MPSC ring, 64 entries | Several title queues and threads; ordering point |
| Submit → landing (in-flight records, in sequence order) | SPSC ring, 256 | Strict FIFO, one producer |
| Retire rings (resources, staging pieces, descriptor slots, allocators, pager quarantine), per class | SPSC ring keyed by `SyncPoint` | Produced by submit, consumed by landing |
| Heap-feed and final-range events (title hooks → submit) | Per-thread SPSC chunk lists, merged at submit | Replaces `FEED: Mutex<Feed>` taken by every hook |
| Job lanes | MPMC + Chase–Lev | Standard |
| Log | Per-thread SPSC → writer thread | Log calls never block |
| Everything else | `larp::Mutex` | Not hot |

### 3.4 Fence and timeline model

- Three host queues, GFX, COMPUTE and COPY (as in `queues.rs`, plus the copy queue). Each has one `ID3D12Fence` and two atomics, `submitted` and `completed`.
- `SyncPoint { u64 seq[3]; }` is a vector clock. An item may retire when `completed[q] >= seq[q]` for all `q`, a 3-compare test.
- Each `Submission` gets a sequence on its queue plus a small `waits` vector of `(queue, seq)`, which becomes host `Queue::Wait` calls. This is the existing "behind the copy fence" logic, expressed as data.
- Landing thread loop:
  1. `WaitForMultipleObjects` on the three fence events and a wake event.
  2. Load the completed values and publish the clock.
  3. Pop retire rings while `clock >= item.sync`.
  4. Run landings in order: readback copies into title memory, query answers, then title fence values (the title reads fence memory directly).
  5. `WakeByAddressAll(&clock)`.
- Anything that needs "after the GPU passed X" registers a continuation on the landing thread. Nothing calls `SetEventOnCompletion` plus wait inline, except device shutdown and the `--sync` timing mode.

### 3.5 Submission pipeline and back-pressure

`ExecuteCommandLists` on a title thread does:

1. Closes its host lists (already recorded).
2. Captures Volatile-class ranges synchronously (§4.2).
3. Pushes a `Submission`.
4. Returns.

The submit thread then:

1. Drains heap-feed and final events into upload batches.
2. Runs **prepare**: a `JobGroup` on the Frame lane with one job per touched mirror (the dirty scan first, then the refreshes in parallel).
3. Builds the prologue and copy lists.
4. Executes copy → waits → title lists.
5. Pushes the in-flight record.

By A4 this is legal as long as the title-visible fence is not signalled before prepare has read the bytes. That holds by construction, because the fence value is written by landing. A `LARP_SYNC_PREPARE=1` switch runs step 2 on the calling thread, for bisecting.

Back-pressure points (the only places a title thread may block in the layer):

| Point | Bound | Mechanism |
|---|---|---|
| Present | Frames in flight ≤ 2 (1 with Reflex) | Wait on the completed clock |
| Submission ring full | 64 | Wait on the ring |
| Upload staging | Bytes outstanding ≤ 256 MiB | Wait for a retire |
| Streaming uploads | Token bucket in MiB per frame, adapted to copy-queue latency | Deferred; no block |
| Pager admission | §4.4 | Fast-fail or park (streaming thread only) |
| Pipeline not ready at draw | Bounded wait (`WAIT_BUDGET`, as today) after a boost | Per-pipeline event |
| dstorage | Compressed bytes in flight ≤ staging size | Credits (as today) |

---

## 4. Memory architecture

### 4.1 Title-memory dirty tracking

The Rust layer asks the kernel per range (19,592 calls in one frame's refresh in one run) and serialises on `JOURNAL` and `GUARDS`. The alternatives:

| Mechanism | Cost model | Wine | Verdict |
|---|---|---|---|
| Title-declared events (finals, heap feed, wc-heap unlock, table fills) | Zero tracking cost; exact | Same | **Primary.** Everything that has an event uses it and is never scanned |
| `MEM_WRITE_WATCH` + `GetWriteWatch(RESET)` | Syscall per call, O(pages); no per-write cost | Each call takes the process VM lock | **Kept, but batched**: one scan per reservation per frame over merged interest ranges |
| Page protection + VEH | A fault per first write per block per epoch; reprotect syscalls | The same lock on reprotect | Only where write watch is impossible (section views), at 64 KiB blocks, with lock-free state |
| Soft-dirty / `userfaultfd-wp` | Cheap on Linux | Not reachable from a PE process without a unix-side helper | Rejected for now; `DirtySource` leaves a slot for it |
| Hash compare (XXH3) | O(bytes); no syscalls or faults | Same | For "hot" pages and to suppress redundant GPU uploads |
| Always copy | O(bytes) | Same | Ranges in pages classified hot |

**Design: an epoch dirty map.**

- `PageDir` is a two-level radix table over the 40-bit title address space at 4 KiB granularity. It is reserved sparse and committed on demand. Each entry is `{u32 last_written_epoch; u16 region; u8 class; u8 flags}`. Lookup is O(1) with no lock; writers are the scan job and the VEH handler, using atomic stores.
- A global `scan_epoch` E advances once per prepare.
- The scan job runs one `GetWriteWatch(RESET)` per reservation over its interest set, and stamps written pages with E. The interest set is the pages some mirror has copied, kept as a hierarchical bitset and merged with a gap tolerance, as `AHEAD_GAP` does today.
- A guarded block's first-write fault stamps `E+1` and unprotects it, by CAS on a per-block state (`Guarded → Written`); there is no `GUARDS` mutex. Re-arming a `Written` block is never done concurrently with title writes without re-checking: either the block stays unprotected for the rest of its active window and falls back to Hot/XXH3 comparison, or the submit thread re-arms it only after stamping `E+1` *after* `VirtualProtect` returns so any write racing the re-protect is still copied on the next prepare.
- Each mirror keeps `copied_epoch` per 64 KiB chunk. Refresh of a range copies a page iff `last_written > copied`, then sets `copied = E`. A write racing the copy is caught by the next scan (stamped E+1, which is greater than E), so the invariant holds without the journal.
- **Adaptive classes per page**:
  - A page dirty in 8 consecutive scans becomes Hot. It leaves the interest set (no syscalls, no faults) and is copied at every use. If the destination is a card buffer and the range is 64 KiB or more, an XXH3 compare suppresses the upload when the bytes are unchanged.
  - A Hot page demotes after 64 clean compares.
- Under Wine the Hot threshold is 2 and guards are avoided wherever an event or a hash will do, since both write watch and reprotect take the VM lock there.
- In-place reads (`safecopy`) are kept: `rep movsb` with a fault landing pad, used where `PageDir` flags say the page is committed and stable. The "may I read in place" decision becomes one flag test.

Expected effect: the kernel calls per frame drop from tens of thousands to a few merged-range calls per reservation; title threads take no lock.

### 4.2 Mirroring classes

Every title range a draw can read belongs to exactly one class. The class is decided at creation or registration, and stored in `PageDir.class`.

| Class | Examples (Rust module) | Host storage | When bytes move | Tracking |
|---|---|---|---|---|
| **Final** | Streamed chunks, wc-heap buffers between unlocks (`finals`, `streamed`, `wcheap`, `bufobj`) | Card buffer (pieces, sparse) | Once per generation, at the event, via staging → copy queue | None |
| **Fed** | The graphics heap (`heapfeed`) | One card buffer | At each announced write; captured on the caller's thread into its per-thread staging chunk | None |
| **Transient** | Execute-read transient pool, table constants (`fillclose`) | Per-list upload arena | At list close, on the recording thread | None |
| **Watched** | Plain reservations and anything without events (`shadow` + `watch`) | A `Shadow`: GPU-upload heap if supported, else a mapped write-back heap (small or dynamic) or a card buffer (large or static) | In submit-thread prepare, in parallel | Epoch map |
| **Volatile** | The two open-lock rings (`bufobj/rings`); anything A4 does not cover | As Watched | Synchronously in `ExecuteCommandLists`, before return | Always copy |
| **GpuOwned** | Readback objects, GPU-written textures (`copyback`) | Card buffer plus readback buffer | Card → readback behind the writing submission; landed by the landing thread | None |

Snapshots disappear as a concept. A byte range is either captured at record or close (Transient), stable by contract (Final, Fed, Watched under A4), or captured at submit (Volatile). `constcheck` remains in `diagx` as the verifier of A4.

### 4.3 VRAM governor and allocators (`vram`)

**The governor**
- Inputs: `IDXGIAdapter3::QueryVideoMemoryInfo(LOCAL)` once per frame, plus `RegisterVideoMemoryBudgetChangeNotificationEvent` for an immediate reaction.
- Derived figures:
  - `untracked = clamp(EMA(max(0, signed(os_usage) − signed(Σ accounts))), 0, untracked_cap)` (driver-internal allocations; clamped because `QueryVideoMemoryInfo` lags behind allocations/evictions and can transiently report `os_usage < Σ accounts`, and capped so transient WDDM spikes do not collapse `target` on 8 GB cards);
  - `target = budget − max(256 MiB, 5%) − untracked_reserve`;
  - `hard = budget − 96 MiB`.
- A user cap is still honoured (`cardmem::ask`).
- **Reservation is mandatory.** No `CreateHeap`, `CreateCommittedResource`, `CreatePlacedResource` or tile mapping happens without one:

```cpp
enum class Grant { Ok, Deferred, Denied };
struct Reservation { u64 bytes; PoolId pool; /* RAII: returns bytes on destroy */ };
Grant Governor::reserve(PoolId, u64 bytes, Priority, Reservation& out);  // lock-free CAS on `committed`
```

- Pools declare a class:
  - **Fixed**: swap chain, alias pool, descriptor heaps, upscaler, ray-tracing scratch.
  - **Elastic**: streamed textures, kept-texture cache, card shadows, pieces, RT structures.
  - **System** (not counted against the card): upload, readback, mapped shadows.
- **Fixed pools are committed early**: at device creation and at resolution or setting change, never at world entry. If they do not fit, we fail at the menu with a message (or pick a lower texture-drop level), not mid-game.

**Allocators**

| Use | Allocator | Notes |
|---|---|---|
| Streamed and placed textures | D3D12MA custom pools, 64 MiB blocks, TLSF | One pool per heap-flag class; block creation gated by `reserve` |
| Frame-lifetime buffers (`heaps.rs`) | Our 128 MiB heaps + `D3D12MA::VirtualBlock` (TLSF), 64 KiB alignment | Freed by retire ring |
| Pieces and sparse buffers | Reserved buffers + tile chunks (as `sparse.rs`); offsets by TLSF in 256-byte units | Idle chunks unmapped by the reclaimer, batched to one `UpdateTileMappings` per frame at most |
| Alias pool (`poolheap`) | One heap; interval-graph placement following the title's physical-page sharing | As today |
| Pager address arena (title addresses, not VRAM) | Buddy, 4 KiB slots / 64 KiB pages, per-order bitmaps | §4.4 |
| Staging and upload | Ring of 16 MiB arenas, bump within; reuse on `SyncPoint` | Per-producer chunks, so producers take no shared lock |
| Command allocators and lists | Per-thread pools keyed by frame; retired by sequence | Replaces `FREE: Mutex` and the `Lease` |

Heap churn is rate-limited, because on Microsoft's runtime every heap create or destroy is a kernel allocation (`made.rs`):

- At most one heap destruction per second.
- Empty heaps are first evicted (`ID3D12Device::Evict`) and kept as spares, up to 2 per pool.
- Re-residency goes through `EnqueueMakeResident(DENY_OVERBUDGET)`, and a fence continuation.

### 4.4 Streamed-texture pager (redesign)

There are two layers of control: (a) what the title believes it may stream (its pager budget and our allocator behind its entry points), and (b) what the host holds per texture (mip residency), which the layer can change without the title knowing.

**(a) Title-facing budget and admission**

1. **Live budget.** `B_stream = clamp(target − Σfixed − floor(other elastic), B_min, console_budget)`. Drops apply immediately; rises are slewed at 64 MiB/s to avoid oscillation. The value is published into the title's pager globals each frame, so the title's own distance and priority logic does the shedding (A7).
2. **Watermarks.** At 85% of `B_stream` the starve signal is raised, and cleared at 75%. The title therefore starts trimming before the hard limit, not at it.
3. **O(1) refusal.** The pager keeps atomics `free_bytes`, `free_epoch` (bumped on every free or budget rise) and, per size class, `fail_epoch[class]`.
   - A request first checks `bytes > free_bytes || fail_epoch[class] == free_epoch`. If true it returns "refused" with no lock, no log line and one relaxed counter increment.
   - Only a request that might succeed takes the arena lock.
4. **Parking.** If the caller is the title's streaming thread (known from `titleglue`) and the request was refused, it does `WaitOnAddress(&free_epoch, …, 2 ms)` before returning. A spin of millions of refusals a minute becomes at most 500 wakeups a second, and a wakeup happens exactly when something was freed. Render and recording threads never park.
5. **No synchronous reclaim.** A freed range goes into the pager quarantine ring with the current `SyncPoint`. The landing thread returns it to the buddy allocator and bumps `free_epoch`. The `IN_FLIGHT` callback and any wait for the GPU inside a title call are removed.
6. **Headroom.** The reclaimer (below) keeps `free_bytes ≥ max(128 MiB, 3% B_stream)` continuously, so the first fill meets existing headroom instead of triggering a reclaim storm.

**(b) Host residency, per texture, by mip**

Each streamed texture has `resident_top` (the first mip present on the card) and a pinned tail (mips of 64 px or less).

- The tail is P1 and is never dropped, so every view always has something to sample. This replaces null views under pressure.
- Shedding the top `k` mips: allocate a smaller placed texture, GPU-copy the surviving mips, swap the staged descriptors at a frame boundary, and retire the old one by `SyncPoint`.
- Promotion is the reverse, with bytes re-read from the dstorage decoded store or the title range. It is asynchronous; the view switches only after the upload's `SyncPoint` lands.
- The same mechanism implements the global `texture_drop` level and defragmentation.
- Reserved (tiled) textures were considered and rejected: tile mapping is kernel paging work on Microsoft's runtime, behaviour varies under vkd3d, and small mips pack poorly into 64 KiB tiles.

**Eviction policy: S3-FIFO** (the CLOCK family; equivalent in intent to CLOCK-Pro), applied to the layer-owned re-creatable sets: the kept-texture cache, top mips, card shadows and idle sparse chunks.

- Each entry has a 2-bit atomic frequency, bumped on bind or stage with no lock and no list movement on the draw path. This is why LRU, ARC and LRU-K are rejected: they need list or heap updates under a lock on every hit.
- Three FIFO queues: small (10%), main and ghost (keys only).
  - New entries enter small.
  - Entries evicted from small with frequency 0 go to ghost; these are the one-hit wonders of driving through the world.
  - A ghost hit admits straight to main.
- Victim choice is size-aware: among the next 8 candidates, pick the largest `bytes / (1 + freq)`.
- Complexity: hit O(1) and lock-free; evict amortised O(1).
- Textures picked by a shader-computed index are invisible to binds. They are touched at material bind (the `tableslots` and `heap_events` hooks). Textures in a material table currently bound are pinned at P2.

**Residency priorities**

| Priority | Contents | Host priority | Evictable |
|---|---|---|---|
| P0 | Swap chain, render targets and alias pool, descriptor heaps, upscaler | `SetResidencyPriority(MAXIMUM)` | Never |
| P1 | Fed heap, pieces in use, live TLAS/BLAS, mip tails | HIGH | Never while live |
| P2 | Mips of textures bound within the last N frames | NORMAL | By shedding |
| P3 | Top mips of cold textures, kept cache, card shadows, idle chunks | LOW | Yes (S3-FIFO) |

**The reclaimer** is a Stream-lane job, once per frame, with a budget of 2 ms CPU and 64 MiB per frame. While `usage > target` or headroom is low, it walks this ladder:

1. Trim spare heaps and idle staging.
2. Evict the kept cache.
3. Demote card shadows to mapped ones.
4. Unmap idle sparse chunks.
5. Shed the top mips of the coldest P3 textures.
6. Lower `B_stream` (the title sheds).
7. Raise the global texture-drop level.
8. Deny new elastic reservations (tail-only views).

Step 9, exceeding the budget, does not exist.

### 4.5 Avoiding device removal

- Budget discipline as above; `hard` is never crossed by our own allocations.
- **Every create is checked.** On `E_OUTOFMEMORY`, run one synchronous ladder pass (steps 1–4 only), retry once, then degrade (tail-only texture or mapped shadow) and count it. Nothing passes a null resource to the host.
- In-flight upload bytes are bounded (§3.5), and a destination texture is reserved before its upload begins.
- A budget drop from another application wakes the reclaimer at once, with a larger per-frame allowance for one second.
- Views past 4 GiB still go through `TryCreateShaderResourceView` (`byteviews`), and indirect arguments stay clamped (`indirect`). These are known removal causes unrelated to memory.
- When removal happens anyway: DRED 1.2 breadcrumbs and page-fault data, optional Aftermath, the governor's last 256 decisions, pool accounts, and the last 64 submissions are written to the crash folder (§8.2).

---

## 5. Shader translation and pipeline cache

### 5.1 IR

The translator's semantics are ported, not redesigned; they were hard-won. What changes is the layout and the pass boundaries.

- **Program** is single-function (A5). Storage is SoA in a per-translation `Arena`, freed wholesale:
  - `Value = u32`;
  - instructions are dense per block, as `{opcode u16, fields-index u32, reads span, writes span}`;
  - phis are in a side array per block;
  - def → instruction is a flat `Value`-indexed array, and use lists are built on demand.
- **SSA** is one-to-one with machine instructions, as in `ir.rs`. Implicit operands (SCC, M0, EXEC, the old VGPR value under EXEC) are explicit. Scheduling-only instructions are dropped.
- **CFG**: dominators by Cooper–Harvey–Kennedy (O(E·α) in practice); a loop forest; a reducibility check (the only shape requirement of DXIL).
- **Lane masks** are a hash-consed BDD (`Bools`): node `{atom, lo, hi}`, with an open-addressing unique table and the same caps as today (`MAX_NODES` 2²¹).
- **Structurisation** is as in `structure.rs`: wave-wide branches become per-lane branches where provable; a path-sensitive proof of EXEC; guards remain where unproven. The `structure_wide` variant serves wave64 on wave32 hosts.
- **Passes** have fixed ids, order and inputs:

```
P0 container parse → P1 native extract + by-hash code patch → P2 gfx10 decode
→ P3 SSA build (+spill rewrite, unspill) → P4 structure → P5 resource track → P6 io raise
   ── analysis artifact ──
→ P7 site substitution (ray queries) → P8 wave analyses (alike/made/own_bits/counted/threading/sections)
→ P9 lower (rule families) → P10 module opt (DEAD/FOLD/REUSE/FACTS/LOADS/FIXED) → P11 pairs (if wave64→32)
→ P12 bitcode write + container + hash
```

P9 is split from `lower.rs` (14.3k lines) into rule-family files, each registering `LARP_RULE(id, version)`: `salu`, `valu_int`, `valu_float`, `cmp`, `mem_smem`, `mem_buf`, `mem_image`, `sample`, `interp`, `export`, `lds`, `wave`, `bvh`, `rayquery`, `halves`, `mesh`, `control`.

### 5.2 Identities

| Id | Definition | Property |
|---|---|---|
| `ContainerId` | BLAKE3-128 of the container bytes | What the title hands us |
| `ProgramId` | BLAKE3-128 of patched GFX10 code ‖ stage ‖ wave bit ‖ the record fields the translator reads | Containers that differ only in unread parts share it |
| `Variant` | `{quad_masked, host_wave_class (32/64), loop_limit, opt_mask, switches}` | Explicit; never an ambient environment read inside a pass |
| `HostShaderId` | BLAKE3-128 of the emitted DXIL container ‖ canonical interface descriptor | Content of the output |
| `PsoKey` | BLAKE3-128 of kind ‖ canonical root descriptor ‖ `HostShaderId` per stage ‖ canonical state bytes | Independent of translator version, thread timing and driver |

**Canonical means** (the fix for A3):

- Immediate samplers are numbered by the rank of their four sampler words within the program, which is a pure function of the code.
- The root descriptor is built from the stages' interface descriptors in fixed stage order, with static samplers sorted by `(stage, register)`.
- No global interning table, serialized-blob byte or first-come index enters any key. The key is computed before any host object exists.
- By-hash `chosen_samplers` rules are inputs keyed by `ProgramId`.

### 5.3 Trace cache: translator changes invalidate only what they touch

The Rust key includes a hash of every translator source file, so any edit retranslates everything. The replacement is a **verifying-trace cache**, the build-system technique of dynamic dependencies with early cutoff.

- While translating, a `TraceRecorder` notes every rule consulted:
  - pass ids P1–P12;
  - each lowering rule family actually executed;
  - each analysis that changed the result;
  - the per-`ProgramId` `by-hash` rule digest (including a sentinel when no rule matched, so adding a *new* `by-hash` rule for an existing `ProgramId` invalidates its cached entry);
  - each `Variant` field read.
- A trace is a sorted vector of `(RuleId u16, version u16)`.
- An entry is stored under `(ContainerId, variant-hash)` as `{trace, HostShaderId, HostShader payload}`.
- **A lookup hits iff every recorded `(rule, version)` equals the current table.** A change to `bvh` lowering invalidates only programs whose trace contains `bvh`. Editing one by-hash rule invalidates one program.
- **The analysis artifact** (after P6: structured IR, resources, IO) is cached separately under `(ProgramId, trace of P1–P6)`. The expensive BDD work survives any change in P7–P12.
- **Early cutoff.** If a retranslation yields the same `HostShaderId`, nothing downstream changes: the `PsoKey` and the driver blob are still valid.

Version hygiene, so that a missed bump cannot ship:

1. `LARP_RULE` versions are bumped by hand with the change.
2. CI runs `larp cache audit`: it retranslates a corpus sample, and any entry whose trace is unchanged but whose output differs fails the build and names the rule families in that entry's trace.
3. Dev builds embed a per-translation-unit source hash. A changed unit with no bumped rule prints a warning at start, and dev builds then key by unit hash as well, which is conservative.

### 5.4 Pipeline creation: parallel, prioritised, deterministic

- Each title `CreatePipelineState` produces a `Pending` (as in `make.rs`) with a provisional key over `ContainerId`s, which is known without translating.
- **Warm manifest** (`pso.manifest`, append-only, compacted at exit). Per provisional key it stores:
  - the creation record (state stream and container ids, as `created.rs`);
  - the resolved `PsoKey`;
  - first-use phase (boot, menu, world) and first-use ordinal;
  - a count of runs in which it was drawn.
- Launch plan from the manifest:
  - **Tier 0**: drawn before the menu.
  - **Tier 1**: drawn in the world in any of the last 5 runs, ordered by median first-use ordinal.
  - **Tier 2**: drawn ever.
  - **Tier 3**: created and never drawn (the bulk of the 84k).
- The title is held at the menu for tiers 0 and 1 only. Tier 2 compiles in the background. Tier 3 is translated lazily and compiled on demand or when idle.
- A first run has no manifest and behaves as today (everything queued, progress panel), but in title creation order with a boost on draw.
- A draw that needs a missing pipeline calls `boost(key)`. An Urgent job translates if needed, then a frame worker compiles at normal priority; the wait is bounded as today.
- Under vkd3d-proton our blob store is bypassed and its own disk cache is used (as in `blobs.rs::prepare_host`). The manifest and canonical keys still apply, which is what stops the recompiles.

### 5.5 Persistence

All files live under the cache directory, are policy-checked, and are partitioned by `H(vendor, device, driver version | vkd3d version, Agility version)` for driver blobs.

| File | Format | Write discipline |
|---|---|---|
| `shaders.pack` / `.idx` | Records `{magic, key[16], trace_len, payload_len, xxh3, trace, payload}`; the index is an open-addressing table that is mmapped | One writer thread; append, then index update; the index can be rebuilt by scanning the pack |
| `analysis.pack` / `.idx` | Same, keyed by `(ProgramId, front trace)` | Same |
| `pso.pack` / `.idx` | `PsoKey` → driver cached blob | Each blob appended once, at creation; a run that dies loses nothing already written |
| `pso.manifest` | Fixed header + variable records, CRC per record | Append; compact on clean exit |
| `containers.pack` | `ContainerId` → container bytes (for pre-creation, as `created-shaders.bin`) | Append |

Corrupt or short records are skipped by checksum. Nothing is ever rewritten whole; that was the 5.35 GB, 79 s pipeline-library failure mode.

---

## 6. Command replay

### 6.1 Structure

Title list methods (`gpu/x/list.cpp`) are thin. They decode arguments and call `replay::Recorder` methods on the list's `HostList`.

```cpp
struct HostList {
  ComPtr<ID3D12GraphicsCommandList10> main, prologue;  // prologue: layer work hoisted ahead of the title's
  FrameArena      arena;        // reset with the list; 64 KiB chunks from a per-thread cache
  DrawState       state;        // POD, fixed arrays
  BarrierBatch    barriers;     // pending groups
  TableCache      tables;       // direct-mapped, 256 entries
  UploadCursor    upload;       // per-list transient upload (constants, expanded rects)
  SmallVec<Use,64> uses;        // mirrors/textures touched → prepare jobs, retire holds
};
```

**The prologue list.** Layer work that does not depend on the order within the list goes to `prologue`, which executes immediately before `main`. That covers uploads, alias copies, indirect clamps whose inputs are complete, and state fix-ups. This removes most layer-caused render-pass breaks under vkd3d-proton (what `passes.rs` counts) and keeps the title's pass structure intact.

### 6.2 Descriptors and root signatures

- **Title heaps** are as today: zeroed memory, handles are addresses, 32-byte view records and 16-byte samplers.
- **Host view heap** regions: `[title mirror | null | singles | staged | memory-run | reports]`. The mirror is written at the title's own view creation and copy calls. Each slot has a sequence word (seqlock), so recorders read slot metadata without a lock.
- **Staged views** (`stage.rs`): one host view per distinct title record.
  - A sharded open-addressing map keys on the 32-byte record and yields the staged slot, with a per-thread 64-entry front cache.
  - Slots are allocated in 256-slot blocks per thread and retired by `SyncPoint`.
  - The slot-free deferral (`slotfree`) uses the same retire ring.
- **Root signature**: ours, defined by the translated stages (as `pipeline/host.rs`). Per stage it has a root-constant block (user data), root CBVs, canonical static samplers, and direct heap indexing (SM 6.6).
  - Signatures are interned by canonical descriptor hash.
  - Layouts are bucketed (user-data dwords rounded up to 8, 16, 32 or 64), so many pipelines share one signature and `SetGraphicsRootSignature` is rarely re-issued.
- **Bind plan**: at host-pipeline creation the `Plan`/`TablePlan` is compiled into a flat array of ops:

```cpp
enum class BindOp : u8 { UserConst, TableList, SamplerTable, RootCbv, RootSrvSized, HeapViewBias, HalfTwin, RtasView, MemoryBase };
struct BindStep { BindOp op; u8 stage; u16 dst_dword; u32 src; };   // 8 bytes
```

The per-draw flush walks only the steps whose source root slot is dirty. Each step has a precomputed dependency mask.

### 6.3 Per-draw fast path

```cpp
LARP_HOT void Recorder::draw(const DrawArgs& a) {
  NoAllocScope _;                                   // debug: any allocation is fatal
  if (state.dirty) [[unlikely]] flush();            // u64 bitmask
  main->DrawIndexedInstanced(...);
}
```

`flush()` handles the dirty bits in a fixed order:

1. pipeline and root signature;
2. targets;
3. viewport, scissor, OM state;
4. vertex and index buffers (resolve address → mirror through `PageDir`, O(1); record the use);
5. root arguments through the bind plan;
6. pending barriers.

Further rules:

- **State dedup.** Each setter compares against `DrawState` and sets a bit only on change. Host-persistent state is forwarded once.
- **Tables.** `TableCache` is keyed by `(table address, fill serial)`, with the serial coming from the `tablefill` hooks. A hit reuses the already written list offset in `t<SLOT_TABLES>`. A miss resolves entries into the per-list arena. Persistent tables are resolved once and invalidated by their write hook.
- **Memory.** Everything a draw needs comes from `arena`, `upload` or fixed arrays. A replay test asserts zero allocations per draw (§8.3).
- Rare paths (rectangle expansion on the CPU, format-alias copies, first-use mirror creation) are out-of-line `[[gnu::cold]]` functions in separate files. These may allocate, but still from arenas.

### 6.4 Barriers

- **The title's barrier groups** (`BarrierX`) pass through as enhanced barriers, with the same value mapping as `barriers.rs`. Buffer entries become global barriers, with entries that order nothing dropped.
- **Batching.** Entries accumulate in `BarrierBatch` and flush only before the next draw, dispatch, copy, clear or close, as one `Barrier()` call with up to three groups.
- **Subsumption within a batch**, by a small open-addressing map on `(resource, subresource range)`:
  - A→B followed by B→C collapses to A→C;
  - A→B→A drops the redundant layout transition (unless a discard flag is present), but preserves any pending write visibility/execution dependency from the first transition's `SyncBefore`/`AccessBefore` to the second's `SyncAfter`/`AccessAfter` as a same-layout barrier;
  - duplicates are dropped;
  - adjacent subresource ranges with equal transitions are merged.
- **A per-subresource state machine**, for the layer's own operations only (uploads, copies, upscaler inputs, readbacks). The title drives its own layouts.
  - `TexState` is either `uniform {layout, access, sync}` or a per-subresource array of 16-bit state ids, interned.
  - Each list keeps a local view (first-required state plus final state per touched texture).
  - At submit the submit thread resolves first-required against the global state, in submission order. Any fix-up goes into the prologue of that list. This is the classic deferred resolve, O(touched subresources).
- **Layer waits** (clamp after a title write, copy before or after) are typed entries in the same batch, so they merge with title barriers instead of adding calls.

### 6.5 Recording parallelism

- The title already records on 5–8 threads. Each title list maps to one `HostList`, recorded on the same thread, with no shared mutable state on the record path.
- The shared reads are `PageDir` (atomics), the staged-view map (sharded, read-mostly), the pipeline pointer (resolved at `SetPipelineState`), and the heap mirror (seqlock).
- The layer adds parallelism where it owns the work: prepare jobs per mirror, upload preparation, detile and BCPack decode, and translation.
- Command allocators come from per-thread pools, with no global free list.

---

## 7. Key data structures and algorithms

Complexities are for the common path. "Replaces" names the Rust structure from the map.

### 7.1 Title memory (`titlemem`)

| Structure | Operations and complexity | Replaces |
|---|---|---|
| `PageDir`: two-level radix over 40-bit addresses, 4 KiB entries, sparse commit; a summary word `max_written_epoch` per 64 KiB chunk | Lookup O(1), lock-free; a clean chunk is one compare | `RwLock<BTreeMap>` in `regions` (`OWNED`), `finals`, `bufobj`, `pieces`; `in_wc_heap`-style range scans |
| `IntervalMap`: sorted flat vector of `[a,b)` with max-end augmentation; readers take an RCU snapshot | Stab O(log n + k); update O(n) by copy (rare) | `BTreeMap` plus `meeting`/`overlapping` scans (`FINALS`, `OBJECTS`, `CREATIONS`) |
| Epoch arrays: `u32` per page (in `PageDir`), `u32 copied_epoch` per 64 KiB chunk per mirror | Dirty test O(1); refresh O(pages in range), skipping clean chunks | `Journal`, `Guards` mutexes; `asked`/`writes` vectors per call |
| Interest set: 3-level 64-ary hierarchical bitset per reservation | Insert O(1); iterate O(set bits) by `tzcnt`; merge runs with gap tolerance in one pass | `ask_ahead` range lists (`AHEAD_GAP`, `AHEAD_MAX`) |
| Guard-block state: one atomic byte per 64 KiB block (`Clean → Guarded → Written`) | CAS in the VEH handler; no lock | `GUARDS: Mutex<Guards>` |
| Hot-page table: per-page saturating counters (dirty streak, clean streak) in `PageDir.flags`; XXH3-64 per 64 KiB chunk for card-backed mirrors | O(1) classify; O(bytes) hash only for Hot chunks | Per-use write-watch asks on always-dirty pages |
| View and alias index: `IntervalMap` keyed by address, plus a flat map `(section, offset/64 KiB) → SmallVec<addr,4>` | Alias lookup O(1) expected | `VIEWS: Mutex<Views>` with two `BTreeMap`s |
| Per-thread event chunks: SPSC lists of `{addr, len, kind, generation}` | Push O(1) with no shared write; merged and sorted by the submit thread, O(n log n) on a small n | `FEED: Mutex<Feed>`; `finals` write locks in hooks |

### 7.2 VRAM, pager, residency (`vram`, `gpu/tex`)

| Structure | Operations and complexity | Replaces |
|---|---|---|
| Governor: `atomic<u64> committed`, per-pool account array, 256-entry decision ring | `reserve` is one CAS loop, O(1); the ladder is O(victims) | `cardmem::LOOK` mutex; `may_grow`/`may_place` checks made separately per pool |
| TLSF (`D3D12MA::VirtualBlock`) for frame heaps, pieces, RT pools | Alloc and free O(1); bounded fragmentation | First-fit vectors in `heaps.rs` (`POOLS: Mutex<[Pool;4]>`); `Runs(BTreeMap)` in `rt`; unit maps in `pieces` |
| Pager arena: binary buddy, orders 4 KiB … 4 GiB, one bitmap and free-list head per order | Alloc and free O(orders) ≤ 20 steps under a short lock; refusal O(1) with no lock (below) | `pager::Locked` taken for every request, refusals included |
| Pager quarantine: SPSC ring of `{addr, order, SyncPoint}` | Push O(1) on free; landing pops while the clock allows | `IN_FLIGHT` callback and waits inside title calls |
| Alias pool placement: members as intervals over physical pages; greedy interval-graph colouring in start order | Rebuild O(n log n) for n ≈ 650; lookup O(1) by member id | `poolheap::STATE` mutex with per-call layout |
| S3-FIFO: three intrusive ring FIFOs (small, main, ghost), 2-bit atomic frequency per entry | Hit: one relaxed atomic op; evict amortised O(1); the size-aware pick scans 8 entries | Idle-frame sweeps (`IDLE_FRAMES`, `IDLE_US`, `CARDED` weak list) |
| Mip residency record: `{resident_top, wanted_top, pinned_tail, state}` packed in one atomic `u64` per texture | State changes by CAS; readers never block | Registry entries behind `SHAPES`/`KEPT` locks |
| Staging: ring of 16 MiB arenas, bump pointer, per-producer chunk leases | Cut O(1) with no shared lock; reuse when `clock ≥ arena.sync` | `Staging` behind one mutex per user |
| Sparse chunk table: flat array of `{heap piece, last_use_frame}` per 4 MiB chunk; pending map and unmap lists | Touch O(1); one batched `UpdateTileMappings` per frame | `SPARSE: Mutex<Registry>` |
| Mip handles: generational slab (24-bit index, 16-bit generation), as today | O(1) | Kept |

### 7.3 Scheduling and timeline (`jobs`, `gpu/host`)

| Structure | Operations and complexity | Replaces |
|---|---|---|
| `SyncPoint` vector clock, 3 × `u64` | Retire test: 3 compares | Submission numbers compared under `RETIRED: Mutex<Vec>` |
| Retire rings: one SPSC ring per class, in producer order | Push and pop O(1); landing tests only the head, because sequence is monotone | `RETIRED`, `COPY_LISTS`, `SMALL_LISTS`, `slotfree::QUEUE` |
| Continuations: binary min-heap keyed by `(queue, seq)`, owned by the landing thread | Insert O(log n); n is tens | Inline `SetEventOnCompletion` waits; `STANDS_AT_VALUE` condvar |
| Job lanes: Vyukov bounded MPMC rings; Chase–Lev deques | Push and pop O(1), lock-free | Ad-hoc worker pools (`make.rs`, dstorage) |
| Compile queue: indexed binary heap plus flat map key → heap index | Push, pop, `boost` O(log n) | Queue plus `DONE: (Mutex, Condvar)` |
| Command-allocator pools: per-thread `SmallVec` keyed by frame | Take O(1), no lock | `allocators::FREE` mutex, `Lease` |
| Stall slots: fixed array of 256 per-thread slots (as `stall.rs`) | A few atomic stores, only when about to block | Kept |

### 7.4 Replay (`gpu/replay`, `gpu/x`)

| Structure | Operations and complexity | Replaces |
|---|---|---|
| General maps: `unordered_dense` | O(1) expected; deterministic iteration | `HashMap`, `BTreeMap` |
| Hot maps: fixed-capacity open addressing, 16-byte tag groups (SSE2 compare), direct-mapped front caches | O(1); no allocation | `HashMap` under `Mutex` |
| `DrawState`: POD with fixed arrays and a `u64` dirty mask | Set: compare and OR; flush: O(set bits) | `draw::State` with `Vec`s; unconditional re-application |
| Bind plan: flat `BindStep[]` (8 bytes each) plus a dependency mask per step | Flush O(steps whose mask ∩ dirty ≠ ∅) | Walking `Plan`/`TablePlan` per draw |
| `TableCache`: 256-entry direct-mapped, key `(table address, fill serial)` | Hit O(1); miss O(entries) into the list arena | Per-draw table resolution (`table_lists`) |
| Staged-view map: 64 shards, open addressing on the 32-byte record (XXH3), plus a 64-entry per-thread front cache | Hit O(1), lock-free via seqlock; insert takes the shard lock | `stage.rs` global sets and frame sets |
| Host heap mirror metadata: seqlock word per slot | Read O(1), retry on a concurrent write | `SHADER_HEAPS` `RwLock` plus an atomic pointer swap |
| `BarrierBatch`: `FixedVec<Entry,64>` plus a 64-slot open-addressing index on `(resource, subresource range)` | Add and subsume O(1); flush O(n) | One host `Barrier` call per title or layer call |
| `TexState`: uniform, or an interned per-subresource `u16` array; per-list `{first_required, final}` | Deferred resolve O(touched subresources) at submit | Layer waits recorded inline in `barriers.rs` |
| Root-signature intern: flat map canonical-descriptor hash → `ComPtr`; 4 size buckets | O(1); few distinct signatures | A signature per pipeline (`pipeline/host.rs`) |
| Root-view sizes: per-thread 2-entry carry (as `rootsize::SET`), fallback sharded map | O(1), no lock on the carry path | `SIZES: Mutex<HashMap>` |

### 7.5 Shader translation and caches (`shader`, `cas`, `gpu/pso`)

| Structure | Operations and complexity | Replaces |
|---|---|---|
| SoA IR in an `Arena`; `Value`-indexed def array | Def lookup O(1); whole program freed in O(1) | `Vec<Block>` of `Vec<Inst>` with per-instruction heap fields |
| SSA build: dominance-frontier phi placement and renaming over register dwords | O(N·α) in practice | `ir::rename` (same result, flat storage) |
| Dominators: Cooper–Harvey–Kennedy; loop forest by back-edge DFS | Near-linear on these CFGs | Same analyses, recomputed in several passes; here computed once and shared |
| `Bools` BDD: unique table (open addressing on `{atom, lo, hi}`), computed-table cache for `and`/`or`/`ite` | Node creation O(1); operations memoised; capped at 2²¹ nodes | `structure::Bools` (`Fx` hash maps) |
| Module optimiser: hash-consed value numbering over the dominator tree (REUSE), scoped fact stack (FACTS), worklist DCE | O(N) expected per pass | `bitcode/opt.rs` (same passes, arena storage) |
| Wave sections: symbolic lane vectors (`Sym[64]`) | O(instructions × lanes) | `wave.rs` (kept) |
| Trace: sorted `(RuleId u16, version u16)[]`; verdict memoised by trace hash | Check O(trace length); O(1) amortised, since programs share few distinct traces | Whole-translator source hash in the key (`shader_cache::build`) |
| Pack index: mmapped open-addressing table `key[16] → {offset, len}`, load factor ≤ 0.5, rebuilt by a pack scan | Lookup O(1), no syscall when warm; append O(1) | One file per entry (`larp-pipeline::Cache`, `blobs/xx/…`) |
| PSO manifest: append log plus in-memory flat map; launch plan by sort on `(tier, median ordinal)` | Load O(n); plan O(n log n) for n ≈ 84k | `created-pipelines.bin` replayed in creation order |
| Container intern: sharded flat map `ContainerId → Ref<Shader>` | O(1) | `SHADERS: Mutex<Option<HashMap>>` |

### 7.6 Loader, HLE, formats

| Structure | Operations and complexity | Replaces |
|---|---|---|
| Near-page allocator: list of 64 KiB pages within ±1.5 GiB of the image, bump within each | O(1); one allocator for thunks, relays, moved data | Separate page lists in `detour`, `callhook`, `tls`, `after`, `replay` |
| Patch journal: vector of `{kind, addr, old, new}` | Append O(1); dumped in crash reports; diffed against Rust | None (implicit) |
| VEH dispatcher: fixed array of handlers by stage | O(stages) ≤ 5 per exception | Several independent vectored handlers |
| HLE export table: `constexpr` sorted `(dll hash, name hash) → fn`, binary search; duplicates checked at compile time | O(log n) at bind time only | `registry()` lookup |
| dstorage scheduler: deficit round-robin over queues weighted by priority (bytes), credit counter, IOCP | Dispatch O(1) | Worker pool with its own queueing |
| Detile: per-level tables `Tx[x] ^ Ty[y] ^ Tz[z]` built once per `(swizzle, bpe, dims)`; addrlib's address bits are XORs of coordinate bits | O(1) per element with no per-element equation evaluation; SIMD row copy for runs within a micro-tile | Per-element address computation (to be verified against the Rust source) |
| BCPack: table-driven rANS lanes, 256-block history ring | O(output); 1:1 port | Kept |

### 7.7 Three algorithms pinned down

**Mirror refresh** (prepare job; E is the current scan epoch):

```cpp
for (chunk : chunks(range)) {                       // 64 KiB
  u32 c = m.copied[chunk];
  if (pd.chunk_max(chunk) <= c && !pd.hot(chunk)) continue;
  for (page : pages(chunk))
    if (pd.epoch(page) > c || pd.is_hot(page)) copy_page(m, page);   // tm::racy_copy
  m.copied[chunk] = E;                              // a racing write is stamped E+1 by the next scan
}
```

**Pager request** (producer invariant: landing updates `free_bytes` *before* `free_epoch.fetch_add(1, release)` so the `acquire` load below synchronizes with `free_bytes`):

```cpp
u64 fe = free_epoch.load(acquire);
if (bytes > free_bytes.load(relaxed) || fail_epoch[cls].load(relaxed) == fe)
  return refuse_or_park(fe);                        // no lock, no log; 64-bit WaitOnAddress on free_epoch
{ Lock l(arena);
  if (auto r = buddy.alloc(order)) { free_bytes.fetch_sub(size, relaxed); return *r; }
  fail_epoch[cls].store(fe, relaxed); }             // fe read before the attempt: a free in between is not lost
return refuse_or_park(fe);
```

**Trace verdict**: `hit ⇔ ∀(rule, ver) ∈ entry.trace: current[rule] == ver`. The verdict is cached per process under the trace's hash, so a warm start checks each distinct trace once and each entry costs one map probe.

---

## 8. Observability and testing

### 8.1 Logging, zones, timers, counters

**Structured, rate-limited logging (`core/log.h`)**

- A call is `LARP_LOG(Info, "pager", "budget {from} -> {to}", LARP_KV(from), LARP_KV(to))`.
- Each call site owns a static `LogSite`: id, level, format, and a token bucket (default burst 8, refill 1/s).
- The caller writes `{tsc, thread, site, typed args}` into its per-thread SPSC ring. Formatting, file I/O and the optional JSONL output (`LARP_LOG_JSON=1`) happen on the writer thread. A log call never blocks, allocates or takes a lock.
- A site that is over its rate increments `suppressed`. The next emitted line carries `(+N suppressed)`.
- `LARP_LOG_ONCE` and `LARP_LOG_ONCE_KEY(key)` (a fixed 64-entry set per site) cover "once per kind, with a count".
- Levels and the `LARP_LOG=module=level,…` filter keep their Rust meaning (`logging.rs`). Release is capped at info.
- `LARP_HOT` code may not log. It counts, and the reporter logs. The pager refusal path and the draw path follow this rule.
- The last 4,096 records stay in memory in binary form for the crash report.

**Tracy (`core/prof.h`)**

- Macros: `LARP_ZONE(name)`, `LARP_ZONE_TEXT(name, fmt…)`, `LARP_ZONE_FINE` (per-draw granularity, only with `LARP_TRACY_FINE=1`), `LARP_FRAME_MARK`, `LARP_PLOT`, lockable wrappers inside `larp::Mutex`.
- They are on-demand and compile to nothing without `LARP_TRACY`.
- Fixed zone set:
  - submit stages: drain, prepare, prologue, execute;
  - landing;
  - one zone per mirror refresh;
  - dirty scan;
  - reclaimer ladder steps;
  - pager slow path;
  - passes P0–P12;
  - PSO compile, with tier and key.
- Card time: the timestamp marks of `cardzones` are harvested by the landing thread and fed to a Tracy GPU context.
- VRAM pools are reported as named memory pools.

**Per-site timers (`core/counters.h`)**

- `LARP_TIMED(site)` takes two TSC reads and updates a per-thread `{count, sum, max, 32 log₂ buckets}`.
- About 40 sites are always on, in every build: title-facing queue calls, present, each submit stage, the dirty scan, pager calls, `CreatePipelineState`, the pipeline wait, dstorage phases.
- Sites are declared in one X-macro file (`core/sites.inc`), so ids are stable across builds. That is what makes A/B comparison possible.
- Output: p50, p99 and max per site in the periodic frame line, the F9 panel, and `perf.json` at exit.

**Counters**

- Declared in `core/counters.inc`. `LARP_COUNT(c, n)` is a plain add into a cache-line-aligned per-thread block. The reporter sums blocks. Gauges such as pool accounts are atomics.
- This replaces the hundreds of `static [AtomicU64; N]` arrays.
- The always-on set:

| Area | Counters |
|---|---|
| Pager | Fast refusals, slow refusals, parks, wakes, quarantine bytes, `B_stream` |
| Governor | Grants, deferred, denied, per-step ladder counts, OS budget, OS usage, untracked |
| Title memory | VM syscalls by kind (successor of `vmcalls`), pages scanned, copied, hot, hash-suppressed bytes |
| Replay | Draws, flushes, bind steps, table-cache hits and misses, barriers in and out, prologue ops |
| Pipelines | Translations, trace hits, analysis hits, early cutoffs, compiles by tier, draw waits (count, ms) |
| Discipline | Allocations seen under `NoAllocScope` (must stay 0), lock contentions by lock name |

### 8.2 Crash, device-removed and stall capture

One VEH dispatcher (`loader/fault`) runs its stages in fixed order:

1. console-instruction emulation;
2. dirty guard;
3. `safecopy` landing pad;
4. diagnostics;
5. crash reporter.

The reporter does not allocate. It signals a pre-created thread with its own stack, which writes `crash/<utc>-<pid>/` under the cache directory (policy-checked):

| File | Contents |
|---|---|
| `report.txt` | Exception, registers, instruction bytes, `module+rva` stacks of all threads, the title's last debug output, stall slots |
| `minidump.dmp` | `MiniDumpWriteDump` with indirectly referenced memory |
| `log-tail.txt`, `counters.json` | The log ring, decoded; a counter and timer snapshot |
| `governor.txt` | The last 256 decisions, pool accounts, 64 samples of OS budget and usage |
| `submissions.txt` | The last 64 submissions: sequences, waits, lists, uses, prologue sizes |
| `dred.txt` | See below |
| `patches.txt`, `build.txt` | Patch journal; commit, switches, `Variant`, driver, Agility or vkd3d version |

**Device removed**

- Detected at every checked `HRESULT` (creates, `Present`, execute) and by the landing thread on a fence-wait timeout.
- DRED uses `ID3D12DeviceRemovedExtendedDataSettings2`: page-fault reporting is always on. Breadcrumbs are in markers-only mode, with our own markers at the `cardzones` mark points (phase, pipeline key prefix). They are on by default in diagnostics builds and behind `LARP_DRED=1` in release.
- Output is read with `GetAutoBreadcrumbsOutput1` and `GetPageFaultAllocationOutput2`.
- Every host object is named `pool/id` at creation, so freed-allocation lists are readable.
- Aftermath stays optional (`LARP_AFTERMATH`).
- Under vkd3d-proton there is no DRED. The CPU-side breadcrumb ring (the last 32 marks per list) and the files above are still written.

**Stalls**

- The watchdog of `stall.rs` is kept: no frame for `LARP_STALL_S` seconds writes `stall-<n>.txt` with slots, lock owners and all-thread stacks.

### 8.3 Testing

**Unit tests** (doctest, one executable per library; ASan and UBSan on Windows, TSan on Linux for the pure libraries)

- Containers and allocators: property tests against reference models (TLSF and buddy against a bitmap model; `IntervalMap` against brute force; S3-FIFO against a scripted trace).
- Lock-free queues: multi-thread stress under TSan with bounded iteration counts.
- `titlemem`: the epoch invariant under simulated writers. No page written after its copy may be missed, for any interleaving of scan, fault and copy.
- `vram`: governor and reclaimer against a `FakeBackend` with a scripted OS budget (drops, oscillation). The assertion is that `committed ≤ hard` always holds.
- Pager: a fake clock and a spinning "streaming thread", with bounds asserted on wakeups and on time spent holding the lock.
- Barriers: a batch after subsumption leaves every subresource in the same final state as the naive sequence (randomised).
- Bind plans: flushing by dirty mask is equivalent to a full flush.
- `pe`, `formats`, `game`: synthetic images and vectors.

**Golden shader tests**

- In the repository: only synthetic GFX10 programs written as dword arrays, about 300, with at least 3 per rule family. Each has its expected SP3 text, IR dump, structured form and DXIL hash.
- About 50 compute programs are also executed on WARP against expected buffer contents.
- Every emitted container passes `dxil.dll` validation and creates a pipeline on WARP (`tools/shadercheck`).
- For the title corpus, goldens live outside the repository (rule #1), in `$LARP_CORPUS/golden.tsv` (`ContainerId`, variant, `HostShaderId`, trace hash). They are generated by the reference build and regenerated only by an explicit `larp shader bless`.

**Differential tests against Rust**

- The Rust tree at the pinned commit gains a small `larp-ref` cdylib (C ABI): `ref_prepare`, `ref_bcpack_decode`, `ref_texture_layout`, `ref_detile`, `ref_xma_decode`, `ref_decode_sp3`, `ref_ir_dump`, `ref_translate`.
- `tools/refdiff` feeds both implementations the same inputs (the user's files plus fuzz-generated ones) and demands byte equality.
- Shaders are compared in `Variant.compat_rust` mode (first-come sampler numbering reproduced single-threaded, Rust rule set). Canonical numbering is switched on only after 100% equality, and from then on goldens are C++'s own.

**Replay tests**

- **Capture.** `.larpcap` is recorded at the D3D12.X boundary by a recorder in the Rust build (and later in the C++ one). It contains:
  - every device, queue and list call with its arguments;
  - title hook events (finals, heap feed, table fills, pager calls);
  - page-granular memory deltas of GPU-visible reservations per submission;
  - cross-thread order at `ExecuteCommandLists`, `Signal` and `Present`.
  
  Captures are game-derived and stay outside the repository.
- **Replay.** `larp replay` reserves the same address ranges, applies deltas, and issues the calls against `gpu` on a real adapter or WARP.
- **Checkpoints compared with the reference:**
  - presented frames (exact on WARP while shaders are byte-equal, SSIM ≥ 0.995 otherwise);
  - bytes landed in title memory (readbacks, query answers);
  - the set of `PsoKey` and `HostShaderId` values;
  - no device removal.
  
  The host command stream itself is not compared, because it differs by design (prologue, batching).
- **Zero-allocation gate.** The same harness runs with `AllocGuard` counting: 0 allocations inside draw and dispatch, and a fixed ceiling per frame.

**Determinism gate (CI)**

- A corpus sample is translated with 1 thread and with N threads, in shuffled order, in two processes.
- `larp cache dump --sorted` of every pack and manifest must be byte-identical.
- Record contents and keys are covered by the rule of §1.4. Append order is not semantic, and the dump canonicalises it.

**Cache audit and fuzzing**

- `larp cache audit` is described in §5.3.
- Fuzz targets (§1.4) run for 10 minutes each per night. The decoders are also fuzzed differentially against `larp-ref`.

### 8.4 A/B performance harness (`tools/abperf`)

- **Inputs.** Two configurations: two binaries, or one binary with two switch sets such as `LARP_SYNC_PREPARE`, `LARP_DIRTY=epoch|always`, `LARP_PAGER_PARK=0`, `LARP_PROLOGUE=0`. Plus a scenario and a run count.
- **Execution.** Runs alternate in ABBA order, each with a fresh process and the cache state the scenario dictates. Each run writes `perf.json`: site histograms, counters, frame times, peak and mean VRAM, time to menu, time to first world frame.
- **Statistics.** Per metric, the median of per-run medians and of per-run p99, with a bootstrap 95% interval on the difference. A regression is flagged when the interval excludes 0 and the effect exceeds 2%.

| Scenario | Driver | Gate (design budgets, §1.1) |
|---|---|---|
| S1 cold start, no caches | Input script to the menu | Reported, not gated |
| S2 warm start | Input script | Menu input ≤ 8 s |
| S3 world entry | Script or capture | No frame > 250 ms; pager wakeups bounded |
| S4 five-minute drive under a cap (`--vram-budget`, plus `tools/budgetthief` taking VRAM from another process) | Script | Usage ≤ budget in every sample; 0 removals; refusal rate bounded |
| S5 translator edit (bump one rule) | Offline | Retranslated set equals the entries whose trace holds the rule |
| S6 replay of a capture | `larp replay` | 0 allocations per draw; VM syscalls per frame under a ceiling; submit-thread time |
| S7 Wine with vkd3d-proton | Script | As S3 and S4 |

---

## 9. Migration plan

### 9.1 Principles

- **The game runs at the end of every phase.** Each C++ library replaces one Rust crate behind a thin Rust shim crate (`larp-*-sys`, C ABI, PODs only, no ownership crossing without an explicit free function). Rust shrinks from the leaves upward and the Rust executable stays the host until Phase 5.
- **The Rust tree is pinned** at one commit for parity. Later Rust fixes go on a tracked delta list and are ported by hand.
- **Parity first, then behaviour changes**, wherever the two can be separated (`pe`, `formats`, `loader`, `shader`, `hle`, `titleglue`).
- **`gpu` is the exception.** It is built on the new architecture directly, with compatibility switches that reproduce the Rust build's observable behaviour for bisection: synchronous prepare, always-copy dirty tracking, no prologue.
- **`diagx` is not ported up front.** A module is ported when a bug needs it. `constcheck`, the verifier of A4, is the exception and is ported in Phase 4.

### 9.2 Phases

Sizes are estimated lines of C++ including tests. Effort is in engineer-weeks. Both are planning estimates.

| Phase | Modules (in order) | Hybrid form | Validation against Rust | Exit milestone | Size | Effort |
|---|---|---|---|---|---|---|
| 0 | Build, CI, presets, layer check; `larp-ref` cdylib and `.larpcap` recorder on the Rust side; `abperf` baselines | None | Baselines for S1–S7 recorded | M0: CI green on both compilers; baselines stored | 3k (+1.5k Rust) | 5 |
| 1 | `core` → `pe` → `formats` → `game` → `loader` | Rust links `larp_formats` and `larp_loader` through shims | Byte-equal `prepare`, BCPack, detile, XMA, layouts; equal patch journal and `move_data` site lists; identical `inspect` and `census` text | M1: title boots to menu and world on the C++ loader | 18k | 12 |
| 2a | `jobs`, `cas`, `shader` front (P0–P6) | Offline | Text-equal SP3 and IR dumps, equal structure and resource summaries on the whole corpus | M2a: 100% of the corpus equal | 14k | 10 |
| 2b | `shader` back (P7–P12), rules, trace cache | Rust `larp-gpu` calls `larp_shader_translate` | Byte-equal DXIL in `compat_rust`; then canonical mode with validator and WARP pipeline creation for all | M2b: live run on C++ shaders; S5 passes | 26k | 20 |
| 3 | `titlemem`, `vram` (with `FakeBackend`) | Not live | Trace-driven simulation: recorded pager request and free logs, budget samples and per-frame write-watch results from Rust runs are replayed. The copied set must be a superset of Rust's, with no refusal storm and no synchronous reclaim | M3: simulations pass; unit gates green | 9k | 10 |
| 4a | `gpu/x`, `gpu/host` (device, submit, landing, present) | `larp_gpu.dll`, chosen by `LARP_GPU=cpp` | Replay of a menu capture: presented frames equal | M4a: menu from a capture | 14k | 14 |
| 4b | `gpu/replay`, `gpu/pso`, descriptors | Same | Menu live; `PsoKey` sets equal; zero-allocation gate | M4b: live menu, S2 gate | 16k | 16 |
| 4c | `gpu/mirror`, `gpu/tex`, pager glue | Same | World capture replay; readbacks equal; `constcheck` clean | M4c: live world; S3 and S4 gates | 15k | 18 |
| 4d | `gpu/rt`, `gpu/fx`, `gpu/present`, `gpu/diag` | Same | Feature matrix (RT, DLSS, FSR, frame generation, Reflex, overlay) by image comparison | M4d: feature parity; Rust `larp-gpu` unused | 10k | 12 |
| 5 | `hle` (kernel, xmem, files first; then the rest), `titleglue`, `tools/larp` | None: the C++ `larp.exe`; Rust is deleted | Census equal; per-module API tests; save folders, the settings file and the dstorage store readable both ways; full S1–S7 | M5: no Rust in the product | 30k | 24 |
| 6 | Tuning with `abperf`, Wine pass, removal of compatibility modes, `diagx` on demand | — | Gates of §8.4 | M6: release | 5–15k | 14 |

Totals: about 160–170k lines and about 155 engineer-weeks.

Parallelism:

- 2a and 3 can start once `core` exists.
- The Phase 5 `hle` port can proceed during Phase 4 against `gpu_api.h`.

With four engineers this is roughly 11–13 calendar months.

During Phase 4 the Rust `hle` still reports regions and views through the old entry points (`title_memory_view`, `title_memory_remapped`). `gpu_api.h` keeps them as forwards into `titlemem` until Phase 5 removes them.

### 9.3 Risks

| # | Risk | Mitigation |
|---|---|---|
| R1 | A4 is false somewhere: the title rewrites bytes before the fence, so asynchronous prepare reads newer data | `constcheck` ported in 4c and run on every capture; per-region reclassification to Volatile; `LARP_SYNC_PREPARE` as a fallback |
| R2 | A1, A2 or A7 is wrong, so the pager redesign misses the real cause | Phase 3 simulations on recorded logs before any live work; parking and budget publication are independent switches |
| R3 | Translator parity: 14k lines of lowering, float folding, ordering | Byte-equal differential on the full corpus before any change; `-ffp-contract=off`; constant folding goes through the same UCRT math calls as Rust on Windows; rule-family files ported in corpus-coverage order |
| R4 | The `gpu` swap is large and cannot be bit-compared | Captures with semantic checkpoints; four sub-milestones; runtime selection of the Rust or C++ gpu on the same machine |
| R5 | Hybrid friction: two allocators, Rust panics, TLS, unwinding across the C ABI | PODs and explicit frees only; shims catch panics and abort; no callbacks that unwind |
| R6 | New undefined behaviour or races where Rust was safe | A short closed list of lock-free structures (§3.3); TSan stress; lock ranks; `tm::` accessors; clang-tidy gate |
| R7 | Drivers or vkd3d react badly to prologue lists, merged barriers or `EnqueueMakeResident` | Each is a switch; S7 in CI; per-vendor defaults in `policy` |
| R8 | A missed rule-version bump serves stale shaders | `larp cache audit` in CI; unit-hash keying in dev builds (§5.3) |
| R9 | The Rust build keeps changing during the port | Pinned commit; delta list reviewed weekly; feature freeze on Rust `larp-gpu` from M4a |
| R10 | Mip shedding causes visible pops or breaks a title assumption about views | Off until M4c is stable; conservative thresholds; tail-only views exercised first in replay |
| R11 | Zydis decodes differently from iced in `relocate`, `replay` or `console_insn` | Site lists and displaced-instruction bytes diffed against Rust for the known build; the per-build counts in `game` tables already refuse on mismatch |
| R12 | Estimates for 4c are optimistic (`texevents`, `shadow`, `mips` hold most of the hard-won behaviour) | Transcribe behaviour first, restructure second; keep the Rust module comments as specification text beside the C++ |

---

## 10. Directory layout and the first files

### 10.1 Layout of the source tree

```
CMakeLists.txt  CMakePresets.json  vcpkg.json  .clang-format  .clang-tidy  .larp-root
cmake/        Toolchain-clang-cl.cmake  LarpTarget.cmake  CheckLayers.cmake  CompileShaders.cmake
              FetchAgility.cmake  Sanitizers.cmake  Masm.cmake
design/       ARCHITECTURE.md  decisions/
ref/          structure-compact.md
include/larp/ core/  jobs/  cas/  pe/  formats/  game/  loader/  shader/  titlemem/  vram/  gpu/  hle/  titleglue/
src/
  core/       base.cpp arena.cpp hash.cpp config.cpp policy.cpp log.cpp counters.cpp platform_win.cpp platform_posix.cpp
              containers/  hot_poison.h  sites.inc  counters.inc
  jobs/  cas/
  pe/         image.cpp implib.cpp
  formats/    bcpack.cpp bcpack_tables.bin texture.cpp texture_tables.inc xma.cpp xma_tables.inc
  game/       builds.cpp hooks.inc mips.inc settings.inc subrender.inc sgd5.cpp
  loader/     image/{prepare,windows,resolve,thunks,tls,threads}.cpp
              patch/{near,detour,callhook,after,replay,relocate}.cpp  patch/thunks.asm
              fault/{dispatch,crash,stacks,console_insn}.cpp
  shader/     container/ gfx10/ ir/ analysis/ lower/ dxil/ rules/ cache/
  titlemem/  vram/
  gpu/        x/ host/ replay/{hot/,cold/} mirror/ tex/ pso/ rt/ fx/ present/ diag/ diagx/
  hle/        modules/<area>.cpp  settings/  resolver.cpp runtime.cpp
  titleglue/
shaders/      layer/{clamp,planes,nis}.hlsl  replace/
tests/        unit/<lib>/  golden/shader/  diff/  replay/  fuzz/  perf/scenarios/
tools/        larp/  shadercheck/  refdiff/  abperf/  capdump/  budgetthief/
third_party/  fmt/ doctest/ unordered_dense/ tracy/        (vendored, pinned)
```

Public headers live only under `include/larp/<lib>/`. A library's private headers sit beside its sources. Game-derived inputs and outputs (corpus, captures, goldens, caches) are never under this tree; `.larp-root` marks it for `ensure_outside_repo`.

### 10.2 The first twelve files of Phase 1

| # | Header (`include/larp/…`) | Source | Responsibility | Validated by |
|---|---|---|---|---|
| 1 | `core/base.h` | `core/base.cpp` | Integer types, `Error`, `Result`, `LARP_TRY`, `narrow`, `fatal`, attributes | Unit |
| 2 | `core/arena.h` | `core/arena.cpp` | `Arena`, marks, `NoAllocScope` and the alloc guard | Unit, ASan |
| 3 | `core/hash.h` | `core/hash.cpp` | BLAKE3-128/256, XXH3, `Key128` | Vectors; equality with Rust keys |
| 4 | `core/config.h` (with `policy.h`) | `config.cpp`, `policy.cpp` | User directories; rule #1 | Unit (paths, symlinks, junctions) |
| 5 | `core/log.h` | `core/log.cpp` | Structured, rate-limited, non-blocking log | Unit, TSan |
| 6 | `core/platform.h` | `platform_win.cpp`, `platform_posix.cpp` | VM, write watch, threads, wait-on-address, mapped files, atomic writes | Unit on both operating systems |
| 7 | `pe/image.h` | `pe/image.cpp` | PE32+ parsing (headers, sections, imports, delay imports, exports, TLS, relocations, CodeView) | Fuzz; `inspect` text diff |
| 8 | `formats/bcpack.h` | `formats/bcpack.cpp` | BCPack decode for BC1 and BC3–7 | `refdiff`, fuzz-diff |
| 9 | `formats/texture.h` | `formats/texture.cpp` | Console texture layout, tile and detile | `refdiff` against `ref_texture_layout` and `ref_detile` |
| 10 | `loader/prepare.h` | `loader/image/prepare.cpp` | Pure rewrite of an image into a loadable, inert DLL | Byte-equal with `ref_prepare` |
| 11 | `loader/image.h` | `loader/image/{windows,resolve,thunks,tls,threads}.cpp` | Map, TLS redirect, import binding, stubs, attach and thread notices | Live boot (M1); bind report diff |
| 12 | `loader/patch.h` | `loader/patch/*.cpp`, `thunks.asm` | All code patching over one near-page allocator and one journal | Journal diff against Rust; live boot |

Next in the phase are `loader/fault.h`, `pe/implib.h`, `pe/layout.h`, `formats/xma.h`, `core/counters.h`, `core/prof.h`, `core/containers/*.h` and the `game/` tables.

**1. `core/base.h`**

```cpp
namespace larp {
using u8 = std::uint8_t;  using u16 = std::uint16_t; using u32 = std::uint32_t; using u64 = std::uint64_t;
using i32 = std::int32_t; using i64 = std::int64_t;  using usize = std::size_t; using uptr = std::uintptr_t;

struct Error { u16 code; i32 hr; u16 site; };                 // trivially copyable; codes in core/errors.inc
template <class T> using Result = std::expected<T, Error>;
[[nodiscard]] constexpr std::unexpected<Error> err(u16 code, i32 hr = 0, u16 site = 0) noexcept;

// No statement expressions (MSVC): two forms.
#define LARP_TRY(expr)          do { if (auto r_ = (expr); !r_) return std::unexpected(r_.error()); } while (0)
#define LARP_TRY_LET(var, expr) auto var##_r = (expr); if (!var##_r) return std::unexpected(var##_r.error()); \
                                auto& var = *var##_r

template <class To, class From> constexpr To narrow(From v) noexcept;     // debug: fatal on loss
[[noreturn]] void fatal(u16 site, fmt::string_view fmt, fmt::format_args) noexcept;  // crash log, then terminate
#define LARP_HOT   /* [[gnu::hot]] on clang; nothing on MSVC */
#define LARP_COLD  /* [[gnu::cold]] + noinline */
#define LARP_ASSERT(c) /* debug and diagnostics: fatal with site */
}
```

**2. `core/arena.h`**

```cpp
namespace larp {
class Arena {                                   // bump allocator; chunks from a ChunkSource (default: vm)
 public:
  explicit Arena(usize chunk_bytes = 64 << 10, struct ChunkSource* src = nullptr) noexcept;
  Arena(Arena&&) noexcept; ~Arena();
  [[nodiscard]] void* alloc(usize bytes, usize align) noexcept;              // never null; fatal on OOM
  template <class T> [[nodiscard]] std::span<T> alloc_span(usize n) noexcept; // T trivially destructible
  template <class T, class... A> [[nodiscard]] T* make(A&&... a) noexcept;
  struct Mark { void* chunk; usize used; };
  Mark mark() const noexcept;  void rewind(Mark) noexcept;
  void reset() noexcept;                         // keeps the first chunk
  usize bytes_used() const noexcept;
};
struct NoAllocScope { NoAllocScope() noexcept; ~NoAllocScope(); };  // guard builds: heap allocation inside is fatal
u64 allocs_under_guard() noexcept;                                  // counter for the replay gate
}
```

**3. `core/hash.h`**

```cpp
namespace larp {
struct Key128 { u64 lo, hi; constexpr auto operator<=>(const Key128&) const = default; };
class Blake3 {
 public:
  Blake3() noexcept;
  Blake3& update(std::span<const u8>) noexcept;
  template <class T> requires std::is_trivially_copyable_v<T> Blake3& pod(const T& v) noexcept;
  Blake3& str(std::string_view) noexcept;       // length-prefixed: no ambiguity between fields
  Key128 finish128() noexcept;  std::array<u8, 32> finish256() noexcept;
};
Key128 blake3_128(std::span<const u8>) noexcept;
u64    xxh3_64(std::span<const u8>, u64 seed = 0) noexcept;
std::array<char, 32> to_hex(Key128) noexcept;   std::optional<Key128> from_hex(std::string_view) noexcept;
}
```

**4. `core/config.h`, `core/policy.h`**

```cpp
namespace larp {
using Path = std::filesystem::path;             // error_code overloads only
struct Config {
  Path cache_dir, data_dir;                     // each from its environment variable, else the default
  static Result<Config> load() noexcept;
  Result<Path> cache_subdir(std::string_view sub) const noexcept;   // creates; policy-checked
  Result<Path> data_subdir(std::string_view sub) const noexcept;
};
inline constexpr std::string_view kRootMarker = ".larp-root";
Result<void> ensure_outside_repo(const Path& destination) noexcept; // resolves links; every writer calls it first
}
```

**5. `core/log.h`**

```cpp
namespace larp {
enum class Level : u8 { Error, Warn, Info, Debug, Trace };
struct LogSite {                                 // one static per call site
  const char* module; const char* fmt; Level level; u8 burst; u16 per_second; u16 id;
  std::atomic<u32> tokens; std::atomic<u64> refill_tsc; std::atomic<u32> suppressed;
};
struct LogArg { u8 tag; const char* name; u64 bits; std::string_view text; };  // ints, floats, bool, Key128, text ≤ 96 B
struct LogOptions { Path file; std::string_view filter; bool json; Level cap; };

void log_init(const LogOptions&) noexcept;       // starts the writer thread
void log_flush() noexcept;
bool log_pass(LogSite&) noexcept;                // filter + token bucket; lock-free
void log_emit(LogSite&, std::span<const LogArg>) noexcept;   // into the thread's SPSC ring; never blocks
usize log_tail(std::span<char> out) noexcept;    // decoded tail for the crash report

#define LARP_KV(x)  ::larp::log_arg(#x, x)
#define LARP_LOG(level, module, fmt, ...)          /* static LogSite; if (log_pass) log_emit */
#define LARP_LOG_ONCE(level, module, fmt, ...)
#define LARP_LOG_ONCE_KEY(key, level, module, fmt, ...)
}
```

**6. `core/platform.h`**

```cpp
namespace larp::vm {
enum class Prot : u8 { None, R, RW, RX, RWX };
enum ReserveFlags : u32 { kWriteWatch = 1, kTopDown = 2, kPlaceholder = 4 };
Result<void*> reserve(usize size, void* at = nullptr, u32 flags = 0) noexcept;
Result<void*> reserve_near(uptr target, usize size, usize reach = 0x6000'0000) noexcept;  // for patch pages
Result<void>  commit(void* at, usize size, Prot) noexcept;
Result<void>  protect(void* at, usize size, Prot, Prot* old = nullptr) noexcept;
void          decommit(void* at, usize size) noexcept;   void release(void* at) noexcept;
usize written(void* base, usize size, std::span<void*> pages_out, bool reset) noexcept;   // GetWriteWatch
}
namespace larp::thread {
u32  current_id() noexcept;            void set_name(std::string_view) noexcept;
void wait_on(const std::atomic<u32>& a, u32 expected, u32 timeout_ms) noexcept;   // WaitOnAddress / futex
void wait_on(const std::atomic<u64>& a, u64 expected, u32 timeout_ms) noexcept;   // 64-bit WaitOnAddress (e.g. pager free_epoch)
void wake_one(const std::atomic<u32>&) noexcept;   void wake_all(const std::atomic<u32>&) noexcept;
void wake_one(const std::atomic<u64>&) noexcept;   void wake_all(const std::atomic<u64>&) noexcept;
u64  tsc() noexcept;                   double tsc_ns(u64 ticks) noexcept;
bool under_wine() noexcept;
}
namespace larp {
class MappedFile { public: static Result<MappedFile> open_read(const Path&) noexcept; std::span<const u8> bytes() const noexcept; };
Result<void> write_file_atomic(const Path&, std::span<const u8>) noexcept;  // temp + rename; calls ensure_outside_repo
}
```

**7. `pe/image.h`**

```cpp
namespace larp::pe {
inline constexpr u16 kMachineAmd64 = 0x8664;
struct Section      { std::string_view name; u32 rva, virtual_size, file_offset, file_size, characteristics; };
struct ImportSymbol { bool by_ordinal; u16 ordinal; std::string_view name; };
struct ImportEntry  { ImportSymbol symbol; u32 iat_rva; };
struct ImportModule { std::string_view dll; std::span<const ImportEntry> entries; bool delay; };
struct Export       { std::string_view name; u32 ordinal, rva; std::string_view forward; };
struct Tls          { u32 directory_rva, index_rva, callbacks_rva; std::span<const u32> callback_rvas; u64 raw_start, raw_end; };
struct CodeView     { std::array<u8, 16> guid; u32 age; std::string_view pdb; };
struct DataDir      { u32 rva, size; };

struct ImageInfo {
  u64 image_base; u32 entry_rva, size_of_image, size_of_headers; u16 characteristics, dll_characteristics, subsystem;
  std::array<DataDir, 16> dirs;
  std::span<const Section> sections;  std::span<const ImportModule> imports;  std::span<const Export> exports;
  std::optional<Tls> tls;  std::optional<CodeView> codeview;
  // All views point into `file` or `arena`; neither may be freed while the ImageInfo is in use.
  static Result<ImageInfo> parse(std::span<const u8> file, Arena& arena) noexcept;
  bool is_dll() const noexcept;
  std::optional<u32> rva_to_file_offset(u32 rva) const noexcept;
  usize import_count() const noexcept;
};
}
```

**8. `formats/bcpack.h`**

```cpp
namespace larp::bcpack {
struct Tables;                                             // models, rank tables, BC7 codes, dictionaries
Result<const Tables*> builtin() noexcept;                  // embedded blob, parsed once, immutable
Result<Tables*> parse(std::span<const u8> blob, Arena&) noexcept;
// bc ∈ {1,3,4,5,6,7}. dst.size() is the exact decoded size (multiple of the block size).
// Pure, reentrant, no allocation: state lives on the stack.
Result<void> decode(u8 bc, std::span<const u8> src, std::span<u8> dst, const Tables&) noexcept;
inline constexpr u32 kDecoderVersion = 1;                  // with the tables' hash: identity of the decoded-result store
Key128 identity() noexcept;
}
```

**9. `formats/texture.h`**

```cpp
namespace larp::tex {
enum class Swizzle : u32 { Linear = 0, S256B = 1, D256B = 2, S4K = 5, D4K = 6, S64K = 9, D64K = 10, S64K_T = 17, D64K_T = 18,
                           S4K_X = 21, D4K_X = 22, R4K_X = 23, Z64K_X = 24, S64K_X = 25, D64K_X = 26, R64K_X = 27 };
enum class Dimension : u8 { Tex1D, Tex2D, Tex3D };
struct Desc  { Dimension dim; u32 width, height, depth_or_layers, mips, samples; u32 bytes_per_element; u8 block; Swizzle swizzle;
               u32 pipe_bank_xor; };
struct Level { u64 offset; u32 pitch, rows, depth; bool in_tail; u32 tail_x, tail_y, tail_z; };   // in elements
struct Layout { u64 size, alignment, slice_size; u32 levels; std::array<Level, 15> level; Desc desc; };
struct Rect  { u32 x, y, z, w, h, d; };                    // elements

Result<Layout> layout(const Desc&) noexcept;               // addrlib-equivalent; pure
u64 element_offset(const Layout&, u32 level, u32 slice, u32 x, u32 y, u32 z) noexcept;
// Tiled ↔ linear rows. `row_pitch` in bytes; Rect in elements of `level`.
Result<void> detile(const Layout&, u32 level, u32 slice, std::span<const u8> tiled, u8* linear, u32 row_pitch, u32 slice_pitch,
                    const Rect* part = nullptr) noexcept;
Result<void> tile(const Layout&, u32 level, u32 slice, const u8* linear, u32 row_pitch, u32 slice_pitch, std::span<u8> tiled,
                  const Rect* part = nullptr) noexcept;
}
```

**10. `loader/prepare.h`**

```cpp
namespace larp::loader {
struct PreparedImage {
  std::vector<u8> bytes;                    // the patched copy: DLL flag set, no entry point, no import directory,
                                            // TLS callbacks detached, checksum cleared
  pe::ImageInfo original;                   // parsed from the input (views into `source` and `arena`)
  std::array<u8, 32> blake3;                // of the original: build identity for `game::identify`
  u32 entry_rva; std::span<const u32> tls_callback_rvas;   // what was removed, for the loader to run itself
  std::string file_name() const;            // "<hash16>.dll"
};
// Pure byte manipulation; testable on any host. `source` and `arena` must outlive the result.
Result<PreparedImage> prepare(std::span<const u8> source, Arena& arena) noexcept;
}
```

**11. `loader/image.h`**

```cpp
namespace larp::loader {
enum class Provenance : u8 { Hle, Host, TitleDll, Stub };
struct Resolution { uptr address; Provenance from; };                    // address 0: missing
struct ImportResolver { Resolution (*resolve)(void* ctx, std::string_view dll, const pe::ImportSymbol&) noexcept; void* ctx; };
enum class Unimplemented : u8 { Stub, Fail };                            // stub: logs the import's name, then fails the call
struct MissingImport { std::string dll, symbol; u32 iat_rva; };
struct BindReport { u32 bound = 0, stubbed = 0; std::vector<MissingImport> missing; };

class LoadedImage {
 public:
  // Writes the prepared copy under `dir` (policy-checked, only if changed), maps it with the Windows loader,
  // redirects static TLS loads (gs:[0x58] sites), registers the image for thread notices.
  static Result<LoadedImage> load(const PreparedImage&, const Path& dir) noexcept;
  uptr base() const noexcept;   const pe::ImageInfo& info() const noexcept;
  std::optional<uptr> find_export(std::string_view name) const noexcept;
  Result<BindReport> bind_imports(ImportResolver, Unimplemented) noexcept;
  Result<uptr> hook_import(std::string_view dll, std::string_view symbol, uptr hook) noexcept;   // returns the previous target
  Result<void> attach() noexcept;            // TLS callbacks, then entry point or DllMain(PROCESS_ATTACH)
  void detach() noexcept;
};
Result<std::vector<LoadedImage>> load_title_dlls(const LoadedImage& main, const Path& dir, ImportResolver) noexcept;
std::optional<u32> title_tls_index() noexcept;
}
```

**12. `loader/patch.h`**

```cpp
namespace larp::loader {
struct Regs { u64 rax, rcx, rdx, r8, r9, r10, r11, rflags; u64 ret; };   // as callhook::Regs; layout fixed by thunks.asm
struct Moved { u32 rva, len, room; };                                    // relocate: table, size, bytes added behind it
struct PatchRecord { u8 kind; u8 len; uptr at; std::array<u8, 19> before, after; };

// One per image. Used only while no title code runs. Owns the near pages and the journal.
// Every operation compares the bytes it is about to replace and refuses on mismatch.
class PatchSet {
 public:
  PatchSet(uptr image_base, usize image_size) noexcept;
  Result<uptr> detour(uptr target, std::span<const u8> expect, uptr hook) noexcept;        // returns the `original` entry
  Result<void> replace(uptr target, std::span<const u8> expect, uptr hook) noexcept;       // whole function; no original kept
  Result<void> call_site(uptr site, uptr expect_target, uptr hook) noexcept;               // retarget an E8 rel32
  Result<void> call_after(uptr site, uptr expect_target, void (*after)(uptr rcx, uptr cookie) noexcept, uptr cookie) noexcept;
  Result<void> hook_entry(uptr entry, std::span<const u8> expect, void (*before)(Regs*) noexcept) noexcept;
  Result<void> bytes(uptr at, std::span<const u8> expect, std::span<const u8> replacement) noexcept;
  Result<uptr> near_data(usize len) noexcept;                                              // zeroed, within rel32 reach
  Result<std::vector<uptr>> move_data(std::span<const Moved>, u32 expected_sites) noexcept; // finds and re-aims RIP-relative uses
  Result<void> replay_install(std::span<const uptr> functions, std::span<const u8> added_slots) noexcept;
  std::span<const PatchRecord> journal() const noexcept;                                   // crash report; diff against Rust
};
}
```