// XTaskQueue and XAsync: the runtime's callback queues and async-call
// blocks, served as the task-queue provider's object from `QueryApiImpl`
// (port of larp-hle modules/xasync.rs).
//
// As documented for the public API: a queue has a work port and a
// completion port, each dispatched manually (the title calls dispatch), on
// a thread pool, serialised on one thread, or immediately on the submitting
// thread. A null queue handle means the process queue. An async block's
// system area holds its status and result size, so both stay readable after
// our state for the call is gone.
#pragma once

#include <cstring>
#include <expected>
#include <functional>
#include <span>
#include <type_traits>
#include <vector>

#include "larp/core/base.h"
#include "larp/hle/modules/xgameruntime.h"

namespace larp::hle::xasync {

using xgameruntime::Hresult;

// The task-queue provider; it is also the interface id titles ask for.
inline constexpr xgameruntime::Guid kProvider{0x073b7dcb, 0x1fcf, 0x4030, {0x94, 0xbe, 0xe3, 0xc9, 0xeb, 0x62, 0x34, 0x28}};

inline constexpr Hresult kPending = static_cast<Hresult>(0x8000000Au);             // E_PENDING
inline constexpr Hresult kAbort = static_cast<Hresult>(0x80004004u);               // E_ABORT
inline constexpr Hresult kNotImpl = static_cast<Hresult>(0x80004001u);             // E_NOTIMPL
inline constexpr Hresult kInvalidArg = static_cast<Hresult>(0x80070057u);          // E_INVALIDARG
inline constexpr Hresult kNotSufficientBuffer = static_cast<Hresult>(0x8007007Au); // E_NOT_SUFFICIENT_BUFFER
inline constexpr Hresult kIllegalMethodCall = static_cast<Hresult>(0x8000000Eu);   // E_ILLEGAL_METHOD_CALL

// A queue handle points at this (reference counted): duplicating and
// closing a handle add and drop a reference.
struct Queue;
struct AsyncBlock;
struct ProviderData;

using Callback = void(void* context, bool canceled);
using MonitorCallback = void(void* context, Queue* queue, u32 port);
using TerminatedCallback = void(void* context);
using CompletionRoutine = void(AsyncBlock* block);
using Provider = Hresult(u32 op, const ProviderData* data);
using Work = Hresult(AsyncBlock* block);

// An async block: what the title fills in, then the system area.
struct AsyncBlock {
  Queue* queue;
  void* context;
  CompletionRoutine* callback;
  // Ours: [unused, status, result size, unused].
  usize internal[4];
};
static_assert(sizeof(AsyncBlock) == 56);

struct ProviderData {
  AsyncBlock* block;
  usize buffer_size;
  void* buffer;
  void* context;
};
static_assert(sizeof(ProviderData) == 32);

// What a provider is asked to do.
inline constexpr u32 kOpBegin = 0;
inline constexpr u32 kOpDoWork = 1;
inline constexpr u32 kOpGetResult = 2;
inline constexpr u32 kOpCancel = 3;
inline constexpr u32 kOpCleanup = 4;

// Port modes are 0 manual, 1 thread pool, 2 serialised, 3 immediate.
Hresult XTaskQueueCreate(u32 work, u32 completion, Queue** out);
// A port handle points at the port, which its queue keeps alive.
Hresult XTaskQueueGetPort(Queue* handle, u32 port, void** out);
Hresult XTaskQueueCreateComposite(void* work, void* completion, Queue** out);
Hresult XTaskQueueDuplicateHandle(Queue* handle, Queue** out);
void XTaskQueueCloseHandle(Queue* handle);
// Runs one queued callback of a manual port; false if none came in time, or
// none can come: the queue was terminated (which ends a wait under way, as
// a dispatcher thread's loop expects).
bool XTaskQueueDispatch(Queue* handle, u32 port, u32 timeout_ms);
Hresult XTaskQueueSubmitDelayedCallback(Queue* handle, u32 port, u32 delay_ms, void* context, Callback* callback);
// Cancels what is still queued (callbacks see `canceled`), refuses new
// work, then calls `callback`.
Hresult XTaskQueueTerminate(Queue* handle, bool wait, void* context, TerminatedCallback* callback);
Hresult XTaskQueueRegisterMonitor(Queue* handle, void* context, MonitorCallback* callback, u64* token);
void XTaskQueueUnregisterMonitor(Queue* handle, u64 token);
// A new handle to the process queue, if there is one.
bool XTaskQueueGetCurrentProcessTaskQueue(Queue** out);
void XTaskQueueSetCurrentProcessTaskQueue(Queue* handle);

Hresult XAsyncBegin(AsyncBlock* block, void* context, const void* identity, const char* identity_name,
                    Provider* provider);
// Queues the provider's `DoWork` on the block's work port.
Hresult XAsyncSchedule(AsyncBlock* block, u32 delay_ms);
// Records the result (the first one wins), wakes waiters and queues the
// completion routine on the block's completion port.
void XAsyncComplete(AsyncBlock* block, Hresult result, usize required_size);
Hresult XAsyncGetStatus(AsyncBlock* block, bool wait);
Hresult XAsyncGetResultSize(AsyncBlock* block, usize* out);
// Asks the provider to cancel; the call fails with `E_ABORT` unless the
// provider completed it first.
void XAsyncCancel(AsyncBlock* block);
// Has the provider write the result into `buffer`, then ends the call.
Hresult XAsyncGetResult(AsyncBlock* block, const void* identity, usize buffer_size, void* buffer, usize* used);
// Runs `work` on the block's work port as an async call of its own; its
// return value is the call's result.
Hresult XAsyncRun(AsyncBlock* block, Work* work);

// The bytes `XAsyncGetResult` hands out, or the call's error.
using AsyncData = std::expected<std::vector<u8>, Hresult>;

// Starts a call on `block` that is already over: it completes with `hr` and
// no result data, through the block's completion port as usual.
Hresult finished(AsyncBlock* block, const void* identity, Hresult hr);
// Like finished(), with the bytes `XAsyncGetResult` hands out for
// `identity` (an error has none).
Hresult finished_with(AsyncBlock* block, const void* identity, AsyncData result);
// Like finished_with(), but the result comes from `work`, run on a thread
// of ours; the call stays pending until it returns (a dialog, say).
Hresult pending_with(AsyncBlock* block, const void* identity, std::function<AsyncData()> work);

// The result of a call begun with finished_with() for `identity`, as a `T`
// written through `out`.
template <class T>
Hresult result(AsyncBlock* block, const void* identity, T* out) {
  return XAsyncGetResult(block, identity, sizeof(T), out, nullptr);
}

// The bytes of a value, for finished_with(): only of a type with no padding,
// whose every byte is a value's (upstream larp #5480), so nothing of this
// side's stack reaches the title.
template <class T>
  requires std::is_trivially_copyable_v<T> && std::has_unique_object_representations_v<T>
[[nodiscard]] std::vector<u8> bytes(const T& value) {
  std::vector<u8> out(sizeof(T));
  std::memcpy(out.data(), &value, sizeof(T));
  return out;
}

// The object `QueryApiImpl` returns. Each method takes the object first,
// then the API's arguments; slot offsets as titles call them.
extern const xgameruntime::Object object;
// Its interface id is the provider's.
[[nodiscard]] std::span<const xgameruntime::Interface> interfaces() noexcept;

}  // namespace larp::hle::xasync
