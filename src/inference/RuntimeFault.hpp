#pragma once

#include "inference/Session.hpp"
#include "base/AllocationBudget.hpp"

#include <algorithm>
#include <array>
#include <string_view>
#include <utility>

namespace aila::inference::detail {

// Protected by the owner's execution/queue mutex. Recording the first failure
// must not allocate: a later drain failure or host OOM must not erase its cause.
class RuntimeFaultRecord final {
public:
    static constexpr size_t MaxMessageBytes = 1024;

    bool Faulted() const noexcept { return faulted; }

    void Record(std::string_view message) noexcept {
        if (faulted) return;
        faulted = true;
        messageSize = std::min(message.size(), MaxMessageBytes);
        if (messageSize < message.size()) {
            while (messageSize &&
                   (static_cast<unsigned char>(message[messageSize]) & 0xc0) == 0x80) {
                --messageSize;
            }
        }
        if (messageSize) std::copy_n(message.data(), messageSize, messageText.data());
        messageText[messageSize] = '\0';
    }

    const char* Message() const noexcept {
        return messageSize ? messageText.data() : "Device execution domain has failed";
    }

    void CheckUsable() const {
        if (faulted) throw Error(ErrorCode::RuntimeFault, Message());
    }

    template <typename Drain>
    void DrainNoThrow(Drain&& drain) noexcept {
        try {
            std::forward<Drain>(drain)();
        } catch (const std::exception& error) {
            Record(error.what());
        } catch (...) {
            Record("Unknown device failure");
        }
    }

    template <typename Drain>
    [[noreturn]] void Fail(std::string_view message, Drain&& drain) {
        // Preserve the synchronous failure before a successful drain can
        // consume it, or a second failure can obscure the original diagnosis.
        Record(message);
        DrainNoThrow(std::forward<Drain>(drain));
        throw Error(ErrorCode::RuntimeFault, Message());
    }

private:
    bool faulted = false;
    std::array<char, MaxMessageBytes + 1> messageText{};
    size_t messageSize = 0;
};

// Device/library exception types are parameters so the same lifecycle policy
// can be fault-injected on a CPU without loading a SYCL runtime. Work is never
// published until its final drain succeeds. Ordinary host/file failures remain
// local unless draining previously submitted device work also fails.
template <typename DeviceException, typename LibraryException, typename Work, typename Drain>
void RunDeviceLifecycle(RuntimeFaultRecord& fault, Work&& work, Drain&& drain) {
    fault.CheckUsable();
    try {
        std::forward<Work>(work)();
    } catch (const DeviceException& error) {
        fault.Fail(error.what(), drain);
    } catch (const LibraryException& error) {
        fault.Fail(error.what(), drain);
    } catch (const Error& error) {
        if (error.Code() == ErrorCode::RuntimeFault) fault.Fail(error.what(), drain);
        fault.DrainNoThrow(drain);
        fault.CheckUsable();
        throw;
    } catch (const aila::memory::AllocationLimitExceeded& error) {
        fault.DrainNoThrow(drain);
        fault.CheckUsable();
        throw Error(ErrorCode::ResourceLimit, error.what());
    } catch (const std::invalid_argument& error) {
        fault.DrainNoThrow(drain);
        fault.CheckUsable();
        throw Error(ErrorCode::InvalidArgument, error.what());
    } catch (...) {
        fault.DrainNoThrow(drain);
        fault.CheckUsable();
        throw;
    }
    // A failure specifically from the queue drain is a device-domain failure,
    // regardless of its C++ exception type. Do not retry it before recording it.
    fault.DrainNoThrow(drain);
    fault.CheckUsable();
}

// Runs the canonical ordered session reset sequence (pending vision cleanup,
// applied vision span cleanup, pending aux L0 sync, session cache reset, and
// speculative draft state reset). Any failure from aux L0 sync, cache reset,
// or speculative reset escalates to a recorded RuntimeFault so recovery never
// reports a recoverable ResourceLimit with partially reset session state.
template <typename ClearPendingVision,
          typename ClearAppliedVisionSpans,
          typename SyncPendingAuxL0,
          typename ResetSessionCache,
          typename ResetSpeculativeState,
          typename RecordFault,
          typename DrainNoThrowFn>
void RunSessionResetSequence(const RuntimeFaultRecord& fault,
                             ClearPendingVision&& clearPendingVision,
                             ClearAppliedVisionSpans&& clearAppliedVisionSpans,
                             SyncPendingAuxL0&& syncPendingAuxL0,
                             ResetSessionCache&& resetSessionCache,
                             ResetSpeculativeState&& resetSpeculativeState,
                             RecordFault&& recordFault,
                             DrainNoThrowFn&& drainNoThrow) {
    clearPendingVision();
    clearAppliedVisionSpans();
    try {
        syncPendingAuxL0();
        resetSessionCache();
        resetSpeculativeState();
    } catch (const Error& error) {
        if (error.Code() == ErrorCode::RuntimeFault && fault.Faulted()) {
            throw;
        }
        recordFault(error.what());
        drainNoThrow();
        throw Error(ErrorCode::RuntimeFault, fault.Message());
    } catch (const std::exception& error) {
        recordFault(error.what());
        drainNoThrow();
        throw Error(ErrorCode::RuntimeFault, fault.Message());
    } catch (...) {
        recordFault("Unknown session reset failure");
        drainNoThrow();
        throw Error(ErrorCode::RuntimeFault, fault.Message());
    }
}

// Shared recovery policy for recoverable AllocationLimitExceeded failures.
// Drains submitted work first, verifies the device is still usable, runs the
// caller's session reset callback, re-verifies usability, and reports
// ErrorCode::ResourceLimit. Any fault raised during drain or reset propagates
// as ErrorCode::RuntimeFault instead.
template <typename DrainNoThrowFn, typename CheckUsableFn, typename RecoverFn>
[[noreturn]] void RecoverAllocationLimit(const aila::memory::AllocationLimitExceeded& error,
                                         DrainNoThrowFn&& drainNoThrow,
                                         CheckUsableFn&& checkUsable,
                                         RecoverFn&& recover) {
    drainNoThrow();
    checkUsable();
    recover();
    checkUsable();
    throw Error(ErrorCode::ResourceLimit, error.what());
}

// Shared recovery policy for ApplyVisionPrompt AllocationLimitExceeded failures.
// Drains first; if the session already holds active tokens with applied vision
// spans, runs the full session reset, otherwise cleans up pending/partial
// vision state without discarding an unaffected text-only KV cache.
template <typename DrainNoThrowFn,
          typename CheckUsableFn,
          typename FullResetFn,
          typename PartialCleanupFn>
[[noreturn]] void RecoverVisionAllocationLimit(const aila::memory::AllocationLimitExceeded& error,
                                               bool requiresFullReset,
                                               DrainNoThrowFn&& drainNoThrow,
                                               CheckUsableFn&& checkUsable,
                                               FullResetFn&& fullReset,
                                               PartialCleanupFn&& partialCleanup) {
    RecoverAllocationLimit(
        error,
        std::forward<DrainNoThrowFn>(drainNoThrow),
        std::forward<CheckUsableFn>(checkUsable),
        [&] {
            if (requiresFullReset) {
                fullReset();
            } else {
                partialCleanup();
            }
        });
}

} // namespace aila::inference::detail
