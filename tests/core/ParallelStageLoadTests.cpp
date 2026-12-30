#include "core/pipeline/ParallelStageLoad.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace aila::pipeline;

void expect(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("ParallelStageLoadTests FAILED: " + msg);
}

void test_empty_and_single_stage() {
    std::string err = "stale";
    int calls = 0;
    const auto r0 = LoadStagesParallel(0, true, [&](std::size_t, std::string*) {
        ++calls;
        return true;
    }, {}, &err);
    expect(r0.ok && !r0.ran_parallel && calls == 0, "stage_count=0 must succeed without calls");

    int seen_stage = -1;
    const auto r1 = LoadStagesParallel(1, true, [&](std::size_t s, std::string*) {
        seen_stage = static_cast<int>(s);
        return true;
    }, {}, &err);
    expect(r1.ok && !r1.ran_parallel && seen_stage == 0, "stage_count=1 must run stage 0 sequentially");
}

void test_sequential_fallback_order_and_cleanup() {
    std::vector<std::size_t> order;
    int cleaned = 0;
    std::string err;

    const auto ok_res = LoadStagesParallel(3, false, [&](std::size_t s, std::string*) {
        order.push_back(s);
        return true;
    }, [&] { ++cleaned; }, &err);
    expect(ok_res.ok && !ok_res.ran_parallel && cleaned == 0, "seq ok mismatch");
    expect(order == std::vector<std::size_t>({0, 1, 2}), "seq order must be 0,1,2");

    order.clear();
    const auto fail_res = LoadStagesParallel(3, false, [&](std::size_t s, std::string* e) {
        order.push_back(s);
        if (s == 1) {
            if (e) *e = "boom1";
            return false;
        }
        return true;
    }, [&] { ++cleaned; }, &err);
    expect(!fail_res.ok && !fail_res.ran_parallel && cleaned == 1, "seq fail cleanup mismatch");
    expect(order == std::vector<std::size_t>({0, 1}), "seq fail must stop at stage 1");
    expect(err.find("Stage 1: boom1") != std::string::npos, "seq fail error text missing: " + err);
}

void test_real_parallel_overlap() {
    constexpr std::size_t kStages = 3;
    std::mutex mu;
    std::condition_variable cv;
    std::size_t arrived = 0;
    bool released = false;
    std::vector<std::thread::id> tids(kStages);
    std::size_t logged_stages = 0;
    bool all_logged = false;

    std::string err;
    const auto res = LoadStagesParallel(
        kStages, true,
        [&](std::size_t s, std::string* e) {
            tids[s] = std::this_thread::get_id();
            std::unique_lock<std::mutex> lock(mu);
            if (++arrived == kStages) {
                released = true;
                cv.notify_all();
            } else {
                const bool met = cv.wait_for(lock, std::chrono::seconds(5),
                                             [&] { return released; });
                if (!met) {
                    if (e) *e = "stages did not overlap at barrier";
                    return false;
                }
            }
            return true;
        },
        {}, &err,
        [&](std::size_t, std::size_t n, double, bool par) {
            expect(n == kStages && par, "stage log args mismatch");
            ++logged_stages;
        },
        [&](std::size_t n, double, bool par) {
            expect(n == kStages && par, "all log args mismatch");
            all_logged = true;
        });

    expect(res.ok && res.ran_parallel, "parallel overlap failed: " + err);
    expect(tids[0] == std::this_thread::get_id(), "stage 0 must run on calling thread");
    expect(tids[1] != tids[0] && tids[2] != tids[0] && tids[1] != tids[2],
           "followers must run on distinct worker threads");
    expect(logged_stages == kStages && all_logged, "log callbacks missing");
}

void test_error_propagation_and_join_before_cleanup() {
    std::atomic<bool> follower_done{false};
    std::atomic<bool> cleanup_saw_follower_done{false};
    std::atomic<int> cleanup_calls{0};
    std::string err;

    // Stage 0 fails early while Stage 1 is still running; cleanup MUST run strictly after join.
    const auto res0 = LoadStagesParallel(
        2, true,
        [&](std::size_t s, std::string* e) {
            if (s == 0) {
                if (e) *e = "s0-fail";
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(60));
            follower_done.store(true, std::memory_order_release);
            return true;
        },
        [&] {
            cleanup_saw_follower_done.store(follower_done.load(std::memory_order_acquire),
                                            std::memory_order_release);
            cleanup_calls.fetch_add(1, std::memory_order_relaxed);
        },
        &err);
    expect(!res0.ok && cleanup_calls.load() == 1, "stage 0 fail must call cleanup once");
    expect(cleanup_saw_follower_done.load(), "cleanup ran before follower joined!");
    expect(err.find("Stage 0: s0-fail") != std::string::npos, "missing stage 0 error: " + err);

    // Follower throws std::runtime_error; must NOT terminate and must aggregate with Stage 0 error.
    follower_done.store(false);
    cleanup_saw_follower_done.store(false);
    cleanup_calls.store(0);
    err.clear();
    const auto res1 = LoadStagesParallel(
        3, true,
        [&](std::size_t s, std::string* e) {
            if (s == 0) {
                if (e) *e = "s0-also-failed";
                return false;
            }
            if (s == 1) {
                std::this_thread::sleep_for(std::chrono::milliseconds(40));
                follower_done.store(true, std::memory_order_release);
                throw std::runtime_error("follower-throw");
            }
            return true;
        },
        [&] {
            cleanup_saw_follower_done.store(follower_done.load(std::memory_order_acquire),
                                            std::memory_order_release);
            cleanup_calls.fetch_add(1, std::memory_order_relaxed);
        },
        &err);
    expect(!res1.ok && cleanup_calls.load() == 1, "follower throw must call cleanup once");
    expect(cleanup_saw_follower_done.load(), "cleanup ran before throwing follower joined!");
    expect(err.find("Stage 0: s0-also-failed") != std::string::npos &&
           err.find("Stage 1: follower-throw") != std::string::npos,
           "aggregated error missing entries: " + err);

    // Non-std exception in follower must also be caught cleanly.
    err.clear();
    const auto res2 = LoadStagesParallel(
        2, true,
        [&](std::size_t s, std::string*) {
            if (s == 1) throw 42;
            return true;
        },
        {}, &err);
    expect(!res2.ok && err.find("Stage 1: unknown exception") != std::string::npos,
           "unknown exception not reported: " + err);
}

void test_scope_raii_early_return_cleanup() {
    std::atomic<bool> follower_done{false};
    std::atomic<bool> cleanup_saw_done{false};
    std::atomic<int> cleanup_calls{0};

    auto simulate_early_return = [&]() {
        ParallelStageLoadScope scope;
        std::string spawn_err;
        expect(scope.Start(2, true,
                           [&](std::size_t, std::string*) {
                               std::this_thread::sleep_for(std::chrono::milliseconds(50));
                               follower_done.store(true, std::memory_order_release);
                               return true;
                           },
                           [&] {
                               cleanup_saw_done.store(follower_done.load(std::memory_order_acquire),
                                                      std::memory_order_release);
                               cleanup_calls.fetch_add(1, std::memory_order_relaxed);
                           },
                           &spawn_err),
               "scope.Start failed: " + spawn_err);
        expect(scope.Active(), "scope should be active after Start");
        return false; // Early return without calling Finish().
    };

    expect(!simulate_early_return(), "expected false");
    expect(cleanup_calls.load() == 1, "scope destructor must run cleanup exactly once");
    expect(cleanup_saw_done.load(), "scope destructor ran cleanup before joining follower!");
}

} // namespace

int main() {
    test_empty_and_single_stage();
    test_sequential_fallback_order_and_cleanup();
    test_real_parallel_overlap();
    test_error_propagation_and_join_before_cleanup();
    test_scope_raii_early_return_cleanup();
    std::cout << "ParallelStageLoadTests PASSED\n";
    return 0;
}
