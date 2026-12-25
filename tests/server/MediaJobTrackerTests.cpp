#include "server/MediaJobTracker.hpp"

#include <iostream>
#include <string>

namespace {

int failures = 0;

void expect(bool condition, const char* message) {
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << message << '\n';
    }
}

uint64_t Counter(const Json::Value& value, const char* name) {
    return value[name].asUInt64();
}

} // namespace

int main() {
    using aila::server::MediaJobTracker;
    using aila::server::MediaKind;

    MediaJobTracker tracker(2);
    const auto id = tracker.Reserve(MediaKind::Tts, "/v1/audio/speech");
    auto before = tracker.ToJson();
    expect(before["active_requests"].asUInt64() == 1, "reserved job must be visible while queued/pending");
    expect(Counter(before["counters"], "admitted") == 0, "reserved but not accepted must not increment admitted");
    tracker.Accept(id);
    tracker.MarkRunning(id);
    auto running = tracker.ToJson();
    expect(Counter(running["modalities"]["tts"]["counters"], "admitted") == 1,
           "TTS admission must be counted in its modality");
    expect(running["modalities"]["tts"]["active_requests"].asUInt64() == 1,
           "running TTS job must be visible to health");
    expect(running["executing_requests"].asUInt64() == 1, "running job must be counted as executing");
    tracker.MarkCompleted(id);
    auto done = tracker.ToJson();
    expect(done["active_requests"].asUInt64() == 0, "completed job must leave active set");
    expect(Counter(done["modalities"]["tts"]["counters"], "completed") == 1,
           "completed TTS job must be counted");
    expect(done["recent_requests"].size() == 1, "completed job must be recorded in recent history");

    const auto failedId = tracker.Reserve(MediaKind::Asr, "/v1/audio/transcriptions");
    tracker.Accept(failedId);
    tracker.MarkRunning(failedId);
    tracker.MarkFailed(failedId, "runtime_fault");
    auto failed = tracker.ToJson();
    expect(Counter(failed["modalities"]["asr"]["counters"], "failed") == 1,
           "failed ASR job must be counted in its modality");
    expect(failed["modalities"]["asr"]["last_error"].asString() == "runtime_fault",
           "last error must be retained");

    const auto rejectedId = tracker.Reserve(MediaKind::Tts, "/v1/audio/speech");
    tracker.MarkRejected(rejectedId, "server_busy");
    auto rejected = tracker.ToJson();
    expect(Counter(rejected["counters"], "admitted") == 2,
           "queue rejection must not increase admitted");
    expect(Counter(rejected["counters"], "rejected") == 1, "queue rejection must be counted");
    expect(rejected["recent_requests"].size() == 2, "recent history must respect its limit");
    const auto next = tracker.Reserve(MediaKind::Vision, "/v1/vision/detections");
    tracker.Accept(next);
    tracker.MarkRunning(next);
    expect(Counter(tracker.ToJson()["modalities"]["vision"]["counters"], "admitted") == 1,
           "each modality must have independent counters");

    if (failures) {
        std::cerr << failures << " test(s) failed\n";
        return 1;
    }
    std::cout << "MediaJobTrackerTests: all checks passed\n";
    return 0;
}
