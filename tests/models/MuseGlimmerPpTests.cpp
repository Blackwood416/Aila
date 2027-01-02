#include "core/Context.hpp"
#include "types/Types.hpp"
#include "inference/Model.hpp"
#include "inference/Request.hpp"
#include "models/muse_glimmer/MuseGlimmerBnb4Backend.hpp"
#include "utils/ModelSpec.hpp"
#include "utils/SafeTensors.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace aila::inference;

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("PP PARITY FAIL: " + msg);
}

int argmax_logits(const std::vector<float>& logits) {
    int best = 0;
    float best_val = logits.empty() ? 0.0f : logits[0];
    for (size_t i = 1; i < logits.size(); ++i) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best = static_cast<int>(i);
        }
    }
    return best;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    require(a.size() == b.size(), "Logits vector size mismatch");
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

std::optional<int> json_int_at(const std::string& text, const std::string& key) {
    const size_t pos = text.find("\"" + key + "\"");
    if (pos == std::string::npos) return std::nullopt;
    const size_t colon = text.find(':', pos + key.size() + 2);
    if (colon == std::string::npos) return std::nullopt;
    size_t i = colon + 1;
    while (i < text.size() && (text[i] == ' ' || text[i] == '\t' || text[i] == '\n' || text[i] == '\r')) ++i;
    if (i >= text.size()) return std::nullopt;
    const char* begin = text.c_str() + i;
    char* end = nullptr;
    const long value = std::strtol(begin, &end, 10);
    if (end == begin) return std::nullopt;
    return static_cast<int>(value);
}

std::vector<int> json_int_array(const std::string& text, const std::string& key) {
    std::vector<int> out;
    const size_t pos = text.find("\"" + key + "\"");
    if (pos == std::string::npos) return out;
    const size_t bracket = text.find('[', pos + key.size() + 2);
    if (bracket == std::string::npos) return out;
    const size_t close = text.find(']', bracket);
    if (close == std::string::npos) return out;
    const std::string body = text.substr(bracket + 1, close - bracket - 1);
    std::stringstream ss(body);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        try {
            out.push_back(std::stoi(tok));
        } catch (...) {
            // Skip malformed entries; the golden fixture only holds integers.
        }
    }
    return out;
}

struct Golden {
    std::vector<int> promptIds;
    std::vector<int> greedyGenerated;
    int vocabSize = 0;
    int numLayers = 0;
    int kvHeads = 0;
    int headDim = 0;
    int hiddenSize = 0;
};

Golden load_golden(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    require(static_cast<bool>(in), "Failed to open golden file: " + path);
    std::stringstream buffer;
    buffer << in.rdbuf();
    const std::string text = buffer.str();
    Golden g;
    g.promptIds = json_int_array(text, "prompt_token_ids");
    g.greedyGenerated = json_int_array(text, "greedy_generated_token_ids");
    if (auto v = json_int_at(text, "vocab_size")) g.vocabSize = *v;
    if (auto v = json_int_at(text, "num_hidden_layers")) g.numLayers = *v;
    if (auto v = json_int_at(text, "num_key_value_heads")) g.kvHeads = *v;
    if (auto v = json_int_at(text, "head_dim")) g.headDim = *v;
    if (auto v = json_int_at(text, "hidden_size")) g.hiddenSize = *v;
    require(!g.promptIds.empty(), "golden.json has no prompt_token_ids");
    return g;
}

void set_env(const char* name, const std::string& value) {
#ifdef _WIN32
    _putenv_s(name, value.c_str());
#else
    setenv(name, value.c_str(), 1);
#endif
}

std::string get_env(const char* name) {
#ifdef _WIN32
    char* value = nullptr;
    size_t size = 0;
    const auto error = _dupenv_s(&value, &size, name);
    const std::unique_ptr<char, decltype(&std::free)> owned(value, &std::free);
    if (error != 0 || !owned) return "";
    return owned.get();
#else
    const char* value = std::getenv(name);
    return value ? value : "";
#endif
}

std::optional<std::filesystem::path> discover_default_model_directory() {
    std::error_code error;
    auto current = std::filesystem::current_path(error);
    if (error) return std::nullopt;
    for (int level = 0; level < 6; ++level) {
        for (const auto& root : {current, current.parent_path()}) {
            if (root.empty()) continue;
            const auto candidate = root / "_research" / "mg15_fixture" / "bnb_nf4";
            if (std::filesystem::is_directory(candidate, error) && !error) return candidate;
            error.clear();
        }
        const auto parent = current.parent_path();
        if (parent.empty() || parent == current) break;
        current = parent;
    }
    return std::nullopt;
}

struct RunResult {
    std::vector<float> prefillLogits;
    std::vector<float> decodeLogits;
    std::vector<int> greedyTokens;
    std::size_t reservationBytes = 0;
    std::size_t sessionCacheBytes = 0;
    int maxSequenceLength = 0;
    int vocabSize = 0;
};

// Single-process workload shared by the single-device reference and the PP
// configuration: prompt prefill, 8 greedy decode tokens and the last decode
// step logits (used by the chunked and truncate sub-checks).
RunResult run_workload(const std::string& modelDir, const std::vector<int>& prompt,
                       const std::vector<int>& goldenGreedy, int greedySteps,
                       bool exerciseChunksAndState) {
    auto runtime = DeviceRuntime::Create();
    ModelOptions options;
    options.maxSequenceLength = 1024;
    options.maxSessions = 2;
    options.maxRecurrentSnapshots = 0;
    auto model = LoadedModel::LoadMuseGlimmerNf4(runtime, modelDir, options);

    RunResult r;
    r.maxSequenceLength = model->MaxSequenceLength();
    r.vocabSize = model->VocabSize();
    r.reservationBytes = model->SessionReservationBytes();

    auto session = model->CreateSession();
    require(session != nullptr, "CreateSession returned null");
    r.sessionCacheBytes = session->CacheBytes();

    r.prefillLogits = session->ForwardLogits(prompt);
    require(static_cast<int>(r.prefillLogits.size()) == r.vocabSize, "prefill logits size mismatch");
    int tok = argmax_logits(r.prefillLogits);
    r.greedyTokens.push_back(tok);
    for (int step = 1; step < greedySteps; ++step) {
        auto logits = session->ForwardLogits({tok});
        if (step == 1) r.decodeLogits = logits;
        tok = argmax_logits(logits);
        r.greedyTokens.push_back(tok);
    }
    for (size_t i = 0; i < r.greedyTokens.size() && i < goldenGreedy.size(); ++i) {
        if (r.greedyTokens[i] != goldenGreedy[i]) {
            std::cerr << "[PPTest] note: greedy step " << i << " got " << r.greedyTokens[i]
                      << " golden " << goldenGreedy[i] << "\n";
        }
    }

    if (exerciseChunksAndState) {
        // Decode step logits for the state checks.
        const int nextToken = r.greedyTokens.empty() ? 0 : r.greedyTokens[0];
        session->Reset();
        require(session->ContextLength() == 0, "Reset did not empty the session");
        const auto replay = session->ForwardLogits(prompt);
        require(max_abs_diff(replay, r.prefillLogits) <= 0.05f,
                "Reset replay prompt logits diverged");
        const auto step1 = session->ForwardLogits({nextToken});

        // Truncate back to the prompt and replay the same token.
        const int promptLen = static_cast<int>(prompt.size());
        const int restored = session->Truncate(promptLen);
        require(restored == promptLen && session->ContextLength() == promptLen,
                "Truncate did not restore the per-stage KV length");
        const auto step2 = session->ForwardLogits({nextToken});
        require(max_abs_diff(step1, step2) <= 0.05f,
                "Truncate replay decode logits diverged");
        require(argmax_logits(step1) == argmax_logits(step2),
                "Truncate replay changed the argmax token");
        session->Reset();
    }
    session.reset();
    return r;
}

// Copy the fixture into tmp/ with its untied lm_head.weight hidden from the
// lazy weight index: the key is renamed to a model.visual.* name the text
// loader ignores, so load() takes the tied-embedding lm_head fallback. The
// source fixture is never modified and the shard data section stays
// byte-identical (every other tensor keeps its offsets).
std::string build_tied_head_model_copy(const std::string& modelDir) {
    namespace fs = std::filesystem;
    const fs::path src(modelDir);
    const fs::path dst = fs::path("tmp") / "mg15_tied_head_fixture";
    std::error_code ec;
    fs::create_directories(dst, ec);
    require(!ec, "Failed to create " + dst.string() + ": " + ec.message());
    for (const char* name : {"config.json", "model-00001-of-00002.safetensors",
                             "model.safetensors.index.json"}) {
        fs::copy_file(src / name, dst / name, fs::copy_options::overwrite_existing, ec);
        require(!ec, std::string("Failed to copy fixture file ") + name + ": " + ec.message());
    }

    const fs::path srcShard = src / "model-00002-of-00002.safetensors";
    std::ifstream input(srcShard, std::ios::binary);
    require(static_cast<bool>(input), "Failed to open " + srcShard.string());
    const std::vector<char> bytes((std::istreambuf_iterator<char>(input)),
                                  std::istreambuf_iterator<char>());
    require(bytes.size() > 8, "Shard 2 is truncated: " + srcShard.string());
    uint64_t headerSize = 0;
    std::memcpy(&headerSize, bytes.data(), sizeof(headerSize));
    require(headerSize <= bytes.size() - 8, "Shard 2 has a corrupt header size");
    std::string header(bytes.data() + 8, static_cast<size_t>(headerSize));
    const std::string lmHeadKey = "\"lm_head.weight\":";
    const size_t keyPos = header.find(lmHeadKey);
    require(keyPos != std::string::npos &&
                header.find(lmHeadKey, keyPos + 1) == std::string::npos,
            "Shard 2 must contain exactly one lm_head.weight entry");
    header.replace(keyPos, lmHeadKey.size(), "\"model.visual.lm_head.weight\":");
    while (header.size() % 8 != 0) header.push_back(' ');

    const fs::path dstShard = dst / "model-00002-of-00002.safetensors";
    std::ofstream output(dstShard, std::ios::binary | std::ios::trunc);
    require(static_cast<bool>(output), "Failed to open " + dstShard.string());
    const uint64_t newHeaderSize = static_cast<uint64_t>(header.size());
    output.write(reinterpret_cast<const char*>(&newHeaderSize), sizeof(newHeaderSize));
    output.write(header.data(), static_cast<std::streamsize>(header.size()));
    output.write(bytes.data() + 8 + static_cast<size_t>(headerSize),
                 static_cast<std::streamsize>(bytes.size() - 8 - static_cast<size_t>(headerSize)));
    output.close();
    require(static_cast<bool>(output), "Failed to write " + dstShard.string());
    return dst.string();
}

std::vector<int> parse_int_list(const std::string& raw) {
    std::vector<int> out;
    std::stringstream ss(raw);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        try {
            out.push_back(std::stoi(tok));
        } catch (...) {
        }
    }
    return out;
}

void run_virtual_or_env_pp_checks(const std::string& modelDir, const Golden& golden,
                                  const RunResult& reference) {
    // Chunked prefill: force small micro-chunks through the existing env knob.
    std::cout << "[PPTest] PP workload (prefill + " << 8 << " decode, chunk micro=7)...\n";
    auto runtime = DeviceRuntime::Create();
    ModelOptions options;
    options.maxSequenceLength = 1024;
    options.maxSessions = 2;
    options.maxRecurrentSnapshots = 0;
    auto model = LoadedModel::LoadMuseGlimmerNf4(runtime, modelDir, options);

    auto session = model->CreateSession();
    require(session != nullptr, "PP CreateSession returned null");

    const auto ppPrefill = session->ForwardLogits(golden.promptIds);
    require(ppPrefill.size() == reference.prefillLogits.size(), "PP prefill logits size mismatch");
    const float prefillDiff = max_abs_diff(ppPrefill, reference.prefillLogits);
    std::cout << "[PPTest] PP prefill logits max_abs_diff=" << std::fixed << std::setprecision(6)
              << prefillDiff << "\n";
    require(prefillDiff <= 0.05f, "PP prefill logits diverged from single-device > 0.05");
    require(argmax_logits(ppPrefill) == argmax_logits(reference.prefillLogits),
            "PP prefill argmax differs from single-device");

    std::vector<int> ppTokens;
    int tok = argmax_logits(ppPrefill);
    ppTokens.push_back(tok);
    std::vector<float> ppDecode1;
    for (int step = 1; step < 8; ++step) {
        auto logits = session->ForwardLogits({tok});
        if (step == 1) ppDecode1 = logits;
        tok = argmax_logits(logits);
        ppTokens.push_back(tok);
    }
    require(ppTokens.size() == reference.greedyTokens.size(), "greedy token count mismatch");
    for (size_t i = 0; i < ppTokens.size(); ++i) {
        require(ppTokens[i] == reference.greedyTokens[i],
                "PP greedy token mismatch at step " + std::to_string(i));
    }
    const float decodeDiff = max_abs_diff(ppDecode1, reference.decodeLogits);
    std::cout << "[PPTest] PP decode1 logits max_abs_diff=" << decodeDiff << "\n";
    require(decodeDiff <= 0.05f, "PP decode logits diverged from single-device > 0.05");
    std::cout << "[PPTest] greedy tokens match single-device reference (8/8)\n";

    // Chunked prefill via AILA_PP_PREFILL_MICRO_CHUNK (micro-chunk >= 2 so the
    // double-buffered transport path is exercised with the 20-token prompt).
    session->Reset();
    const std::string saved_chunk = get_env("AILA_PP_PREFILL_MICRO_CHUNK");
    set_env("AILA_PP_PREFILL_MICRO_CHUNK", "7");
    const auto chunked = session->ForwardLogits(golden.promptIds);
    set_env("AILA_PP_PREFILL_MICRO_CHUNK", saved_chunk);
    const float chunkDiff = max_abs_diff(chunked, ppPrefill);
    std::cout << "[PPTest] chunked (micro=7) prefill logits max_abs_diff=" << chunkDiff << "\n";
    require(chunkDiff <= 0.05f, "Chunked PP prefill logits diverged from unchunked PP");
    require(argmax_logits(chunked) == argmax_logits(ppPrefill),
            "Chunked PP prefill changed the argmax token");

    // Reset + Truncate keep every stage's KV length synchronized.
    session->Reset();
    require(session->ContextLength() == 0, "PP Reset did not empty the session");
    const auto replay = session->ForwardLogits(golden.promptIds);
    require(max_abs_diff(replay, ppPrefill) <= 0.05f, "PP Reset replay logits diverged");
    const int nextToken = ppTokens[0];
    const auto step1 = session->ForwardLogits({nextToken});
    const int promptLen = static_cast<int>(golden.promptIds.size());
    const int restored = session->Truncate(promptLen);
    require(restored == promptLen && session->ContextLength() == promptLen,
            "PP Truncate did not restore the prompt length");
    const auto step2 = session->ForwardLogits({nextToken});
    require(max_abs_diff(step1, step2) <= 0.05f, "PP Truncate replay logits diverged");
    require(argmax_logits(step1) == argmax_logits(step2),
            "PP Truncate replay changed the argmax token");
    std::cout << "[PPTest] PP Reset/Truncate state operations consistent across stages\n";
    session->Reset();

    // Per-stage session accounting: stage 0 owns 4 of the 8 layers (3 sliding
    // + 1 full on the fixture pattern [S,S,S,F]x2). The PP model reservation
    // sums the ranges of every stage (head + followers), which equals the
    // single-device reservation for all layers; the session cache is the head
    // stage's own slice.
    const std::size_t capacity = static_cast<std::size_t>(model->MaxSequenceLength());
    // Fixture sliding_window=8: sliding layers keep min(capacity, 2*window)=16
    // ring rows (window + one rewind window), full layers keep capacity.
    constexpr std::size_t kFixtureWindow = 8;
    static const std::size_t s_ring_mult = []() -> std::size_t {
        const int v = aila::env::read_int_raw("AILA_MUSE_RING_MULT", 2);
        if (v >= 8) return 8;
        if (v >= 4) return 4;
        return 2;
    }();
    const std::size_t ringRows = std::min(capacity, s_ring_mult * kFixtureWindow);
    const std::size_t stageLayers = static_cast<std::size_t>(golden.numLayers / 2);
    const std::size_t stageFull = stageLayers / 4;
    const std::size_t stageSliding = stageLayers - stageFull;
    // K and V, each BF16 (4 bytes per element-pair per kv head / head dim).
    const std::size_t bytesPerRow =
        4ull * static_cast<std::size_t>(golden.kvHeads) *
        static_cast<std::size_t>(golden.headDim);
    const std::size_t expectedStageBytes =
        (stageSliding * ringRows + stageFull * capacity) * bytesPerRow;
    const std::size_t expectedPpReservationBytes = 2 * expectedStageBytes;
    std::cout << "[PPTest] PP reservation=" << model->SessionReservationBytes()
              << " expected all-stage=" << expectedPpReservationBytes
              << " session cache=" << session->CacheBytes()
              << " reference full reservation=" << reference.reservationBytes << "\n";
    require(model->SessionReservationBytes() == expectedPpReservationBytes,
            "PP session reservation is not the sum of every stage layer range");
    require(session->CacheBytes() == expectedPpReservationBytes,
            "PP Session::CacheBytes must match the all-stage reservation (InferenceWorker check)");
    require(reference.reservationBytes == 2 * expectedStageBytes,
            "Single-device reservation is not for all layers");
    require(model->SessionReservationBytes() == reference.reservationBytes,
            "PP reservation does not match the single-device all-layer reservation");
    require(session->CacheBytes() <= model->SessionReservationBytes(),
            "Session cache exceeds the pipeline reservation");
    std::cout << "[PPTest] session accounting by stage OK\n";
    session.reset();
    require(model->ActiveSessions() == 0, "Releasing the session did not reset ActiveSessions");
}

void run_tied_head_follower_check(const std::string& modelDir, const Golden& golden) {
    // A follower last stage takes the tied-lm_head fallback in load() while
    // embed_weight_ is null there (the first stage owns the embedding), so
    // running the tied checkpoint through PP exercises that fallback.
    std::cout << "[PPTest] Tied lm_head (no lm_head.weight): single-device vs PP...\n";
    const std::string tiedDir = build_tied_head_model_copy(modelDir);
    const std::string savedDevices = get_env("AILA_PP_DEVICES");
    const std::string savedVirtual = get_env("AILA_ALLOW_VIRTUAL_PP");
    const std::string savedSplit = get_env("AILA_PP_SPLIT");
    set_env("AILA_PP_DEVICES", "");
    set_env("AILA_ALLOW_VIRTUAL_PP", "");
    set_env("AILA_PP_SPLIT", "");
    const RunResult tiedReference =
        run_workload(tiedDir, golden.promptIds, golden.greedyGenerated, 8, false);
    set_env("AILA_PP_DEVICES", savedDevices);
    set_env("AILA_ALLOW_VIRTUAL_PP", savedVirtual);
    set_env("AILA_PP_SPLIT", savedSplit);
    run_virtual_or_env_pp_checks(tiedDir, golden, tiedReference);
    std::cout << "[PPTest] tied lm_head PP parity OK\n";
}

struct ScopedEnvVar {
    std::string name;
    std::string saved;
    explicit ScopedEnvVar(std::string n) : name(std::move(n)), saved(get_env(name.c_str())) {}
    ~ScopedEnvVar() { set_env(name.c_str(), saved); }
};

struct DebugCaptureRecord {
    std::thread::id caller_tid;
    bool wrong_thread = false;
    bool saw_layer0 = false;
    bool saw_last_layer = false;
    bool saw_final_norm = false;
    int last_layer_idx = -1;
    bool out_of_order = false;
};

void pp_debug_capture_cb(void* user, Context&, const char* name, const void*, size_t) {
    auto* rec = static_cast<DebugCaptureRecord*>(user);
    if (std::this_thread::get_id() != rec->caller_tid) rec->wrong_thread = true;
    const std::string s(name ? name : "");
    if (s == "final_norm") {
        rec->saw_final_norm = true;
        return;
    }
    if (s.rfind("layer_", 0) == 0) {
        const int idx = std::stoi(s.substr(6));
        if (idx == 0) rec->saw_layer0 = true;
        if (idx < rec->last_layer_idx) rec->out_of_order = true;
        rec->last_layer_idx = idx;
    }
}

void run_b3_prefill_pipeline_checks(const std::string& modelDir, const Golden& golden) {
    std::cout << "[PPTest] B3 prefill pipeline checks (auto tier, boundaries, fail seam, debug override)...\n";
    auto makePrompt = [&](int len) {
        std::vector<int> ids;
        ids.reserve(static_cast<size_t>(len));
        const int cycle = static_cast<int>(golden.promptIds.size());
        for (int i = 0; i < len; ++i) {
            ids.push_back(golden.promptIds[static_cast<size_t>(i % cycle)]);
        }
        return ids;
    };

    const std::vector<int> prompt1024 = makePrompt(1024);
    const std::vector<int> prompt600 = makePrompt(600);

    auto runtime = DeviceRuntime::Create();
    ModelOptions options;
    options.maxSequenceLength = 1024;
    options.maxSessions = 2;
    options.maxRecurrentSnapshots = 0;
    auto model = LoadedModel::LoadMuseGlimmerNf4(runtime, modelDir, options);
    auto session = model->CreateSession();
    require(session != nullptr, "B3 CreateSession returned null");

    // 1. Auto tier at count=1024 (env unset -> micro_chunk=512 -> 512+512)
    //    vs explicit serialized (micro_chunk=0).
    std::vector<float> auto1024;
    {
        ScopedEnvVar envChunk("AILA_PP_PREFILL_MICRO_CHUNK");
        ScopedEnvVar envFail("AILA_PP_TEST_FAIL_CHUNK");
        set_env("AILA_PP_PREFILL_MICRO_CHUNK", "");
        set_env("AILA_PP_TEST_FAIL_CHUNK", "");
        session->Reset();
        auto1024 = session->ForwardLogits(prompt1024);
        require(session->ContextLength() == 1024, "B3 auto 1024 did not advance length to 1024");

        set_env("AILA_PP_PREFILL_MICRO_CHUNK", "0");
        session->Reset();
        const auto ser1024 = session->ForwardLogits(prompt1024);
        require(session->ContextLength() == 1024, "B3 serialized 1024 did not advance length to 1024");
        const float diff = max_abs_diff(auto1024, ser1024);
        std::cout << "[PPTest] B3 auto(1024) vs serialized max_abs_diff=" << std::fixed
                  << std::setprecision(6) << diff << "\n";
        require(diff <= 0.05f, "B3 auto(1024) diverged from serialized > 0.05");
        require(argmax_logits(auto1024) == argmax_logits(ser1024),
                "B3 auto(1024) argmax differs from serialized");
    }

    // 2. Boundary shapes: 600 with micro=512 (512+88) and 1024 with micro=341 (341,341,341,1).
    {
        ScopedEnvVar envChunk("AILA_PP_PREFILL_MICRO_CHUNK");
        set_env("AILA_PP_PREFILL_MICRO_CHUNK", "0");
        session->Reset();
        const auto ser600 = session->ForwardLogits(prompt600);

        set_env("AILA_PP_PREFILL_MICRO_CHUNK", "512");
        session->Reset();
        const auto pipe600 = session->ForwardLogits(prompt600);
        require(session->ContextLength() == 600, "B3 pipe 600 did not advance length to 600");
        const float d600 = max_abs_diff(pipe600, ser600);
        std::cout << "[PPTest] B3 pipe(600, micro=512) max_abs_diff=" << d600 << "\n";
        require(d600 <= 0.05f, "B3 pipe 600 diverged from serialized > 0.05");
        require(argmax_logits(pipe600) == argmax_logits(ser600), "B3 pipe 600 argmax mismatch");

        set_env("AILA_PP_PREFILL_MICRO_CHUNK", "341");
        session->Reset();
        const auto pipe341 = session->ForwardLogits(prompt1024);
        require(session->ContextLength() == 1024, "B3 pipe 1024 (micro=341) length mismatch");
        const float d341 = max_abs_diff(pipe341, auto1024);
        std::cout << "[PPTest] B3 pipe(1024, micro=341 -> tail=1) max_abs_diff=" << d341 << "\n";
        require(d341 <= 0.05f, "B3 pipe 1024 (micro=341) diverged > 0.05");
        require(argmax_logits(pipe341) == argmax_logits(auto1024),
                "B3 pipe 1024 (micro=341) argmax mismatch");
    }

    // 3. Failure mid-pipeline KV consistency (direct backend, because
    //    Session::ForwardLogits records any non-validation exception as a
    //    sticky RuntimeFault on the shared DeviceRuntime):
    //    (a) total count=10 > fixture sliding_window=8, micro=4 (failing chunk_len=4 <= 8!):
    //        must Reset to 0 because recovery uses total count, not chunk_len.
    //    (b) total count=6 <= fixture sliding_window=8, micro=4 (chunks 4+2):
    //        must leave CurrentLength unchanged (no advance, no Reset).
    {
        ScopedEnvVar envChunk("AILA_PP_PREFILL_MICRO_CHUNK");
        ScopedEnvVar envFail("AILA_PP_TEST_FAIL_CHUNK");
        const std::vector<int> prompt10 = makePrompt(10);
        const std::vector<int> prompt6 = makePrompt(6);

        Context directCtx;
        ModelSpec spec;
        std::string loadErr;
        require(aila::modelspec::load_from_dir(modelDir, spec, &loadErr),
                "B3 ModelSpec::load_from_dir failed: " + loadErr);
        ModelWeights weights = LoadModelWeightsLazy(modelDir, directCtx, /*include_visual=*/false);
        MuseGlimmerBnb4Backend backend;
        require(backend.load(directCtx, weights, spec, /*max_seq_len=*/1024, &loadErr),
                "B3 direct backend load failed: " + loadErr);

        auto forwardIds = [&](const std::vector<int>& ids) -> std::vector<float> {
            const int n = static_cast<int>(ids.size());
            Tensor devIds = Tensor::allocate(directCtx, {n}, aila::DType::s32);
            directCtx.memcpy_h2d(devIds.data(), ids.data(), static_cast<size_t>(n) * sizeof(int));
            Tensor& logits = backend.forward(directCtx, devIds.data_as<int>(), n);
            std::vector<uint16_t> bits(static_cast<size_t>(golden.vocabSize));
            directCtx.memcpy_d2h(bits.data(), logits.data(), bits.size() * sizeof(uint16_t));
            std::vector<float> out(bits.size());
            for (size_t i = 0; i < bits.size(); ++i) {
                const uint32_t raw = static_cast<uint32_t>(bits[i]) << 16;
                float val = 0.0f;
                std::memcpy(&val, &raw, sizeof(val));
                out[i] = val;
            }
            return out;
        };

        backend.reset();
        set_env("AILA_PP_PREFILL_MICRO_CHUNK", "4");
        set_env("AILA_PP_TEST_FAIL_CHUNK", "0");
        bool threw = false;
        try {
            (void)forwardIds(prompt10);
        } catch (const std::exception&) {
            threw = true;
        }
        require(threw, "B3 fail-chunk seam did not throw for count=10");
        require(backend.get_current_context_len() == 0,
                "B3 failed call with total count > window did not Reset KV to 0");

        set_env("AILA_PP_TEST_FAIL_CHUNK", "");
        const auto clean10 = forwardIds(prompt10);
        require(backend.get_current_context_len() == 10,
                "B3 recovery prefill did not advance length to 10");
        backend.reset();
        const auto clean10Repeat = forwardIds(prompt10);
        const float repDiff = max_abs_diff(clean10, clean10Repeat);
        set_env("AILA_PP_PREFILL_MICRO_CHUNK", "0");
        backend.reset();
        const auto ser10 = forwardIds(prompt10);
        const float serDiff = max_abs_diff(clean10, ser10);
        std::cout << "[PPTest] B3 recovery diff: vs_clean_micro4=" << std::fixed
                  << std::setprecision(6) << repDiff << " vs_serialized=" << serDiff << "\n";
        require(repDiff <= 0.001f,
                "B3 recovery prefill after failure differed from clean micro=4 run");
        require(serDiff <= 0.06f,
                "B3 recovery prefill after failure diverged from serialized > 0.06");

        backend.reset();
        (void)forwardIds(std::vector<int>{prompt6[0], prompt6[1]});
        const int before = backend.get_current_context_len();
        require(before == 2, "B3 setup prefix length expected 2");
        set_env("AILA_PP_PREFILL_MICRO_CHUNK", "4");
        set_env("AILA_PP_TEST_FAIL_CHUNK", "0");
        threw = false;
        try {
            (void)forwardIds(prompt6);
        } catch (const std::exception&) {
            threw = true;
        }
        require(threw, "B3 fail-chunk seam did not throw for count=6");
        require(backend.get_current_context_len() == before,
                "B3 failed call with total count <= window altered ContextLength");
        std::cout << "[PPTest] B3 failure KV consistency (count>window Reset, count<=window keep) OK\n";
    }

    // 5. Short tail chunk (AILA_MUSE_PP_TAIL_CHUNK): the schedule must cover the
    //    prompt exactly and produce the same KV state and logits as the
    //    serialized path, for the default tail, an explicit tail and tail off.
    {
        ScopedEnvVar envChunk("AILA_PP_PREFILL_MICRO_CHUNK");
        ScopedEnvVar envTail("AILA_MUSE_PP_TAIL_CHUNK");
        set_env("AILA_PP_PREFILL_MICRO_CHUNK", "0");
        set_env("AILA_MUSE_PP_TAIL_CHUNK", "");
        session->Reset();
        const auto serTailBase = session->ForwardLogits(prompt1024);
        require(session->ContextLength() == 1024, "B3 tail baseline 1024 length mismatch");

        for (const char* tail : {"", "0", "64", "192"}) {
            set_env("AILA_PP_PREFILL_MICRO_CHUNK", "");
            set_env("AILA_MUSE_PP_TAIL_CHUNK", tail);
            session->Reset();
            const auto pipe = session->ForwardLogits(prompt1024);
            require(session->ContextLength() == 1024,
                    std::string("B3 tail=") + tail + " length mismatch");
            const float d = max_abs_diff(pipe, serTailBase);
            std::cout << "[PPTest] B3 tail=" << (tail[0] ? tail : "default")
                      << " (1024, auto) max_abs_diff=" << std::fixed << std::setprecision(6) << d
                      << "\n";
            require(d <= 0.05f, std::string("B3 tail=") + tail + " diverged from serialized > 0.05");
            require(argmax_logits(pipe) == argmax_logits(serTailBase),
                    std::string("B3 tail=") + tail + " argmax mismatch");
        }
    }

    // 6. A scheduler step no larger than micro_chunk must still overlap the
    //    stages: count=1024 with micro=1024 halves to 512 and pipelines.
    {
        ScopedEnvVar envChunk("AILA_PP_PREFILL_MICRO_CHUNK");
        ScopedEnvVar envTail("AILA_MUSE_PP_TAIL_CHUNK");
        set_env("AILA_MUSE_PP_TAIL_CHUNK", "0");
        set_env("AILA_PP_PREFILL_MICRO_CHUNK", "1024");
        session->Reset();
        const auto pipe = session->ForwardLogits(prompt1024);
        require(session->ContextLength() == 1024, "B3 count<=micro 1024 length mismatch");
        const float d = max_abs_diff(pipe, auto1024);
        std::cout << "[PPTest] B3 count<=micro (1024, micro=1024 -> 512+512) max_abs_diff="
                  << std::fixed << std::setprecision(6) << d << "\n";
        require(d <= 0.05f, "B3 count<=micro diverged from serialized > 0.05");
        require(argmax_logits(pipe) == argmax_logits(auto1024),
                "B3 count<=micro argmax mismatch");
    }

    // 4. Debug hidden capture forces serialized path on caller thread.
    {
        ScopedEnvVar envChunk("AILA_PP_PREFILL_MICRO_CHUNK");
        set_env("AILA_PP_PREFILL_MICRO_CHUNK", "");
        DebugCaptureRecord rec{};
        rec.caller_tid = std::this_thread::get_id();
        struct DebugGuard {
            DebugGuard(DebugCaptureRecord* r) {
                MuseGlimmerBnb4Backend::SetDebugHiddenCapture(&pp_debug_capture_cb, r);
            }
            ~DebugGuard() { MuseGlimmerBnb4Backend::SetDebugHiddenCapture(nullptr, nullptr); }
        } guard(&rec);
        session->Reset();
        const auto dbg1024 = session->ForwardLogits(prompt1024);
        require(!rec.wrong_thread, "B3 debug hidden capture fired off caller thread");
        require(rec.saw_layer0 && rec.saw_final_norm && !rec.out_of_order,
                "B3 debug hidden capture did not fire in stage order");
        require(max_abs_diff(dbg1024, auto1024) <= 0.05f,
                "B3 debug capture serialized 1024 diverged > 0.05");
        std::cout << "[PPTest] B3 debug capture forces serialized caller-thread path OK\n";
    }
    session.reset();
    std::cout << "[PPTest] B3 prefill pipeline checks PASSED\n";
}

void run_b2_relay_and_argmax_checks(const std::string& modelDir, const Golden& golden,
                                    const RunResult& reference) {
    std::cout << "[PPTest] B2 relay/argmax/SyclDirty checks...\n";
    auto decodeBf16 = [&](Context& ctx, const void* ptr, int count) -> std::vector<float> {
        std::vector<uint16_t> bits(static_cast<size_t>(count));
        ctx.memcpy_d2h(bits.data(), ptr, bits.size() * sizeof(uint16_t));
        std::vector<float> out(bits.size());
        for (size_t i = 0; i < bits.size(); ++i) {
            const uint32_t raw = static_cast<uint32_t>(bits[i]) << 16;
            float val = 0.0f;
            std::memcpy(&val, &raw, sizeof(val));
            out[i] = val;
        }
        return out;
    };

    auto loadDirect = [&](Context& ctx, MuseGlimmerBnb4Backend& backend,
                          std::unique_ptr<ModelWeights>& outWeights) {
        ModelSpec spec;
        std::string loadErr;
        require(aila::modelspec::load_from_dir(modelDir, spec, &loadErr),
                "B2 ModelSpec::load_from_dir failed: " + loadErr);
        // Keep ModelWeights alive for the lifetime of the backend: InitNf4FusedRows
        // keeps pointers into source quant_map/absmax tensors.
        outWeights = std::make_unique<ModelWeights>(
            LoadModelWeightsLazy(modelDir, ctx, /*include_visual=*/false));
        require(backend.load(ctx, *outWeights, spec, /*max_seq_len=*/1024, &loadErr),
                "B2 direct backend load failed: " + loadErr);
    };

    auto runDirectGreedy = [&](Context& ctx, MuseGlimmerBnb4Backend& backend,
                               int steps, bool useHostToken, bool skipD2D,
                               int prefillMicroChunk,
                               std::vector<float>* outStep1Logits) -> std::vector<int> {
        ScopedEnvVar envChunk("AILA_PP_PREFILL_MICRO_CHUNK");
        set_env("AILA_PP_PREFILL_MICRO_CHUNK", std::to_string(prefillMicroChunk));
        backend.reset();

        const int pLen = static_cast<int>(golden.promptIds.size());
        Tensor devPrompt = Tensor::allocate(ctx, {pLen}, aila::DType::s32);
        ctx.memcpy_h2d(devPrompt.data(), golden.promptIds.data(), static_cast<size_t>(pLen) * sizeof(int));
        ForwardOptions prefillOpts{};
        Tensor& prefillLogits = backend.forward(ctx, devPrompt.data_as<int>(), pLen, prefillOpts);
        const auto prefillHost = decodeBf16(ctx, prefillLogits.data(), golden.vocabSize);
        int tok = argmax_logits(prefillHost);
        std::vector<int> tokens;
        tokens.push_back(tok);

        Tensor devTok = Tensor::allocate(ctx, {1}, aila::DType::s32);
        std::vector<int> tokStorage(static_cast<size_t>(steps + 1), 0);
        for (int step = 1; step < steps; ++step) {
            tokStorage[static_cast<size_t>(step)] = tok;
            const int* hTokPtr = &tokStorage[static_cast<size_t>(step)];
            // Write token asynchronously into per-step host slot so no synchronous
            // H2D/D2H token cache masks a missing sycl_dirty_ sync and the host
            // source stays alive across the entire decode step.
            sycl::event h2dEv{};
            if (useHostToken) {
                h2dEv = ctx.memcpy_h2d_async(devTok.data(), hTokPtr, sizeof(int));
            } else {
                ctx.memcpy_h2d(devTok.data(), hTokPtr, sizeof(int));
            }
            ForwardOptions opts{};
            opts.host_token_ids = useHostToken ? hTokPtr : nullptr;
            opts.skip_logits_d2d_if_l0_argmax = skipD2D;
            Tensor& logits = backend.forward(ctx, devTok.data_as<int>(), 1, opts);
            if (useHostToken) h2dEv.wait();
            if (skipD2D) {
                int l0Tok = -1;
                require(backend.ConsumeLastL0Argmax(&l0Tok),
                        "B2 skipD2D expected ConsumeLastL0Argmax to succeed");
                int cachedTok = -1;
                require(ctx.consume_precomputed_argmax(logits.data(), golden.vocabSize, &cachedTok),
                        "B2 skipD2D expected precomputed argmax on context");
                require(l0Tok == cachedTok,
                        "B2 ConsumeLastL0Argmax and precomputed argmax disagree");
                tok = l0Tok;
            } else {
                const auto hostLogits = decodeBf16(ctx, logits.data(), golden.vocabSize);
                if (step == 1 && outStep1Logits) *outStep1Logits = hostLogits;
                tok = argmax_logits(hostLogits);
                int l0Tok = -1;
                if (backend.ConsumeLastL0Argmax(&l0Tok)) {
                    require(l0Tok == tok,
                            "B2 tail L0 argmax mismatch vs host argmax at step " + std::to_string(step));
                }
            }
            tokens.push_back(tok);
        }
        return tokens;
    };

    // 1. shared_ctx=1: relay ON vs OFF (16 steps), SYCL->L0 race (micro=0 & micro=7),
    //    skipD2D argmax equivalence, profile log, SetExecutionPolicy & reload safety.
    std::vector<int> sharedOffTokens;
    std::vector<int> sharedOnTokens;
    {
        ScopedEnvVar envShared("AILA_PP_SHARED_CTX");
        ScopedEnvVar envRelay("AILA_MUSE_PP_L0_RELAY");
        ScopedEnvVar envArgmax("AILA_MUSE_L0_HEAD_ARGMAX");
        ScopedEnvVar envProfile("AILA_MUSE_PROFILE_PP_RELAY");

        set_env("AILA_PP_SHARED_CTX", "1");
        set_env("AILA_MUSE_L0_HEAD_ARGMAX", "1");
        set_env("AILA_MUSE_PROFILE_PP_RELAY", "1");

        Context ctx;
        MuseGlimmerBnb4Backend backend;
        std::unique_ptr<ModelWeights> weights;
        loadDirect(ctx, backend, weights);

        // Relay OFF baseline (16 steps)
        set_env("AILA_MUSE_PP_L0_RELAY", "0");
        std::vector<float> offStep1;
        sharedOffTokens = runDirectGreedy(ctx, backend, 16, /*useHostToken=*/true,
                                          /*skipD2D=*/false, /*micro=*/0, &offStep1);

        // Relay ON (16 steps) + immediate post-prefill decode race check (micro=0)
        set_env("AILA_MUSE_PP_L0_RELAY", "1");
        std::vector<float> onStep1;
        sharedOnTokens = runDirectGreedy(ctx, backend, 16, /*useHostToken=*/true,
                                         /*skipD2D=*/false, /*micro=*/0, &onStep1);
        require(sharedOnTokens == sharedOffTokens,
                "B2 relay ON vs OFF greedy tokens diverged (16 steps)");
        const float relayDiff = max_abs_diff(onStep1, offStep1);
        const float refDiff = max_abs_diff(onStep1, reference.decodeLogits);
        std::cout << "[PPTest] B2 relay ON vs OFF step1 max_abs_diff=" << std::fixed
                  << std::setprecision(6) << relayDiff << " vs_ref=" << refDiff << "\n";
        require(relayDiff <= 0.05f, "B2 relay ON vs OFF step1 logits diverged > 0.05");
        require(refDiff <= 0.05f, "B2 relay ON step1 logits diverged from single-device > 0.05");

        // Pipelined prefill (micro=7) -> immediate L0 decode with host_token_ids:
        // compare relay ON vs relay OFF on the same micro=7 tiling to catch any
        // missing SyclDirty_ sync without BF16 chunk-boundary tie flips.
        set_env("AILA_MUSE_PP_L0_RELAY", "0");
        std::vector<float> pipeOffStep1;
        const auto pipeOffTokens = runDirectGreedy(ctx, backend, 8, /*useHostToken=*/true,
                                                   /*skipD2D=*/false, /*micro=*/7, &pipeOffStep1);
        set_env("AILA_MUSE_PP_L0_RELAY", "1");
        std::vector<float> pipeStep1;
        const auto pipeTokens = runDirectGreedy(ctx, backend, 8, /*useHostToken=*/true,
                                                /*skipD2D=*/false, /*micro=*/7, &pipeStep1);
        require(pipeTokens == pipeOffTokens,
                "B2 micro=7->L0 decode relay ON vs OFF token mismatch");
        require(max_abs_diff(pipeStep1, pipeOffStep1) <= 0.001f,
                "B2 micro=7->L0 decode relay ON vs OFF step1 logits diverged");
        require(max_abs_diff(pipeStep1, onStep1) <= 0.05f,
                "B2 micro=7->L0 decode step1 logits diverged > 0.05 from micro=0");

        // True undrained prefill -> immediate L0 decode (no blocking memcpy_d2h
        // between prefill and step 1) with host_token_ids supplied.
        {
            ScopedEnvVar envChunk("AILA_PP_PREFILL_MICRO_CHUNK");
            set_env("AILA_PP_PREFILL_MICRO_CHUNK", "0");
            backend.reset();
            const int pLen = static_cast<int>(golden.promptIds.size());
            Tensor devPrompt = Tensor::allocate(ctx, {pLen}, aila::DType::s32);
            Tensor devTok = Tensor::allocate(ctx, {1}, aila::DType::s32);
            const int firstTok = sharedOnTokens[0];
            ctx.memcpy_h2d(devPrompt.data(), golden.promptIds.data(),
                           static_cast<size_t>(pLen) * sizeof(int));
            ForwardOptions prefillOpts{};
            (void)backend.forward(ctx, devPrompt.data_as<int>(), pLen, prefillOpts);
            // NO decodeBf16 / synchronize here!
            auto h2dEv = ctx.memcpy_h2d_async(devTok.data(), &firstTok, sizeof(int));
            ForwardOptions decOpts{};
            decOpts.host_token_ids = &firstTok;
            decOpts.skip_logits_d2d_if_l0_argmax = false;
            Tensor& undrainedLogits = backend.forward(ctx, devTok.data_as<int>(), 1, decOpts);
            h2dEv.wait();
            const auto undrainedHost = decodeBf16(ctx, undrainedLogits.data(), golden.vocabSize);
            require(max_abs_diff(undrainedHost, onStep1) <= 0.001f,
                    "B2 undrained prefill->L0 decode diverged from drained step1");
            require(argmax_logits(undrainedHost) == sharedOnTokens[1],
                    "B2 undrained prefill->L0 decode argmax mismatch");
        }

        // skip_logits_d2d_if_l0_argmax=true matches non-skipped greedy tokens
        const auto skipTokens = runDirectGreedy(ctx, backend, 8, /*useHostToken=*/true,
                                                /*skipD2D=*/true, /*micro=*/0, nullptr);
        for (size_t i = 0; i < skipTokens.size(); ++i) {
            require(skipTokens[i] == sharedOnTokens[i],
                    "B2 skipD2D greedy token mismatch at step " + std::to_string(i));
        }

        // Cross-check with AILA_MUSE_L0_HEAD_ARGMAX=0
        set_env("AILA_MUSE_PROFILE_PP_RELAY", "0");
        set_env("AILA_MUSE_L0_HEAD_ARGMAX", "0");
        const auto noArgmaxTokens = runDirectGreedy(ctx, backend, 8, /*useHostToken=*/true,
                                                    /*skipD2D=*/false, /*micro=*/0, nullptr);
        for (size_t i = 0; i < noArgmaxTokens.size(); ++i) {
            require(noArgmaxTokens[i] == sharedOnTokens[i],
                    "B2 L0_HEAD_ARGMAX=0 greedy token mismatch at step " + std::to_string(i));
        }

        // SetExecutionPolicy invalidates L0 plan and rebuilds cleanly after relay
        set_env("AILA_MUSE_L0_HEAD_ARGMAX", "1");
        aila::ExecutionPolicy pol = backend.GetExecutionPolicy();
        pol.bf16_gemv = !pol.bf16_gemv;
        backend.SetExecutionPolicy(pol);
        const auto afterPolTokens = runDirectGreedy(ctx, backend, 8, /*useHostToken=*/true,
                                                    /*skipD2D=*/true, /*micro=*/0, nullptr);
        for (size_t i = 0; i < afterPolTokens.size(); ++i) {
            require(afterPolTokens[i] == sharedOnTokens[i],
                    "B2 post-SetExecutionPolicy relay token mismatch at step " + std::to_string(i));
        }

        // Reload safety after relay frees old slots and rebuilds cleanly
        std::unique_ptr<ModelWeights> reloadedWeights;
        loadDirect(ctx, backend, reloadedWeights);
        weights = std::move(reloadedWeights);
        const auto afterReloadTokens = runDirectGreedy(ctx, backend, 8, /*useHostToken=*/true,
                                                       /*skipD2D=*/true, /*micro=*/0, nullptr);
        for (size_t i = 0; i < afterReloadTokens.size(); ++i) {
            require(afterReloadTokens[i] == sharedOnTokens[i],
                    "B2 post-reload relay token mismatch at step " + std::to_string(i));
        }
    }

    // 2. shared_ctx=0 fallback parity (Windows default).
    {
        ScopedEnvVar envShared("AILA_PP_SHARED_CTX");
        ScopedEnvVar envRelay("AILA_MUSE_PP_L0_RELAY");
        ScopedEnvVar envArgmax("AILA_MUSE_L0_HEAD_ARGMAX");
        set_env("AILA_PP_SHARED_CTX", "0");
        set_env("AILA_MUSE_PP_L0_RELAY", "1");
        set_env("AILA_MUSE_L0_HEAD_ARGMAX", "1");
        Context ctx;
        MuseGlimmerBnb4Backend backend;
        std::unique_ptr<ModelWeights> weights;
        loadDirect(ctx, backend, weights);
        const auto fallbackTokens = runDirectGreedy(ctx, backend, 8, /*useHostToken=*/true,
                                                    /*skipD2D=*/true, /*micro=*/0, nullptr);
        for (size_t i = 0; i < fallbackTokens.size(); ++i) {
            require(fallbackTokens[i] == sharedOnTokens[i],
                    "B2 shared_ctx=0 fallback token mismatch at step " + std::to_string(i));
        }
    }
    std::cout << "[PPTest] B2 relay/argmax/SyclDirty checks PASSED\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string modelDirectory;
        std::string goldenPath;
        bool wantReal = false;
        for (int i = 1; i < argc; ++i) {
            const std::string argument = argv[i];
            if (argument == "--help") {
                std::cout << "Usage: MuseGlimmerPpTests [--model <dir>] [--golden <golden.json>] [--real-pp]\n"
                             "Environment: AILA_MUSEGLIMMER_TEST_MODEL, AILA_MUSEGLIMMER_GOLDEN\n"
                             "Virtual PP defaults to AILA_ALLOW_VIRTUAL_PP=1 AILA_PP_DEVICES=0,0 AILA_PP_SPLIT=4,4.\n"
                             "AILA_PP_DEVICES with distinct devices (e.g. 0,1) runs a real PP=2 pass instead.\n";
                return 0;
            }
            if (argument == "--model") {
                require(i + 1 < argc && modelDirectory.empty(), "Expected --model <directory>");
                modelDirectory = argv[++i];
                continue;
            }
            if (argument == "--golden") {
                require(i + 1 < argc && goldenPath.empty(), "Expected --golden <file>");
                goldenPath = argv[++i];
                continue;
            }
            if (argument == "--real-pp") {
                wantReal = true;
                continue;
            }
            throw std::runtime_error("Unexpected argument: " + argument);
        }
        if (modelDirectory.empty()) modelDirectory = get_env("AILA_MUSEGLIMMER_TEST_MODEL");
        if (goldenPath.empty()) goldenPath = get_env("AILA_MUSEGLIMMER_GOLDEN");
        if (modelDirectory.empty()) {
            if (const auto discovered = discover_default_model_directory()) {
                modelDirectory = discovered->string();
            }
        }
        if (modelDirectory.empty()) {
            std::cout << "[SKIP] Specify --model <directory> or AILA_MUSEGLIMMER_TEST_MODEL\n";
            return 77;
        }
        if (goldenPath.empty()) {
            const auto sibling = std::filesystem::path(modelDirectory).parent_path() / "golden.json";
            std::error_code error;
            if (std::filesystem::is_regular_file(sibling, error) && !error) goldenPath = sibling.string();
        }
        if (goldenPath.empty()) {
            std::cout << "[SKIP] Specify --golden <golden.json> or AILA_MUSEGLIMMER_GOLDEN\n";
            return 77;
        }
        const Golden golden = load_golden(goldenPath);
        std::filesystem::create_directories("tmp");
        {
            std::ofstream meta("tmp/muse_glimmer_pp_test_model.txt");
            (void)meta;
        }

    // Scenario selection: an explicit distinct AILA_PP_DEVICES from the caller
    // selects a real PP pass; --real-pp requests devices 0,1; otherwise a
    // single-card virtual PP (0,0) with a 4/4 split is used.
    const std::string callerPpDevices = get_env("AILA_PP_DEVICES");
    bool callerRequestsReal = false;
    if (!callerPpDevices.empty()) {
        const auto parsed = parse_int_list(callerPpDevices);
        for (size_t i = 1; i < parsed.size(); ++i) {
            for (size_t j = 0; j < i; ++j) {
                if (parsed[i] != parsed[j]) callerRequestsReal = true;
            }
        }
    }

        // 1. Single-device reference (PP disabled).
        set_env("AILA_PP_DEVICES", "");
        set_env("AILA_ALLOW_VIRTUAL_PP", "");
        set_env("AILA_PP_SPLIT", "");
        set_env("AILA_PP_PREFILL_MICRO_CHUNK", "");
        std::cout << "[PPTest] Single-device reference load + workload...\n";
        const RunResult reference =
            run_workload(modelDirectory, golden.promptIds, golden.greedyGenerated, 8,
                         /*exerciseChunksAndState=*/false);
        std::cout << "[PPTest] reference reservation=" << reference.reservationBytes
                  << " vocab=" << reference.vocabSize
                  << " max_seq=" << reference.maxSequenceLength << "\n";
        require(reference.maxSequenceLength > 0, "Model reported a zero sequence capacity");
        if (!golden.greedyGenerated.empty()) {
            // Golden fixture greedy tokens are a sanity record; log mismatches
            // (small fixture tolerances may flip a low-margin step).
            bool all = reference.greedyTokens.size() <= golden.greedyGenerated.size();
            for (size_t i = 0; all && i < reference.greedyTokens.size(); ++i) {
                all = reference.greedyTokens[i] == golden.greedyGenerated[i];
            }
            std::cout << "[PPTest] single-device greedy vs golden: " << (all ? "match" : "differs")
                      << "\n";
        }

        // 2. PP pass (virtual PP=2 on one card by default, or a real device
        // list). A real pass that cannot find >= 2 GPU devices returns 77.
        const bool realPass = callerRequestsReal || wantReal;
        set_env("AILA_PP_DEVICES", callerRequestsReal ? callerPpDevices : (wantReal ? "0,1" : "0,0"));
        set_env("AILA_ALLOW_VIRTUAL_PP", realPass ? "0" : "1");
        set_env("AILA_PP_SPLIT", "4,4");
        std::cout << "[PPTest] PP workload on AILA_PP_DEVICES=" << get_env("AILA_PP_DEVICES")
                  << " AILA_ALLOW_VIRTUAL_PP=" << get_env("AILA_ALLOW_VIRTUAL_PP")
                  << " AILA_PP_SPLIT=" << get_env("AILA_PP_SPLIT") << "\n";
        try {
            run_virtual_or_env_pp_checks(modelDirectory, golden, reference);
            run_tied_head_follower_check(modelDirectory, golden);
            run_b3_prefill_pipeline_checks(modelDirectory, golden);
            run_b2_relay_and_argmax_checks(modelDirectory, golden, reference);
        } catch (const std::exception& error) {
            const std::string what = error.what();
            if (realPass &&
                (what.find("out of range") != std::string::npos ||
                 what.find("no Level Zero GPU devices") != std::string::npos ||
                 what.find("requires at least 2") != std::string::npos ||
                 what.find("detected ") != std::string::npos)) {
                std::cout << "[SKIP] Real PP=2 requires >= 2 GPU devices: " << what << "\n";
                return 77;
            }
            throw;
        }

        set_env("AILA_PP_DEVICES", "");
        set_env("AILA_ALLOW_VIRTUAL_PP", "");
        set_env("AILA_PP_SPLIT", "");
        set_env("AILA_PP_PREFILL_MICRO_CHUNK", "");
        std::cout << "\nALL MuseGlimmerPpTests CHECKS PASSED!\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "MuseGlimmerPpTests failed: " << error.what() << std::endl;
        return 1;
    }
}
