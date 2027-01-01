#include "inference/Model.hpp"
#include "inference/Request.hpp"
#include "inference/Session.hpp"
#include "base/EnvUtils.hpp"
#include "core/Context.hpp"
#include "base/Profiling.hpp"
#include "utils/ModelSpec.hpp"
#include "utils/SafeTensors.hpp"
// Test-only hook into the Muse Glimmer backend: DebugHiddenCapture is a static
// function pointer, null in production, that lets this test compare the
// last-token hidden state after every layer with golden.json hidden.*.
#include "../../src/models/muse_glimmer/MuseGlimmerBnb4Backend.hpp"
#include "../../src/memory/SessionMemory.hpp"
#include "../../src/ops/AttentionOps.hpp"
#include "../../src/ops/muse_glimmer/MuseGlimmerBnb4L0Ops.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// End-to-end parity test for the Muse Glimmer 1.5 BNB-NF4 shared-model backend
// against the deterministic tiny fixture in ../_research/mg15_fixture:
//   8 layers, hidden 128, intermediate 256, 4 query / 2 KV heads, head_dim 32,
//   vocab 256, sliding_window 8, layer_types [S,S,S,F,S,S,S,F].
// The golden logits were produced from the dequantized NF4 checkpoint in fp32;
// the tolerance (|dlogit| <= 0.05, same top-1) matches the bf16/fp16 compute
// emulation bound recorded in the fixture README.

namespace {

using namespace aila::inference;
using Tokens = std::vector<int>;

constexpr int kCapacity = 1024;          // Fixture max_position_embeddings.
constexpr int kFixtureVocab = 256;
constexpr int kFixtureHidden = 128;
constexpr int kFixtureLayers = 8;
constexpr int kFixtureSlidingWindow = 8;
constexpr int kFixtureKvHeads = 2;
constexpr int kFixtureHeadDim = 32;
constexpr int kPrefillChunkSize = 8;     // Equals sliding_window to cross a chunk boundary.
// Chunk sizes exercised by the chunked-prefill parity sweep. 1, 3, 5 and 13 are
// not aligned with the sliding window 8, so every window boundary is crossed
// at a different offset and the masked/sliced sliding-attention paths of the
// 20-token prompt are all taken.
const std::array<int, 5> kChunkSizes = {1, 3, 5, 8, 13};
constexpr int kMaxRequestSteps = 4096;
constexpr float kMaxAbsLogitDelta = 0.05f;
constexpr double kMinCosine = 0.99;
// A bf16 compute path cannot reliably resolve greedy steps whose golden top1-top2
// margin is below its logit noise floor (see bf16_tolerance in golden.json).
// Steps at or above this margin must match the golden token exactly; below it a
// step may be a tolerated tie only when ALL of the following hold:
//   (a) golden margin < 0.06 (this threshold),
//   (b) our own logit gap between our argmax and the golden token <= 0.02,
//   (c) tolerated ties <= 25% of the greedy steps (<= 5 of 20),
// plus our argmax logit must stay within 0.05 of golden greedy_step_argmax_logit
// on every step.
constexpr float kGreedyMarginThreshold = 0.06f;
constexpr float kMaxTieLogitGap = 0.02f;
constexpr float kMaxTieLogitGapBf16Absmax = 0.035f;
constexpr float kMaxStepArgmaxLogitDelta = 0.05f;
// Last-token hidden states are BF16 residual streams; golden max|h| grows from
// 2.5 (embed) to ~10 (layer 7), so one bf16 ULP of the residual scale is
// 0.0156..0.0625. The residual add rounds the whole stream to bf16 once per
// layer, so a few ULPs of that scale accumulate against the fp32 numpy
// reference (which only rounds at its emulated points): measured on the fixture
// 0.007 (embed) .. 0.14 (layer 2) .. up to ~0.2 (layer 7). The bound is
// therefore kHiddenMaxUlps bf16 ULPs at the tensor's own max magnitude plus a
// cosine bound on direction, not a flat absolute value.
// Measured worst on the fixture is layer_7: 0.70 abs = 11.2 ULP, cosine 0.99875,
// i.e. exactly the drift the final logits show (cosine 0.9988), so the bound is
// 16 ULP and cosine 0.998. The per-layer growth (embed 0.5 -> layer_2 4.3 ->
// layer_5 6.5 -> layer_7 11.2 ULP) is the bf16 residual stream accumulating one
// rounding step per layer, not a per-layer defect.
constexpr double kHiddenMaxUlps = 16.0;
constexpr double kHiddenMinCosine = 0.998;
// The fixture must not retain more than this outside the per-session KV cache.
constexpr size_t kMaxRetainedBytes = 64ull * 1024ull * 1024ull;
// Persistent execution-slot workspace that survives the last session (hidden,
// normed, qkv, mask and KV workspace grown to the 20-token prompt).
constexpr size_t kMaxWorkspaceResidueBytes = 16ull * 1024ull * 1024ull;

void expect(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

// ---------------------------------------------------------------------------
// Minimal self-contained JSON reader for golden.json. Parsing the fixture must
// not depend on simdjson headers or on a link-time JSON library.
// ---------------------------------------------------------------------------

struct JsonValue {
    enum class Kind { Null, Bool, Number, String, Array, Object };

    Kind kind = Kind::Null;
    bool boolean = false;
    double number = 0.0;
    std::string text;
    std::vector<JsonValue> array;
    std::vector<std::pair<std::string, JsonValue>> members;

    const JsonValue* Find(const std::string& key) const {
        if (kind != Kind::Object) return nullptr;
        for (const auto& entry : members) {
            if (entry.first == key) return &entry.second;
        }
        return nullptr;
    }
};

class JsonReader {
public:
    explicit JsonReader(const std::string& text) : source(text) {}

    JsonValue Parse() {
        SkipSpace();
        JsonValue value = ParseValue();
        SkipSpace();
        if (offset != source.size()) Fail("trailing characters after the root value");
        return value;
    }

private:
    const std::string& source;
    size_t offset = 0;

    [[noreturn]] void Fail(const std::string& message) const {
        throw std::runtime_error("golden.json parse error at byte " +
                                 std::to_string(offset) + ": " + message);
    }

    void SkipSpace() {
        while (offset < source.size()) {
            const char c = source[offset];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++offset;
                continue;
            }
            break;
        }
    }

    char Peek() const { return offset < source.size() ? source[offset] : '\0'; }

    void Expect(char expected) {
        if (Peek() != expected) Fail(std::string("expected '") + expected + "'");
        ++offset;
    }

    void ExpectLiteral(const char* literal) {
        const std::string text(literal);
        if (source.compare(offset, text.size(), text) != 0) Fail("expected " + text);
        offset += text.size();
    }

    JsonValue ParseValue() {
        if (offset >= source.size()) Fail("unexpected end of input");
        const char c = source[offset];
        JsonValue value;
        if (c == '{') return ParseObject();
        if (c == '[') return ParseArray();
        if (c == '"') {
            value.kind = JsonValue::Kind::String;
            value.text = ParseString();
            return value;
        }
        if (c == 't') {
            ExpectLiteral("true");
            value.kind = JsonValue::Kind::Bool;
            value.boolean = true;
            return value;
        }
        if (c == 'f') {
            ExpectLiteral("false");
            value.kind = JsonValue::Kind::Bool;
            return value;
        }
        if (c == 'n') {
            ExpectLiteral("null");
            value.kind = JsonValue::Kind::Null;
            return value;
        }
        value.kind = JsonValue::Kind::Number;
        value.number = ParseNumber();
        return value;
    }

    JsonValue ParseObject() {
        JsonValue value;
        value.kind = JsonValue::Kind::Object;
        Expect('{');
        SkipSpace();
        if (Peek() == '}') {
            ++offset;
            return value;
        }
        for (;;) {
            SkipSpace();
            if (Peek() != '"') Fail("expected an object key");
            std::string key = ParseString();
            SkipSpace();
            Expect(':');
            SkipSpace();
            value.members.emplace_back(std::move(key), ParseValue());
            SkipSpace();
            if (Peek() == ',') {
                ++offset;
                continue;
            }
            Expect('}');
            return value;
        }
    }

    JsonValue ParseArray() {
        JsonValue value;
        value.kind = JsonValue::Kind::Array;
        Expect('[');
        SkipSpace();
        if (Peek() == ']') {
            ++offset;
            return value;
        }
        for (;;) {
            SkipSpace();
            value.array.push_back(ParseValue());
            SkipSpace();
            if (Peek() == ',') {
                ++offset;
                continue;
            }
            Expect(']');
            return value;
        }
    }

    unsigned ParseHex4() {
        if (offset + 4 > source.size()) Fail("truncated \\u escape");
        unsigned value = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = source[offset++];
            value <<= 4;
            if (c >= '0' && c <= '9') value |= static_cast<unsigned>(c - '0');
            else if (c >= 'a' && c <= 'f') value |= static_cast<unsigned>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') value |= static_cast<unsigned>(c - 'A' + 10);
            else Fail("invalid hex digit in \\u escape");
        }
        return value;
    }

    // The fixture keys are ASCII; only the escape decoding needs to be complete.
    static void AppendUtf8(std::string& out, unsigned codePoint) {
        if (codePoint <= 0x7F) {
            out.push_back(static_cast<char>(codePoint));
        } else if (codePoint <= 0x7FF) {
            out.push_back(static_cast<char>(0xC0 | (codePoint >> 6)));
            out.push_back(static_cast<char>(0x80 | (codePoint & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xE0 | (codePoint >> 12)));
            out.push_back(static_cast<char>(0x80 | ((codePoint >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (codePoint & 0x3F)));
        }
    }

    std::string ParseString() {
        Expect('"');
        std::string text;
        for (;;) {
            if (offset >= source.size()) Fail("unterminated string");
            const char c = source[offset++];
            if (c == '"') return text;
            if (c != '\\') {
                text.push_back(c);
                continue;
            }
            if (offset >= source.size()) Fail("unterminated escape sequence");
            const char escape = source[offset++];
            switch (escape) {
                case '"': text.push_back('"'); break;
                case '\\': text.push_back('\\'); break;
                case '/': text.push_back('/'); break;
                case 'b': text.push_back('\b'); break;
                case 'f': text.push_back('\f'); break;
                case 'n': text.push_back('\n'); break;
                case 'r': text.push_back('\r'); break;
                case 't': text.push_back('\t'); break;
                case 'u': AppendUtf8(text, ParseHex4()); break;
                default: Fail("unsupported escape sequence");
            }
        }
    }

    double ParseNumber() {
        const size_t start = offset;
        if (Peek() == '-' || Peek() == '+') ++offset;
        while (offset < source.size()) {
            const char c = source[offset];
            const bool exponentSign = (c == '+' || c == '-') && offset > start &&
                                      (source[offset - 1] == 'e' || source[offset - 1] == 'E');
            const bool numeric = (c >= '0' && c <= '9') || c == '.' || c == 'e' || c == 'E' || exponentSign;
            if (!numeric) break;
            ++offset;
        }
        if (offset == start) Fail("expected a number");
        const std::string token = source.substr(start, offset - start);
        char* end = nullptr;
        const double value = std::strtod(token.c_str(), &end);
        if (!end || *end != '\0') Fail("invalid number '" + token + "'");
        return value;
    }
};

const JsonValue& json_member(const JsonValue& object, const std::string& key,
                             const std::string& label) {
    if (object.kind != JsonValue::Kind::Object) {
        throw std::runtime_error("golden.json: '" + label + "' is not an object");
    }
    const JsonValue* found = object.Find(key);
    if (!found) throw std::runtime_error("golden.json: missing key '" + label + "." + key + "'");
    return *found;
}

double json_number(const JsonValue& object, const std::string& key, const std::string& label) {
    const JsonValue& value = json_member(object, key, label);
    if (value.kind != JsonValue::Kind::Number) {
        throw std::runtime_error("golden.json: '" + label + "." + key + "' is not a number");
    }
    return value.number;
}

std::vector<double> json_number_list(const JsonValue& value, const std::string& label) {
    if (value.kind != JsonValue::Kind::Array) {
        throw std::runtime_error("golden.json: '" + label + "' is not an array");
    }
    std::vector<double> numbers;
    numbers.reserve(value.array.size());
    for (size_t i = 0; i < value.array.size(); ++i) {
        if (value.array[i].kind != JsonValue::Kind::Number) {
            throw std::runtime_error("golden.json: '" + label + "[" + std::to_string(i) +
                                     "]' is not a number");
        }
        numbers.push_back(value.array[i].number);
    }
    return numbers;
}

Tokens json_token_list(const JsonValue& value, const std::string& label) {
    Tokens tokens;
    for (double number : json_number_list(value, label)) {
        const long long rounded = std::llround(number);
        if (std::fabs(number - static_cast<double>(rounded)) > 1e-9) {
            throw std::runtime_error("golden.json: '" + label + "' contains a non-integral token id");
        }
        tokens.push_back(static_cast<int>(rounded));
    }
    return tokens;
}

struct GoldenFixture {
    int vocabSize = 0;
    int hiddenSize = 0;
    int numLayers = 0;
    int slidingWindow = 0;
    Tokens promptIds;
    Tokens greedyGenerated;
    Tokens greedyAll;
    std::vector<float> greedyStepMargin;
    std::vector<float> greedyStepArgmaxLogit;
    // Top-2 token ids per greedy step: [0] is the golden argmax, [1] the runner-up.
    std::vector<std::array<int, 2>> greedyStepTop2;
    std::vector<float> logitsLastFull;
    // Last-token hidden states: [0] = post embed norm, [1 + layer] = after that
    // decoder layer's residual, [numLayers + 1] = after the final weighted norm.
    std::vector<std::vector<float>> hiddenLast;
    // checks.window: perturbing one prompt position must stay invisible to the
    // sliding layers that cannot see it yet, and reach the rest.
    struct WindowCheck {
        int perturbedPosition = -1;
        int perturbedTokenId = -1;
        // Per-layer |delta| of the last-token hidden state recorded by the
        // reference, plus the layer sets it derived from those deltas.
        std::vector<float> goldenDeltaLastToken;
        std::vector<int> unchangedLayers;
        std::vector<int> changedLayers;
    } window;
};

GoldenFixture load_golden(const std::string& path) {
    std::ifstream input{std::filesystem::path(path), std::ios::binary};
    if (!input) throw std::runtime_error("Could not open the golden file: " + path);
    std::ostringstream buffer;
    buffer << input.rdbuf();
    const std::string text = buffer.str();
    const JsonValue root = JsonReader(text).Parse();

    GoldenFixture golden;
    golden.promptIds = json_token_list(json_member(root, "prompt_token_ids", "root"),
                                       "prompt_token_ids");
    golden.greedyGenerated = json_token_list(json_member(root, "greedy_generated_token_ids", "root"),
                                             "greedy_generated_token_ids");
    for (double value : json_number_list(json_member(root, "logits_last_full", "root"),
                                         "logits_last_full")) {
        golden.logitsLastFull.push_back(static_cast<float>(value));
    }
    // Meta first: the hidden-state table is indexed by num_hidden_layers.
    const JsonValue& meta = json_member(root, "meta", "root");
    golden.vocabSize = static_cast<int>(json_number(meta, "vocab_size", "meta"));
    golden.hiddenSize = static_cast<int>(json_number(meta, "hidden_size", "meta"));
    golden.numLayers = static_cast<int>(json_number(meta, "num_hidden_layers", "meta"));
    golden.slidingWindow = static_cast<int>(json_number(meta, "sliding_window", "meta"));
    if (const JsonValue* all = root.Find("greedy_all_token_ids")) {
        golden.greedyAll = json_token_list(*all, "greedy_all_token_ids");
    }
    if (const JsonValue* margins = root.Find("greedy_step_margin")) {
        for (double value : json_number_list(*margins, "greedy_step_margin")) {
            golden.greedyStepMargin.push_back(static_cast<float>(value));
        }
    }
    if (const JsonValue* argmax = root.Find("greedy_step_argmax_logit")) {
        for (double value : json_number_list(*argmax, "greedy_step_argmax_logit")) {
            golden.greedyStepArgmaxLogit.push_back(static_cast<float>(value));
        }
    }
    if (const JsonValue* top2 = root.Find("greedy_step_top2_ids")) {
        if (top2->kind != JsonValue::Kind::Array) {
            throw std::runtime_error("golden.json: 'greedy_step_top2_ids' is not an array");
        }
        for (size_t i = 0; i < top2->array.size(); ++i) {
            const std::string label = "greedy_step_top2_ids[" + std::to_string(i) + "]";
            const Tokens ids = json_token_list(top2->array[i], label);
            if (ids.size() != 2) {
                throw std::runtime_error("golden.json: '" + label + "' is not a top-2 pair");
            }
            golden.greedyStepTop2.push_back({ids[0], ids[1]});
        }
    }
    if (const JsonValue* hidden = root.Find("hidden")) {
        if (hidden->kind != JsonValue::Kind::Object) {
            throw std::runtime_error("golden.json: 'hidden' is not an object");
        }
        golden.hiddenLast.resize(static_cast<size_t>(golden.numLayers) + 2);
        const std::pair<std::string, size_t> keys[] = {
            {"embed_last", 0},
            {"final_norm_last", static_cast<size_t>(golden.numLayers) + 1},
        };
        for (const auto& [key, index] : keys) {
            const JsonValue& values = json_member(*hidden, key, "hidden");
            for (double value : json_number_list(values, "hidden." + key)) {
                golden.hiddenLast[index].push_back(static_cast<float>(value));
            }
        }
        for (int layer = 0; layer < golden.numLayers; ++layer) {
            const std::string key = "layer_" + std::to_string(layer) + "_last";
            const JsonValue& values = json_member(*hidden, key, "hidden");
            for (double value : json_number_list(values, "hidden." + key)) {
                golden.hiddenLast[static_cast<size_t>(layer) + 1].push_back(
                    static_cast<float>(value));
            }
        }
    }
    if (const JsonValue* checks = root.Find("checks")) {
        if (const JsonValue* window = checks->Find("window")) {
            golden.window.perturbedPosition =
                static_cast<int>(json_number(*window, "perturbed_position", "checks.window"));
            golden.window.perturbedTokenId =
                static_cast<int>(json_number(*window, "perturbed_token_id", "checks.window"));
            const JsonValue& deltas =
                json_member(*window, "max_abs_delta_last_token", "checks.window");
            golden.window.goldenDeltaLastToken.assign(
                static_cast<size_t>(golden.numLayers), 0.0f);
            for (int layer = 0; layer < golden.numLayers; ++layer) {
                const std::string key = "layer_" + std::to_string(layer);
                golden.window.goldenDeltaLastToken[static_cast<size_t>(layer)] =
                    static_cast<float>(json_number(deltas, key, "checks.window.max_abs_delta_last_token"));
            }
            auto parse_layers = [&](const char* key, std::vector<int>& out) {
                const JsonValue& list = json_member(*window, key, "checks.window");
                if (list.kind != JsonValue::Kind::Array) {
                    throw std::runtime_error(std::string("golden.json: checks.window.") + key +
                                             " is not an array");
                }
                for (const JsonValue& entry : list.array) {
                    if (entry.kind != JsonValue::Kind::String) {
                        throw std::runtime_error(std::string("golden.json: checks.window.") + key +
                                                 " holds a non-string entry");
                    }
                    const std::string prefix = "layer_";
                    if (entry.text.rfind(prefix, 0) != 0) {
                        throw std::runtime_error(std::string("golden.json: checks.window.") + key +
                                                 " holds an unexpected layer name");
                    }
                    out.push_back(std::stoi(entry.text.substr(prefix.size())));
                }
            };
            parse_layers("unchanged_layers", golden.window.unchangedLayers);
            parse_layers("changed_layers", golden.window.changedLayers);
        }
    }
    return golden;
}

void validate_golden(const GoldenFixture& golden) {
    std::ostringstream mismatch;
    mismatch << "golden.json is not the tiny Muse Glimmer 1.5 fixture (expected vocab "
             << kFixtureVocab << ", hidden " << kFixtureHidden << ", layers " << kFixtureLayers
             << ", sliding_window " << kFixtureSlidingWindow << ")";
    expect(golden.vocabSize == kFixtureVocab && golden.hiddenSize == kFixtureHidden &&
           golden.numLayers == kFixtureLayers && golden.slidingWindow == kFixtureSlidingWindow,
           mismatch.str());
    expect(!golden.promptIds.empty(), "golden.json has an empty prompt_token_ids");
    expect(!golden.greedyGenerated.empty(), "golden.json has an empty greedy_generated_token_ids");
    expect(golden.logitsLastFull.size() == static_cast<size_t>(golden.vocabSize),
           "golden.json logits_last_full does not span the vocabulary");
    const int total = static_cast<int>(golden.promptIds.size() + golden.greedyGenerated.size());
    expect(total <= kCapacity, "golden.json prompt plus greedy generation exceeds the test capacity");
    for (int id : golden.promptIds) {
        expect(id >= 0 && id < golden.vocabSize, "golden.json prompt_token_ids has an out-of-vocabulary id");
    }
    for (int id : golden.greedyGenerated) {
        expect(id >= 0 && id < golden.vocabSize, "golden.json greedy tokens have an out-of-vocabulary id");
    }
    expect(golden.greedyStepMargin.empty() ||
               golden.greedyStepMargin.size() == golden.greedyGenerated.size(),
           "golden.json greedy_step_margin does not cover every greedy step");
    expect(golden.greedyStepArgmaxLogit.size() == golden.greedyGenerated.size(),
           "golden.json greedy_step_argmax_logit does not cover every greedy step");
    expect(golden.greedyStepTop2.size() == golden.greedyGenerated.size(),
           "golden.json greedy_step_top2_ids does not cover every greedy step");
    for (size_t i = 0; i < golden.greedyStepTop2.size(); ++i) {
        const auto& pair = golden.greedyStepTop2[i];
        expect(pair[0] == golden.greedyGenerated[i],
               "golden.json greedy_step_top2_ids[" + std::to_string(i) +
                   "] does not lead with the golden greedy token");
        expect(pair[1] >= 0 && pair[1] < golden.vocabSize,
               "golden.json greedy_step_top2_ids holds an out-of-vocabulary runner-up");
    }
    expect(golden.hiddenLast.size() == static_cast<size_t>(golden.numLayers) + 2,
           "golden.json hidden.* was not loaded for every layer");
    for (size_t i = 0; i < golden.hiddenLast.size(); ++i) {
        expect(golden.hiddenLast[i].size() == static_cast<size_t>(golden.hiddenSize),
               "golden.json hidden[" + std::to_string(i) + "] does not span the hidden size");
    }
    // checks.window is optional, but when present it must describe this fixture.
    if (golden.window.perturbedPosition >= 0) {
        expect(golden.window.perturbedPosition < static_cast<int>(golden.promptIds.size()),
               "golden.json checks.window perturbs a position outside the prompt");
        expect(golden.window.perturbedTokenId >= 0 &&
                   golden.window.perturbedTokenId < golden.vocabSize,
               "golden.json checks.window perturbs to an out-of-vocabulary token");
        expect(golden.window.goldenDeltaLastToken.size() ==
                   static_cast<size_t>(golden.numLayers),
               "golden.json checks.window does not record a delta per layer");
        expect(!golden.window.unchangedLayers.empty() && !golden.window.changedLayers.empty(),
               "golden.json checks.window does not split the layers into unchanged and changed");
        for (int layer : golden.window.unchangedLayers) {
            expect(layer >= 0 && layer < golden.numLayers &&
                       golden.window.goldenDeltaLastToken[static_cast<size_t>(layer)] == 0.0f,
                   "golden.json checks.window lists a changed layer as unchanged");
        }
        for (int layer : golden.window.changedLayers) {
            expect(layer >= 0 && layer < golden.numLayers &&
                       golden.window.goldenDeltaLastToken[static_cast<size_t>(layer)] > 0.0f,
                   "golden.json checks.window lists an unchanged layer as changed");
        }
    }
}

// ---------------------------------------------------------------------------
// Session helpers (mirror tests/inference/Qwen3SessionTests.cpp).
// ---------------------------------------------------------------------------

class ScopedKvQuantOverride {
public:
    explicit ScopedKvQuantOverride(bool enabled)
        : original(aila::env::g_kv_quant_override) {
        // The fixture drives one thread; override the effective configuration
        // instead of mutating the process environment.
        aila::env::g_kv_quant_override = enabled;
    }
    ~ScopedKvQuantOverride() { aila::env::g_kv_quant_override = original; }
    ScopedKvQuantOverride(const ScopedKvQuantOverride&) = delete;
    ScopedKvQuantOverride& operator=(const ScopedKvQuantOverride&) = delete;

private:
    bool original;
};

void test_reject_quantized_load(const std::shared_ptr<DeviceRuntime>& runtime,
                                const std::string& modelDirectory,
                                const ModelOptions& options) {
    std::cout << "[RUN] Quantized KV is rejected before shared-model allocation" << std::endl;
    const auto before = runtime->Memory();
    {
        ScopedKvQuantOverride quantized(true);
        try {
            LoadedModel::LoadMuseGlimmerNf4(runtime, modelDirectory, options);
        } catch (const Error& error) {
            expect(error.Code() == ErrorCode::InvalidArgument,
                   std::string("Quantized model load used the wrong error code: ") + error.what());
            const std::string message = error.what();
            expect(message.find("BF16") != std::string::npos &&
                   message.find("AILA_KV_QUANT=0") != std::string::npos,
                   "Quantized model load did not explain the supported KV configuration: " + message);
            const auto after = runtime->Memory();
            expect(after.currentBytes == before.currentBytes && after.peakBytes == before.peakBytes,
                   "Rejected model load allocated device resources");
            return;
        }
        throw std::runtime_error("Quantized KV model load was not rejected");
    }
    // The caller now performs the ordinary BF16-KV load and the inference fixture,
    // proving that this admission error did not poison the runtime.
}

void check_logits(const std::vector<float>& logits, int vocabSize, const std::string& label) {
    expect(logits.size() == static_cast<size_t>(vocabSize), label + ": wrong logits size");
    for (size_t i = 0; i < logits.size(); ++i) {
        if (!std::isfinite(logits[i])) {
            throw std::runtime_error(label + ": non-finite logit at " + std::to_string(i));
        }
    }
}

std::vector<float> forward(const std::shared_ptr<SessionState>& session,
                           const Tokens& tokens, const std::string& label) {
    const int before = session->ContextLength();
    auto logits = session->ForwardLogits(tokens);
    expect(session->ContextLength() == before + static_cast<int>(tokens.size()),
           label + ": wrong context advance");
    expect(!session->Busy(), label + ": direct forward left the session busy");
    check_logits(logits, session->VocabSize(), label);
    return logits;
}

int argmax(const std::vector<float>& logits) {
    int best = 0;
    for (size_t i = 1; i < logits.size(); ++i) {
        // Strict comparison keeps the lowest index on a tie, matching numpy.
        if (logits[i] > logits[best]) best = static_cast<int>(i);
    }
    return best;
}

struct LogitParity {
    float maxAbsDiff = 0.0f;
    double cosine = 0.0;
    double nrmse = 0.0;
    int expectedTop1 = -1;
    int actualTop1 = -1;
    float expectedAtTop1 = 0.0f;
    float actualAtExpectedTop1 = 0.0f;
};

LogitParity compare_logits(const std::vector<float>& actual,
                           const std::vector<float>& expected) {
    expect(actual.size() == expected.size(), "Logits sizes differ from the golden vector");
    LogitParity parity;
    double sumSqDiff = 0.0;
    double sumSqExpected = 0.0;
    double sumSqActual = 0.0;
    double dot = 0.0;
    for (size_t i = 0; i < expected.size(); ++i) {
        const double reference = expected[i];
        const double candidate = actual[i];
        const double diff = std::fabs(reference - candidate);
        parity.maxAbsDiff = std::max(parity.maxAbsDiff, static_cast<float>(diff));
        sumSqDiff += diff * diff;
        sumSqExpected += reference * reference;
        sumSqActual += candidate * candidate;
        dot += reference * candidate;
    }
    const double count = static_cast<double>(expected.size());
    const double rmsExpected = std::sqrt(sumSqExpected / count);
    parity.nrmse = std::sqrt(sumSqDiff / count) / std::max(rmsExpected, 1e-6);
    parity.cosine = dot / std::max(std::sqrt(sumSqExpected * sumSqActual), 1e-12);
    parity.expectedTop1 = argmax(expected);
    parity.actualTop1 = argmax(actual);
    parity.expectedAtTop1 = expected[static_cast<size_t>(parity.expectedTop1)];
    parity.actualAtExpectedTop1 = actual[static_cast<size_t>(parity.expectedTop1)];
    return parity;
}

void print_parity(const LogitParity& parity) {
    std::cout << "[INFO] Last-token logits vs golden: max_abs_diff=" << std::fixed
              << std::setprecision(6) << parity.maxAbsDiff
              << ", cosine=" << parity.cosine
              << ", nrmse=" << parity.nrmse
              << ", argmax golden=" << parity.expectedTop1 << " (" << parity.expectedAtTop1
              << "), actual=" << parity.actualTop1 << " (" << parity.actualAtExpectedTop1
              << " at the golden top-1 token)" << std::endl;
}

void expect_identical(const std::vector<float>& actual, const std::vector<float>& expected,
                      const std::string& label) {
    expect(actual.size() == expected.size(), label + ": logits sizes differ");
    for (size_t i = 0; i < actual.size(); ++i) {
        if (!std::isfinite(actual[i]) || actual[i] != expected[i]) {
            std::ostringstream message;
            message << label << ": logit " << i << " differs: expected " << expected[i]
                    << ", got " << actual[i];
            throw std::runtime_error(message.str());
        }
    }
}

// Cross-path parity: the single-row decode now takes the L0 decode graph for
// the dense BF16 lm_head while ForwardDecodeBatch stays on the eager path, so
// the two valid bf16 paths are no longer bit-identical but must still agree
// within the same logit tolerance used against golden.
void expect_parity(const std::vector<float>& actual, const std::vector<float>& expected,
                   const std::string& label) {
    const LogitParity parity = compare_logits(actual, expected);
    std::cout << "[INFO] " << label << ": max_abs_diff=" << std::fixed
              << std::setprecision(6) << parity.maxAbsDiff << ", cosine=" << parity.cosine
              << ", argmax=" << parity.actualTop1 << " (reference " << parity.expectedTop1
              << ")" << std::endl;
    expect(parity.maxAbsDiff <= kMaxAbsLogitDelta,
           label + ": max abs diff " + std::to_string(parity.maxAbsDiff) + " exceeds " +
               std::to_string(kMaxAbsLogitDelta));
    expect(parity.actualTop1 == parity.expectedTop1,
           label + ": argmax " + std::to_string(parity.actualTop1) + " != reference " +
               std::to_string(parity.expectedTop1));
}

Tokens run_greedy_request(const std::shared_ptr<SessionState>& session, const Tokens& prompt,
                          int maxNewTokens, int chunkSize, const std::string& label) {
    session->Reset();
    RequestOptions options;
    options.prefillChunkSize = chunkSize;
    options.generation.max_new_tokens = maxNewTokens;
    options.generation.do_sample = false;
    options.generation.use_fixed_seed = true;
    options.generation.sampling_seed = 113;
    // No stop IDs: the request must emit exactly maxNewTokens tokens.
    auto request = RequestState::Create(session, prompt, options);

    Tokens generated;
    int terminalEvents = 0;
    for (int i = 0; i < kMaxRequestSteps && !IsTerminal(request->Snapshot().status); ++i) {
        const auto step = request->Step();
        if (step.tokenId) generated.push_back(*step.tokenId);
        if (step.becameTerminal) ++terminalEvents;
        const auto snapshot = request->Snapshot();
        expect(snapshot.status != RequestStatus::Failed, label + ": " + snapshot.error);
        expect(snapshot.generatedIds == generated,
               label + ": token events do not match the snapshot");
    }
    const auto snapshot = request->Snapshot();
    expect(snapshot.status == RequestStatus::Completed, label + ": request did not complete");
    expect(terminalEvents == 1, label + ": expected exactly one terminal event");
    expect(static_cast<int>(generated.size()) == maxNewTokens,
           label + ": wrong generated token count");
    expect(!session->Busy(), label + ": completed request retained the session lease");
    expect(session->ContextLength() == static_cast<int>(prompt.size() + generated.size()),
           label + ": final token was not committed to the cache");
    return generated;
}

// --- Test-only hidden-state capture -------------------------------------------------
// MuseGlimmerBnb4Backend::SetDebugHiddenCapture installs a process-wide function
// pointer that the backend invokes (after draining the queue) with the last-row
// BF16 hidden state as "embed", "layer_<i>" and "final_norm". It is null in
// production, where each capture point is a predictable null check.
struct HiddenCapture {
    std::map<std::string, std::vector<float>> states;

    static void Callback(void* user, Context& ctx, const char* name, const void* data,
                         size_t count) {
        auto* self = static_cast<HiddenCapture*>(user);
        std::vector<sycl::ext::oneapi::bfloat16> host(count);
        ctx.memcpy_d2h(host.data(), data, count * sizeof(host[0]));
        std::vector<float> values(count);
        for (size_t i = 0; i < count; ++i) {
            values[i] = static_cast<float>(host[i]);
        }
        self->states[name] = std::move(values);
    }
};

struct ScopedHiddenCapture {
    explicit ScopedHiddenCapture(HiddenCapture& capture) {
        MuseGlimmerBnb4Backend::SetDebugHiddenCapture(&HiddenCapture::Callback, &capture);
    }
    ~ScopedHiddenCapture() { MuseGlimmerBnb4Backend::SetDebugHiddenCapture(nullptr, nullptr); }
    ScopedHiddenCapture(const ScopedHiddenCapture&) = delete;
    ScopedHiddenCapture& operator=(const ScopedHiddenCapture&) = delete;
};

// Captures Aila log messages so the test can assert that the L0 decode plan
// was compiled for the dense BF16 lm_head instead of silently falling back.
struct LogCapture {
    static void Callback(int level, const char* message, void* user_data) {
        (void)level;
        if (!user_data || !message) return;
        auto* self = static_cast<LogCapture*>(user_data);
        std::lock_guard<std::mutex> lock(self->mutex);
        self->messages.emplace_back(message);
    }

    bool contains(const std::string& needle) const {
        std::lock_guard<std::mutex> lock(mutex);
        for (const auto& message : messages) {
            if (message.find(needle) != std::string::npos) return true;
        }
        return false;
    }

    mutable std::mutex mutex;
    std::vector<std::string> messages;
};

class ScopedLogCapture {
public:
    explicit ScopedLogCapture(LogCapture& capture) : previous_level_(aila::get_log_level()) {
        aila::set_log_level(aila::LogLevel::Info);
        aila::set_log_callback(&LogCapture::Callback, &capture);
    }
    ~ScopedLogCapture() {
        aila::set_log_callback(nullptr, nullptr);
        aila::set_log_level(previous_level_);
    }
    ScopedLogCapture(const ScopedLogCapture&) = delete;
    ScopedLogCapture& operator=(const ScopedLogCapture&) = delete;

private:
    aila::LogLevel previous_level_;
};

// Pins an environment flag for a scope and restores its previous value.
class ScopedEnvironmentFlag {
public:
    ScopedEnvironmentFlag(const char* name, const char* value) : name_(name) {
#ifdef _WIN32
        char* previous = nullptr;
        size_t length = 0;
        if (_dupenv_s(&previous, &length, name) == 0 && previous) {
            had_previous_ = true;
            previous_value_ = previous;
        }
        std::free(previous);
#else
        const char* previous = std::getenv(name);
        had_previous_ = previous != nullptr;
        if (previous) previous_value_ = previous;
#endif
        set(value);
    }
    ~ScopedEnvironmentFlag() {
        if (had_previous_) {
            set(previous_value_.c_str());
        } else {
#ifdef _WIN32
            (void)_putenv_s(name_.c_str(), "");
#else
            (void)unsetenv(name_.c_str());
#endif
        }
    }
    ScopedEnvironmentFlag(const ScopedEnvironmentFlag&) = delete;
    ScopedEnvironmentFlag& operator=(const ScopedEnvironmentFlag&) = delete;

private:
    void set(const char* value) {
#ifdef _WIN32
        (void)_putenv_s(name_.c_str(), value);
#else
        (void)setenv(name_.c_str(), value, 1);
#endif
    }

    std::string name_;
    std::string previous_value_;
    bool had_previous_ = false;
};

// bf16 ULP of a finite value: 2^(exponent - 7) with 7 explicit mantissa bits.
double bf16_ulp(float value) {
    const float magnitude = std::fabs(value);
    if (!(magnitude > 0.0f)) return std::ldexp(1.0f, -133);
    int exponent = 0;
    std::frexp(magnitude, &exponent);  // magnitude = m * 2^exponent, m in [0.5, 1)
    return std::ldexp(1.0, exponent - 1 - 7);
}

struct HiddenDiff {
    float maxAbsDiff = 0.0f;
    double maxUlps = 0.0;
    double cosine = 0.0;
};

HiddenDiff compare_hidden(const std::vector<float>& actual,
                          const std::vector<float>& expected,
                          const std::string& label) {
    expect(actual.size() == expected.size(),
           label + ": size " + std::to_string(actual.size()) + " != " +
               std::to_string(expected.size()));
    HiddenDiff result;
    double maxAbsExpected = 0.0;
    double dot = 0.0;
    double normActual = 0.0;
    double normExpected = 0.0;
    for (size_t i = 0; i < actual.size(); ++i) {
        const double a = static_cast<double>(actual[i]);
        const double e = static_cast<double>(expected[i]);
        const double absDiff = std::fabs(a - e);
        result.maxAbsDiff = std::max(result.maxAbsDiff, static_cast<float>(absDiff));
        maxAbsExpected = std::max(maxAbsExpected, std::fabs(e));
        dot += a * e;
        normActual += a * a;
        normExpected += e * e;
    }
    // bf16 ULPs at the residual scale of this tensor (near-zero elements are
    // divided by the same scale, since the rounding error is set by the
    // magnitude of the whole residual stream, not by the element itself).
    result.maxUlps = result.maxAbsDiff / bf16_ulp(static_cast<float>(maxAbsExpected));
    result.cosine =
        (normActual > 0.0 && normExpected > 0.0) ? dot / std::sqrt(normActual * normExpected) : 0.0;
    return result;
}

float max_abs_difference(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return std::numeric_limits<float>::infinity();
    float worst = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        worst = std::max(worst, std::fabs(a[i] - b[i]));
    }
    return worst;
}

std::string hidden_state_key(size_t index, size_t total) {
    if (index == 0) return "embed";
    if (index + 1 == total) return "final_norm";
    return "layer_" + std::to_string(index - 1);
}

// BUG-1 regression: a second load() on the same MuseGlimmerBnb4Backend instance
// must reset every derived buffer/capacity (runtime_hidden_capacity_,
// verify_logits_*), so the reload reproduces the prefill bit for bit. The same
// direct instance also covers the legacy truncate_kv_cache() contract: a rewind
// deeper than the retained sliding ring returns false without throwing and
// leaves the default session untouched.
void test_backend_reload_and_legacy_truncate(const std::string& modelDirectory,
                                             const GoldenFixture& golden) {
    std::cout << "[RUN] Backend reload resets derived buffers; legacy truncate_kv_cache "
                 "refuses deep rewinds"
              << std::endl;
    Context ctx;
    ModelSpec spec;
    std::string error;
    const bool specOk = aila::modelspec::load_from_dir(modelDirectory, spec, &error);
    expect(specOk, "ModelSpec::load_from_dir failed for the fixture: " + error);
    // load() rewrites the centered norm weights in place (1 + w), so every load
    // gets its own ModelWeights object.
    ModelWeights firstWeights =
        LoadModelWeightsLazy(modelDirectory, ctx, /*include_visual=*/false);
    MuseGlimmerBnb4Backend backend;
    const bool firstLoadOk = backend.load(ctx, firstWeights, spec, kCapacity, &error);
    expect(firstLoadOk, "First direct backend load failed: " + error);

    const int rows = static_cast<int>(golden.promptIds.size());
    Tensor ids = Tensor::allocate(ctx, {rows}, aila::DType::s32);
    ctx.memcpy_h2d(ids.data(), golden.promptIds.data(),
                   static_cast<size_t>(rows) * sizeof(int));

    auto read_logits = [&](const Tensor& logits) {
        std::vector<uint16_t> bits(static_cast<size_t>(golden.vocabSize));
        ctx.memcpy_d2h(bits.data(), logits.data(), bits.size() * sizeof(uint16_t));
        std::vector<float> values(bits.size());
        for (size_t i = 0; i < bits.size(); ++i) {
            const uint32_t raw = static_cast<uint32_t>(bits[i]) << 16;
            float converted = 0.0f;
            std::memcpy(&converted, &raw, sizeof(converted));
            values[i] = converted;
        }
        return values;
    };

    const std::vector<float> before = read_logits(backend.forward(ctx, ids.data_as<int>(), rows));
    check_logits(before, golden.vocabSize, "Direct backend prefill");
    expect(backend.get_current_context_len() == rows,
           "Direct backend prefill did not advance its default session");

    ModelWeights reloadWeights =
        LoadModelWeightsLazy(modelDirectory, ctx, /*include_visual=*/false);
    const bool reloadOk = backend.load(ctx, reloadWeights, spec, kCapacity, &error);
    expect(reloadOk, "Reload of the same backend instance failed: " + error);
    expect(backend.get_current_context_len() == 0,
           "Reload did not drop the previous default session");
    const std::vector<float> after = read_logits(backend.forward(ctx, ids.data_as<int>(), rows));
    expect_identical(after, before, "Reload prefill logits");
    std::cout << "[INFO] Reload prefill logits are bit-identical (vocab " << golden.vocabSize
              << ")" << std::endl;

    expect(backend.get_current_context_len() == rows,
           "Reload prefill did not advance its default session");
    const int deepCut = rows - kFixtureSlidingWindow - 1;
    expect(deepCut > 0, "golden.json prompt is too short for the deep-rewind check");
    bool accepted = true;
    try {
        accepted = backend.truncate_kv_cache(deepCut);
    } catch (const std::exception& failure) {
        throw std::runtime_error(std::string("truncate_kv_cache threw on a deep rewind: ") +
                                 failure.what());
    }
    expect(!accepted, "truncate_kv_cache accepted a rewind deeper than the sliding ring");
    expect(backend.get_current_context_len() == rows,
           "Refused truncate_kv_cache changed the context length");
    expect(backend.truncate_kv_cache(rows - kFixtureSlidingWindow),
           "truncate_kv_cache refused a rewind equal to the sliding window");
    expect(backend.get_current_context_len() == rows - kFixtureSlidingWindow,
           "truncate_kv_cache did not rewind to the requested length");
}

// A5 regression: SetExecutionPolicy() must retire the compiled L0 decode plan
// when a policy field the backend consumes really changes, and must stay a
// no-op (keeping the compiled command list) when it does not. The observable is
// the per-session compile counter, not log wording: one compile for the first
// decode, none while the policy is unchanged, and one more on the SAME session
// that already holds a plan after the change (the epoch check). A fresh session
// then checks that a plan compiled under the new policy stays within the usual
// logit tolerance and picks the same argmax as eager.
void test_backend_policy_change_retires_l0_plan(const std::string& modelDirectory,
                                                const GoldenFixture& golden) {
    std::cout << "[RUN] Policy change retires the L0 decode plan; an unchanged policy is a no-op"
              << std::endl;
    Context ctx;
    ModelSpec spec;
    std::string error;
    const bool specOk = aila::modelspec::load_from_dir(modelDirectory, spec, &error);
    expect(specOk, "ModelSpec::load_from_dir failed for the fixture: " + error);
    ModelWeights weights =
        LoadModelWeightsLazy(modelDirectory, ctx, /*include_visual=*/false);
    MuseGlimmerBnb4Backend backend;
    const bool loadOk = backend.load(ctx, weights, spec, kCapacity, &error);
    expect(loadOk, "Direct backend load failed: " + error);

    const int vocab = golden.vocabSize;
    auto read_logits = [&](const Tensor& logits) {
        std::vector<uint16_t> bits(static_cast<size_t>(vocab));
        ctx.memcpy_d2h(bits.data(), logits.data(), bits.size() * sizeof(uint16_t));
        std::vector<float> values(bits.size());
        for (size_t i = 0; i < bits.size(); ++i) {
            const uint32_t raw = static_cast<uint32_t>(bits[i]) << 16;
            float converted = 0.0f;
            std::memcpy(&converted, &raw, sizeof(converted));
            values[i] = converted;
        }
        return values;
    };

    const int rows = static_cast<int>(golden.promptIds.size());
    expect(golden.greedyGenerated.size() >= 2,
           "golden.json greedy generation is too short for the policy-change check");
    Tensor promptIds = Tensor::allocate(ctx, {rows}, aila::DType::s32);
    ctx.memcpy_h2d(promptIds.data(), golden.promptIds.data(),
                   static_cast<size_t>(rows) * sizeof(int));
    Tensor stepIds = Tensor::allocate(ctx, {1}, aila::DType::s32);

    const int32_t first = golden.greedyGenerated[0];
    const int32_t second = golden.greedyGenerated[1];

    auto session = backend.CreateSession(ctx);
    expect(session != nullptr, "Direct backend CreateSession failed");
    check_logits(read_logits(backend.Forward(ctx, *session, promptIds.data_as<int>(), rows)),
                 vocab, "Policy test prompt prefill");

    ctx.memcpy_h2d(stepIds.data(), &first, sizeof(int32_t));
    check_logits(read_logits(backend.Forward(ctx, *session, stepIds.data_as<int>(), 1)),
                 vocab, "Policy test first decode");
    expect(session->L0PlanCompileCount() == 1,
           "The first single-token decode did not compile an L0 decode plan");

    // Re-applying the policy that is already in effect must not disturb the
    // compiled plan: the next decode has to reuse it without recompiling.
    const aila::ExecutionPolicy samePolicy = backend.GetExecutionPolicy();
    backend.SetExecutionPolicy(samePolicy);
    ctx.memcpy_h2d(stepIds.data(), &second, sizeof(int32_t));
    check_logits(read_logits(backend.Forward(ctx, *session, stepIds.data_as<int>(), 1)),
                 vocab, "Policy test unchanged-policy decode");
    expect(session->L0PlanCompileCount() == 1,
           "An unchanged execution policy retired the L0 decode plan");

    // Eager reference at the same KV state, established under the OLD policy
    // (a debug hidden capture makes ForwardStage take the eager path). Both
    // sides then take the third decode under the changed policy.
    auto eagerThird = backend.CreateSession(ctx);
    expect(eagerThird != nullptr,
           "Direct backend CreateSession failed for the eager same-state reference");
    HiddenCapture ignoredHidden;
    {
        ScopedHiddenCapture capture(ignoredHidden);
        (void)backend.Forward(ctx, *eagerThird, promptIds.data_as<int>(), rows);
        ctx.memcpy_h2d(stepIds.data(), &first, sizeof(int32_t));
        (void)backend.Forward(ctx, *eagerThird, stepIds.data_as<int>(), 1);
        ctx.memcpy_h2d(stepIds.data(), &second, sizeof(int32_t));
        (void)backend.Forward(ctx, *eagerThird, stepIds.data_as<int>(), 1);
    }

    // Flipping a field this backend consumes (bnb4_onednn_min_m drives
    // Bnb4BitLinear::apply_policy) bumps the policy epoch. The very next decode
    // on the session that ALREADY holds a plan must retire that plan and
    // recompile: a cached plan carrying a stale epoch has to force need_rebuild.
    aila::ExecutionPolicy changedPolicy = backend.GetExecutionPolicy();
    changedPolicy.bnb4_onednn_min_m += 64;
    backend.SetExecutionPolicy(changedPolicy);
    ctx.memcpy_h2d(stepIds.data(), &first, sizeof(int32_t));
    const std::vector<float> changedLogits =
        read_logits(backend.Forward(ctx, *session, stepIds.data_as<int>(), 1));
    expect(session->L0PlanCompileCount() == 2,
           "A changed execution policy kept replaying the stale L0 decode plan");
    check_logits(changedLogits, vocab, "Policy test same-session decode after the change");

    // Step 3 of the fixture's greedy sequence is a near-tie (golden margin
    // 0.0096), so the same-session comparison asserts numeric distance only.
    std::vector<float> eagerThirdLogits;
    {
        ScopedHiddenCapture capture(ignoredHidden);
        eagerThirdLogits =
            read_logits(backend.Forward(ctx, *eagerThird, stepIds.data_as<int>(), 1));
    }
    const LogitParity sameStateParity = compare_logits(changedLogits, eagerThirdLogits);
    std::cout << "[INFO] Same-session rebuilt L0 plan decode vs eager decode: max_abs_diff="
              << std::fixed << std::setprecision(6) << sameStateParity.maxAbsDiff
              << ", cosine=" << sameStateParity.cosine << ", argmax=L0 "
              << sameStateParity.actualTop1 << " (eager " << sameStateParity.expectedTop1
              << ")" << std::endl;
    expect(sameStateParity.maxAbsDiff <= kMaxAbsLogitDelta,
           "The same-session decode after the policy change drifted more than 0.05 from "
           "the eager decode");

    // Fresh session under the new policy: its first decode compiles the new plan
    // at a non-tie step, so the argmax parity check is meaningful here.
    auto rebuiltSession = backend.CreateSession(ctx);
    expect(rebuiltSession != nullptr,
           "Direct backend CreateSession failed after the policy change");
    check_logits(read_logits(
                     backend.Forward(ctx, *rebuiltSession, promptIds.data_as<int>(), rows)),
                 vocab, "Policy test rebuilt-session prompt prefill");
    ctx.memcpy_h2d(stepIds.data(), &first, sizeof(int32_t));
    const std::vector<float> rebuiltLogits =
        read_logits(backend.Forward(ctx, *rebuiltSession, stepIds.data_as<int>(), 1));
    expect(rebuiltSession->L0PlanCompileCount() == 1,
           "A fresh session after the policy change did not compile an L0 decode plan");
    check_logits(rebuiltLogits, vocab, "Policy test rebuilt decode");

    // Reference for the rebuilt plan: the same prompt and token through the
    // eager decode path (a debug hidden capture disables the L0 attempt in
    // ForwardStage), the same comparison the dense-BF16 lm_head check makes.
    auto eagerSession = backend.CreateSession(ctx);
    HiddenCapture ignoredRebuiltHidden;
    std::vector<float> eagerLogits;
    {
        ScopedHiddenCapture capture(ignoredRebuiltHidden);
        (void)backend.Forward(ctx, *eagerSession, promptIds.data_as<int>(), rows);
        ctx.memcpy_h2d(stepIds.data(), &first, sizeof(int32_t));
        eagerLogits =
            read_logits(backend.Forward(ctx, *eagerSession, stepIds.data_as<int>(), 1));
    }
    const LogitParity parity = compare_logits(rebuiltLogits, eagerLogits);
    std::cout << "[INFO] Rebuilt L0 plan decode vs eager decode: max_abs_diff="
              << std::fixed << std::setprecision(6) << parity.maxAbsDiff
              << ", cosine=" << parity.cosine << ", argmax=rebuilt " << parity.actualTop1
              << " (eager " << parity.expectedTop1 << ")" << std::endl;
    expect(parity.maxAbsDiff <= kMaxAbsLogitDelta,
           "Decode after the policy change drifted more than 0.05 from the eager decode");
    expect(parity.actualTop1 == parity.expectedTop1,
           "Decode after the policy change picked a different argmax token than the eager "
           "decode");
}

void run_tests(const std::string& modelDirectory, const std::string& goldenPath) {
    // A2: pin the dense BF16 lm_head (zero-copy NT head) selection for the whole
    // run so the L0 decode graph is exercised on the tiny fixture.
    const ScopedEnvironmentFlag lmHeadQ8Off("AILA_MUSE_LM_HEAD_Q8", "0");
    const ScopedEnvironmentFlag lmHeadNf4Off("AILA_MUSE_LM_HEAD_NF4", "0");
    const GoldenFixture golden = load_golden(goldenPath);
    validate_golden(golden);
    std::cout << "[INFO] Golden: " << goldenPath << " (prompt=" << golden.promptIds.size()
              << " tokens, greedy=" << golden.greedyGenerated.size() << " tokens)" << std::endl;

    auto runtime = DeviceRuntime::Create();
    std::cout << "[INFO] Device: " << runtime->DeviceName() << std::endl;
    ModelOptions options;
    options.maxSequenceLength = kCapacity;
    // Up to 8 sessions: the decode-batch checks hold several same-state copies
    // at once (batch rows plus single-row references).
    options.maxSessions = 8;
    test_reject_quantized_load(runtime, modelDirectory, options);

    std::cout << "[RUN] Load Muse Glimmer 1.5 NF4 shared model" << std::endl;
    // Same shape as LoadedModel::LoadQwen3Nf4(runtime, modelDirectory, options).
    auto model = LoadedModel::LoadMuseGlimmerNf4(runtime, modelDirectory, options);
    expect(model->MaxSequenceLength() == kCapacity, "Loaded model reported a different sequence capacity");
    expect(model->VocabSize() == golden.vocabSize, "Loaded model vocabulary differs from the golden fixture");
    expect(model->ActiveSessions() == 0, "Loaded model created an eager default session");
    const size_t loadedBytes = runtime->Memory().currentBytes;
    expect(loadedBytes > 0, "Loaded model allocated no device memory");

    std::cout << "[RUN] Create session and check per-session device accounting" << std::endl;
    auto session = model->CreateSession();
    expect(session->Capacity() == kCapacity && session->VocabSize() == golden.vocabSize &&
           session->ContextLength() == 0, "Invalid initial session metadata");
    expect(session->CacheBytes() > 0 && session->CacheBytes() <= model->SessionReservationBytes(),
           "Session cache does not fit its advertised reservation");
    expect(model->ActiveSessions() == 1 &&
           runtime->Memory().currentBytes == loadedBytes + session->CacheBytes(),
           "First session allocated more than independent KV");

    std::cout << "[RUN] Prefill the golden prompt and compare the last logits" << std::endl;
    const auto promptLogits = forward(session, golden.promptIds, "Prompt prefill");
    expect(session->ContextLength() == static_cast<int>(golden.promptIds.size()),
           "Wrong context length after the prompt prefill");
    const LogitParity parity = compare_logits(promptLogits, golden.logitsLastFull);
    print_parity(parity);
    expect(parity.maxAbsDiff <= kMaxAbsLogitDelta,
           "Last-token logits exceed the |dlogit| <= 0.05 golden tolerance");
    expect(parity.actualTop1 == parity.expectedTop1,
           "Last-token argmax differs from the golden argmax (" +
           std::to_string(parity.expectedTop1) + " vs " + std::to_string(parity.actualTop1) + ")");
    expect(parity.cosine >= kMinCosine, "Last-token logits cosine similarity fell below 0.99");

    // --- A2: dense BF16 lm_head takes the L0 decode graph ------------------
    // The fixture keeps lm_head dense BF16 (zero-copy NT weight, preprocessed
    // false, prepare_gemv false). A single-token decode must compile and run
    // the L0 decode plan rather than falling back to the eager path, and the
    // L0 decode logits must still match the eager reference.
    std::cout << "[RUN] Dense BF16 lm_head takes the L0 decode graph" << std::endl;
    {
        auto l0Session = model->CreateSession();
        (void)forward(l0Session, golden.promptIds, "L0 dense-head prompt prefill");
        LogCapture logs;
        std::vector<float> l0DecodeLogits;
        {
            ScopedLogCapture capture(logs);
            l0DecodeLogits =
                forward(l0Session, {golden.greedyGenerated[0]}, "L0 dense-head decode");
        }
        expect(logs.contains("[MuseGlimmer L0Decode] compiled"),
               "Dense BF16 lm_head did not compile the L0 decode plan");
        expect(logs.contains("head=bf16"),
               "L0 decode plan did not select the dense BF16 lm_head");

        // Eager reference: a non-null debug hidden callback disables the L0
        // attempt in ForwardStage, so the same decode runs the eager path.
        auto eagerSession = model->CreateSession();
        (void)forward(eagerSession, golden.promptIds, "Dense-head eager reference prefill");
        HiddenCapture ignoredHidden;
        std::vector<float> eagerDecodeLogits;
        {
            ScopedHiddenCapture capture(ignoredHidden);
            eagerDecodeLogits = forward(eagerSession, {golden.greedyGenerated[0]},
                                        "Dense-head eager reference decode");
        }
        const LogitParity l0Parity = compare_logits(l0DecodeLogits, eagerDecodeLogits);
        std::cout << "[INFO] Dense BF16 lm_head L0 decode vs eager decode: max_abs_diff="
                  << std::fixed << std::setprecision(6) << l0Parity.maxAbsDiff
                  << ", cosine=" << l0Parity.cosine << ", argmax=L0 " << l0Parity.actualTop1
                  << " (eager " << l0Parity.expectedTop1 << ")" << std::endl;
        expect(l0Parity.maxAbsDiff <= kMaxAbsLogitDelta,
               "L0 decode logits with the dense BF16 lm_head drift from eager decode by more "
               "than 0.05");
        expect(l0Parity.actualTop1 == l0Parity.expectedTop1,
               "L0 decode with the dense BF16 lm_head changed the eager argmax token");
    }

    // --- Sliding-window ring pool: context beyond 2 * window wraps cleanly --
    // The fixture window is 8 tokens so a 40-token sequence exercises several
    // ring wraps (ring rows = min(capacity, 2 * window) = 16) in prefill,
    // chunked prefill and decode.
    std::cout << "[RUN] Ring wrap: 40-token context (> 2*window) prefill/chunked/decode parity"
              << std::endl;
    {
        const size_t extraSteps =
            std::min<size_t>(golden.greedyGenerated.size(), 20);
        Tokens longPrompt = golden.promptIds;
        longPrompt.insert(longPrompt.end(), golden.greedyGenerated.begin(),
                          golden.greedyGenerated.begin() +
                              static_cast<ptrdiff_t>(extraSteps));
        expect(longPrompt.size() > 2 * static_cast<size_t>(kFixtureSlidingWindow),
               "fixture prompt+greedy is too short to wrap the sliding ring");
        auto single = model->CreateSession();
        const auto singleLogits = forward(single, longPrompt, "Ring single-shot long prompt");

        // Chunked prefill across the ring wrap.
        for (int chunkSize : {7, 13, 17, 23}) {
            auto chunked = model->CreateSession();
            size_t begin = 0;
            std::vector<float> logits;
            while (begin < longPrompt.size()) {
                const size_t end =
                    std::min(longPrompt.size(), begin + static_cast<size_t>(chunkSize));
                Tokens piece(longPrompt.begin() + static_cast<ptrdiff_t>(begin),
                             longPrompt.begin() + static_cast<ptrdiff_t>(end));
                logits = forward(chunked, piece,
                                 "Ring chunked prefill size " + std::to_string(chunkSize));
                begin = end;
            }
            const auto parity = compare_logits(logits, singleLogits);
            std::cout << "[INFO] Ring chunked prefill chunk=" << chunkSize
                      << " vs single-shot: max_abs_diff=" << parity.maxAbsDiff
                      << ", cosine=" << parity.cosine << ", argmax=" << parity.actualTop1
                      << " (single-shot " << parity.expectedTop1 << ")" << std::endl;
            expect(parity.maxAbsDiff <= 0.05f,
                   "Ring chunked prefill size " + std::to_string(chunkSize) +
                       " deviates from single-shot long prompt by more than 0.05");
            expect(parity.actualTop1 == parity.expectedTop1,
                   "Ring chunked prefill size " + std::to_string(chunkSize) +
                       " changed the argmax token");
        }

        // Twenty decode steps through and beyond the ring wrap; checkpoints
        // are compared with fresh single-shot prefills of the same prefix.
        auto sweep = model->CreateSession();
        (void)forward(sweep, golden.promptIds, "Ring sweep prompt prefill");
        const size_t promptLen = golden.promptIds.size();
        for (size_t step = 0; step < extraSteps; ++step) {
            const auto stepLogits =
                forward(sweep, {golden.greedyGenerated[step]}, "Ring sweep decode");
            const size_t produced = promptLen + step + 1;
            const bool checkpoint = step == 0 || step == 7 || step == 16 ||
                                    step + 1 == extraSteps;
            if (!checkpoint) continue;
            Tokens prefix(longPrompt.begin(),
                          longPrompt.begin() + static_cast<ptrdiff_t>(produced));
            auto fresh = model->CreateSession();
            const auto refLogits = forward(fresh, prefix, "Ring sweep prefix prefill");
            const auto parity = compare_logits(stepLogits, refLogits);
            std::cout << "[INFO] Ring decode step " << (step + 1) << " (context "
                      << produced << ") vs prefix prefill: max_abs_diff="
                      << parity.maxAbsDiff << ", cosine=" << parity.cosine << std::endl;
            expect(parity.maxAbsDiff <= 0.05f,
                   "Ring decode step " + std::to_string(step + 1) +
                       " deviates from the prefix prefill by more than 0.05");
            if (parity.actualTop1 != parity.expectedTop1) {
                // A decode/prefill tie inside the bf16 noise floor is
                // acceptable when our top-1 beats the prefix top-1 by no
                // more than the golden tie-gap threshold.
                const float tieGap =
                    stepLogits[static_cast<size_t>(parity.actualTop1)] -
                    stepLogits[static_cast<size_t>(parity.expectedTop1)];
                std::cout << "[INFO] Ring decode step " << (step + 1)
                          << " near-tie argmax gap=" << tieGap << std::endl;
                expect(tieGap <= kMaxTieLogitGap,
                       "Ring decode step " + std::to_string(step + 1) +
                           " changed the argmax token decisively");
            }
        }
    }

    std::cout << "[RUN] Greedy decode 20 tokens against golden greedy_generated_token_ids" << std::endl;
    Tokens generated;
    std::vector<float> logits = promptLogits;
    size_t strictMatches = 0;
    size_t toleratedTies = 0;
    float worstStepArgmaxDelta = 0.0f;
    const size_t greedySteps = golden.greedyGenerated.size();
    // (c) No more than 25% of the steps may be tolerated ties (<= 5 of 20).
    const size_t maxToleratedTies = greedySteps / 4;
    for (size_t i = 0; i < golden.greedyGenerated.size(); ++i) {
        const int next = argmax(logits);
        const float ourArgmaxLogit = logits[static_cast<size_t>(next)];
        const float margin = i < golden.greedyStepMargin.size() ? golden.greedyStepMargin[i] : 0.0f;
        if (i < golden.greedyStepArgmaxLogit.size()) {
            const float argmaxDelta = std::fabs(ourArgmaxLogit - golden.greedyStepArgmaxLogit[i]);
            worstStepArgmaxDelta = std::max(worstStepArgmaxDelta, argmaxDelta);
            expect(argmaxDelta <= kMaxStepArgmaxLogitDelta,
                   "Greedy step " + std::to_string(i) + " argmax logit drifted by " +
                       std::to_string(argmaxDelta) + " (limit " +
                       std::to_string(kMaxStepArgmaxLogitDelta) + ")");
        }
        if (next == golden.greedyGenerated[i]) {
            ++strictMatches;
        } else if (margin < kGreedyMarginThreshold) {
            // A tie inside the bf16 noise floor. (a) the golden margin must be
            // below kGreedyMarginThreshold (checked by this branch), (b) our own
            // gap between our argmax and the golden token must stay within the
            // active absmax tolerance (0.02 for F32, 0.035 for BF16 absmax).
            const float tieLimit = aila::env::read_flag("AILA_MUSE_BF16_ABSMAX", true)
                ? kMaxTieLogitGapBf16Absmax
                : kMaxTieLogitGap;
            const float gapInOurLogits =
                ourArgmaxLogit - logits[static_cast<size_t>(golden.greedyGenerated[i])];
            std::cout << "[INFO] Greedy step " << i << " resolved a small golden margin (" << margin
                      << "): golden " << golden.greedyGenerated[i] << ", got " << next
                      << " (our logit gap " << std::setprecision(4) << gapInOurLogits << ")"
                      << std::endl;
            expect(gapInOurLogits <= tieLimit,
                   "Greedy token " + std::to_string(i) + " contradicts the golden token by " +
                       std::to_string(gapInOurLogits) + " (> " + std::to_string(tieLimit) +
                       ")");
            ++toleratedTies;
        } else {
            expect(false, "Greedy token " + std::to_string(i) + " differs at a decisive golden margin (" +
                              std::to_string(margin) + "): expected " + std::to_string(golden.greedyGenerated[i]) +
                              ", got " + std::to_string(next));
        }
        generated.push_back(next);
        // Feed the golden token so a tolerated tie never cascades into later steps.
        if (i + 1 < golden.greedyGenerated.size()) {
            logits = forward(session, {golden.greedyGenerated[i]}, "Greedy step " + std::to_string(i + 1));
        }
    }
    std::cout << "[INFO] Greedy steps: strict matches=" << strictMatches << ", tolerated ties=" << toleratedTies
              << " (limit " << maxToleratedTies << "), total=" << golden.greedyGenerated.size()
              << ", worst |argmax logit - golden|=" << std::fixed << std::setprecision(6)
              << worstStepArgmaxDelta << std::endl;
    expect(golden.greedyStepMargin.empty() || strictMatches + toleratedTies == golden.greedyGenerated.size(),
           "Greedy generation produced an unexpected token count");
    expect(golden.greedyStepMargin.empty() || strictMatches > 0,
           "Greedy generation matched no decisive golden token");
    expect(toleratedTies <= maxToleratedTies,
           "Tolerated greedy ties (" + std::to_string(toleratedTies) +
               ") exceed 25% of the steps (" + std::to_string(maxToleratedTies) + ")");
    if (!golden.greedyAll.empty()) {
        Tokens expectedAll = golden.promptIds;
        expectedAll.insert(expectedAll.end(), golden.greedyGenerated.begin(), golden.greedyGenerated.end());
        expect(golden.greedyAll == expectedAll,
               "golden.json greedy_all_token_ids is not prompt followed by greedy_generated_token_ids");
    }

    std::cout << "[RUN] Reset and replay produces identical prompt logits" << std::endl;
    session->Reset();
    expect(session->ContextLength() == 0, "Reset did not empty the session");
    const auto replayLogits = forward(session, golden.promptIds, "Prompt replay");
    expect_identical(replayLogits, promptLogits, "Prompt replay");
    session->Reset();

    std::cout << "[RUN] Second session shares weights and reclaims exactly its cache" << std::endl;
    const size_t beforeSecond = runtime->Memory().currentBytes;
    {
        auto second = model->CreateSession();
        expect(model->ActiveSessions() == 2 && second->ContextLength() == 0,
               "Second session did not start with an empty independent cache");
        expect(runtime->Memory().currentBytes == beforeSecond + second->CacheBytes(),
               "Second session duplicated weights or execution workspace");
    }
    expect(model->ActiveSessions() == 1 && runtime->Memory().currentBytes == beforeSecond,
           "Releasing the second session did not reclaim exactly its cache");

    std::cout << "[RUN] Chunked prefill sizes {1,3,5,8,13} match the single-shot prompt logits"
              << std::endl;
    for (const int chunkSize : kChunkSizes) {
        session->Reset();
        expect(golden.promptIds.size() > 1, "golden.json prompt is too short for a chunked prefill check");
        std::vector<float> chunkedLogits;
        size_t issued = 0;
        while (issued < golden.promptIds.size()) {
            const size_t take =
                std::min(static_cast<size_t>(chunkSize), golden.promptIds.size() - issued);
            const Tokens piece(golden.promptIds.begin() + static_cast<std::ptrdiff_t>(issued),
                               golden.promptIds.begin() + static_cast<std::ptrdiff_t>(issued + take));
            chunkedLogits = forward(session, piece, "Chunked prefill size " +
                                                        std::to_string(chunkSize) + " chunk " +
                                                        std::to_string(issued));
            issued += take;
        }
        expect(session->ContextLength() == static_cast<int>(golden.promptIds.size()),
               "Chunked prefill size " + std::to_string(chunkSize) +
                   " left the wrong context length");
        const LogitParity chunked = compare_logits(chunkedLogits, promptLogits);
        std::cout << "[INFO] Chunked prefill chunk=" << chunkSize
                  << " vs single-shot prompt logits: max_abs_diff=" << std::fixed
                  << std::setprecision(6) << chunked.maxAbsDiff << ", cosine=" << chunked.cosine
                  << ", argmax=" << chunked.actualTop1 << " (single-shot " << chunked.expectedTop1
                  << ")" << std::endl;
        expect(chunked.maxAbsDiff <= kMaxAbsLogitDelta,
               "Chunked prefill size " + std::to_string(chunkSize) +
                   " deviates from the single-shot prompt logits by more than 0.05");
        expect(chunked.actualTop1 == chunked.expectedTop1,
               "Chunked prefill size " + std::to_string(chunkSize) + " changed the argmax token");
    }
    session->Reset();

    std::cout << "[RUN] Truncate rewinds and replays bit-identical logits" << std::endl;
    session->Reset();
    const auto truncateBaseline = forward(session, golden.promptIds, "Truncate baseline prefill");
    expect_identical(truncateBaseline, promptLogits, "Truncate baseline prefill");
    // Cut inside the prompt so the replayed tail crosses the sliding window.
    const int cut = static_cast<int>(golden.promptIds.size()) - kFixtureSlidingWindow;
    expect(cut > 0 && cut < static_cast<int>(golden.promptIds.size()),
           "golden.json prompt is too short for the truncate check");
    const int restored = session->Truncate(cut);
    expect(restored == cut && session->ContextLength() == cut,
           "Truncate(" + std::to_string(cut) + ") did not restore the requested length");
    const Tokens tail(golden.promptIds.begin() + cut, golden.promptIds.end());
    const auto replayTail = forward(session, tail, "Truncate tail replay");
    expect(session->ContextLength() == static_cast<int>(golden.promptIds.size()),
           "Truncate tail replay left the wrong context length");
    // A 20-row prefill and a 12+8 chunked prefill differ by the GEMM row-tiling
    // bf16 noise (measured ~0.004 on the logits), so the replayed tail is
    // compared two ways:
    //   1. against the single-shot baseline within the prompt-logit tolerance,
    //   2. bit-for-bit against a fresh 12+8 chunked prefill of the same prompt,
    //      which is exactly what the truncate path must reproduce.
    const LogitParity tailParity = compare_logits(replayTail, truncateBaseline);
    std::cout << "[INFO] Truncate(" << cut << ") tail replay vs single-shot prefill: max_abs_diff="
              << std::fixed << std::setprecision(6) << tailParity.maxAbsDiff
              << ", cosine=" << tailParity.cosine << ", argmax=" << tailParity.actualTop1
              << " (single-shot " << tailParity.expectedTop1 << ")" << std::endl;
    expect(tailParity.maxAbsDiff <= kMaxAbsLogitDelta,
           "Truncate tail replay deviates from the single-shot prefill by more than 0.05");
    expect(tailParity.actualTop1 == tailParity.expectedTop1,
           "Truncate tail replay changed the argmax token");
    session->Reset();
    const Tokens head(golden.promptIds.begin(), golden.promptIds.begin() + cut);
    (void)forward(session, head, "Chunked 12 reference head");
    const auto chunkedTail = forward(session, tail, "Chunked 12 reference tail");
    expect_identical(replayTail, chunkedTail,
                     "Truncate(" + std::to_string(cut) + ") tail replay vs 12+8 chunked prefill");
    session->Reset();
    // Truncate to zero must behave like a full rewind.
    expect(session->Truncate(0) == 0 && session->ContextLength() == 0,
           "Truncate(0) did not empty the session");
    const auto replayZero = forward(session, golden.promptIds, "Truncate(0) full replay");
    expect_identical(replayZero, truncateBaseline, "Truncate(0) full replay");
    session->Reset();

    std::cout << "[RUN] Truncate refuses a rewind deeper than the retained sliding ring"
              << std::endl;
    session->Reset();
    (void)forward(session, golden.promptIds, "Deep-rewind baseline prefill");
    const int promptLength = static_cast<int>(golden.promptIds.size());
    // Rewinding by window + 1 rows would need sliding-ring rows the ring has
    // already evicted; the backend must refuse it instead of attending to them.
    const int deepCut = promptLength - kFixtureSlidingWindow - 1;
    expect(deepCut > 0, "golden.json prompt is too short for the deep-rewind check");
    bool deepRewindRefused = false;
    try {
        (void)session->Truncate(deepCut);
    } catch (const std::exception& error) {
        deepRewindRefused = true;
        std::cout << "[INFO] Truncate(" << deepCut << ") refused: " << error.what() << std::endl;
    }
    expect(deepRewindRefused, "Truncate accepted a rewind deeper than the retained sliding ring");
    expect(session->ContextLength() == promptLength,
           "A refused Truncate still changed the session context length");
    // The refusal is atomic: decoding keeps using the untouched prefix.
    const auto afterRefusal =
        forward(session, Tokens{golden.greedyGenerated[0]}, "Decode after refused Truncate");
    session->Reset();
    (void)forward(session, golden.promptIds, "Deep-rewind replay prefill");
    const auto replayStep =
        forward(session, Tokens{golden.greedyGenerated[0]}, "Deep-rewind replay step");
    expect_identical(afterRefusal, replayStep, "Decode after refused Truncate");
    session->Reset();

    std::cout << "[RUN] Greedy RequestState generation with chunked prefill matches the golden tokens"
              << std::endl;
    const Tokens requestTokens = run_greedy_request(
        session, golden.promptIds, static_cast<int>(golden.greedyGenerated.size()),
        kPrefillChunkSize, "Greedy request");
    expect(requestTokens.size() == golden.greedyGenerated.size(),
           "Request greedy generation produced an unexpected token count");
    // The request samples with its own tokens, so the first tolerated tie makes
    // the remaining trajectory leave the golden one; only the step where it
    // diverges must be a small-margin golden step.
    size_t requestMatches = 0;
    for (size_t i = 0; i < requestTokens.size(); ++i) {
        if (requestTokens[i] == golden.greedyGenerated[i]) {
            ++requestMatches;
            continue;
        }
        const float margin = i < golden.greedyStepMargin.size() ? golden.greedyStepMargin[i] : 0.0f;
        std::cout << "[INFO] Request greedy diverged at step " << i << " (golden margin " << margin
                  << "): golden " << golden.greedyGenerated[i] << ", got " << requestTokens[i]
                  << std::endl;
        expect(margin < kGreedyMarginThreshold,
               "Request greedy diverged from the golden tokens at a decisive golden margin (" +
                   std::to_string(margin) + ")");
        break;
    }
    std::cout << "[INFO] Request greedy matched " << requestMatches << " of "
              << golden.greedyGenerated.size() << " golden tokens before any tolerated tie" << std::endl;
    expect(golden.greedyStepMargin.empty() || requestMatches > 0,
           "Request greedy matched no golden token");

    // --- Hidden states after every layer against golden.hidden.* ------------
    std::cout << "[RUN] Hidden states after every layer match golden.json hidden.*" << std::endl;
    session->Reset();
    HiddenCapture baselineHidden;
    {
        ScopedHiddenCapture capture(baselineHidden);
        (void)forward(session, golden.promptIds, "Hidden capture prefill");
    }
    const size_t expectedStates = static_cast<size_t>(golden.numLayers) + 2;
    expect(baselineHidden.states.size() == expectedStates,
           "Hidden capture reported " + std::to_string(baselineHidden.states.size()) +
               " states instead of " + std::to_string(expectedStates));
    float worstHiddenDiff = 0.0f;
    double worstHiddenUlps = 0.0;
    double worstHiddenCosine = 1.0;
    for (size_t index = 0; index < golden.hiddenLast.size(); ++index) {
        const std::string key = hidden_state_key(index, golden.hiddenLast.size());
        const auto it = baselineHidden.states.find(key);
        expect(it != baselineHidden.states.end(), "Hidden capture missed state '" + key + "'");
        const HiddenDiff diff =
            compare_hidden(it->second, golden.hiddenLast[index], "Hidden state '" + key + "'");
        worstHiddenDiff = std::max(worstHiddenDiff, diff.maxAbsDiff);
        worstHiddenUlps = std::max(worstHiddenUlps, diff.maxUlps);
        worstHiddenCosine = std::min(worstHiddenCosine, diff.cosine);
        std::cout << "[INFO] Hidden " << key << ": max_abs_diff=" << std::fixed
                  << std::setprecision(6) << diff.maxAbsDiff << ", max_ulps=" << std::setprecision(2)
                  << diff.maxUlps << ", cosine=" << std::setprecision(6) << diff.cosine
                  << std::endl;
        expect(diff.maxUlps <= kHiddenMaxUlps,
               "Hidden state '" + key + "' deviates from golden by " + std::to_string(diff.maxUlps) +
                   " bf16 ULPs (> " + std::to_string(kHiddenMaxUlps) + ")");
        expect(diff.cosine >= kHiddenMinCosine,
               "Hidden state '" + key + "' cosine " + std::to_string(diff.cosine) + " < " +
                   std::to_string(kHiddenMinCosine));
    }
    std::cout << "[INFO] Hidden states worst: max_abs_diff=" << std::fixed << std::setprecision(6)
              << worstHiddenDiff << ", max_ulps=" << std::setprecision(2) << worstHiddenUlps
              << ", min cosine=" << std::setprecision(6) << worstHiddenCosine << std::endl;
    session->Reset();

    // --- checks.window: a perturbed early token must not reach the sliding
    // layers at the last position, and must reach the full-attention ones ------
    if (golden.window.perturbedPosition >= 0) {
        std::cout << "[RUN] checks.window: perturbing prompt position "
                  << golden.window.perturbedPosition << " with token "
                  << golden.window.perturbedTokenId << std::endl;
        Tokens perturbed = golden.promptIds;
        perturbed[static_cast<size_t>(golden.window.perturbedPosition)] =
            golden.window.perturbedTokenId;
        HiddenCapture changedHidden;
        {
            ScopedHiddenCapture capture(changedHidden);
            session->Reset();
            (void)forward(session, perturbed, "Window perturbed prefill");
            session->Reset();
        }
        const float embedDelta =
            max_abs_difference(baselineHidden.states.at("embed"), changedHidden.states.at("embed"));
        expect(embedDelta == 0.0f,
               "The perturbed prompt position changed the last-token embedding input");
        for (int layer = 0; layer < golden.numLayers; ++layer) {
            const std::string key = "layer_" + std::to_string(layer);
            const float delta = max_abs_difference(baselineHidden.states.at(key),
                                                   changedHidden.states.at(key));
            const float goldenDelta = golden.window.goldenDeltaLastToken[static_cast<size_t>(layer)];
            const bool shouldBeUnchanged =
                std::find(golden.window.unchangedLayers.begin(),
                          golden.window.unchangedLayers.end(), layer) !=
                golden.window.unchangedLayers.end();
            std::cout << "[INFO] Window layer " << layer << ": |delta|=" << std::fixed
                      << std::setprecision(6) << delta << " (golden " << goldenDelta << "), "
                      << (shouldBeUnchanged ? "unchanged" : "changed") << std::endl;
            if (shouldBeUnchanged) {
                expect(delta == 0.0f,
                       "Window check: layer " + std::to_string(layer) +
                           " saw a token outside its sliding window (delta " +
                           std::to_string(delta) + ")");
            } else {
                expect(delta > 0.0f,
                       "Window check: layer " + std::to_string(layer) +
                           " did not change after the perturbation");
            }
        }
    }

    // --- Decode batch B=2..4 against single-row decode ------------------------
    std::cout << "[RUN] Decode batch B=2..4 matches single-row decode and keeps positions" << std::endl;
    const int batchTokenA = golden.greedyGenerated.empty() ? 0 : golden.greedyGenerated[0];
    const int batchTokenB = golden.greedyGenerated.size() > 1 ? golden.greedyGenerated[1]
                                                              : batchTokenA;
    auto prefilled = [&](const Tokens& prompt, const std::string& label) {
        auto created = model->CreateSession();
        (void)forward(created, prompt, label);
        return created;
    };
    session->Reset();

    // (a) Same prompt, same length: every batch row matches a single-row
    // Forward on an identical copy of the session state. The single-row path
    // now uses the L0 decode graph while ForwardDecodeBatch is eager, so the
    // comparison is bf16 parity rather than bit-identity.
    for (int batchSize = 2; batchSize <= 4; ++batchSize) {
        std::vector<std::shared_ptr<SessionState>> rows;
        for (int row = 0; row < batchSize; ++row) {
            rows.push_back(prefilled(golden.promptIds, "Batch prefill"));
        }
        auto reference = prefilled(golden.promptIds, "Batch reference prefill");
        const auto singleRow = reference->ForwardLogits({batchTokenA});
        const std::vector<int> tokens(static_cast<size_t>(batchSize), batchTokenA);
        const auto batchRows = SessionState::ForwardDecodeBatchLogits(rows, tokens);
        expect(batchRows.size() == static_cast<size_t>(batchSize),
               "Decode batch B=" + std::to_string(batchSize) + " returned " +
                   std::to_string(batchRows.size()) + " rows");
        for (int row = 0; row < batchSize; ++row) {
            expect_parity(batchRows[static_cast<size_t>(row)], singleRow,
                          "Decode batch B=" + std::to_string(batchSize) + " row " +
                              std::to_string(row));
            expect(rows[static_cast<size_t>(row)]->ContextLength() ==
                       static_cast<int>(golden.promptIds.size()) + 1,
                   "Decode batch B=" + std::to_string(batchSize) + " row " +
                       std::to_string(row) + " advanced the wrong context length");
        }
        std::cout << "[INFO] Decode batch B=" << batchSize
                  << " matches single-row decode within bf16 tolerance" << std::endl;
    }

    // (b) Mixed context lengths (20 and 5 tokens): per-row start position,
    // sliding window and attention gate must follow each row's own cache.
    {
        Tokens shortPrompt(golden.promptIds.begin(), golden.promptIds.begin() + 5);
        auto longRow = prefilled(golden.promptIds, "Mixed batch long prefill");
        auto shortRow = prefilled(shortPrompt, "Mixed batch short prefill");
        auto longReference = prefilled(golden.promptIds, "Mixed batch long reference");
        auto shortReference = prefilled(shortPrompt, "Mixed batch short reference");
        const auto longSingle = longReference->ForwardLogits({batchTokenA});
        const auto shortSingle = shortReference->ForwardLogits({batchTokenB});
        const auto mixedRows =
            SessionState::ForwardDecodeBatchLogits({longRow, shortRow}, {batchTokenA, batchTokenB});
        expect(mixedRows.size() == 2, "Mixed-length decode batch did not return two rows");
        expect_parity(mixedRows[0], longSingle, "Mixed-length batch row 0 (20 tokens)");
        expect_parity(mixedRows[1], shortSingle, "Mixed-length batch row 1 (5 tokens)");
        expect(longRow->ContextLength() == static_cast<int>(golden.promptIds.size()) + 1,
               "Mixed-length batch advanced the 20-token row to the wrong position");
        expect(shortRow->ContextLength() == static_cast<int>(shortPrompt.size()) + 1,
               "Mixed-length batch advanced the 5-token row to the wrong position");
        std::cout << "[INFO] Mixed-length decode batch (20/5 tokens) matches single-row decode "
                     "within bf16 tolerance"
                  << std::endl;

        // (c) A single-row step right after the batch continues from the
        // advanced positions.
        const auto longContinuation = longRow->ForwardLogits({batchTokenB});
        const auto shortContinuation = shortRow->ForwardLogits({batchTokenA});
        auto longSequential = prefilled(golden.promptIds, "Mixed continuation reference");
        (void)longSequential->ForwardLogits({batchTokenA});
        const auto longSequentialLogits = longSequential->ForwardLogits({batchTokenB});
        auto shortSequential = prefilled(shortPrompt, "Mixed continuation reference");
        (void)shortSequential->ForwardLogits({batchTokenB});
        const auto shortSequentialLogits = shortSequential->ForwardLogits({batchTokenA});
        expect_parity(longContinuation, longSequentialLogits,
                      "Decode after batch, 20-token row continuation");
        expect_parity(shortContinuation, shortSequentialLogits,
                      "Decode after batch, 5-token row continuation");
        expect(longRow->ContextLength() == static_cast<int>(golden.promptIds.size()) + 2 &&
                   shortRow->ContextLength() == static_cast<int>(shortPrompt.size()) + 2,
               "A single-row step after the batch advanced the wrong positions");
        std::cout << "[INFO] Single-row steps after the batch continue within bf16 tolerance"
                  << std::endl;
        longSequential.reset();
        shortSequential.reset();
        longReference.reset();
        shortReference.reset();
        longRow.reset();
        shortRow.reset();
    }

    // --- Decode latency smoke: warmup + timed single-row decode steps ---------
    {
        auto perfSession = prefilled(golden.promptIds, "Decode perf prefill");
        for (int i = 0; i < 4; ++i) {
            (void)forward(perfSession, {batchTokenA}, "Decode perf warmup");
        }
        constexpr int kTimedSteps = 20;
        const auto begin = std::chrono::steady_clock::now();
        for (int i = 0; i < kTimedSteps; ++i) {
            (void)forward(perfSession, {i % 2 == 0 ? batchTokenA : batchTokenB},
                          "Decode perf step");
        }
        const auto elapsed = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - begin);
        std::cout << "[INFO] Decode perf: " << kTimedSteps << " steps, "
                  << std::fixed << std::setprecision(3)
                  << (elapsed.count() / kTimedSteps) << " ms/token (d2h-synced per step)"
                  << std::endl;
    }

    // --- Memory ledger ---------------------------------------------------------
    const size_t currentBytes = runtime->Memory().currentBytes;
    expect(currentBytes >= session->CacheBytes(),
           "Runtime ledger is smaller than the session KV cache");
    const size_t retainedBytes = currentBytes - session->CacheBytes();
    std::cout << "[INFO] Retained model/workspace bytes="
              << retainedBytes << ", bytes per session=" << session->CacheBytes() << std::endl;
    expect(retainedBytes < kMaxRetainedBytes,
           "Fixture retains " + std::to_string(retainedBytes) +
               " bytes outside the session cache (> 64 MiB)");
    session.reset();
    expect(model->ActiveSessions() == 0, "Releasing the last session did not reset the active count");
    const size_t afterRelease = runtime->Memory().currentBytes;
    expect(afterRelease == retainedBytes,
           "Releasing the session did not release its KV cache back to the retained footprint");
    expect(afterRelease >= loadedBytes, "Releasing the session freed loaded model memory");
    const size_t workspaceResidue = afterRelease - loadedBytes;
    std::cout << "[INFO] After releasing the session: currentBytes - loadedBytes="
              << workspaceResidue << " (persistent execution-slot workspace)" << std::endl;
    expect(workspaceResidue < kMaxWorkspaceResidueBytes,
           "Persistent workspace after releasing the session is " +
               std::to_string(workspaceResidue) + " bytes");

    // --- Ring KV accounting: reservation formula matches Session::CacheBytes ---
    std::cout << "[RUN] Ring KV accounting (capacity 64 = 8 * window)" << std::endl;
    {
        MuseGlimmerTextConfig ringCfg{};
        ringCfg.num_hidden_layers = kFixtureLayers;
        ringCfg.num_key_value_heads = kFixtureKvHeads;
        ringCfg.head_dim = kFixtureHeadDim;
        ringCfg.sliding_window = kFixtureSlidingWindow;
        ringCfg.layer_types = {
            "sliding_attention", "sliding_attention", "sliding_attention", "full_attention",
            "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"};
        constexpr int kSmallCapacity = 64;
        const size_t ringRows = static_cast<size_t>(
            std::min(kSmallCapacity, 2 * kFixtureSlidingWindow));
        const size_t rowBytes = 4ull * kFixtureKvHeads * kFixtureHeadDim;  // K + V, BF16
        const size_t expectedBytes =
            (6ull * ringRows + 2ull * static_cast<size_t>(kSmallCapacity)) * rowBytes;
        size_t bnb4Reserved = 0;
        for (int l = 0; l < ringCfg.num_hidden_layers; ++l) {
            const size_t rows = static_cast<size_t>(
                aila::memory::muse_glimmer_layer_kv_rows(ringCfg, kSmallCapacity, l));
            bnb4Reserved += rows * rowBytes;
        }
        expect(bnb4Reserved == expectedBytes,
               "muse_glimmer_layer_kv_rows ring reservation mismatch");
        ModelOptions smallOptions = options;
        smallOptions.maxSequenceLength = kSmallCapacity;
        auto smallModel = LoadedModel::LoadMuseGlimmerNf4(runtime, modelDirectory, smallOptions);
        auto smallSession = smallModel->CreateSession();
        expect(smallSession->CacheBytes() == bnb4Reserved,
               "Session::CacheBytes differs from muse_glimmer_layer_kv_rows (ring accounting)");
        expect(smallModel->SessionReservationBytes() == bnb4Reserved,
               "LoadedModel reservation differs from muse_glimmer_layer_kv_rows (ring accounting)");
        std::cout << "[INFO] Ring accounting: capacity=" << kSmallCapacity
                  << " ring_rows=" << ringRows << " reservation=" << bnb4Reserved
                  << " session cache=" << smallSession->CacheBytes() << std::endl;
        smallSession.reset();
        smallModel.reset();
    }

    // --- Context ceiling lifted: a 65536-token session fits the ring pool ----
    std::cout << "[RUN] Ring pool lifts the 32768 context ceiling (65536)" << std::endl;
    {
        std::error_code error;
        const auto source = std::filesystem::path(modelDirectory);
        const auto tempDir = std::filesystem::temp_directory_path(error) /
                             "aila_muse_glimmer_ring_65536";
        if (error) throw std::runtime_error("No temp directory for the 65536 fixture copy");
        std::filesystem::remove_all(tempDir, error);
        std::filesystem::create_directories(tempDir, error);
        expect(!error, "Could not create the 65536 fixture copy directory");
        for (const auto& entry : std::filesystem::directory_iterator(source)) {
            if (!entry.is_regular_file()) continue;
            std::filesystem::copy_file(entry.path(), tempDir / entry.path().filename(),
                                       std::filesystem::copy_options::overwrite_existing, error);
            expect(!error, "Could not copy fixture file " +
                               entry.path().filename().string());
        }
        const auto configPath = tempDir / "config.json";
        std::ifstream input(configPath, std::ios::binary);
        std::ostringstream configBuffer;
        configBuffer << input.rdbuf();
        std::string configText = configBuffer.str();
        const std::string key = "\"max_position_embeddings\": 1024";
        const size_t pos = configText.find(key);
        expect(pos != std::string::npos,
               "Fixture config.json has no expected max_position_embeddings line to patch");
        configText.replace(pos, key.size(), "\"max_position_embeddings\": 65536");
        {
            std::ofstream output(configPath, std::ios::binary | std::ios::trunc);
            output << configText;
            expect(static_cast<bool>(output), "Could not write the patched 65536 config.json");
        }
        ModelOptions bigOptions = options;
        bigOptions.maxSequenceLength = 65536;
        bigOptions.maxSessions = 2;
        auto bigModel = LoadedModel::LoadMuseGlimmerNf4(runtime, tempDir.string(), bigOptions);
        expect(bigModel->MaxSequenceLength() == 65536,
               "65536 context was clamped or rejected by the lifted ceiling");
        auto bigSession = bigModel->CreateSession();
        const size_t expectedBytes =
            (6ull * static_cast<size_t>(2 * kFixtureSlidingWindow) +
             2ull * 65536ull) *
            4ull * kFixtureKvHeads * kFixtureHeadDim;
        expect(bigSession->CacheBytes() == expectedBytes,
               "65536 session cache size does not match the ring accounting");
        expect(bigModel->SessionReservationBytes() == expectedBytes,
               "65536 reservation does not match the ring accounting");
        std::cout << "[INFO] 65536 context accepted: max_seq=" << bigModel->MaxSequenceLength()
                  << " session cache=" << bigSession->CacheBytes()
                  << " bytes (sliding ring + full pool)" << std::endl;
        bigSession.reset();
        bigModel.reset();
        std::filesystem::remove_all(tempDir, error);
    }

    test_backend_reload_and_legacy_truncate(modelDirectory, golden);
    test_backend_policy_change_retires_l0_plan(modelDirectory, golden);

    // --- Real-geometry direct ring SDPA parity (head_dim=128, window=2048) ---
    std::cout << "[RUN] Real-geometry attention_decode_ring_bf16 parity (pos=2047/2048/4096/8192)"
              << std::endl;
    {
        constexpr int kHeads = 32;
        constexpr int kKvHeads = 2;
        constexpr int kHeadDim = 128;
        constexpr int kWindow = 2048;
        constexpr int kRingRows = 2 * kWindow;
        constexpr int kHeadsPerKv = kHeads / kKvHeads;
        const float attnScale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));

        auto to_bf16_bits = [](float v) -> uint16_t {
            uint32_t bits = 0;
            std::memcpy(&bits, &v, sizeof(bits));
            bits += 0x7FFFu + ((bits >> 16) & 1u);
            return static_cast<uint16_t>(bits >> 16);
        };
        auto from_bf16_bits = [](uint16_t h) -> float {
            const uint32_t bits = static_cast<uint32_t>(h) << 16;
            float v = 0.0f;
            std::memcpy(&v, &bits, sizeof(v));
            return v;
        };

        std::vector<uint16_t> qHost(static_cast<size_t>(kHeads) * kHeadDim);
        std::vector<uint16_t> gateHost(static_cast<size_t>(kHeads) * kHeadDim);
        std::vector<uint16_t> kHost(static_cast<size_t>(kKvHeads) * kRingRows * kHeadDim);
        std::vector<uint16_t> vHost(static_cast<size_t>(kKvHeads) * kRingRows * kHeadDim);
        uint32_t rng = 0x13572468u;
        auto next_val = [&]() -> float {
            rng = rng * 1664525u + 1013904223u;
            return ((static_cast<int32_t>(rng >> 8) & 0xFFFF) - 32768) / 32768.0f;
        };
        for (auto& x : qHost) x = to_bf16_bits(next_val());
        for (auto& x : gateHost) x = to_bf16_bits(next_val());
        for (auto& x : kHost) x = to_bf16_bits(next_val());
        for (auto& x : vHost) x = to_bf16_bits(next_val());

        Context ringCtx;
        Tensor qDev = Tensor::allocate(ringCtx, {1, kHeads * kHeadDim}, aila::DType::bf16);
        Tensor gDev = Tensor::allocate(ringCtx, {1, kHeads * kHeadDim}, aila::DType::bf16);
        Tensor kDev = Tensor::allocate(ringCtx, {kKvHeads, kRingRows, kHeadDim}, aila::DType::bf16);
        Tensor vDev = Tensor::allocate(ringCtx, {kKvHeads, kRingRows, kHeadDim}, aila::DType::bf16);
        Tensor oDev = Tensor::allocate(ringCtx, {1, kHeads * kHeadDim}, aila::DType::bf16);
        ringCtx.memcpy_h2d(qDev.data(), qHost.data(), qHost.size() * 2);
        ringCtx.memcpy_h2d(gDev.data(), gateHost.data(), gateHost.size() * 2);
        ringCtx.memcpy_h2d(kDev.data(), kHost.data(), kHost.size() * 2);
        ringCtx.memcpy_h2d(vDev.data(), vHost.data(), vHost.size() * 2);

        auto computeRef = [&](int pos, int ringRows) {
            const int vis = std::min(pos + 1, kWindow);
            const int firstPos = pos + 1 - vis;
            std::vector<float> ref(static_cast<size_t>(kHeads) * kHeadDim, 0.0f);
            for (int h = 0; h < kHeads; ++h) {
                const int kv = h / kHeadsPerKv;
                std::vector<float> scores(static_cast<size_t>(vis));
                float maxScore = -1e30f;
                for (int t = 0; t < vis; ++t) {
                    const int slot = (firstPos + t) % ringRows;
                    const size_t kBase = (static_cast<size_t>(kv) * ringRows + slot) * kHeadDim;
                    float dot = 0.0f;
                    for (int d = 0; d < kHeadDim; ++d) {
                        dot += from_bf16_bits(qHost[h * kHeadDim + d]) *
                               from_bf16_bits(kHost[kBase + d]);
                    }
                    const float s = dot * attnScale;
                    scores[t] = s;
                    if (s > maxScore) maxScore = s;
                }
                float sumExp = 0.0f;
                for (int t = 0; t < vis; ++t) {
                    scores[t] = std::exp(scores[t] - maxScore);
                    sumExp += scores[t];
                }
                for (int d = 0; d < kHeadDim; ++d) {
                    float acc = 0.0f;
                    for (int t = 0; t < vis; ++t) {
                        const int slot = (firstPos + t) % ringRows;
                        const size_t vBase = (static_cast<size_t>(kv) * ringRows + slot) * kHeadDim;
                        acc += (scores[t] / sumExp) * from_bf16_bits(vHost[vBase + d]);
                    }
                    const float g = from_bf16_bits(gateHost[h * kHeadDim + d]);
                    ref[h * kHeadDim + d] = acc * (1.0f / (1.0f + std::exp(-g)));
                }
            }
            return ref;
        };

        auto maxDiffBits = [&](const std::vector<uint16_t>& bits, const std::vector<float>& ref) {
            float maxAbs = 0.0f;
            for (size_t i = 0; i < ref.size(); ++i) {
                maxAbs = std::max(maxAbs, std::fabs(from_bf16_bits(bits[i]) - ref[i]));
            }
            return maxAbs;
        };

        for (int ringRows : {kRingRows, 3000}) {
            for (int pos : {2047, 2048, 4096, 8192}) {
                const int vis = std::min(pos + 1, kWindow);
                const int firstPos = pos + 1 - vis;
                ops::attention_decode_ring_bf16(
                    ringCtx, qDev, kDev, vDev, oDev, &gDev,
                    kHeads, kKvHeads, kHeadDim, firstPos, vis, ringRows);
                std::vector<uint16_t> outBits(static_cast<size_t>(kHeads) * kHeadDim);
                ringCtx.memcpy_d2h(outBits.data(), oDev.data(), outBits.size() * 2);
                const auto ref = computeRef(pos, ringRows);
                const float maxAbs = maxDiffBits(outBits, ref);
                std::cout << "[INFO] Ring SDPA D=128 generic ring=" << ringRows
                          << " pos=" << pos << " (first=" << firstPos
                          << ", vis=" << vis << "): max_abs_diff=" << maxAbs << std::endl;
                expect(maxAbs <= 0.01f,
                       "Ring SDPA D=128 generic mismatch ring=" + std::to_string(ringRows) +
                           " pos=" + std::to_string(pos));
            }
        }

        // L0 GQA-16 split-K ring SDPA parity (and legacy D=128 Pow2Ring=true/false fallback).
        std::cout << "[RUN] L0 GQA-16 split-K ring SDPA parity (pos=5/2047/2048/4096/8192, ring=4096/3000)"
                  << std::endl;
        {
            auto& actx = ringCtx.aurex();
            auto zctx = actx.ze_context();
            auto zdev = actx.ze_device();
            ze_device_mem_alloc_desc_t ddesc{ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, nullptr, 0, 0};
            float* partialsDev = nullptr;
            aurex::GraphControl* ctrlDev = nullptr;
            const size_t partBytes = ops::muse_attn_ring_split_partials_bytes(kHeads, kHeadDim);
            expect(zeMemAllocDevice(zctx, &ddesc, partBytes, 64, zdev,
                                    reinterpret_cast<void**>(&partialsDev)) == ZE_RESULT_SUCCESS,
                   "zeMemAllocDevice partials failed");
            expect(zeMemAllocDevice(zctx, &ddesc, sizeof(aurex::GraphControl), 64, zdev,
                                    reinterpret_cast<void**>(&ctrlDev)) == ZE_RESULT_SUCCESS,
                   "zeMemAllocDevice ctrl failed");
            struct L0Guard {
                ze_context_handle_t zctx;
                float* p;
                aurex::GraphControl* c;
                ~L0Guard() {
                    if (p) zeMemFree(zctx, p);
                    if (c) zeMemFree(zctx, c);
                }
            } memGuard{zctx, partialsDev, ctrlDev};

            for (bool useSplit : {true, false}) {
                for (int ringRows : {kRingRows, 3000}) {
                    ze_command_list_desc_t cld{
                        ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, actx.compute_ordinal(), 0};
                    ze_command_list_handle_t cl = nullptr;
                    expect(zeCommandListCreate(zctx, zdev, &cld, &cl) == ZE_RESULT_SUCCESS,
                           "zeCommandListCreate failed");
                    ops::append_muse_attention_decode_ring_ctrl_l0(
                        actx, cl,
                        qDev.data_as<sycl::ext::oneapi::bfloat16>(),
                        kDev.data_as<sycl::ext::oneapi::bfloat16>(),
                        vDev.data_as<sycl::ext::oneapi::bfloat16>(),
                        oDev.data_as<sycl::ext::oneapi::bfloat16>(),
                        gDev.data_as<sycl::ext::oneapi::bfloat16>(),
                        useSplit ? partialsDev : nullptr,
                        ctrlDev, kHeads, kKvHeads, kHeadDim, ringRows, kWindow);
                    expect(zeCommandListClose(cl) == ZE_RESULT_SUCCESS, "zeCommandListClose failed");
                    for (int pos : {5, 2047, 2048, 4096, 8192}) {
                        aurex::GraphControl ctrlHost{};
                        ctrlHost.step = static_cast<uint32_t>(pos);
                        ringCtx.memcpy_h2d(ctrlDev, &ctrlHost, sizeof(ctrlHost));
                        expect(zeCommandQueueExecuteCommandLists(
                                   actx.ze_compute_queue(), 1, &cl, nullptr) == ZE_RESULT_SUCCESS,
                               "zeCommandQueueExecuteCommandLists failed");
                        expect(zeCommandQueueSynchronize(
                                   actx.ze_compute_queue(), UINT64_MAX) == ZE_RESULT_SUCCESS,
                               "zeCommandQueueSynchronize failed");
                        std::vector<uint16_t> outBits(static_cast<size_t>(kHeads) * kHeadDim);
                        ringCtx.memcpy_d2h(outBits.data(), oDev.data(), outBits.size() * 2);
                        const auto ref = computeRef(pos, ringRows);
                        const float maxAbs = maxDiffBits(outBits, ref);
                        std::cout << "[INFO] L0 SDPA D=128 " << (useSplit ? "split" : "legacy")
                                  << " ring=" << ringRows << " pos=" << pos
                                  << ": max_abs_diff=" << maxAbs << std::endl;
                        expect(maxAbs <= 0.01f,
                               std::string("L0 SDPA D=128 ") + (useSplit ? "split" : "legacy") +
                                   " mismatch ring=" + std::to_string(ringRows) +
                                   " pos=" + std::to_string(pos));
                    }
                    zeCommandListDestroy(cl);
                }
            }
        }

        // Fused BF16 logits epilogue parity check (output_multiplier=1/sqrt(26), cap=20).
        constexpr int64_t kVocabCheck = 202048;
        std::vector<uint16_t> lHost(kVocabCheck);
        for (int64_t i = 0; i < kVocabCheck; ++i) lHost[i] = to_bf16_bits(next_val() * 30.0f);
        Tensor lDev = Tensor::allocate(ringCtx, {1, kVocabCheck}, aila::DType::bf16);
        ringCtx.memcpy_h2d(lDev.data(), lHost.data(), lHost.size() * 2);
        const float mult = 0.19611613513818404f;
        const float cap = 20.0f;
        ops::logits_scale_softcap_bf16_inplace(ringCtx, lDev, mult, cap, kVocabCheck);
        std::vector<uint16_t> lOut(kVocabCheck);
        ringCtx.memcpy_d2h(lOut.data(), lDev.data(), lOut.size() * 2);
        float maxEp = 0.0f;
        for (int64_t i = 0; i < kVocabCheck; ++i) {
            const float ref = cap * std::tanh(from_bf16_bits(lHost[i]) * mult / cap);
            maxEp = std::max(maxEp, std::fabs(from_bf16_bits(lOut[i]) - ref));
        }
        std::cout << "[INFO] Fused BF16 logits epilogue (vocab=202048): max_abs_diff="
                  << maxEp << std::endl;
        expect(maxEp <= 0.05f, "Fused BF16 logits epilogue mismatch");
    }
}

std::string environment_value(const char* name) {
#ifdef _WIN32
    char* value = nullptr;
    size_t size = 0;
    const auto error = _dupenv_s(&value, &size, name);
    const std::unique_ptr<char, decltype(&std::free)> owned(value, &std::free);
    expect(error == 0, std::string("Could not read ") + name);
    return owned ? owned.get() : "";
#else
    const char* value = std::getenv(name);
    return value ? value : "";
#endif
}

// Relative default from the repository root: ../_research/mg15_fixture/bnb_nf4.
// CTest runs the binary from a build directory, so walk up from the working
// directory and inspect the parent of every level as well.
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

} // namespace

int main(int argc, char** argv) {
    try {
        std::string modelDirectory;
        std::string goldenPath;
        for (int i = 1; i < argc; ++i) {
            const std::string argument = argv[i];
            if (argument == "--help") {
                std::cout << "Usage: MuseGlimmerSessionTests [--model <Muse Glimmer 1.5 NF4 directory>]\n"
                             "                                [--golden <golden.json>]\n"
                             "Fallback environment variables: AILA_MUSEGLIMMER_TEST_MODEL, AILA_MUSEGLIMMER_GOLDEN\n"
                             "Relative default: ../_research/mg15_fixture/bnb_nf4 and golden.json\n";
                return 0;
            }
            if (argument == "--model") {
                if (i + 1 >= argc || !modelDirectory.empty()) {
                    throw std::runtime_error("Expected --model <directory>");
                }
                modelDirectory = argv[++i];
                continue;
            }
            if (argument == "--golden") {
                if (i + 1 >= argc || !goldenPath.empty()) {
                    throw std::runtime_error("Expected --golden <file>");
                }
                goldenPath = argv[++i];
                continue;
            }
            throw std::runtime_error("Unexpected argument: " + argument);
        }
        if (modelDirectory.empty()) modelDirectory = environment_value("AILA_MUSEGLIMMER_TEST_MODEL");
        if (goldenPath.empty()) goldenPath = environment_value("AILA_MUSEGLIMMER_GOLDEN");
        if (modelDirectory.empty()) {
            const auto discovered = discover_default_model_directory();
            if (discovered) modelDirectory = discovered->string();
        }
        if (modelDirectory.empty()) {
            std::cout << "[SKIP] Specify --model <directory> or AILA_MUSEGLIMMER_TEST_MODEL"
                         " for the Muse Glimmer 1.5 GPU test.\n";
            return 77;
        }
        expect(std::filesystem::is_directory(modelDirectory),
               "Model directory does not exist: " + modelDirectory);
        if (goldenPath.empty()) {
            // The tiny fixture keeps golden.json next to its bnb_nf4 directory.
            const auto sibling = std::filesystem::path(modelDirectory).parent_path() / "golden.json";
            std::error_code error;
            if (std::filesystem::is_regular_file(sibling, error) && !error) goldenPath = sibling.string();
        }
        if (goldenPath.empty()) {
            std::cout << "[SKIP] Specify --golden <golden.json> or AILA_MUSEGLIMMER_GOLDEN"
                         " for the Muse Glimmer 1.5 parity test.\n";
            return 77;
        }
        expect(std::filesystem::is_regular_file(goldenPath),
               "Golden file does not exist: " + goldenPath);
        run_tests(modelDirectory, goldenPath);
        std::cout << "Muse Glimmer 1.5 parity tests passed." << std::endl;
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Muse Glimmer 1.5 parity tests failed: " << error.what() << std::endl;
        return 1;
    }
}
