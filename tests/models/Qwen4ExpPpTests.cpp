#include "inference/Model.hpp"
#include "inference/Request.hpp"
#include "utils/Tokenizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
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
        float d = std::fabs(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

struct GoldenRecord {
    std::vector<float> prefill_logits;
    std::vector<float> decode1_logits;
    std::vector<float> decode2_logits;
    std::vector<int> single_decode_tokens;
    std::vector<int> batch0_tokens;
    std::vector<int> batch1_tokens;
    std::vector<int> truncate_tokens;
    std::vector<float> after_suspend_logits;
    std::vector<float> long_prefill_logits;
    std::vector<int> long_prefill_tokens;
};

void write_vec_f(std::ofstream& out, const std::vector<float>& v) {
    uint64_t n = v.size();
    out.write(reinterpret_cast<const char*>(&n), sizeof(n));
    if (n) out.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(n * sizeof(float)));
}
void read_vec_f(std::ifstream& in, std::vector<float>& v) {
    uint64_t n = 0;
    in.read(reinterpret_cast<char*>(&n), sizeof(n));
    v.resize(static_cast<size_t>(n));
    if (n) in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(float)));
}
void write_vec_i(std::ofstream& out, const std::vector<int>& v) {
    uint64_t n = v.size();
    out.write(reinterpret_cast<const char*>(&n), sizeof(n));
    if (n) out.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(n * sizeof(int)));
}
void read_vec_i(std::ifstream& in, std::vector<int>& v) {
    uint64_t n = 0;
    in.read(reinterpret_cast<char*>(&n), sizeof(n));
    v.resize(static_cast<size_t>(n));
    if (n) in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(int)));
}

void save_golden(const std::string& path, const GoldenRecord& g) {
    std::ofstream out(path, std::ios::binary);
    require(static_cast<bool>(out), "Failed to open golden output file: " + path);
    write_vec_f(out, g.prefill_logits);
    write_vec_f(out, g.decode1_logits);
    write_vec_f(out, g.decode2_logits);
    write_vec_i(out, g.single_decode_tokens);
    write_vec_i(out, g.batch0_tokens);
    write_vec_i(out, g.batch1_tokens);
    write_vec_i(out, g.truncate_tokens);
    write_vec_f(out, g.after_suspend_logits);
    write_vec_f(out, g.long_prefill_logits);
    write_vec_i(out, g.long_prefill_tokens);
}

GoldenRecord load_golden(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    require(static_cast<bool>(in), "Failed to open golden input file: " + path);
    GoldenRecord g;
    read_vec_f(in, g.prefill_logits);
    read_vec_f(in, g.decode1_logits);
    read_vec_f(in, g.decode2_logits);
    read_vec_i(in, g.single_decode_tokens);
    read_vec_i(in, g.batch0_tokens);
    read_vec_i(in, g.batch1_tokens);
    read_vec_i(in, g.truncate_tokens);
    read_vec_f(in, g.after_suspend_logits);
    read_vec_f(in, g.long_prefill_logits);
    read_vec_i(in, g.long_prefill_tokens);
    return g;
}

GoldenRecord run_workload(const std::string& model_dir) {
    auto runtime = DeviceRuntime::Create();
    ModelOptions options;
    options.maxSequenceLength = 2048;
    options.maxSessions = 2;
    options.maxRecurrentSnapshots = 4;

    std::cout << "[PPTest] Loading Qwen4Exp model from " << model_dir << " (warmup ON)...\n";
    auto model = LoadedModel::LoadQwen4ExpNf4(runtime, model_dir, options);

    Tokenizer tokenizer;
    require(tokenizer.load(model_dir), "Failed to load tokenizer");

    const auto prompt_a = tokenizer.encode(
        "You are an expert systems engineer. Explain in three concise points how pipeline parallelism works across two GPUs:");
    const auto prompt_b = tokenizer.encode(
        "Write a short C++ function that reverses a singly linked list in place:");
    const auto suffix = tokenizer.encode(" Also include one sentence about latency.");
    require(!prompt_a.empty() && !prompt_b.empty() && !suffix.empty(), "Tokenization produced empty prompt");

    GoldenRecord rec;

    // 1. Prefill + Single-Stream L0 Decode (24 greedy tokens)
    std::cout << "[PPTest] 1. Prefill + Single-Stream L0 Decode (24 tokens)...\n";
    auto sess_a = model->CreateSession();
    rec.prefill_logits = sess_a->ForwardLogits(prompt_a);
    int tok = argmax_logits(rec.prefill_logits);
    rec.single_decode_tokens.push_back(tok);
    for (int step = 1; step < 24; ++step) {
        auto logits = sess_a->ForwardLogits({tok});
        if (step == 1) rec.decode1_logits = logits;
        if (step == 2) rec.decode2_logits = logits;
        tok = argmax_logits(logits);
        rec.single_decode_tokens.push_back(tok);
    }
    std::cout << "  Single decode first 8 tokens:";
    for (int i = 0; i < 8 && i < static_cast<int>(rec.single_decode_tokens.size()); ++i) {
        std::cout << " " << rec.single_decode_tokens[static_cast<size_t>(i)];
    }
    std::cout << "\n";

    // 2. Prefix Cache Truncate + Suffix Continuation (12 greedy tokens)
    std::cout << "[PPTest] 2. Truncate to prompt_a + suffix continuation (12 tokens)...\n";
    int truncated_to = sess_a->Truncate(static_cast<int>(prompt_a.size()));
    std::cout << "  Truncate(" << prompt_a.size() << ") -> " << truncated_to << "\n";
    require(truncated_to > 0, "Expected non-zero snapshot restore on Truncate");
    std::vector<int> feed;
    if (truncated_to < static_cast<int>(prompt_a.size())) {
        feed.insert(feed.end(), prompt_a.begin() + truncated_to, prompt_a.end());
    }
    feed.insert(feed.end(), suffix.begin(), suffix.end());
    auto trunc_logits = sess_a->ForwardLogits(feed);
    tok = argmax_logits(trunc_logits);
    rec.truncate_tokens.push_back(tok);
    for (int step = 1; step < 12; ++step) {
        auto logits = sess_a->ForwardLogits({tok});
        tok = argmax_logits(logits);
        rec.truncate_tokens.push_back(tok);
    }

    // 3. Cross-Session Native L0 Batch Decode (c=2, 16 greedy tokens each)
    std::cout << "[PPTest] 3. Cross-Session L0 Batch Decode (c=2, 16 tokens each)...\n";
    sess_a->Reset();
    auto sess_b = model->CreateSession();
    int ta = argmax_logits(sess_a->ForwardLogits(prompt_a));
    int tb = argmax_logits(sess_b->ForwardLogits(prompt_b));
    rec.batch0_tokens.push_back(ta);
    rec.batch1_tokens.push_back(tb);
    for (int step = 1; step < 16; ++step) {
        auto batch_logits = SessionState::ForwardDecodeBatchLogits({sess_a, sess_b}, {ta, tb});
        require(batch_logits.size() == 2, "Expected 2 batch logit rows");
        ta = argmax_logits(batch_logits[0]);
        tb = argmax_logits(batch_logits[1]);
        rec.batch0_tokens.push_back(ta);
        rec.batch1_tokens.push_back(tb);
    }

    // 4. Forward after Reset + second prompt (verifies clean state reuse across stages)
    std::cout << "[PPTest] 4. Reset + replay verification...\n";
    sess_a->Reset();
    rec.after_suspend_logits = sess_a->ForwardLogits(prompt_a);

    // 5. Long Prefill (640 tokens -> triggers PP micro-chunk double-buffered pipelining when micro_chunk=256)
    std::cout << "[PPTest] 5. Long Prefill micro-chunk pipelining (640 tokens + 8 decode)...\n";
    sess_a->Reset();
    std::vector<int> long_prompt;
    long_prompt.reserve(640);
    while (long_prompt.size() < 640) {
        for (int id : prompt_a) {
            long_prompt.push_back(id);
            if (long_prompt.size() == 640) break;
        }
        for (int id : prompt_b) {
            if (long_prompt.size() == 640) break;
            long_prompt.push_back(id);
        }
    }
    const char* pp_env = std::getenv("AILA_PP_DEVICES");
    const bool is_pp = (pp_env && *pp_env);
    int rec_chunk = 0;
    if (!is_pp) {
        if (const char* mc_env = std::getenv("AILA_PP_PREFILL_MICRO_CHUNK"); mc_env && *mc_env) {
            rec_chunk = std::atoi(mc_env);
        }
    }
    if (!is_pp && rec_chunk > 0 && rec_chunk < static_cast<int>(long_prompt.size())) {
        for (size_t off = 0; off < long_prompt.size(); off += static_cast<size_t>(rec_chunk)) {
            const size_t end = std::min(long_prompt.size(), off + static_cast<size_t>(rec_chunk));
            std::vector<int> slice(long_prompt.begin() + static_cast<std::ptrdiff_t>(off),
                                   long_prompt.begin() + static_cast<std::ptrdiff_t>(end));
            auto lg = sess_a->ForwardLogits(slice);
            if (end == long_prompt.size()) rec.long_prefill_logits = std::move(lg);
        }
    } else {
        rec.long_prefill_logits = sess_a->ForwardLogits(long_prompt);
    }
    int lt = argmax_logits(rec.long_prefill_logits);
    rec.long_prefill_tokens.push_back(lt);
    for (int step = 1; step < 8; ++step) {
        auto logits = sess_a->ForwardLogits({lt});
        lt = argmax_logits(logits);
        rec.long_prefill_tokens.push_back(lt);
    }
    return rec;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cout << "Usage: " << argv[0] << " <model_dir> <--record|--verify> <golden_path>\n";
        return 77;
    }
    try {
        const std::string model_dir = argv[1];
        const std::string mode = argv[2];
        const std::string golden_path = argv[3];

        auto cur = run_workload(model_dir);
        if (mode == "--record") {
            save_golden(golden_path, cur);
            std::cout << "[PPTest] Recorded golden baseline to " << golden_path << "\n";
            return 0;
        } else if (mode == "--verify") {
            auto ref = load_golden(golden_path);
            const float prefill_diff = max_abs_diff(cur.prefill_logits, ref.prefill_logits);
            const float decode1_diff = max_abs_diff(cur.decode1_logits, ref.decode1_logits);
            const float decode2_diff = max_abs_diff(cur.decode2_logits, ref.decode2_logits);
            const float replay_diff = max_abs_diff(cur.after_suspend_logits, ref.after_suspend_logits);
            const float long_prefill_diff = max_abs_diff(cur.long_prefill_logits, ref.long_prefill_logits);
            std::cout << std::fixed << std::setprecision(6);
            std::cout << "[PPTest] Parity Summary:\n"
                      << "  Prefill logits max_abs_diff : " << prefill_diff << "\n"
                      << "  Decode1 logits max_abs_diff : " << decode1_diff << "\n"
                      << "  Decode2 logits max_abs_diff : " << decode2_diff << "\n"
                      << "  Replay  logits max_abs_diff : " << replay_diff << "\n"
                      << "  LongPF  logits max_abs_diff : " << long_prefill_diff << "\n";
            if (!ref.decode2_logits.empty() && !cur.decode2_logits.empty()) {
                int r2 = ref.single_decode_tokens[2];
                int c2 = cur.single_decode_tokens[2];
                std::cout << "  Decode2 ref[" << r2 << "]=" << ref.decode2_logits[r2]
                          << " ref[" << c2 << "]=" << ref.decode2_logits[c2]
                          << " | cur[" << r2 << "]=" << cur.decode2_logits[r2]
                          << " cur[" << c2 << "]=" << cur.decode2_logits[c2] << "\n";
            }

            bool all_ok = true;
            auto check_tokens = [&](const char* name, const std::vector<int>& got, const std::vector<int>& exp) {
                require(got.size() == exp.size(), std::string(name) + " length mismatch");
                size_t matches = 0;
                for (size_t i = 0; i < got.size(); ++i) {
                    if (got[i] == exp[i]) ++matches;
                    else {
                        std::cerr << "  MISMATCH in " << name << " at step " << i
                                  << ": got=" << got[i] << " expected=" << exp[i] << "\n";
                        all_ok = false;
                        break;
                    }
                }
                std::cout << "  " << name << ": " << matches << "/" << exp.size() << " exact token matches\n";
            };

            require(prefill_diff <= 0.05f, "Prefill logits diverged beyond BF16 tolerance");
            require(replay_diff <= 0.05f, "Replay logits diverged beyond BF16 tolerance");
            check_tokens("Single L0 Decode (24 tok)", cur.single_decode_tokens, ref.single_decode_tokens);
            check_tokens("Truncate + Suffix (12 tok)", cur.truncate_tokens, ref.truncate_tokens);
            if (!ref.long_prefill_tokens.empty() && !cur.long_prefill_tokens.empty()) {
                int rl = ref.long_prefill_tokens[0];
                int cl = cur.long_prefill_tokens[0];
                std::cout << "  LongPF ref[" << rl << "]=" << ref.long_prefill_logits[rl]
                          << " | cur[" << cl << "]=" << cur.long_prefill_logits[cl]
                          << " (cur[" << rl << "]=" << cur.long_prefill_logits[rl] << ")\n";
            }
            check_tokens("Batch L0 Decode Row0 (16 tok)", cur.batch0_tokens, ref.batch0_tokens);
            check_tokens("Batch L0 Decode Row1 (16 tok)", cur.batch1_tokens, ref.batch1_tokens);
            check_tokens("LongPF Micro-Chunk Decode (8 tok)", cur.long_prefill_tokens, ref.long_prefill_tokens);
            require(long_prefill_diff <= 0.25f, "Long Prefill micro-chunk logits diverged beyond BF16 tolerance");
            require(all_ok, "One or more token parity checks mismatched");
            std::cout << "\nALL Qwen4ExpPpTests PARITY CHECKS PASSED!\n";
            return 0;
        } else {
            std::cerr << "Unknown mode: " << mode << "\n";
            return 2;
        }
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
