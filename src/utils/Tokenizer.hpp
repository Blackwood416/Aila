#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <algorithm>
#include "types/Types.hpp"

// ============================================================
// BPE Tokenizer for Qwen3
// 从 vocab.json + merges.txt 加载
// ============================================================
class Tokenizer {
public:
    Tokenizer() = default;

    // 从模型目录加载 vocab.json + merges.txt
    bool load(const std::string& model_dir);

    // 编码: 文本 -> token ID 列表
    std::vector<int> encode(const std::string& text) const;

    // 解码: 单个 token ID -> 文本片段
    std::string decode(int token_id) const;

    // 零拷贝解码: 返回预计算解码表中的只读视图 (越界返回空视图)
    std::string_view decode_view(int token_id) const noexcept;

    // 解码: token ID 列表 -> 文本
    std::string decode(const std::vector<int>& token_ids) const;

    // 应用 ChatML 对话模板
    // 用户消息末尾追加 "/no_think" 时，会尝试关闭思考模式注入。
    std::vector<int> apply_chat_template(
        const std::string& system_prompt,
        const std::string& user_message) const;

    // Multi-turn: encode full conversation history
    std::vector<int> apply_chat_template(
        const std::string& system_prompt,
        const ChatHistory& history) const;

    // 判断是否为结束 token
    bool is_eos(int token_id) const;

    // Lookup a special token ID by name (e.g. "</think>"). Returns -1 if not found.
    int special_token_id(const std::string& name) const {
        auto it = special_tokens_.find(name);
        return (it != special_tokens_.end()) ? it->second : -1;
    }

    void register_special_token(const std::string& name, int id) {
        if (name.empty() || id < 0) return;
        special_tokens_[name] = id;
        added_token_ids_.insert(id);
        true_special_token_ids_.insert(id);
        rebuild_special_token_index();
        update_decoded_token(id);
    }

    void register_eos_token(int id) {
        if (id < 0) return;
        if (eos_id_ < 0) eos_id_ = id;
        extra_eos_ids_.insert(id);
    }

    int vocab_size() const { return static_cast<int>(id_to_token_.size()); }
    int token_id(const std::string& token) const {
        auto it = token_to_id_.find(token);
        return it != token_to_id_.end() ? it->second : -1;
    }
    int im_start_id() const { return im_start_id_; }
    int im_end_id() const { return im_end_id_; }
    int eos_id() const { return eos_id_; }
    int eot_id() const { return eot_id_; }
    int bos_id() const { return bos_id_; }
    int pad_id() const { return pad_id_; }
    const std::string& chat_template() const { return chat_template_; }
    const std::string& bos_token() const { return bos_token_; }
    const std::string& eos_token() const { return eos_token_; }
    std::string raw_token(int token_id) const {
        if (token_id < 0 || token_id >= static_cast<int>(id_to_token_.size())) return "";
        return id_to_token_[token_id];
    }

private:
    // tokenizer.json BPE dialect. Qwen uses GPT-2 byte-to-unicode, while
    // Gemma uses a SentencePiece-style space marker plus byte fallback, and
    // Mistral v15 uses Tekken byte-level rank BPE (tekken.json).
    bool sentencepiece_bpe_ = false;
    bool tekken_bpe_ = false;
    // o200k-shaped Split pre-tokenizer (Muse Glimmer / o200k_base): case-aware
    // letter runs, digit runs of up to three, contractions attached to the
    // word. Emulated by pretokenize_plain_segment_o200k. Detected from the
    // Split regex signature or the Muse marker vocabulary; it only selects the
    // pre-tokenizer, never the eos/eot resolution.
    bool o200k_pretokenize_ = false;
    // tokenizer.json model.ignore_merges: a pre-tokenized piece that already
    // is a vocabulary entry is emitted without running the merges.
    bool ignore_merges_ = false;
    int tekken_num_special_tokens_ = 0;
    std::unordered_map<std::string, int> tekken_bytes_to_rank_;
    std::array<int, 256> tekken_byte_ranks_{};
    int bos_id_ = -1;
    int pad_id_ = -1;

    // 词表
    std::unordered_map<std::string, int> token_to_id_;
    std::vector<std::string> id_to_token_;
    std::vector<std::string> decoded_tokens_;

    // Integer-indexed BPE merge tables:
    // Each vocabulary piece and merge-only intermediate piece is mapped to a
    // dense uint32_t symbol ID; packed pairs (left_sym << 32 | right_sym) map
    // to their merge rank and merged symbol ID.
    static constexpr uint32_t kUnknownSymbol = ~uint32_t{0};
    struct PairMerge {
        int32_t rank = 0;
        uint32_t merged_sym = 0;
    };
    std::unordered_map<std::string, uint32_t> piece_to_sym_;
    std::unordered_map<uint64_t, PairMerge> pair_merges_;
    std::vector<int> sym_to_token_id_;
    std::unordered_map<uint32_t, std::string> non_vocab_sym_pieces_;
    std::array<uint32_t, 256> byte_to_sym_{};
    std::array<uint32_t, 128> ascii_to_sym_{};
    std::array<int, 256> byte_fallback_ids_{};

    // 特殊 token ID
    int im_start_id_ = 151644;
    int im_end_id_ = 151645;
    int eos_id_ = 151645;
    int eot_id_ = 151643;
    std::unordered_set<int> extra_eos_ids_;
    std::string chat_template_;
    std::string bos_token_;
    std::string eos_token_;
    std::string pad_token_;

    // Added/special token maps (special_tokens_ holds all added tokens for atomic
    // encode/lookup; true_special_token_ids_ tracks tokens with "special": true
    // that decode() should skip, while added_token_ids_ preserves non-special added
    // tokens verbatim).
    struct SpecialTokenEntry {
        std::string text;
        int id = -1;
    };
    std::unordered_map<std::string, int> special_tokens_;
    std::vector<std::string> special_token_order_;
    std::array<bool, 256> special_first_byte_{};
    std::array<std::vector<SpecialTokenEntry>, 256> special_token_buckets_{};
    std::unordered_set<int> added_token_ids_;
    std::unordered_set<int> true_special_token_ids_;

    void rebuild_special_token_index() {
        special_token_order_.clear();
        special_token_order_.reserve(special_tokens_.size());
        special_first_byte_.fill(false);
        for (auto& bucket : special_token_buckets_) {
            bucket.clear();
        }
        for (const auto& [token, id] : special_tokens_) {
            if (token.empty()) continue;
            special_token_order_.push_back(token);
            const unsigned char first = static_cast<unsigned char>(token[0]);
            special_first_byte_[first] = true;
            special_token_buckets_[first].push_back(SpecialTokenEntry{token, id});
        }
        std::sort(special_token_order_.begin(), special_token_order_.end(),
                  [](const std::string& a, const std::string& b) {
                      if (a.size() != b.size()) return a.size() > b.size();
                      return a < b;
                  });
        for (auto& bucket : special_token_buckets_) {
            if (bucket.size() > 1) {
                std::sort(bucket.begin(), bucket.end(),
                          [](const SpecialTokenEntry& a, const SpecialTokenEntry& b) {
                              if (a.text.size() != b.text.size()) return a.text.size() > b.text.size();
                              return a.text < b.text;
                          });
            }
        }
    }

    std::string compute_decoded_token(int token_id) const;
    void rebuild_decoded_table();
    void update_decoded_token(int token_id);

    // Reusable per-call BPE scratch buffers (defined in Tokenizer.cpp).
    struct BpeScratch;

    // BPE 编码核心: 将单个 word 进行 O(L log L) 整数索引 BPE 合并并输出 token IDs
    void bpe_encode(std::string_view word, std::vector<int>& out_ids, BpeScratch& scratch) const;

    // 流式预分词 + BPE 编码 (零 per-word string 拷贝)
    void encode_gpt2_bpe(std::string_view text, std::vector<int>& out_ids) const;
    void encode_sentencepiece_bpe(std::string_view text, std::vector<int>& out_ids) const;
    void pretokenize_tekken(std::string_view text, std::vector<int>& out_ids) const;
    void tekken_bpe_encode(std::string_view piece, std::vector<int>& out_ids) const;
    bool load_tekken_json(const std::string& tekken_path);

    // Byte-to-unicode 映射 (GPT-2 / Qwen 风格)
    static std::unordered_map<uint8_t, std::string> byte_to_unicode();
    static std::unordered_map<std::string, uint8_t> unicode_to_byte();
};
