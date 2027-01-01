#include "Tokenizer.hpp"
#include "TokenizerUnicodeTables.hpp"
#include "base/EnvUtils.hpp"
#include "simdjson.h"
#include <fstream>
#include <sstream>
#include "base/Profiling.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cctype>
#include <climits>
#include <cstdint>
#include <cstring>
#include <queue>

// ============================================================
// GPT-2 style byte-to-unicode mapping
// ============================================================

namespace {

struct Utf8Char {
    uint32_t cp = 0;
    size_t bytes = 1;
};

Utf8Char decode_utf8_char(std::string_view text, size_t offset) {
    Utf8Char out{};
    if (offset >= text.size()) {
        return out;
    }

    const unsigned char c0 = static_cast<unsigned char>(text[offset]);
    out.cp = c0;
    out.bytes = 1;

    if (c0 < 0x80) {
        return out;
    }

    auto cont = [&](size_t idx) -> uint32_t {
        return static_cast<unsigned char>(text[offset + idx]) & 0x3Fu;
    };

    if ((c0 & 0xE0) == 0xC0 && offset + 1 < text.size()) {
        out.cp = ((c0 & 0x1Fu) << 6) | cont(1);
        out.bytes = 2;
    } else if ((c0 & 0xF0) == 0xE0 && offset + 2 < text.size()) {
        out.cp = ((c0 & 0x0Fu) << 12) | (cont(1) << 6) | cont(2);
        out.bytes = 3;
    } else if ((c0 & 0xF8) == 0xF0 && offset + 3 < text.size()) {
        out.cp = ((c0 & 0x07u) << 18) | (cont(1) << 12) | (cont(2) << 6) | cont(3);
        out.bytes = 4;
    }

    return out;
}

bool is_newline_cp(uint32_t cp) {
    return cp == '\n' || cp == '\r';
}

// Character classes below follow the Unicode general categories of the
// reference `tokenizers` regexes exactly (see TokenizerUnicodeTables.hpp):
//   \s   = White_Space
//   \p{L} = Lu|Ll|Lt|Lm|Lo        \p{N} = Nd|Nl|No        \p{M} = Mn|Mc|Me
bool is_whitespace_cp(uint32_t cp) {
    return aila::tokenizer_unicode::is_white_space(cp);
}

bool is_mark_cp(uint32_t cp) {
    return aila::tokenizer_unicode::is_mark(cp);
}

bool is_digit_cp(uint32_t cp) {
    return aila::tokenizer_unicode::is_number(cp);
}

bool is_ascii_punct_cp(uint32_t cp) {
    return cp < 0x80 && std::ispunct(static_cast<unsigned char>(cp)) != 0;
}

bool is_punctuation_or_symbol_cp(uint32_t cp) {
    if (is_ascii_punct_cp(cp)) {
        return true;
    }
    return (cp >= 0x2000 && cp <= 0x206F) ||
           (cp >= 0x20A0 && cp <= 0x214F) ||
           (cp >= 0x2190 && cp <= 0x27BF) ||
           (cp >= 0x2E00 && cp <= 0x2E7F) ||
           (cp >= 0x3000 && cp <= 0x303F) ||
           (cp >= 0xFE10 && cp <= 0xFE1F) ||
           (cp >= 0xFE30 && cp <= 0xFE6F) ||
           (cp >= 0xFF01 && cp <= 0xFF0F) ||
           (cp >= 0xFF1A && cp <= 0xFF20) ||
           (cp >= 0xFF3B && cp <= 0xFF40) ||
           (cp >= 0xFF5B && cp <= 0xFF65) ||
           (cp >= 0x1F300 && cp <= 0x1FAFF);
}

bool is_letter_cp(uint32_t cp) {
    return aila::tokenizer_unicode::is_letter(cp);
}

bool is_letter_or_mark_cp(uint32_t cp) {
    return is_letter_cp(cp) || is_mark_cp(cp);
}

// Membership of the two o200k letter-run classes:
//   U = \p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}, L = \p{Ll}\p{Lm}\p{Lo}\p{M}.
// Caseless letters (\p{Lm}, \p{Lo}) and marks belong to both, titlecase
// letters only to U, uppercase only to U and lowercase only to L.
bool o200k_upper_class_cp(uint32_t cp) {
    return aila::tokenizer_unicode::is_o200k_upper_class(cp);
}

bool o200k_lower_class_cp(uint32_t cp) {
    return aila::tokenizer_unicode::is_o200k_lower_class(cp);
}

// Length in bytes of `(?i:'s|'t|'re|'ve|'m|'ll|'d)` starting at `pos`, or 0.
size_t o200k_contraction_len(std::string_view text, size_t pos) {
    if (pos >= text.size() || text[pos] != '\'') {
        return 0;
    }
    auto lower = [&](size_t idx) -> char {
        if (idx >= text.size()) return '\0';
        const char c = text[idx];
        return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
    };
    const char c0 = lower(pos + 1);
    const char c1 = lower(pos + 2);
    if ((c0 == 'r' && c1 == 'e') || (c0 == 'v' && c1 == 'e') || (c0 == 'l' && c1 == 'l')) {
        return 3;
    }
    if (c0 == 's' || c0 == 't' || c0 == 'm' || c0 == 'd') {
        return 2;
    }
    return 0;
}

bool is_ascii_case_insensitive_match(std::string_view text,
                                     size_t offset,
                                     const char* literal) {
    for (size_t i = 0; literal[i] != '\0'; ++i) {
        if (offset + i >= text.size()) {
            return false;
        }
        unsigned char a = static_cast<unsigned char>(text[offset + i]);
        unsigned char b = static_cast<unsigned char>(literal[i]);
        if (std::tolower(a) != std::tolower(b)) {
            return false;
        }
    }
    return true;
}

uint64_t pack_pair(uint32_t left, uint32_t right) noexcept {
    return (static_cast<uint64_t>(left) << 32) | static_cast<uint64_t>(right);
}

} // namespace

std::unordered_map<uint8_t, std::string> Tokenizer::byte_to_unicode() {
    std::unordered_map<uint8_t, std::string> b2u;
    std::vector<int> bs;
    for (int i = 33; i <= 126; i++) bs.push_back(i);
    for (int i = 161; i <= 172; i++) bs.push_back(i);
    for (int i = 174; i <= 255; i++) bs.push_back(i);
    std::vector<int> cs(bs.begin(), bs.end());
    int n = 0;
    for (int b = 0; b < 256; b++) {
        if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
            bs.push_back(b);
            cs.push_back(256 + n);
            n++;
        }
    }
    for (size_t i = 0; i < bs.size(); i++) {
        uint8_t byte_val = static_cast<uint8_t>(bs[i]);
        int cp = cs[i];
        std::string utf8_char;
        if (cp < 0x80) {
            utf8_char = std::string(1, static_cast<char>(cp));
        } else if (cp < 0x800) {
            utf8_char += static_cast<char>(0xC0 | (cp >> 6));
            utf8_char += static_cast<char>(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            utf8_char += static_cast<char>(0xE0 | (cp >> 12));
            utf8_char += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            utf8_char += static_cast<char>(0x80 | (cp & 0x3F));
        }
        b2u[byte_val] = utf8_char;
    }
    return b2u;
}

std::unordered_map<std::string, uint8_t> Tokenizer::unicode_to_byte() {
    auto b2u = byte_to_unicode();
    std::unordered_map<std::string, uint8_t> u2b;
    for (auto& p : b2u) {
        u2b[p.second] = p.first;
    }
    return u2b;
}

// ============================================================
// Load vocab.json + merges.txt
// ============================================================

bool Tokenizer::load(const std::string& model_dir) {
    auto file_exists = [](const std::string& p) {
        std::ifstream f(p, std::ios::binary);
        return f.is_open();
    };
    std::string effective_dir = model_dir;
    if (!file_exists(model_dir + "/vocab.json") && !file_exists(model_dir + "/tokenizer.json")) {
        const std::string compat_dir = model_dir + "/tokenizer-compat";
        if (file_exists(compat_dir + "/tokenizer.json") || file_exists(compat_dir + "/vocab.json")) {
            effective_dir = compat_dir;
            AILA_LOG_INFO("[Tokenizer] Using tokenizer-compat directory: %s", effective_dir.c_str());
        }
    }
    const std::string vocab_path = effective_dir + "/vocab.json";
    const std::string merges_path = effective_dir + "/merges.txt";
    const std::string tokenizer_json_path = effective_dir + "/tokenizer.json";

    token_to_id_.clear();
    id_to_token_.clear();
    decoded_tokens_.clear();
    piece_to_sym_.clear();
    pair_merges_.clear();
    sym_to_token_id_.clear();
    non_vocab_sym_pieces_.clear();
    byte_to_sym_.fill(kUnknownSymbol);
    ascii_to_sym_.fill(kUnknownSymbol);
    byte_fallback_ids_.fill(-1);
    special_tokens_.clear();
    for (auto& bucket : special_by_first_byte_) {
        bucket.clear();
    }
    added_token_ids_.clear();
    true_special_token_ids_.clear();
    chat_template_.clear();
    bos_token_.clear();
    eos_token_.clear();
    pad_token_.clear();
    extra_eos_ids_.clear();
    sentencepiece_bpe_ = false;
    o200k_pretokenize_ = false;
    ignore_merges_ = false;
    tekken_bpe_ = false;
    tekken_num_special_tokens_ = 0;
    tekken_bytes_to_rank_.clear();
    bos_id_ = -1;
    pad_id_ = -1;

    if (!file_exists(vocab_path) && !file_exists(tokenizer_json_path) &&
        file_exists(effective_dir + "/tekken.json")) {
        return load_tekken_json(effective_dir + "/tekken.json");
    }

    auto load_special_tokens_from_tokenizer_json = [&]() {
        try {
            std::ifstream tf(tokenizer_json_path, std::ios::binary);
            if (!tf.is_open()) {
                return;
            }

            std::string tj_str((std::istreambuf_iterator<char>(tf)),
                                std::istreambuf_iterator<char>());
            tf.close();

            // Gemma's tokenizer.json declares a Replace(" " -> "▁")
            // normalizer and ByteFallback decoder. It is a Unicode BPE, not
            // GPT-2's byte-to-unicode BPE used by Qwen.
            {
                simdjson::dom::parser metadata_parser;
                simdjson::dom::element metadata = metadata_parser.parse(tj_str);
                simdjson::dom::element normalizer;
                if (metadata.at_key("normalizer").get(normalizer) == simdjson::SUCCESS) {
                    std::string_view type;
                    std::string_view content;
                    simdjson::dom::element pattern;
                    std::string_view pattern_string;
                    if (normalizer.at_key("type").get_string().get(type) == simdjson::SUCCESS &&
                        normalizer.at_key("content").get_string().get(content) == simdjson::SUCCESS &&
                        normalizer.at_key("pattern").get(pattern) == simdjson::SUCCESS &&
                        pattern.at_key("String").get_string().get(pattern_string) == simdjson::SUCCESS &&
                        type == "Replace" && pattern_string == " " && content == "▁") {
                        sentencepiece_bpe_ = true;
                    }
                    // VoxCPM2/Llama-style tokenizer.json wraps the same
                    // replacement in a normalizer sequence.
                    simdjson::dom::array parts;
                    if (normalizer.at_key("normalizers").get_array().get(parts) == simdjson::SUCCESS) {
                        for (simdjson::dom::element part : parts) {
                            std::string_view part_type, part_content, part_pattern;
                            simdjson::dom::element part_pattern_element;
                            if (part.at_key("type").get_string().get(part_type) == simdjson::SUCCESS &&
                                part.at_key("content").get_string().get(part_content) == simdjson::SUCCESS &&
                                part.at_key("pattern").get(part_pattern_element) == simdjson::SUCCESS &&
                                part_pattern_element.at_key("String").get_string().get(part_pattern) == simdjson::SUCCESS &&
                                part_type == "Replace" && part_pattern == " " && part_content == "▁") {
                                sentencepiece_bpe_ = true;
                            }
                        }
                    }
                }
                // o200k_base (e.g. Muse Glimmer) declares a Sequence pre-tokenizer
                // of Split(o200k regex) + ByteLevel and model.ignore_merges.
                // Two independent signals identify the dialect:
                //   a) the Split regex signature (\p{N}{1,3}) with a
                //      non-inverted Split and a non-regex ByteLevel step;
                //   b) the Muse marker vocabulary in added_tokens
                //      (<|start|>+<|message|> or <|begin_of_text|>+<|eot|>).
                simdjson::dom::element pre_tokenizer;
                if (metadata.at_key("pre_tokenizer").get(pre_tokenizer) == simdjson::SUCCESS) {
                    std::string_view pt_type;
                    simdjson::dom::array steps;
                    if (pre_tokenizer.at_key("type").get_string().get(pt_type) == simdjson::SUCCESS &&
                        pt_type == "Sequence" &&
                        pre_tokenizer.at_key("pretokenizers").get_array().get(steps) == simdjson::SUCCESS) {
                        bool has_o200k_split = false;
                        bool has_byte_level = false;
                        for (simdjson::dom::element step : steps) {
                            std::string_view step_type;
                            if (step.at_key("type").get_string().get(step_type) != simdjson::SUCCESS) {
                                continue;
                            }
                            if (step_type == "ByteLevel") {
                                bool use_regex = false;
                                if (step.at_key("use_regex").get_bool().get(use_regex) != simdjson::SUCCESS) {
                                    use_regex = false;
                                }
                                bool add_prefix_space = false;
                                if (step.at_key("add_prefix_space").get_bool().get(add_prefix_space) != simdjson::SUCCESS) {
                                    add_prefix_space = false;
                                }
                                if (add_prefix_space) {
                                    AILA_LOG_WARN("[Tokenizer] ByteLevel pre-tokenizer has "
                                                  "add_prefix_space=true; the tokenizer emulation "
                                                  "does not prepend a prefix space");
                                }
                                has_byte_level = !use_regex;
                                continue;
                            }
                            if (step_type != "Split") continue;
                            bool invert = false;
                            if (step.at_key("invert").get_bool().get(invert) != simdjson::SUCCESS) {
                                invert = false;
                            }
                            if (invert) continue;
                            simdjson::dom::element pattern;
                            std::string_view regex;
                            if (step.at_key("pattern").get(pattern) != simdjson::SUCCESS) continue;
                            if (pattern.type() == simdjson::dom::element_type::STRING) {
                                if (pattern.get_string().get(regex) != simdjson::SUCCESS) continue;
                            } else if (pattern.at_key("Regex").get_string().get(regex) != simdjson::SUCCESS) {
                                continue;
                            }
                            if (regex.find("\\p{N}{1,3}") != std::string_view::npos) {
                                has_o200k_split = true;
                            }
                        }
                        o200k_pretokenize_ = has_o200k_split && has_byte_level;
                    }
                }
                simdjson::dom::element model_meta;
                if (metadata.at_key("model").get(model_meta) == simdjson::SUCCESS) {
                    bool ignore_merges = false;
                    if (model_meta.at_key("ignore_merges").get_bool().get(ignore_merges) == simdjson::SUCCESS) {
                        ignore_merges_ = ignore_merges;
                    }
                }
            }

            simdjson::padded_string tj_padded(tj_str);
            simdjson::ondemand::parser tj_parser;
            simdjson::ondemand::document tj_doc = tj_parser.iterate(tj_padded);

            bool has_begin_of_text = false;
            bool has_eot = false;
            bool has_start = false;
            bool has_message = false;
            auto added_tokens = tj_doc["added_tokens"].get_array();
            for (auto token_obj : added_tokens) {
                std::string tok_str;
                bool has_content = false;
                int64_t id = -1;
                bool has_id = false;
                bool is_special = false;
                for (auto field : token_obj.get_object()) {
                    std::string_view key = field.unescaped_key();
                    if (key == "content") {
                        std::string_view content;
                        if (field.value().get_string().get(content) == simdjson::SUCCESS) {
                            tok_str.assign(content.data(), content.size());
                            has_content = true;
                        }
                    } else if (key == "id") {
                        has_id = field.value().get_int64().get(id) == simdjson::SUCCESS;
                    } else if (key == "special") {
                        bool special_val = false;
                        if (field.value().get_bool().get(special_val) == simdjson::SUCCESS) {
                            is_special = special_val;
                        }
                    }
                }
                if (!has_content || !has_id || id < 0) {
                    continue;
                }
                const int tok_id = static_cast<int>(id);

                if (tok_str == "<|begin_of_text|>") has_begin_of_text = true;
                else if (tok_str == "<|eot|>") has_eot = true;
                else if (tok_str == "<|start|>") has_start = true;
                else if (tok_str == "<|message|>") has_message = true;

                token_to_id_[tok_str] = tok_id;
                if (id >= static_cast<int64_t>(id_to_token_.size())) {
                    id_to_token_.resize(static_cast<size_t>(id) + 1);
                }
                id_to_token_[tok_id] = tok_str;
                special_tokens_[tok_str] = tok_id;
                added_token_ids_.insert(tok_id);
                if (is_special) {
                    true_special_token_ids_.insert(tok_id);
                }
            }

            if ((has_start && has_message) || (has_begin_of_text && has_eot)) {
                o200k_pretokenize_ = true;
            }
            if (ignore_merges_ && !o200k_pretokenize_) {
                AILA_LOG_WARN("[Tokenizer] model.ignore_merges=true without a recognised "
                              "o200k pre-tokenizer; pre-tokenized pieces will be emitted "
                              "verbatim when present in the vocabulary");
            }

            AILA_LOG_INFO("[Tokenizer] Loaded %zu added tokens from tokenizer.json (%zu special)",
                          added_token_ids_.size(), true_special_token_ids_.size());
        } catch (const std::exception& e) {
            AILA_LOG_WARN("[Tokenizer] Could not load tokenizer.json special tokens: %s", e.what());
        }
    };

    auto load_added_tokens_from_tokenizer_config_json = [&]() {
        try {
            const std::string tokenizer_config_path = effective_dir + "/tokenizer_config.json";
            std::ifstream tf(tokenizer_config_path, std::ios::binary);
            if (!tf.is_open()) {
                return;
            }

            std::string tc_str((std::istreambuf_iterator<char>(tf)),
                                std::istreambuf_iterator<char>());
            tf.close();

            // Hugging Face uses an intentionally huge sentinel for
            // model_max_length in some tokenizers (for Gemma 4 it is larger
            // than uint64).  simdjson DOM rejects that number before we can
            // read unrelated string fields such as bos/eos.  The tokenizer
            // runtime does not consume this field, so replace only an
            // oversized decimal value with zero before parsing.
            const std::string max_length_key = "\"model_max_length\"";
            const size_t key_pos = tc_str.find(max_length_key);
            if (key_pos != std::string::npos) {
                const size_t colon = tc_str.find(':', key_pos + max_length_key.size());
                if (colon != std::string::npos) {
                    const size_t number_begin = tc_str.find_first_of("-0123456789", colon + 1);
                    if (number_begin != std::string::npos) {
                        size_t number_end = number_begin;
                        if (tc_str[number_end] == '-') ++number_end;
                        while (number_end < tc_str.size() &&
                               tc_str[number_end] >= '0' && tc_str[number_end] <= '9') {
                            ++number_end;
                        }
                        if (number_end - number_begin > 19) {
                            tc_str.replace(number_begin, number_end - number_begin, "0");
                        }
                    }
                }
            }

            simdjson::dom::parser tc_parser;
            simdjson::dom::element tc_root = tc_parser.parse(tc_str);

            // 1. 读取 chat_template（若 tokenizer_config.json 未内嵌，尝试加载同目录 chat_template.jinja）
            simdjson::dom::element chat_template_val;
            if (tc_root.at_key("chat_template").get(chat_template_val) == simdjson::SUCCESS) {
                std::string_view chat_template_sv;
                if (chat_template_val.get_string().get(chat_template_sv) == simdjson::SUCCESS) {
                    chat_template_ = std::string(chat_template_sv);
                    AILA_LOG_INFO("[Tokenizer] Loaded chat_template from tokenizer_config.json (length: %zu)",
                                  chat_template_.size());
                }
            }
            if (chat_template_.empty()) {
                for (const std::string& jinja_path : {effective_dir + "/chat_template.jinja",
                                                      model_dir + "/chat_template.jinja"}) {
                    std::ifstream jf(jinja_path, std::ios::binary);
                    if (jf.is_open()) {
                        chat_template_.assign((std::istreambuf_iterator<char>(jf)),
                                              std::istreambuf_iterator<char>());
                        if (!chat_template_.empty()) {
                            AILA_LOG_INFO("[Tokenizer] Loaded chat_template from %s (length: %zu)",
                                          jinja_path.c_str(), chat_template_.size());
                            break;
                        }
                    }
                }
            }

            // 2. 读取 bos_token
            simdjson::dom::element bos_token_val;
            if (tc_root.at_key("bos_token").get(bos_token_val) == simdjson::SUCCESS) {
                std::string_view bos_sv;
                if (bos_token_val.get_string().get(bos_sv) == simdjson::SUCCESS) {
                    bos_token_ = std::string(bos_sv);
                } else {
                    simdjson::dom::object bos_obj;
                    if (bos_token_val.get_object().get(bos_obj) == simdjson::SUCCESS) {
                        std::string_view content_sv;
                        if (bos_obj.at_key("content").get_string().get(content_sv) == simdjson::SUCCESS) {
                            bos_token_ = std::string(content_sv);
                        }
                    }
                }
            }

            // 3. 读取 eos_token
            simdjson::dom::element eos_token_val;
            if (tc_root.at_key("eos_token").get(eos_token_val) == simdjson::SUCCESS) {
                std::string_view eos_sv;
                if (eos_token_val.get_string().get(eos_sv) == simdjson::SUCCESS) {
                    eos_token_ = std::string(eos_sv);
                } else {
                    simdjson::dom::object eos_obj;
                    if (eos_token_val.get_object().get(eos_obj) == simdjson::SUCCESS) {
                        std::string_view content_sv;
                        if (eos_obj.at_key("content").get_string().get(content_sv) == simdjson::SUCCESS) {
                            eos_token_ = std::string(content_sv);
                        }
                    }
                }
            }

            // 3b. Read pad_token (e.g. <|finetune_right_pad|>)
            simdjson::dom::element pad_token_val;
            if (tc_root.at_key("pad_token").get(pad_token_val) == simdjson::SUCCESS) {
                std::string_view pad_sv;
                if (pad_token_val.get_string().get(pad_sv) == simdjson::SUCCESS) {
                    pad_token_ = std::string(pad_sv);
                } else {
                    simdjson::dom::object pad_obj;
                    if (pad_token_val.get_object().get(pad_obj) == simdjson::SUCCESS) {
                        std::string_view content_sv;
                        if (pad_obj.at_key("content").get_string().get(content_sv) == simdjson::SUCCESS) {
                            pad_token_ = std::string(content_sv);
                        }
                    }
                }
            }

            // 4. 读取 added_tokens_decoder
            simdjson::dom::element decoder_val;
            if (tc_root.at_key("added_tokens_decoder").get(decoder_val) != simdjson::SUCCESS) {
                return;
            }

            simdjson::dom::object decoder_obj;
            if (decoder_val.get_object().get(decoder_obj) != simdjson::SUCCESS) {
                return;
            }

            size_t loaded_count = 0;
            for (auto field : decoder_obj) {
                std::string_view id_str = field.key;
                simdjson::dom::object token_obj;
                if (field.value.get_object().get(token_obj) != simdjson::SUCCESS) {
                    continue;
                }
                
                std::string_view content_view;
                if (token_obj.at_key("content").get_string().get(content_view) != simdjson::SUCCESS) {
                    continue;
                }
                std::string tok_str(content_view);
                
                int64_t id = std::stoll(std::string(id_str));
                if (id < 0) {
                    continue;
                }
                const int tok_id = static_cast<int>(id);
                
                token_to_id_[tok_str] = tok_id;
                if (id >= static_cast<int64_t>(id_to_token_.size())) {
                    id_to_token_.resize(static_cast<size_t>(id) + 1);
                }
                id_to_token_[tok_id] = tok_str;

                bool has_special = false;
                bool is_special = false;
                simdjson::dom::element special_val;
                if (token_obj.at_key("special").get(special_val) == simdjson::SUCCESS) {
                    if (special_val.get_bool().get(is_special) == simdjson::SUCCESS) {
                        has_special = true;
                    } else {
                        is_special = false;
                    }
                }

                special_tokens_[tok_str] = tok_id;
                added_token_ids_.insert(tok_id);
                if (has_special) {
                    if (is_special) {
                        true_special_token_ids_.insert(tok_id);
                    } else {
                        true_special_token_ids_.erase(tok_id);
                    }
                }
                loaded_count++;
            }
            AILA_LOG_INFO("[Tokenizer] Loaded %zu added tokens from tokenizer_config.json (total special tokens: %zu)",
                          loaded_count, special_tokens_.size());
        } catch (const std::exception& e) {
            AILA_LOG_WARN("[Tokenizer] Could not load tokenizer_config.json added tokens: %s", e.what());
        }
    };

    bool loaded_base_tokenizer = false;
    auto intern_symbol = [&](const std::string& piece) -> uint32_t {
        const auto next_id = static_cast<uint32_t>(piece_to_sym_.size());
        auto [it, inserted] = piece_to_sym_.emplace(piece, next_id);
        return it->second;
    };

    try {
        std::ifstream vf(vocab_path, std::ios::binary);
        std::ifstream mf(merges_path);
        if (vf.is_open() && mf.is_open()) {
            std::string vocab_str((std::istreambuf_iterator<char>(vf)),
                                   std::istreambuf_iterator<char>());
            vf.close();

            simdjson::padded_string padded(vocab_str);
            simdjson::ondemand::parser parser;
            simdjson::ondemand::document doc = parser.iterate(padded);

            int max_id = 0;
            {
                simdjson::padded_string padded2(vocab_str);
                simdjson::ondemand::parser parser2;
                simdjson::ondemand::document doc2 = parser2.iterate(padded2);
                for (auto field : doc2.get_object()) {
                    int64_t id = field.value().get_int64();
                    if (id > max_id) max_id = static_cast<int>(id);
                }
            }

            id_to_token_.resize(max_id + 1);
            for (auto field : doc.get_object()) {
                std::string_view key = field.unescaped_key();
                int64_t id = field.value().get_int64();
                std::string token_str(key);
                token_to_id_[token_str] = static_cast<int>(id);
                intern_symbol(token_str);
                if (id >= 0 && id < static_cast<int64_t>(id_to_token_.size())) {
                    id_to_token_[static_cast<int>(id)] = token_str;
                }
            }
            AILA_LOG_INFO("[Tokenizer] Loaded vocab: %zu tokens (max_id=%d)",
                          token_to_id_.size(), max_id);

            std::string line;
            int32_t rank = 0;
            while (std::getline(mf, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (line.empty()) continue;
                // '#' is a legitimate merge-rule character (e.g. "## ##",
                // "# include"); only the optional "#version" header is a comment.
                if (line[0] == '#' && line.rfind("#version", 0) == 0) continue;
                auto space_pos = line.find(' ');
                if (space_pos == std::string::npos) continue;

                const std::string a = line.substr(0, space_pos);
                const std::string b = line.substr(space_pos + 1);
                const uint32_t sym_a = intern_symbol(a);
                const uint32_t sym_b = intern_symbol(b);
                const uint32_t sym_merged = intern_symbol(a + b);
                // Preserve last-write-wins precedence if a merge file repeats a pair.
                pair_merges_[pack_pair(sym_a, sym_b)] = PairMerge{rank, sym_merged};
                rank++;
            }
            mf.close();

            AILA_LOG_INFO("[Tokenizer] Loaded %zu merge rules", pair_merges_.size());
            loaded_base_tokenizer = true;
        }
    } catch (const std::exception& e) {
        AILA_LOG_ERROR("[Tokenizer] Failed to load legacy vocab/merges: %s", e.what());
        return false;
    }

    if (!loaded_base_tokenizer) {
        try {
            std::ifstream tf(tokenizer_json_path, std::ios::binary);
            if (!tf.is_open()) {
                AILA_LOG_ERROR("[Tokenizer] Cannot open %s (legacy vocab.json/merges.txt also missing)",
                               tokenizer_json_path.c_str());
                return false;
            }

            std::string tj_str((std::istreambuf_iterator<char>(tf)),
                                std::istreambuf_iterator<char>());
            tf.close();

            simdjson::padded_string tj_padded(tj_str);
            simdjson::ondemand::parser tj_parser;
            simdjson::ondemand::document tj_doc = tj_parser.iterate(tj_padded);
            auto model = tj_doc["model"].get_object();

            std::vector<std::pair<std::string, int>> vocab_entries;
            int max_id = 0;
            for (auto field : model["vocab"].get_object()) {
                std::string_view key = field.unescaped_key();
                int64_t id = field.value().get_int64();
                vocab_entries.emplace_back(std::string(key), static_cast<int>(id));
                if (id > max_id) {
                    max_id = static_cast<int>(id);
                }
            }

            id_to_token_.resize(max_id + 1);
            for (const auto& [token, id] : vocab_entries) {
                token_to_id_[token] = id;
                intern_symbol(token);
                if (id >= 0 && id < static_cast<int>(id_to_token_.size())) {
                    id_to_token_[id] = token;
                }
            }

            int32_t rank = 0;
            for (auto merge_entry : model["merges"].get_array()) {
                std::string first;
                std::string second;
                int parts = 0;
                auto merge_type = merge_entry.type();
                if (merge_type.error() == simdjson::SUCCESS &&
                    merge_type.value() == simdjson::ondemand::json_type::string) {
                    std::string_view merge_text;
                    if (merge_entry.get_string().get(merge_text) == simdjson::SUCCESS) {
                        const size_t split = merge_text.find(' ');
                        if (split != std::string_view::npos) {
                            first = std::string(merge_text.substr(0, split));
                            second = std::string(merge_text.substr(split + 1));
                            parts = 2;
                        }
                    }
                } else {
                    for (auto item : merge_entry.get_array()) {
                        std::string_view piece = item.get_string();
                        if (parts == 0) {
                            first = std::string(piece);
                        } else if (parts == 1) {
                            second = std::string(piece);
                        }
                        parts++;
                    }
                }
                if (parts != 2) {
                    continue;
                }

                const uint32_t sym_a = intern_symbol(first);
                const uint32_t sym_b = intern_symbol(second);
                const uint32_t sym_merged = intern_symbol(first + second);
                pair_merges_[pack_pair(sym_a, sym_b)] = PairMerge{rank, sym_merged};
                rank++;
            }

            AILA_LOG_INFO("[Tokenizer] Loaded vocab from tokenizer.json: %zu tokens (max_id=%d)",
                          token_to_id_.size(), max_id);
            AILA_LOG_INFO("[Tokenizer] Loaded %zu merge rules from tokenizer.json", pair_merges_.size());
        } catch (const std::exception& e) {
            AILA_LOG_ERROR("[Tokenizer] Failed to load tokenizer.json model: %s", e.what());
            return false;
        }
    }

    load_special_tokens_from_tokenizer_json();
    load_added_tokens_from_tokenizer_config_json();

    // Finalize symbol -> token ID mappings and fast byte/ASCII lookup tables
    // after added tokens and normalizer metadata have been loaded.
    for (const auto& [tok, _] : token_to_id_) {
        intern_symbol(tok);
    }
    sym_to_token_id_.assign(piece_to_sym_.size(), -1);
    non_vocab_sym_pieces_.clear();
    for (const auto& [piece, sym] : piece_to_sym_) {
        auto it = token_to_id_.find(piece);
        if (it != token_to_id_.end()) {
            sym_to_token_id_[sym] = it->second;
        } else if (sentencepiece_bpe_) {
            non_vocab_sym_pieces_.emplace(sym, piece);
        }
    }

    const auto b2u = byte_to_unicode();
    for (int b = 0; b < 256; ++b) {
        auto b2u_it = b2u.find(static_cast<uint8_t>(b));
        const std::string key = (b2u_it != b2u.end())
                                    ? b2u_it->second
                                    : std::string(1, static_cast<char>(b));
        auto sym_it = piece_to_sym_.find(key);
        if (sym_it != piece_to_sym_.end()) {
            byte_to_sym_[static_cast<size_t>(b)] = sym_it->second;
        }
    }
    for (int c = 0; c < 128; ++c) {
        std::string key(1, static_cast<char>(c));
        auto sym_it = piece_to_sym_.find(key);
        if (sym_it != piece_to_sym_.end()) {
            ascii_to_sym_[static_cast<size_t>(c)] = sym_it->second;
        }
    }
    if (sentencepiece_bpe_) {
        static constexpr char hex[] = "0123456789ABCDEF";
        for (int b = 0; b < 256; ++b) {
            std::string fallback = "<0x00>";
            fallback[3] = hex[(b >> 4) & 0xF];
            fallback[4] = hex[b & 0xF];
            auto byte_it = token_to_id_.find(fallback);
            if (byte_it != token_to_id_.end()) {
                byte_fallback_ids_[static_cast<size_t>(b)] = byte_it->second;
            }
        }
    }

    rebuild_special_token_index();

    auto find_special = [&](const std::string& token) -> int {
        auto it = special_tokens_.find(token);
        return (it != special_tokens_.end()) ? it->second : -1;
    };

    im_start_id_ = find_special("<|im_start|>");
    im_end_id_ = find_special("<|im_end|>");
    eot_id_ = find_special("<|endoftext|>");
    if (eot_id_ < 0) eot_id_ = find_special("<|end_of_text|>");
    if (eot_id_ < 0) eot_id_ = find_special("<|eot|>");
    eos_id_ = im_end_id_;
    if (eos_id_ < 0 && !eos_token_.empty()) {
        auto it = token_to_id_.find(eos_token_);
        if (it != token_to_id_.end()) eos_id_ = it->second;
    }
    if (eos_id_ < 0 && eot_id_ >= 0) {
        eos_id_ = eot_id_;
    }
    if (!eos_token_.empty()) {
        auto it = token_to_id_.find(eos_token_);
        if (it != token_to_id_.end()) extra_eos_ids_.insert(it->second);
    }
    const int eot_short_id = find_special("<|eot|>");
    if (eot_short_id >= 0 && im_end_id_ < 0) {
        extra_eos_ids_.insert(eot_short_id);
    }
    bos_id_ = bos_token_.empty() ? -1 : find_special(bos_token_);
    pad_id_ = pad_token_.empty() ? -1 : find_special(pad_token_);

    if (eos_token_.empty() && eos_id_ >= 0) {
        eos_token_ = raw_token(eos_id_);
    }

    rebuild_decoded_table();

    AILA_LOG_INFO("[Tokenizer] Special tokens: im_start=%d im_end=%d eot=%d total_special=%zu "
                  "eos=%d bos=%d pad=%d o200k_pretokenize=%d ignore_merges=%d",
                  im_start_id_, im_end_id_, eot_id_, special_tokens_.size(),
                  eos_id_, bos_id_, pad_id_,
                  o200k_pretokenize_ ? 1 : 0, ignore_merges_ ? 1 : 0);

    return true;
}


// ============================================================
// Pretokenize: split text into words
// ============================================================

std::vector<std::string> Tokenizer::pretokenize(const std::string& text) const {
    if (sentencepiece_bpe_) {
        return pretokenize_sentencepiece(text);
    }

    std::vector<std::string> result;
    if (text.empty()) return result;

    // Split on added/special tokens before regex pretokenization (matching
    // HuggingFace tokenizers AddedVocabulary semantics). This guarantees no
    // regex branch (space+punct, whitespace backtracking, letters, etc.) can
    // consume across a special-token boundary or see the start of a special
    // token as trailing non-whitespace for `\s+(?!\S)`.
    const std::string_view full(text);
    size_t plain_begin = 0;
    size_t pos = 0;
    while (pos < full.size()) {
        const std::string* matched = nullptr;
        const auto& bucket = special_by_first_byte_[static_cast<unsigned char>(full[pos])];
        for (const auto& token : bucket) {
            if (pos + token.size() <= full.size() &&
                full.compare(pos, token.size(), token) == 0) {
                matched = &token;
                break;
            }
        }
        if (matched) {
            if (pos > plain_begin) {
                pretokenize_plain_segment(full.substr(plain_begin, pos - plain_begin), result);
            }
            result.push_back(*matched);
            pos += matched->size();
            plain_begin = pos;
        } else {
            ++pos;
        }
    }
    if (plain_begin < full.size()) {
        pretokenize_plain_segment(full.substr(plain_begin), result);
    }

    return result;
}

void Tokenizer::pretokenize_plain_segment(std::string_view text,
                                          std::vector<std::string>& result) const {
    if (o200k_pretokenize_) {
        pretokenize_plain_segment_o200k(text, result);
        return;
    }
    size_t i = 0;
    while (i < text.size()) {
        const size_t start = i;
        const Utf8Char cur = decode_utf8_char(text, i);

        if (cur.cp == '\'' || cur.cp == 0x2019) {
            static const std::array<const char*, 6> contractions = {
                "s", "t", "re", "ve", "m", "ll"
            };
            for (const char* suffix : contractions) {
                if (is_ascii_case_insensitive_match(text, i + cur.bytes, suffix)) {
                    size_t len = cur.bytes + std::strlen(suffix);
                    result.emplace_back(text.substr(i, len));
                    i += len;
                    break;
                }
            }
            if (i != start) {
                continue;
            }
            if (is_ascii_case_insensitive_match(text, i + cur.bytes, "d")) {
                result.emplace_back(text.substr(i, cur.bytes + 1));
                i += cur.bytes + 1;
                continue;
            }
        }

        if (!is_newline_cp(cur.cp) && !is_letter_cp(cur.cp) && !is_digit_cp(cur.cp)) {
            size_t j = i + cur.bytes;
            if (j < text.size()) {
                Utf8Char next = decode_utf8_char(text, j);
                if (is_letter_or_mark_cp(next.cp)) {
                    while (j < text.size()) {
                        Utf8Char cp = decode_utf8_char(text, j);
                        if (!is_letter_or_mark_cp(cp.cp)) {
                            break;
                        }
                        j += cp.bytes;
                    }
                    result.emplace_back(text.substr(start, j - start));
                    i = j;
                    continue;
                }
            }
        }

        if (is_letter_or_mark_cp(cur.cp)) {
            size_t j = i + cur.bytes;
            while (j < text.size()) {
                Utf8Char cp = decode_utf8_char(text, j);
                if (!is_letter_or_mark_cp(cp.cp)) {
                    break;
                }
                j += cp.bytes;
            }
            result.emplace_back(text.substr(start, j - start));
            i = j;
            continue;
        }

        if (is_digit_cp(cur.cp)) {
            result.emplace_back(text.substr(i, cur.bytes));
            i += cur.bytes;
            continue;
        }

        if (cur.cp == ' ') {
            size_t j = i + cur.bytes;
            if (j < text.size()) {
                Utf8Char next = decode_utf8_char(text, j);
                if (is_punctuation_or_symbol_cp(next.cp) &&
                    !is_letter_or_mark_cp(next.cp) &&
                    !is_digit_cp(next.cp) &&
                    !is_whitespace_cp(next.cp)) {
                    while (j < text.size()) {
                        Utf8Char cp = decode_utf8_char(text, j);
                        if (is_whitespace_cp(cp.cp) || is_letter_or_mark_cp(cp.cp) || is_digit_cp(cp.cp)) {
                            break;
                        }
                        j += cp.bytes;
                    }
                    while (j < text.size()) {
                        Utf8Char cp = decode_utf8_char(text, j);
                        if (!is_newline_cp(cp.cp)) {
                            break;
                        }
                        j += cp.bytes;
                    }
                    result.emplace_back(text.substr(start, j - start));
                    i = j;
                    continue;
                }
            }
        }

        if (is_punctuation_or_symbol_cp(cur.cp) &&
            !is_letter_or_mark_cp(cur.cp) &&
            !is_digit_cp(cur.cp) &&
            !is_whitespace_cp(cur.cp)) {
            size_t j = i + cur.bytes;
            while (j < text.size()) {
                Utf8Char cp = decode_utf8_char(text, j);
                if (is_whitespace_cp(cp.cp) || is_letter_or_mark_cp(cp.cp) || is_digit_cp(cp.cp)) {
                    break;
                }
                j += cp.bytes;
            }
            while (j < text.size()) {
                Utf8Char cp = decode_utf8_char(text, j);
                if (!is_newline_cp(cp.cp)) {
                    break;
                }
                j += cp.bytes;
            }
            result.emplace_back(text.substr(start, j - start));
            i = j;
            continue;
        }

        if (is_whitespace_cp(cur.cp)) {
            size_t j = i;
            size_t last_ws = i;
            while (j < text.size()) {
                Utf8Char cp = decode_utf8_char(text, j);
                if (!is_whitespace_cp(cp.cp) || is_newline_cp(cp.cp)) {
                    break;
                }
                last_ws = j;
                j += cp.bytes;
            }
            if (j < text.size()) {
                Utf8Char cp = decode_utf8_char(text, j);
                if (is_newline_cp(cp.cp)) {
                    while (j < text.size()) {
                        Utf8Char nl = decode_utf8_char(text, j);
                        if (!is_newline_cp(nl.cp)) {
                            break;
                        }
                        j += nl.bytes;
                    }
                    result.emplace_back(text.substr(start, j - start));
                    i = j;
                    continue;
                }
                // `\s+(?!\S)` on a run followed by a non-whitespace
                // character: keep the final character for the next branch
                // (`[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+`,
                // ` ?[^\s\p{L}\p{M}\p{N}]+` or standalone `\s+`).
                if (last_ws > start) {
                    result.emplace_back(text.substr(start, last_ws - start));
                    i = last_ws;
                    continue;
                }
            }
            if (j == start) {
                j += cur.bytes;
            }
            while (j < text.size()) {
                Utf8Char cp = decode_utf8_char(text, j);
                if (!is_whitespace_cp(cp.cp) || is_newline_cp(cp.cp)) {
                    break;
                }
                j += cp.bytes;
            }
            result.emplace_back(text.substr(start, j - start));
            i = j;
            continue;
        }

        result.emplace_back(text.substr(i, cur.bytes));
        i += cur.bytes;
    }
}

void Tokenizer::pretokenize_plain_segment_o200k(std::string_view text,
                                                std::vector<std::string>& result) const {
    // Emulates the o200k Split pattern declared in tokenizer.json
    // (pre_tokenizer.pretokenizers[0]), alternatives in regex order:
    //   1|2  [^\r\n\p{L}\p{N}]? U* L+ (?i:'s|'t|'re|'ve|'m|'ll|'d)?
    //        [^\r\n\p{L}\p{N}]? U+ L* (?i:'s|'t|'re|'ve|'m|'ll|'d)?
    //   3    \p{N}{1,3}
    //   4     ?[^\s\p{L}\p{N}]+[\r\n/]*
    //   5-7  \s*[\r\n]+ | \s+(?!\S) | \s+
    size_t i = 0;
    while (i < text.size()) {
        const size_t start = i;
        const Utf8Char cur = decode_utf8_char(text, i);

        size_t word_end = 0;
        for (int with_prefix = 1; with_prefix >= 0 && word_end == 0; --with_prefix) {
            size_t p = i;
            if (with_prefix != 0) {
                if (is_newline_cp(cur.cp) || is_letter_cp(cur.cp) || is_digit_cp(cur.cp)) {
                    continue;
                }
                p = i + cur.bytes;
                if (p >= text.size()) continue;
            }
            size_t run_end = p;
            while (run_end < text.size()) {
                const Utf8Char cp = decode_utf8_char(text, run_end);
                if (!is_letter_or_mark_cp(cp.cp)) break;
                run_end += cp.bytes;
            }
            if (run_end == p) continue;

            size_t upper_end = p;
            size_t last_caseless_end = 0;
            while (upper_end < run_end) {
                const Utf8Char cp = decode_utf8_char(text, upper_end);
                if (!o200k_upper_class_cp(cp.cp)) break;
                if (o200k_lower_class_cp(cp.cp)) last_caseless_end = upper_end + cp.bytes;
                upper_end += cp.bytes;
            }
            if (upper_end < run_end) {
                word_end = upper_end;
                while (word_end < run_end) {
                    const Utf8Char cp = decode_utf8_char(text, word_end);
                    if (!o200k_lower_class_cp(cp.cp)) break;
                    word_end += cp.bytes;
                }
            } else if (last_caseless_end != 0) {
                word_end = last_caseless_end;
            } else if (upper_end > p) {
                word_end = run_end;
            }
            if (word_end == 0) continue;
            word_end += o200k_contraction_len(text, word_end);
        }
        if (word_end != 0) {
            result.emplace_back(text.substr(start, word_end - start));
            i = word_end;
            continue;
        }

        // Alternative 3: \p{N}{1,3}
        if (is_digit_cp(cur.cp)) {
            size_t j = i;
            size_t digits = 0;
            while (j < text.size() && digits < 3) {
                const Utf8Char cp = decode_utf8_char(text, j);
                if (!is_digit_cp(cp.cp)) break;
                j += cp.bytes;
                ++digits;
            }
            result.emplace_back(text.substr(start, j - start));
            i = j;
            continue;
        }

        // Alternative 4: ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
        // Marks (\p{M}) are not letters, so they belong to this symbol class.
        {
            auto is_symbol_class = [](uint32_t cp) {
                return !is_whitespace_cp(cp) && !is_letter_cp(cp) && !is_digit_cp(cp);
            };
            size_t j = i;
            uint32_t next_cp = cur.cp;
            if (cur.cp == ' ' && i + cur.bytes < text.size()) {
                j = i + cur.bytes;
                next_cp = decode_utf8_char(text, j).cp;
            }
            if (is_symbol_class(next_cp)) {
                while (j < text.size()) {
                    const Utf8Char cp = decode_utf8_char(text, j);
                    if (!is_symbol_class(cp.cp)) break;
                    j += cp.bytes;
                }
                while (j < text.size()) {
                    const Utf8Char cp = decode_utf8_char(text, j);
                    if (!is_newline_cp(cp.cp) && cp.cp != '/') break;
                    j += cp.bytes;
                }
                result.emplace_back(text.substr(start, j - start));
                i = j;
                continue;
            }
        }

        // Alternatives 5-7 (whitespace): \s*[\r\n]+ then \s+(?!\S) then \s+.
        if (is_whitespace_cp(cur.cp)) {
            size_t j = i;
            size_t prev_boundary = i;
            size_t run_cps = 0;
            size_t last_nl_end = 0;
            while (j < text.size()) {
                const Utf8Char cp = decode_utf8_char(text, j);
                if (!is_whitespace_cp(cp.cp)) break;
                if (is_newline_cp(cp.cp)) {
                    last_nl_end = j + cp.bytes;
                }
                prev_boundary = j;
                ++run_cps;
                j += cp.bytes;
            }
            if (last_nl_end != 0) {
                result.emplace_back(text.substr(start, last_nl_end - start));
                i = last_nl_end;
                continue;
            }
            if (j < text.size() && run_cps >= 2) {
                result.emplace_back(text.substr(start, prev_boundary - start));
                i = prev_boundary;
                continue;
            }
            result.emplace_back(text.substr(start, j - start));
            i = j;
            continue;
        }

        result.emplace_back(text.substr(start, cur.bytes));
        i += cur.bytes;
    }
}

std::vector<std::string> Tokenizer::pretokenize_sentencepiece(
    const std::string& text) const {
    std::vector<std::string> result;
    size_t i = 0;
    size_t plain_begin = 0;

    auto flush_plain = [&](size_t end) {
        if (end <= plain_begin) return;
        std::string normalized;
        normalized.reserve(end - plain_begin);
        for (size_t p = plain_begin; p < end; ++p) {
            if (text[p] == ' ') {
                normalized += "▁";
            } else {
                normalized.push_back(text[p]);
            }
        }
        if (!normalized.empty()) result.push_back(std::move(normalized));
    };

    while (i < text.size()) {
        const std::string* match = nullptr;
        const auto& bucket = special_by_first_byte_[static_cast<unsigned char>(text[i])];
        for (const auto& token : bucket) {
            if (i + token.size() <= text.size() &&
                text.compare(i, token.size(), token) == 0) {
                match = &token;
                break;
            }
        }
        if (match) {
            flush_plain(i);
            result.push_back(*match);
            i += match->size();
            plain_begin = i;
        } else {
            ++i;
        }
    }
    flush_plain(text.size());
    return result;
}

// ============================================================
// BPE encode: O(L log L) integer-indexed linked list + min-heap
// ============================================================

void Tokenizer::bpe_encode(std::string_view word, std::vector<int>& out_ids) const {
    if (word.empty()) return;

    struct BpeNode {
        int32_t prev = -1;
        int32_t next = -1;
        uint32_t sym = kUnknownSymbol;
        uint32_t version = 0;
        size_t byte_offset = 0;
        uint32_t byte_len = 0;
        bool alive = true;
    };

    std::vector<BpeNode> nodes;
    nodes.reserve(word.size());

    if (sentencepiece_bpe_) {
        std::string utf8_key;
        size_t i = 0;
        while (i < word.size()) {
            const Utf8Char cp = decode_utf8_char(word, i);
            uint32_t sym = kUnknownSymbol;
            if (cp.bytes == 1 && static_cast<unsigned char>(word[i]) < 0x80) {
                sym = ascii_to_sym_[static_cast<unsigned char>(word[i])];
            } else {
                utf8_key.assign(word.data() + i, cp.bytes);
                auto it = piece_to_sym_.find(utf8_key);
                if (it != piece_to_sym_.end()) {
                    sym = it->second;
                }
            }
            const int32_t idx = static_cast<int32_t>(nodes.size());
            nodes.push_back(BpeNode{
                idx - 1,
                -1,
                sym,
                0,
                i,
                static_cast<uint32_t>(cp.bytes),
                true,
            });
            if (idx > 0) {
                nodes[static_cast<size_t>(idx - 1)].next = idx;
            }
            i += cp.bytes;
        }
    } else {
        for (size_t i = 0; i < word.size(); ++i) {
            const uint32_t sym = byte_to_sym_[static_cast<unsigned char>(word[i])];
            const int32_t idx = static_cast<int32_t>(nodes.size());
            nodes.push_back(BpeNode{
                idx - 1,
                -1,
                sym,
                0,
                i,
                1,
                true,
            });
            if (idx > 0) {
                nodes[static_cast<size_t>(idx - 1)].next = idx;
            }
        }
    }

    if (nodes.empty()) return;

    if (nodes.size() > 1 && !pair_merges_.empty()) {
        struct HeapEntry {
            int32_t rank;
            int32_t left;
            int32_t right;
            uint32_t left_version;
            uint32_t right_version;
            uint32_t merged_sym;
        };
        struct HeapEntryGreater {
            bool operator()(const HeapEntry& a, const HeapEntry& b) const noexcept {
                if (a.rank != b.rank) return a.rank > b.rank;
                return a.left > b.left;
            }
        };

        std::vector<HeapEntry> heap_storage;
        heap_storage.reserve(nodes.size());
        std::priority_queue<HeapEntry, std::vector<HeapEntry>, HeapEntryGreater> heap(
            HeapEntryGreater{}, std::move(heap_storage));

        auto push_pair = [&](int32_t left_idx, int32_t right_idx) {
            if (left_idx < 0 || right_idx < 0) return;
            const BpeNode& left = nodes[static_cast<size_t>(left_idx)];
            const BpeNode& right = nodes[static_cast<size_t>(right_idx)];
            if (left.sym == kUnknownSymbol || right.sym == kUnknownSymbol) return;
            auto it = pair_merges_.find(pack_pair(left.sym, right.sym));
            if (it == pair_merges_.end()) return;
            heap.push(HeapEntry{
                it->second.rank,
                left_idx,
                right_idx,
                left.version,
                right.version,
                it->second.merged_sym,
            });
        };

        for (size_t i = 0; i + 1 < nodes.size(); ++i) {
            push_pair(static_cast<int32_t>(i), static_cast<int32_t>(i + 1));
        }

        while (!heap.empty()) {
            const HeapEntry top = heap.top();
            heap.pop();

            BpeNode& left = nodes[static_cast<size_t>(top.left)];
            BpeNode& right = nodes[static_cast<size_t>(top.right)];
            if (!left.alive || !right.alive) continue;
            if (left.next != top.right) continue;
            if (left.version != top.left_version || right.version != top.right_version) continue;

            left.sym = top.merged_sym;
            left.version++;
            right.alive = false;

            const int32_t next_idx = right.next;
            left.next = next_idx;
            if (next_idx >= 0) {
                nodes[static_cast<size_t>(next_idx)].prev = top.left;
            }

            if (left.prev >= 0) {
                push_pair(left.prev, top.left);
            }
            if (next_idx >= 0) {
                push_pair(top.left, next_idx);
            }
        }
    }

    auto emit_byte_fallback = [&](std::string_view bytes) {
        for (const char ch : bytes) {
            const int fb_id = byte_fallback_ids_[static_cast<unsigned char>(ch)];
            if (fb_id >= 0) {
                out_ids.push_back(fb_id);
            }
        }
    };

    for (int32_t idx = 0; idx >= 0; idx = nodes[static_cast<size_t>(idx)].next) {
        const BpeNode& node = nodes[static_cast<size_t>(idx)];
        if (node.sym != kUnknownSymbol) {
            const int tok_id = sym_to_token_id_[node.sym];
            if (tok_id >= 0) {
                out_ids.push_back(tok_id);
            } else if (sentencepiece_bpe_) {
                auto piece_it = non_vocab_sym_pieces_.find(node.sym);
                if (piece_it != non_vocab_sym_pieces_.end()) {
                    emit_byte_fallback(piece_it->second);
                }
            }
        } else if (sentencepiece_bpe_) {
            emit_byte_fallback(word.substr(node.byte_offset, node.byte_len));
        }
    }
}

// ============================================================
// Encode: text -> token IDs
// ============================================================

std::vector<int> Tokenizer::encode(const std::string& text) const {
    if (tekken_bpe_) {
        std::vector<int> ids;
        auto pieces = pretokenize_tekken(text);
        for (const auto& piece : pieces) {
            auto sp_it = special_tokens_.find(piece);
            if (sp_it != special_tokens_.end()) {
                ids.push_back(sp_it->second);
                continue;
            }
            auto sub = tekken_bpe_encode(piece);
            ids.insert(ids.end(), sub.begin(), sub.end());
        }
        return ids;
    }
    std::vector<int> ids;
    auto words = pretokenize(text);

    for (const auto& word : words) {
        auto sp_it = special_tokens_.find(word);
        if (sp_it != special_tokens_.end()) {
            ids.push_back(sp_it->second);
            continue;
        }

        // tokenizer.json model.ignore_merges: emit a pre-tokenized piece
        // directly when its byte-level representation is already in the vocab.
        if (ignore_merges_ && !sentencepiece_bpe_ && !word.empty()) {
            static const std::array<std::string, 256> kByteToUnicode = [] {
                std::array<std::string, 256> table{};
                const auto b2u = byte_to_unicode();
                for (int b = 0; b < 256; ++b) {
                    auto it = b2u.find(static_cast<uint8_t>(b));
                    table[static_cast<size_t>(b)] = (it != b2u.end())
                        ? it->second
                        : std::string(1, static_cast<char>(b));
                }
                return table;
            }();
            std::string joined;
            joined.reserve(word.size() * 2);
            for (unsigned char b : word) {
                joined += kByteToUnicode[b];
            }
            auto direct = token_to_id_.find(joined);
            if (direct != token_to_id_.end()) {
                ids.push_back(direct->second);
                continue;
            }
        }

        bpe_encode(word, ids);
    }

    return ids;
}

// ============================================================
// Decode
// ============================================================

std::string Tokenizer::compute_decoded_token(int token_id) const {
    if (token_id < 0 || token_id >= static_cast<int>(id_to_token_.size())) {
        return "";
    }

    const std::string& token = id_to_token_[token_id];

    if (tekken_bpe_) {
        if (token_id < tekken_num_special_tokens_) {
            if (true_special_token_ids_.count(token_id)) {
                return "";
            }
            return token;
        }
        return token;
    }

    if (true_special_token_ids_.count(token_id)) {
        // Keep think markers and ASR text tags visible so users and downstreams can parse them.
        if (token == "<think>" || token == "</think>" || token == "<asr_text>" ||
            token == "<|start|>" || token == "<|message|>" || token == "<|eom|>") {
            return token;
        }
        return "";
    }
    if (added_token_ids_.count(token_id)) {
        return token;
    }

    if (sentencepiece_bpe_) {
        if (token.size() == 6 && token[0] == '<' && token[1] == '0' &&
            token[2] == 'x' && token[5] == '>') {
            auto hex_value = [](char c) -> int {
                if (c >= '0' && c <= '9') return c - '0';
                if (c >= 'A' && c <= 'F') return c - 'A' + 10;
                if (c >= 'a' && c <= 'f') return c - 'a' + 10;
                return -1;
            };
            const int hi = hex_value(token[3]);
            const int lo = hex_value(token[4]);
            if (hi >= 0 && lo >= 0) {
                return std::string(1, static_cast<char>((hi << 4) | lo));
            }
        }
        std::string result = token;
        const std::string marker = "▁";
        size_t pos = 0;
        while ((pos = result.find(marker, pos)) != std::string::npos) {
            result.replace(pos, marker.size(), " ");
            ++pos;
        }
        return result;
    }

    static const auto u2b = unicode_to_byte();
    std::string result;

    size_t i = 0;
    while (i < token.size()) {
        bool matched = false;
        for (int len = 4; len >= 1; len--) {
            if (i + len <= token.size()) {
                std::string sub = token.substr(i, len);
                auto it = u2b.find(sub);
                if (it != u2b.end()) {
                    result += static_cast<char>(it->second);
                    i += len;
                    matched = true;
                    break;
                }
            }
        }
        if (!matched) {
            result += token[i];
            i++;
        }
    }

    return result;
}

void Tokenizer::rebuild_decoded_table() {
    decoded_tokens_.clear();
    decoded_tokens_.resize(id_to_token_.size());
    for (size_t i = 0; i < id_to_token_.size(); ++i) {
        decoded_tokens_[i] = compute_decoded_token(static_cast<int>(i));
    }
}

void Tokenizer::update_decoded_token(int token_id) {
    if (token_id < 0 || token_id >= static_cast<int>(id_to_token_.size())) {
        return;
    }
    if (decoded_tokens_.size() != id_to_token_.size()) {
        rebuild_decoded_table();
        return;
    }
    decoded_tokens_[static_cast<size_t>(token_id)] = compute_decoded_token(token_id);
}

std::string_view Tokenizer::decode_view(int token_id) const noexcept {
    if (token_id < 0 || token_id >= static_cast<int>(decoded_tokens_.size())) {
        return {};
    }
    return decoded_tokens_[static_cast<size_t>(token_id)];
}

std::string Tokenizer::decode(int token_id) const {
    return std::string(decode_view(token_id));
}

std::string Tokenizer::decode(const std::vector<int>& token_ids) const {
    size_t total_size = 0;
    for (int id : token_ids) {
        total_size += decode_view(id).size();
    }
    std::string result;
    result.reserve(total_size);
    for (int id : token_ids) {
        const std::string_view piece = decode_view(id);
        result.append(piece.data(), piece.size());
    }
    return result;
}

// ============================================================
// Apply ChatML template
// ============================================================

std::vector<int> Tokenizer::apply_chat_template(
    const std::string& system_prompt,
    const std::string& user_message) const {

    if (tekken_bpe_) {
        std::vector<int> ids;
        ids.push_back(bos_id_ >= 0 ? bos_id_ : 1);
        const std::string effort = aila::env::read_string("AILA_MISTRAL_REASONING_EFFORT", "low");
        if (!effort.empty() && effort != "none") {
            const int ms_start = special_token_id("[MODEL_SETTINGS]");
            const int ms_end = special_token_id("[/MODEL_SETTINGS]");
            if (ms_start >= 0 && ms_end >= 0) {
                ids.push_back(ms_start);
                auto j = encode("{\"reasoning_effort\": \"" + effort + "\"}");
                ids.insert(ids.end(), j.begin(), j.end());
                ids.push_back(ms_end);
            }
        }
        if (!system_prompt.empty()) {
            const int sys_start = special_token_id("[SYSTEM_PROMPT]");
            const int sys_end = special_token_id("[/SYSTEM_PROMPT]");
            if (sys_start >= 0 && sys_end >= 0) {
                ids.push_back(sys_start);
                auto s = encode(system_prompt);
                ids.insert(ids.end(), s.begin(), s.end());
                ids.push_back(sys_end);
            }
        }
        ids.push_back(im_start_id_); // [INST] = 3
        auto u = encode(user_message);
        ids.insert(ids.end(), u.begin(), u.end());
        ids.push_back(im_end_id_);   // [/INST] = 4
        return ids;
    }

    std::vector<int> ids;
    std::string cleaned_user_message = user_message;
    bool disable_think = false;

    auto rtrim = [](std::string& s) {
        while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) {
            s.pop_back();
        }
    };

    rtrim(cleaned_user_message);
    const std::string kNoThinkCmd = "/no_think";
    if (cleaned_user_message.size() >= kNoThinkCmd.size()) {
        size_t pos = cleaned_user_message.size() - kNoThinkCmd.size();
        if (cleaned_user_message.compare(pos, kNoThinkCmd.size(), kNoThinkCmd) == 0) {
            bool boundary_ok = (pos == 0) ||
                               std::isspace(static_cast<unsigned char>(cleaned_user_message[pos - 1]));
            if (boundary_ok) {
                disable_think = true;
                cleaned_user_message.erase(pos);
                rtrim(cleaned_user_message);
            }
        }
    }

    if (!system_prompt.empty()) {
        ids.push_back(im_start_id_);
        auto sys_tokens = encode("system\n" + system_prompt);
        ids.insert(ids.end(), sys_tokens.begin(), sys_tokens.end());
        ids.push_back(im_end_id_);
        auto nl = encode("\n");
        ids.insert(ids.end(), nl.begin(), nl.end());
    }

    ids.push_back(im_start_id_);
    auto user_tokens = encode("user\n" + cleaned_user_message);
    ids.insert(ids.end(), user_tokens.begin(), user_tokens.end());
    ids.push_back(im_end_id_);
    auto nl = encode("\n");
    ids.insert(ids.end(), nl.begin(), nl.end());

    ids.push_back(im_start_id_);
    auto asst_tokens = encode("assistant\n");
    ids.insert(ids.end(), asst_tokens.begin(), asst_tokens.end());

    // Only attempt to skip thinking when user explicitly appends "/no_think".
    if (disable_think) {
        auto end_think_it = special_tokens_.find("</think>");
        if (end_think_it != special_tokens_.end()) {
            auto nl_tokens = encode("\n");
            ids.push_back(end_think_it->second);
            ids.insert(ids.end(), nl_tokens.begin(), nl_tokens.end());

            // Reinforce no-think behavior with an explicit assistant prefix.
            auto direct_tokens = encode("Please answer directly and briefly.\n");
            ids.insert(ids.end(), direct_tokens.begin(), direct_tokens.end());
        }
    }

    return ids;
}

// ============================================================
// Check EOS
// ============================================================

bool Tokenizer::is_eos(int token_id) const {
    if (token_id < 0) return false;
    return token_id == eos_id_ || token_id == eot_id_ ||
           extra_eos_ids_.find(token_id) != extra_eos_ids_.end();
}

namespace {

std::string base64_decode_bytes(std::string_view src) {
    static const std::array<int8_t, 256> kTbl = [] {
        std::array<int8_t, 256> t{};
        t.fill(-1);
        for (int i = 0; i < 26; ++i) {
            t[static_cast<unsigned char>('A' + i)] = static_cast<int8_t>(i);
            t[static_cast<unsigned char>('a' + i)] = static_cast<int8_t>(26 + i);
        }
        for (int i = 0; i < 10; ++i) {
            t[static_cast<unsigned char>('0' + i)] = static_cast<int8_t>(52 + i);
        }
        t[static_cast<unsigned char>('+')] = 62;
        t[static_cast<unsigned char>('/')] = 63;
        return t;
    }();
    std::string out;
    out.reserve((src.size() * 3) / 4);
    uint32_t buf = 0;
    int bits = 0;
    for (char ch : src) {
        if (ch == '=') break;
        const int8_t val = kTbl[static_cast<unsigned char>(ch)];
        if (val < 0) continue;
        buf = (buf << 6) | static_cast<uint32_t>(val);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<char>((buf >> bits) & 0xFFu));
        }
    }
    return out;
}

bool is_tekken_upper_like(uint32_t cp) {
    return (cp >= 'A' && cp <= 'Z') || (cp >= 0x80 && is_letter_cp(cp)) || is_mark_cp(cp);
}

bool is_tekken_lower_like(uint32_t cp) {
    return (cp >= 'a' && cp <= 'z') || (cp >= 0x80 && is_letter_cp(cp)) || is_mark_cp(cp);
}

bool is_tekken_not_crlf_ln(uint32_t cp) {
    return !is_newline_cp(cp) && !is_letter_or_mark_cp(cp) && !is_digit_cp(cp);
}

bool is_tekken_punct(uint32_t cp) {
    return !is_whitespace_cp(cp) && !is_letter_or_mark_cp(cp) && !is_digit_cp(cp);
}

size_t match_tekken_letters(std::string_view text, size_t start) {
    // Matches branches 1 & 2:
    //   [^\r\n\p{L}\p{N}]? U* L+
    //   [^\r\n\p{L}\p{N}]? U+ L*
    auto try_from = [&](size_t pos) -> size_t {
        if (pos >= text.size()) return 0;
        std::vector<size_t> ends;
        std::vector<uint32_t> cps;
        size_t cur = pos;
        while (cur < text.size()) {
            const Utf8Char ch = decode_utf8_char(text, cur);
            if (!is_tekken_upper_like(ch.cp) && !is_tekken_lower_like(ch.cp)) break;
            cps.push_back(ch.cp);
            cur += ch.bytes;
            ends.push_back(cur);
        }
        if (cps.empty()) return 0;
        const size_t n = cps.size();
        // Branch 1: longest U* L+
        for (size_t len = n; len >= 1; --len) {
            if (!is_tekken_lower_like(cps[len - 1])) continue;
            size_t split = len - 1;
            while (split > 0 && is_tekken_lower_like(cps[split - 1])) --split;
            bool ok = true;
            for (size_t k = 0; k < split; ++k) {
                if (!is_tekken_upper_like(cps[k])) { ok = false; break; }
            }
            if (ok) return ends[len - 1];
        }
        // Branch 2: longest U+ L*
        size_t u = 0;
        while (u < n && is_tekken_upper_like(cps[u])) ++u;
        if (u > 0) {
            size_t end = u;
            while (end < n && is_tekken_lower_like(cps[end])) ++end;
            return ends[end - 1];
        }
        return 0;
    };

    const size_t direct = try_from(start);
    const Utf8Char first = decode_utf8_char(text, start);
    if (is_tekken_not_crlf_ln(first.cp)) {
        const size_t with_prefix = try_from(start + first.bytes);
        if (with_prefix > 0) return with_prefix;
    }
    return direct;
}

} // namespace

bool Tokenizer::load_tekken_json(const std::string& tekken_path) {
    try {
        std::ifstream tf(tekken_path, std::ios::binary);
        if (!tf.is_open()) {
            AILA_LOG_ERROR("[Tokenizer] Cannot open tekken.json: %s", tekken_path.c_str());
            return false;
        }
        std::string tj_str((std::istreambuf_iterator<char>(tf)),
                           std::istreambuf_iterator<char>());
        tf.close();

        simdjson::dom::parser parser;
        simdjson::dom::element root = parser.parse(tj_str);

        int num_special = 1000;
        int vocab_size = 262144;
        simdjson::dom::element cfg;
        if (root.at_key("config").get(cfg) == simdjson::SUCCESS && cfg.is_object()) {
            int64_t v = 0;
            if (cfg.at_key("default_num_special_tokens").get_int64().get(v) == simdjson::SUCCESS && v > 0) {
                num_special = static_cast<int>(v);
            }
            if (cfg.at_key("default_vocab_size").get_int64().get(v) == simdjson::SUCCESS && v > 0) {
                vocab_size = static_cast<int>(v);
            }
        }

        tekken_bpe_ = true;
        tekken_num_special_tokens_ = num_special;
        id_to_token_.assign(static_cast<size_t>(vocab_size), std::string{});
        tekken_bytes_to_rank_.reserve(static_cast<size_t>(vocab_size));

        simdjson::dom::array sp_arr;
        if (root.at_key("special_tokens").get_array().get(sp_arr) == simdjson::SUCCESS) {
            for (simdjson::dom::element item : sp_arr) {
                int64_t rank = -1;
                std::string_view tok_sv;
                bool is_ctrl = true;
                if (item.at_key("rank").get_int64().get(rank) != simdjson::SUCCESS) continue;
                if (item.at_key("token_str").get_string().get(tok_sv) != simdjson::SUCCESS) continue;
                (void)item.at_key("is_control").get_bool().get(is_ctrl);
                if (rank < 0 || rank >= vocab_size) continue;
                const int id = static_cast<int>(rank);
                std::string tok(tok_sv);
                id_to_token_[static_cast<size_t>(id)] = tok;
                if (is_ctrl) true_special_token_ids_.insert(id);
                else added_token_ids_.insert(id);
                if (!tok.empty() && tok.rfind("<SPECIAL_", 0) != 0) {
                    special_tokens_[tok] = id;
                    token_to_id_[tok] = id;
                }
            }
        }
        rebuild_special_token_index();

        bos_id_ = 1;
        eos_id_ = 2;
        eot_id_ = 2;
        im_start_id_ = 3;
        im_end_id_ = 4;
        bos_token_ = "<s>";
        eos_token_ = "</s>";

        size_t loaded_vocab = 0;
        simdjson::dom::array v_arr;
        if (root.at_key("vocab").get_array().get(v_arr) == simdjson::SUCCESS) {
            for (simdjson::dom::element item : v_arr) {
                int64_t rank = -1;
                std::string_view b64;
                if (item.at_key("rank").get_int64().get(rank) != simdjson::SUCCESS) continue;
                if (item.at_key("token_bytes").get_string().get(b64) != simdjson::SUCCESS) continue;
                const int id = static_cast<int>(rank) + num_special;
                if (id < 0 || id >= static_cast<int>(id_to_token_.size())) continue;
                std::string bytes = base64_decode_bytes(b64);
                id_to_token_[static_cast<size_t>(id)] = bytes;
                if (tekken_bytes_to_rank_.find(bytes) == tekken_bytes_to_rank_.end()) {
                    tekken_bytes_to_rank_.emplace(std::move(bytes), static_cast<int>(rank));
                }
                ++loaded_vocab;
            }
        }

        rebuild_decoded_table();

        AILA_LOG_INFO("[Tokenizer] Loaded tekken.json: vocab=%zu special=%d total=%zu",
                      loaded_vocab, num_special, id_to_token_.size());
        return loaded_vocab > 0;
    } catch (const std::exception& e) {
        AILA_LOG_ERROR("[Tokenizer] Failed to load tekken.json: %s", e.what());
        return false;
    }
}

std::vector<std::string> Tokenizer::pretokenize_tekken(std::string_view text) const {
    std::vector<std::string> result;
    if (text.empty()) return result;

    auto split_plain = [&](std::string_view seg) {
        size_t i = 0;
        while (i < seg.size()) {
            // 1 & 2: optional non-crlf/letter/digit + letter run
            const size_t l_end = match_tekken_letters(seg, i);
            if (l_end > i) {
                result.emplace_back(seg.substr(i, l_end - i));
                i = l_end;
                continue;
            }
            const Utf8Char cur = decode_utf8_char(seg, i);
            // 3: right-aligned 3-digit grouping
            if (is_digit_cp(cur.cp)) {
                size_t scan = i;
                size_t count = 0;
                std::vector<size_t> d_ends;
                while (scan < seg.size()) {
                    const Utf8Char dc = decode_utf8_char(seg, scan);
                    if (!is_digit_cp(dc.cp)) break;
                    scan += dc.bytes;
                    d_ends.push_back(scan);
                    ++count;
                }
                const size_t take = (count % 3 == 0) ? 3 : (count % 3);
                result.emplace_back(seg.substr(i, d_ends[take - 1] - i));
                i = d_ends[take - 1];
                continue;
            }
            // 4:  ?[^\s\p{L}\p{N}]+[\r\n/]*
            if (is_tekken_punct(cur.cp) ||
                (cur.cp == ' ' && i + cur.bytes < seg.size() &&
                 is_tekken_punct(decode_utf8_char(seg, i + cur.bytes).cp))) {
                size_t j = (cur.cp == ' ') ? (i + cur.bytes) : i;
                while (j < seg.size()) {
                    const Utf8Char pc = decode_utf8_char(seg, j);
                    if (!is_tekken_punct(pc.cp)) break;
                    j += pc.bytes;
                }
                while (j < seg.size()) {
                    const Utf8Char nc = decode_utf8_char(seg, j);
                    if (nc.cp != '\r' && nc.cp != '\n' && nc.cp != '/') break;
                    j += nc.bytes;
                }
                result.emplace_back(seg.substr(i, j - i));
                i = j;
                continue;
            }
            // 5, 6, 7: whitespace runs
            if (is_whitespace_cp(cur.cp)) {
                size_t j = i;
                size_t last_nl_end = 0;
                size_t last_ws_start = i;
                while (j < seg.size()) {
                    const Utf8Char wc = decode_utf8_char(seg, j);
                    if (!is_whitespace_cp(wc.cp)) break;
                    last_ws_start = j;
                    j += wc.bytes;
                    if (is_newline_cp(wc.cp)) last_nl_end = j;
                }
                if (last_nl_end > i) {
                    result.emplace_back(seg.substr(i, last_nl_end - i));
                    i = last_nl_end;
                } else if (j < seg.size() && last_ws_start > i) {
                    // \s+(?!\S): leave the final whitespace char for the next token
                    result.emplace_back(seg.substr(i, last_ws_start - i));
                    i = last_ws_start;
                } else {
                    result.emplace_back(seg.substr(i, j - i));
                    i = j;
                }
                continue;
            }
            // Fallback single codepoint
            result.emplace_back(seg.substr(i, cur.bytes));
            i += cur.bytes;
        }
    };

    size_t i = 0;
    size_t plain_begin = 0;
    while (i < text.size()) {
        const std::string* match = nullptr;
        const auto& bucket = special_by_first_byte_[static_cast<unsigned char>(text[i])];
        for (const auto& tok : bucket) {
            if (i + tok.size() <= text.size() &&
                text.compare(i, tok.size(), tok) == 0) {
                match = &tok;
                break;
            }
        }
        if (match) {
            if (i > plain_begin) split_plain(text.substr(plain_begin, i - plain_begin));
            result.push_back(*match);
            i += match->size();
            plain_begin = i;
        } else {
            ++i;
        }
    }
    if (plain_begin < text.size()) split_plain(text.substr(plain_begin));
    return result;
}

std::vector<int> Tokenizer::tekken_bpe_encode(const std::string& piece) const {
    if (piece.empty()) return {};
    auto full_it = tekken_bytes_to_rank_.find(piece);
    if (full_it != tekken_bytes_to_rank_.end()) {
        return {full_it->second + tekken_num_special_tokens_};
    }

    std::vector<std::string> parts;
    parts.reserve(piece.size());
    for (unsigned char b : piece) {
        parts.emplace_back(1, static_cast<char>(b));
    }

    std::string merged;
    while (parts.size() > 1) {
        int best_rank = INT_MAX;
        size_t best_idx = parts.size();
        for (size_t i = 0; i + 1 < parts.size(); ++i) {
            merged.assign(parts[i]);
            merged.append(parts[i + 1]);
            auto it = tekken_bytes_to_rank_.find(merged);
            if (it != tekken_bytes_to_rank_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = i;
            }
        }
        if (best_idx >= parts.size()) break;
        parts[best_idx].append(parts[best_idx + 1]);
        parts.erase(parts.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
    }

    std::vector<int> out;
    out.reserve(parts.size());
    for (const auto& p : parts) {
        auto it = tekken_bytes_to_rank_.find(p);
        if (it != tekken_bytes_to_rank_.end()) {
            out.push_back(it->second + tekken_num_special_tokens_);
        }
    }
    return out;
}

// ============================================================
// Apply ChatML template (multi-turn)
// ============================================================

std::vector<int> Tokenizer::apply_chat_template(
    const std::string& system_prompt,
    const ChatHistory& history) const {

    if (tekken_bpe_) {
        std::vector<int> ids;
        ids.push_back(bos_id_ >= 0 ? bos_id_ : 1);
        const std::string effort = aila::env::read_string("AILA_MISTRAL_REASONING_EFFORT", "low");
        if (!effort.empty() && effort != "none") {
            const int ms_start = special_token_id("[MODEL_SETTINGS]");
            const int ms_end = special_token_id("[/MODEL_SETTINGS]");
            if (ms_start >= 0 && ms_end >= 0) {
                ids.push_back(ms_start);
                auto j = encode("{\"reasoning_effort\": \"" + effort + "\"}");
                ids.insert(ids.end(), j.begin(), j.end());
                ids.push_back(ms_end);
            }
        }
        if (!system_prompt.empty()) {
            const int sys_start = special_token_id("[SYSTEM_PROMPT]");
            const int sys_end = special_token_id("[/SYSTEM_PROMPT]");
            if (sys_start >= 0 && sys_end >= 0) {
                ids.push_back(sys_start);
                auto s = encode(system_prompt);
                ids.insert(ids.end(), s.begin(), s.end());
                ids.push_back(sys_end);
            }
        }
        for (const auto& msg : history.messages()) {
            if (msg.role == "user") {
                ids.push_back(im_start_id_);
                auto u = encode(msg.content);
                ids.insert(ids.end(), u.begin(), u.end());
                ids.push_back(im_end_id_);
            } else if (msg.role == "assistant") {
                auto a = encode(msg.content);
                ids.insert(ids.end(), a.begin(), a.end());
                ids.push_back(eos_id_);
            } else if (msg.role == "system" && !msg.content.empty()) {
                const int sys_start = special_token_id("[SYSTEM_PROMPT]");
                const int sys_end = special_token_id("[/SYSTEM_PROMPT]");
                if (sys_start >= 0 && sys_end >= 0) {
                    ids.push_back(sys_start);
                    auto s = encode(msg.content);
                    ids.insert(ids.end(), s.begin(), s.end());
                    ids.push_back(sys_end);
                }
            }
        }
        return ids;
    }

    std::vector<int> ids;

    // System prompt
    if (!system_prompt.empty()) {
        ids.push_back(im_start_id_);
        auto sys_tokens = encode("system\n" + system_prompt);
        ids.insert(ids.end(), sys_tokens.begin(), sys_tokens.end());
        ids.push_back(im_end_id_);
        auto nl = encode("\n");
        ids.insert(ids.end(), nl.begin(), nl.end());
    }

    // All conversation turns
    auto rtrim = [](std::string& s) {
        while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
    };

    for (size_t i = 0; i < history.messages().size(); ++i) {
        auto msg = history.messages()[i];  // copy — we may strip /no_think
        bool is_last_user = (msg.role == "user" && i == history.messages().size() - 1);
        bool no_think = false;

        if (is_last_user) {
            rtrim(msg.content);
            const std::string kNoThinkCmd = "/no_think";
            if (msg.content.size() >= kNoThinkCmd.size()) {
                size_t pos = msg.content.size() - kNoThinkCmd.size();
                if (msg.content.compare(pos, kNoThinkCmd.size(), kNoThinkCmd) == 0) {
                    bool boundary_ok = (pos == 0) ||
                        std::isspace(static_cast<unsigned char>(msg.content[pos - 1]));
                    if (boundary_ok) {
                        no_think = true;
                        msg.content.erase(pos);
                        rtrim(msg.content);
                    }
                }
            }
        }

        ids.push_back(im_start_id_);

        if (msg.role == "user" || msg.role == "assistant") {
            auto role_tokens = encode(msg.role + "\n" + msg.content);
            ids.insert(ids.end(), role_tokens.begin(), role_tokens.end());
        }

        if (is_last_user) {
            // Last user message: close user turn, open assistant turn
            ids.push_back(im_end_id_);
            auto nl = encode("\n");
            ids.insert(ids.end(), nl.begin(), nl.end());
            ids.push_back(im_start_id_);
            auto asst_tokens = encode("assistant\n");
            ids.insert(ids.end(), asst_tokens.begin(), asst_tokens.end());

            if (no_think) {
                auto end_think_it = special_tokens_.find("</think>");
                if (end_think_it != special_tokens_.end()) {
                    auto nl_tokens = encode("\n");
                    ids.push_back(end_think_it->second);
                    ids.insert(ids.end(), nl_tokens.begin(), nl_tokens.end());
                    auto direct_tokens = encode("Please answer directly and briefly.\n");
                    ids.insert(ids.end(), direct_tokens.begin(), direct_tokens.end());
                }
            }
        } else {
            // Completed turns: close with im_end
            ids.push_back(im_end_id_);
            auto nl = encode("\n");
            ids.insert(ids.end(), nl.begin(), nl.end());
        }
    }

    return ids;
}
