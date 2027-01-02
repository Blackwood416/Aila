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

bool read_file_bytes(const std::string& path, std::string& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) {
        return false;
    }
    const std::streampos end_pos = f.tellg();
    if (end_pos < 0) {
        f.clear();
        f.seekg(0, std::ios::beg);
        out.assign((std::istreambuf_iterator<char>(f)),
                   std::istreambuf_iterator<char>());
        return !f.bad();
    }
    const size_t size = static_cast<size_t>(end_pos);
    out.resize(size);
    if (size == 0) {
        return true;
    }
    f.seekg(0, std::ios::beg);
    f.read(out.data(), static_cast<std::streamsize>(size));
    if (f.bad()) {
        return false;
    }
    out.resize(static_cast<size_t>(f.gcount()));
    return true;
}

bool parse_sentencepiece_normalizer(simdjson::ondemand::value val) {
    simdjson::ondemand::json_type jt;
    if (val.type().get(jt) != simdjson::SUCCESS ||
        jt != simdjson::ondemand::json_type::object) {
        return false;
    }

    simdjson::ondemand::object norm_obj;
    if (val.get_object().get(norm_obj) != simdjson::SUCCESS) {
        return false;
    }

    bool is_replace = false;
    bool has_sp_content = false;
    bool has_space_pattern = false;
    bool found_in_sequence = false;

    for (auto field : norm_obj) {
        std::string_view key;
        if (field.unescaped_key().get(key) != simdjson::SUCCESS) {
            continue;
        }
        if (key == "type") {
            simdjson::ondemand::value v = field.value();
            simdjson::ondemand::json_type vt;
            std::string_view type_sv;
            if (v.type().get(vt) == simdjson::SUCCESS &&
                vt == simdjson::ondemand::json_type::string &&
                v.get_string().get(type_sv) == simdjson::SUCCESS &&
                type_sv == "Replace") {
                is_replace = true;
            }
        } else if (key == "content") {
            simdjson::ondemand::value v = field.value();
            simdjson::ondemand::json_type vt;
            std::string_view content_sv;
            if (v.type().get(vt) == simdjson::SUCCESS &&
                vt == simdjson::ondemand::json_type::string &&
                v.get_string().get(content_sv) == simdjson::SUCCESS &&
                content_sv == "▁") {
                has_sp_content = true;
            }
        } else if (key == "pattern") {
            simdjson::ondemand::value v = field.value();
            simdjson::ondemand::json_type vt;
            simdjson::ondemand::object pat_obj;
            if (v.type().get(vt) == simdjson::SUCCESS &&
                vt == simdjson::ondemand::json_type::object &&
                v.get_object().get(pat_obj) == simdjson::SUCCESS) {
                for (auto pf : pat_obj) {
                    std::string_view pk;
                    if (pf.unescaped_key().get(pk) == simdjson::SUCCESS && pk == "String") {
                        simdjson::ondemand::value pv = pf.value();
                        simdjson::ondemand::json_type pvt;
                        std::string_view pat_str;
                        if (pv.type().get(pvt) == simdjson::SUCCESS &&
                            pvt == simdjson::ondemand::json_type::string &&
                            pv.get_string().get(pat_str) == simdjson::SUCCESS &&
                            pat_str == " ") {
                            has_space_pattern = true;
                        }
                    }
                }
            }
        } else if (key == "normalizers") {
            // VoxCPM2/Llama-style tokenizer.json wraps the same
            // replacement in a normalizer sequence.
            simdjson::ondemand::value v = field.value();
            simdjson::ondemand::json_type vt;
            simdjson::ondemand::array parts;
            if (v.type().get(vt) == simdjson::SUCCESS &&
                vt == simdjson::ondemand::json_type::array &&
                v.get_array().get(parts) == simdjson::SUCCESS) {
                for (auto part_res : parts) {
                    simdjson::ondemand::value part_val;
                    if (std::move(part_res).get(part_val) == simdjson::SUCCESS &&
                        parse_sentencepiece_normalizer(part_val)) {
                        found_in_sequence = true;
                    }
                }
            }
        }
    }

    return (is_replace && has_sp_content && has_space_pattern) || found_in_sequence;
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
    special_token_order_.clear();
    special_first_byte_.fill(false);
    for (auto& bucket : special_token_buckets_) {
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
    tekken_byte_ranks_.fill(-1);
    bos_id_ = -1;
    pad_id_ = -1;

    if (!file_exists(vocab_path) && !file_exists(tokenizer_json_path) &&
        file_exists(effective_dir + "/tekken.json")) {
        return load_tekken_json(effective_dir + "/tekken.json");
    }

    struct BufferedAddedToken {
        std::string content;
        int id = -1;
        bool is_special = false;
    };

    auto intern_symbol = [&](const std::string& piece) -> uint32_t {
        const auto next_id = static_cast<uint32_t>(piece_to_sym_.size());
        auto [it, inserted] = piece_to_sym_.emplace(piece, next_id);
        return it->second;
    };

    auto load_tokenizer_json = [&](bool load_model) -> bool {
        if (!file_exists(tokenizer_json_path)) {
            if (load_model) {
                AILA_LOG_ERROR("[Tokenizer] Cannot open %s (legacy vocab.json/merges.txt also missing)",
                               tokenizer_json_path.c_str());
                return false;
            }
            return true;
        }

        try {
            simdjson::padded_string tj_padded;
            const auto load_err = simdjson::padded_string::load(tokenizer_json_path).get(tj_padded);
            if (load_err != simdjson::SUCCESS) {
                if (load_model) {
                    AILA_LOG_ERROR("[Tokenizer] Cannot load %s: %s",
                                   tokenizer_json_path.c_str(), simdjson::error_message(load_err));
                    return false;
                }
                AILA_LOG_WARN("[Tokenizer] Could not load tokenizer.json special tokens: %s",
                              simdjson::error_message(load_err));
                return true;
            }

            simdjson::ondemand::parser tj_parser;
            simdjson::ondemand::document tj_doc = tj_parser.iterate(tj_padded);
            simdjson::ondemand::object root_obj = tj_doc.get_object();

            bool found_model = false;
            bool has_vocab = false;
            int vocab_max_id = 0;
            std::vector<BufferedAddedToken> buffered_added_tokens;

            for (auto top_field : root_obj) {
                std::string_view top_key = top_field.unescaped_key();
                if (top_key == "normalizer") {
                    // Gemma's tokenizer.json declares a Replace(" " -> "▁")
                    // normalizer and ByteFallback decoder. It is a Unicode BPE,
                    // not GPT-2's byte-to-unicode BPE used by Qwen.
                    if (parse_sentencepiece_normalizer(top_field.value())) {
                        sentencepiece_bpe_ = true;
                    }
                } else if (top_key == "added_tokens") {
                    simdjson::ondemand::value at_val = top_field.value();
                    simdjson::ondemand::json_type at_type;
                    simdjson::ondemand::array added_tokens;
                    if (at_val.type().get(at_type) == simdjson::SUCCESS &&
                        at_type == simdjson::ondemand::json_type::array &&
                        at_val.get_array().get(added_tokens) == simdjson::SUCCESS) {
                        for (auto token_res : added_tokens) {
                            simdjson::ondemand::value token_val;
                            simdjson::ondemand::json_type token_type;
                            simdjson::ondemand::object token_obj;
                            if (std::move(token_res).get(token_val) != simdjson::SUCCESS ||
                                token_val.type().get(token_type) != simdjson::SUCCESS ||
                                token_type != simdjson::ondemand::json_type::object ||
                                token_val.get_object().get(token_obj) != simdjson::SUCCESS) {
                                continue;
                            }
                            std::string tok_str;
                            bool has_content = false;
                            int64_t id = -1;
                            bool has_id = false;
                            bool is_special = false;
                            for (auto field : token_obj) {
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
                            buffered_added_tokens.push_back(
                                BufferedAddedToken{std::move(tok_str), static_cast<int>(id), is_special});
                        }
                    }
                } else if (top_key == "pre_tokenizer") {
                    simdjson::ondemand::value pt_val;
                    simdjson::ondemand::object pt_obj;
                    if (top_field.value().get(pt_val) == simdjson::SUCCESS &&
                        !pt_val.is_null() &&
                        pt_val.get_object().get(pt_obj) == simdjson::SUCCESS) {
                        std::string pt_type;
                        bool has_o200k_split = false;
                        bool has_byte_level = false;
                        for (auto pt_field : pt_obj) {
                            std::string_view pt_key = pt_field.unescaped_key();
                            if (pt_key == "type") {
                                std::string_view sv;
                                if (pt_field.value().get_string().get(sv) == simdjson::SUCCESS) {
                                    pt_type.assign(sv.data(), sv.size());
                                }
                            } else if (pt_key == "pretokenizers") {
                                simdjson::ondemand::array steps;
                                if (pt_field.value().get_array().get(steps) == simdjson::SUCCESS) {
                                    for (auto step_res : steps) {
                                        simdjson::ondemand::object step_obj;
                                        if (step_res.get_object().get(step_obj) != simdjson::SUCCESS) {
                                            continue;
                                        }
                                        std::string step_type;
                                        bool use_regex = false;
                                        bool add_prefix_space = false;
                                        bool invert = false;
                                        bool pattern_has_o200k = false;
                                        for (auto sf : step_obj) {
                                            std::string_view sk = sf.unescaped_key();
                                            if (sk == "type") {
                                                std::string_view sv;
                                                if (sf.value().get_string().get(sv) == simdjson::SUCCESS) {
                                                    step_type.assign(sv.data(), sv.size());
                                                }
                                            } else if (sk == "use_regex") {
                                                bool b = false;
                                                if (sf.value().get_bool().get(b) == simdjson::SUCCESS) use_regex = b;
                                            } else if (sk == "add_prefix_space") {
                                                bool b = false;
                                                if (sf.value().get_bool().get(b) == simdjson::SUCCESS) add_prefix_space = b;
                                            } else if (sk == "invert") {
                                                bool b = false;
                                                if (sf.value().get_bool().get(b) == simdjson::SUCCESS) invert = b;
                                            } else if (sk == "pattern") {
                                                simdjson::ondemand::value pat_v;
                                                simdjson::ondemand::json_type pat_t;
                                                if (sf.value().get(pat_v) == simdjson::SUCCESS &&
                                                    pat_v.type().get(pat_t) == simdjson::SUCCESS) {
                                                    std::string_view regex_sv;
                                                    if (pat_t == simdjson::ondemand::json_type::string) {
                                                        if (pat_v.get_string().get(regex_sv) == simdjson::SUCCESS &&
                                                            regex_sv.find("\\p{N}{1,3}") != std::string_view::npos) {
                                                            pattern_has_o200k = true;
                                                        }
                                                    } else if (pat_t == simdjson::ondemand::json_type::object) {
                                                        simdjson::ondemand::object pat_obj;
                                                        if (pat_v.get_object().get(pat_obj) == simdjson::SUCCESS) {
                                                            for (auto pf : pat_obj) {
                                                                std::string_view pfk = pf.unescaped_key();
                                                                if (pfk == "Regex" &&
                                                                    pf.value().get_string().get(regex_sv) == simdjson::SUCCESS &&
                                                                    regex_sv.find("\\p{N}{1,3}") != std::string_view::npos) {
                                                                    pattern_has_o200k = true;
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        if (step_type == "ByteLevel") {
                                            if (add_prefix_space) {
                                                AILA_LOG_WARN("[Tokenizer] ByteLevel pre-tokenizer has "
                                                              "add_prefix_space=true; the tokenizer emulation "
                                                              "does not prepend a prefix space");
                                            }
                                            has_byte_level = !use_regex;
                                        } else if (step_type == "Split" && !invert && pattern_has_o200k) {
                                            has_o200k_split = true;
                                        }
                                    }
                                }
                            }
                        }
                        if (pt_type == "Sequence") {
                            o200k_pretokenize_ = has_o200k_split && has_byte_level;
                        }
                    }
                } else if (top_key == "model") {
                    found_model = true;
                    simdjson::ondemand::object model = top_field.value().get_object();
                    for (auto model_field : model) {
                        std::string_view model_key = model_field.unescaped_key();
                        if (model_key == "ignore_merges") {
                            bool ignore_merges = false;
                            if (model_field.value().get_bool().get(ignore_merges) == simdjson::SUCCESS) {
                                ignore_merges_ = ignore_merges;
                            }
                        } else if (load_model && model_key == "vocab") {
                            has_vocab = true;
                            std::vector<std::pair<std::string, int>> vocab_entries;
                            vocab_entries.reserve(tj_padded.size() / 64);
                            int max_id = 0;
                            for (auto field : model_field.value().get_object()) {
                                std::string_view key = field.unescaped_key();
                                int64_t id = field.value().get_int64();
                                vocab_entries.emplace_back(std::string(key), static_cast<int>(id));
                                if (id > max_id) {
                                    max_id = static_cast<int>(id);
                                }
                            }
                            vocab_max_id = max_id;
                            id_to_token_.resize(static_cast<size_t>(max_id) + 1);
                            token_to_id_.reserve(vocab_entries.size());
                            piece_to_sym_.reserve(piece_to_sym_.size() + vocab_entries.size() +
                                                  vocab_entries.size() / 4);
                            for (auto& [token, id] : vocab_entries) {
                                token_to_id_[token] = id;
                                intern_symbol(token);
                                if (id >= 0 && id < static_cast<int>(id_to_token_.size())) {
                                    id_to_token_[static_cast<size_t>(id)] = std::move(token);
                                }
                            }
                        } else if (load_model && model_key == "merges") {
                            const size_t merge_reserve =
                                token_to_id_.empty() ? (tj_padded.size() / 64) : token_to_id_.size();
                            if (merge_reserve > 0) {
                                pair_merges_.reserve(merge_reserve);
                            }
                            int32_t rank = 0;
                            std::string first;
                            std::string second;
                            std::string merged;
                            for (auto merge_entry : model_field.value().get_array()) {
                                first.clear();
                                second.clear();
                                int parts = 0;
                                simdjson::ondemand::value entry_val;
                                if (std::move(merge_entry).get(entry_val) != simdjson::SUCCESS) {
                                    continue;
                                }
                                simdjson::ondemand::json_type merge_type;
                                if (entry_val.type().get(merge_type) == simdjson::SUCCESS &&
                                    merge_type == simdjson::ondemand::json_type::string) {
                                    std::string_view merge_text;
                                    if (entry_val.get_string().get(merge_text) == simdjson::SUCCESS) {
                                        const size_t split = merge_text.find(' ');
                                        if (split != std::string_view::npos) {
                                            first.assign(merge_text.data(), split);
                                            second.assign(merge_text.data() + split + 1,
                                                          merge_text.size() - split - 1);
                                            parts = 2;
                                        }
                                    }
                                } else {
                                    for (auto item : entry_val.get_array()) {
                                        std::string_view piece = item.get_string();
                                        if (parts == 0) {
                                            first.assign(piece.data(), piece.size());
                                        } else if (parts == 1) {
                                            second.assign(piece.data(), piece.size());
                                        }
                                        parts++;
                                    }
                                }
                                if (parts != 2) {
                                    continue;
                                }

                                merged.clear();
                                merged.reserve(first.size() + second.size());
                                merged.append(first);
                                merged.append(second);
                                const uint32_t sym_a = intern_symbol(first);
                                const uint32_t sym_b = intern_symbol(second);
                                const uint32_t sym_merged = intern_symbol(merged);
                                pair_merges_[pack_pair(sym_a, sym_b)] = PairMerge{rank, sym_merged};
                                rank++;
                            }
                        }
                    }
                }
            }

            if (load_model && (!found_model || !has_vocab)) {
                AILA_LOG_ERROR("[Tokenizer] Failed to load tokenizer.json model: missing model/vocab");
                return false;
            }

            if (load_model) {
                AILA_LOG_INFO("[Tokenizer] Loaded vocab from tokenizer.json: %zu tokens (max_id=%d)",
                              token_to_id_.size(), vocab_max_id);
                AILA_LOG_INFO("[Tokenizer] Loaded %zu merge rules from tokenizer.json", pair_merges_.size());
            }

            if (!buffered_added_tokens.empty()) {
                int max_added_id = -1;
                for (const auto& entry : buffered_added_tokens) {
                    if (entry.id > max_added_id) {
                        max_added_id = entry.id;
                    }
                }
                if (max_added_id >= static_cast<int>(id_to_token_.size())) {
                    id_to_token_.resize(static_cast<size_t>(max_added_id) + 1);
                }
                bool has_begin_of_text = false;
                bool has_eot = false;
                bool has_start = false;
                bool has_message = false;
                for (const auto& entry : buffered_added_tokens) {
                    if (entry.content == "<|begin_of_text|>") has_begin_of_text = true;
                    else if (entry.content == "<|eot|>") has_eot = true;
                    else if (entry.content == "<|start|>") has_start = true;
                    else if (entry.content == "<|message|>") has_message = true;
                    token_to_id_[entry.content] = entry.id;
                    id_to_token_[static_cast<size_t>(entry.id)] = entry.content;
                    special_tokens_[entry.content] = entry.id;
                    added_token_ids_.insert(entry.id);
                    if (entry.is_special) {
                        true_special_token_ids_.insert(entry.id);
                    }
                }
                if ((has_start && has_message) || (has_begin_of_text && has_eot)) {
                    o200k_pretokenize_ = true;
                }
                AILA_LOG_INFO("[Tokenizer] Loaded %zu added tokens from tokenizer.json (%zu special)",
                              added_token_ids_.size(), true_special_token_ids_.size());
            }
            if (ignore_merges_ && !o200k_pretokenize_) {
                AILA_LOG_WARN("[Tokenizer] model.ignore_merges=true without a recognised "
                              "o200k pre-tokenizer; pre-tokenized pieces will be emitted "
                              "verbatim when present in the vocabulary");
            }
            return true;
        } catch (const std::exception& e) {
            if (load_model) {
                AILA_LOG_ERROR("[Tokenizer] Failed to load tokenizer.json model: %s", e.what());
                return false;
            }
            AILA_LOG_WARN("[Tokenizer] Could not load tokenizer.json special tokens: %s", e.what());
            return true;
        }
    };

    auto load_added_tokens_from_tokenizer_config_json = [&]() {
        try {
            const std::string tokenizer_config_path = effective_dir + "/tokenizer_config.json";
            std::string tc_str;
            if (!read_file_bytes(tokenizer_config_path, tc_str)) {
                return;
            }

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
                    if (read_file_bytes(jinja_path, chat_template_) && !chat_template_.empty()) {
                        AILA_LOG_INFO("[Tokenizer] Loaded chat_template from %s (length: %zu)",
                                      jinja_path.c_str(), chat_template_.size());
                        break;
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

    try {
        if (file_exists(vocab_path) && file_exists(merges_path)) {
            simdjson::padded_string padded;
            const auto vocab_err = simdjson::padded_string::load(vocab_path).get(padded);
            if (vocab_err != simdjson::SUCCESS) {
                AILA_LOG_ERROR("[Tokenizer] Failed to read %s: %s",
                               vocab_path.c_str(), simdjson::error_message(vocab_err));
                return false;
            }

            simdjson::ondemand::parser parser;
            simdjson::ondemand::document doc = parser.iterate(padded);

            std::vector<std::pair<std::string, int>> vocab_entries;
            vocab_entries.reserve(padded.size() / 16);
            int max_id = 0;
            for (auto field : doc.get_object()) {
                std::string_view key = field.unescaped_key();
                int64_t id = field.value().get_int64();
                vocab_entries.emplace_back(std::string(key), static_cast<int>(id));
                if (id > max_id) {
                    max_id = static_cast<int>(id);
                }
            }

            id_to_token_.resize(static_cast<size_t>(max_id) + 1);
            token_to_id_.reserve(vocab_entries.size());
            piece_to_sym_.reserve(vocab_entries.size() + vocab_entries.size() / 4);
            for (auto& [token_str, id] : vocab_entries) {
                token_to_id_[token_str] = id;
                intern_symbol(token_str);
                if (id >= 0 && id < static_cast<int>(id_to_token_.size())) {
                    id_to_token_[static_cast<size_t>(id)] = std::move(token_str);
                }
            }
            AILA_LOG_INFO("[Tokenizer] Loaded vocab: %zu tokens (max_id=%d)",
                          token_to_id_.size(), max_id);

            std::ifstream mf(merges_path);
            if (!mf.is_open()) {
                AILA_LOG_ERROR("[Tokenizer] Failed to open %s", merges_path.c_str());
                return false;
            }
            pair_merges_.reserve(vocab_entries.size());

            std::string line;
            std::string a;
            std::string b;
            std::string merged;
            int32_t rank = 0;
            while (std::getline(mf, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (line.empty()) continue;
                // '#' is a legitimate merge-rule character (e.g. "## ##",
                // "# include"); only the optional "#version" header is a comment.
                if (line[0] == '#' && line.rfind("#version", 0) == 0) continue;
                auto space_pos = line.find(' ');
                if (space_pos == std::string::npos) continue;

                a.assign(line.data(), space_pos);
                b.assign(line.data() + space_pos + 1, line.size() - space_pos - 1);
                merged.clear();
                merged.reserve(a.size() + b.size());
                merged.append(a);
                merged.append(b);
                const uint32_t sym_a = intern_symbol(a);
                const uint32_t sym_b = intern_symbol(b);
                const uint32_t sym_merged = intern_symbol(merged);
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

    if (!load_tokenizer_json(!loaded_base_tokenizer)) {
        return false;
    }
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
// Reusable per-call BPE scratch & bounded GPT-2 word cache
// ============================================================

struct Tokenizer::BpeScratch {
    struct BpeNode {
        int32_t prev = -1;
        int32_t next = -1;
        uint32_t sym = kUnknownSymbol;
        uint32_t version = 0;
        size_t byte_offset = 0;
        uint32_t byte_len = 0;
        bool alive = true;
    };

    struct HeapEntry {
        int32_t rank;
        int32_t left;
        int32_t right;
        uint32_t left_version;
        uint32_t right_version;
        uint32_t merged_sym;
    };

    std::vector<BpeNode> nodes;
    std::vector<HeapEntry> heap_storage;
    std::string utf8_key;
    std::string ignore_merges_buf;
};

namespace {

uint64_t hash_string_view(std::string_view s) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}

class BpeWordCache {
public:
    static constexpr size_t kMaxWords = 4096;
    static constexpr size_t kMaxWordBytes = 64;
    static constexpr size_t kMaxTableSlots = kMaxWords * 2;

    explicit BpeWordCache(size_t text_size) noexcept
        : enabled_(text_size >= 32) {
        if (!enabled_) return;
        const size_t target = std::clamp<size_t>(text_size / 8, 64, kMaxTableSlots);
        size_t cap = 64;
        while (cap < target && cap < kMaxTableSlots) {
            cap <<= 1;
        }
        initial_slots_ = cap;
    }

    bool enabled() const noexcept { return enabled_; }

    bool append_if_hit(std::string_view key, uint64_t hash, std::vector<int>& out_ids) const {
        if (slots_.empty()) return false;
        size_t idx = static_cast<size_t>(hash) & mask_;
        while (!slots_[idx].key.empty()) {
            const Slot& slot = slots_[idx];
            if (slot.hash == hash && slot.key == key) {
                if (slot.length > 0) {
                    const auto begin = token_pool_.begin() + static_cast<std::ptrdiff_t>(slot.offset);
                    out_ids.insert(out_ids.end(), begin, begin + static_cast<std::ptrdiff_t>(slot.length));
                }
                return true;
            }
            idx = (idx + 1) & mask_;
        }
        return false;
    }

    void insert(std::string_view key, uint64_t hash, const int* ids, size_t len) {
        if (!enabled_ || count_ >= kMaxWords) return;
        if (slots_.empty()) {
            slots_.resize(initial_slots_);
            mask_ = initial_slots_ - 1;
            token_pool_.reserve(initial_slots_);
        } else if ((count_ + 1) * 2 > slots_.size() && slots_.size() < kMaxTableSlots) {
            rehash(slots_.size() * 2);
        }

        size_t idx = static_cast<size_t>(hash) & mask_;
        while (!slots_[idx].key.empty()) {
            if (slots_[idx].hash == hash && slots_[idx].key == key) {
                return;
            }
            idx = (idx + 1) & mask_;
        }

        const uint32_t offset = static_cast<uint32_t>(token_pool_.size());
        if (len > 0) {
            token_pool_.insert(token_pool_.end(), ids, ids + len);
        }
        slots_[idx] = Slot{key, hash, offset, static_cast<uint32_t>(len)};
        ++count_;
    }

private:
    struct Slot {
        std::string_view key;
        uint64_t hash = 0;
        uint32_t offset = 0;
        uint32_t length = 0;
    };

    void rehash(size_t new_size) {
        std::vector<Slot> next(new_size);
        const size_t new_mask = new_size - 1;
        for (const Slot& slot : slots_) {
            if (slot.key.empty()) continue;
            size_t idx = static_cast<size_t>(slot.hash) & new_mask;
            while (!next[idx].key.empty()) {
                idx = (idx + 1) & new_mask;
            }
            next[idx] = slot;
        }
        slots_.swap(next);
        mask_ = new_mask;
    }

    bool enabled_ = false;
    size_t initial_slots_ = 0;
    size_t count_ = 0;
    size_t mask_ = 0;
    std::vector<Slot> slots_;
    std::vector<int> token_pool_;
};

template <typename EmitWord>
void pretokenize_plain_segment_stream(std::string_view text, EmitWord&& emit_word) {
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
                    emit_word(text.substr(i, len));
                    i += len;
                    break;
                }
            }
            if (i != start) {
                continue;
            }
            if (is_ascii_case_insensitive_match(text, i + cur.bytes, "d")) {
                emit_word(text.substr(i, cur.bytes + 1));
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
                    emit_word(text.substr(start, j - start));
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
            emit_word(text.substr(start, j - start));
            i = j;
            continue;
        }

        if (is_digit_cp(cur.cp)) {
            emit_word(text.substr(i, cur.bytes));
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
                    emit_word(text.substr(start, j - start));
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
            emit_word(text.substr(start, j - start));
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
                    emit_word(text.substr(start, j - start));
                    i = j;
                    continue;
                }
                // `\s+(?!\S)` on a run followed by a non-whitespace
                // character: keep the final character for the next branch
                // (`[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+`,
                // ` ?[^\s\p{L}\p{M}\p{N}]+` or standalone `\s+`).
                if (last_ws > start) {
                    emit_word(text.substr(start, last_ws - start));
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
            emit_word(text.substr(start, j - start));
            i = j;
            continue;
        }

        emit_word(text.substr(i, cur.bytes));
        i += cur.bytes;
    }
}

template <typename EmitWord>
void pretokenize_plain_segment_o200k_stream(std::string_view text, EmitWord&& emit_word) {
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
            emit_word(text.substr(start, word_end - start));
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
            emit_word(text.substr(start, j - start));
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
                emit_word(text.substr(start, j - start));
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
                emit_word(text.substr(start, last_nl_end - start));
                i = last_nl_end;
                continue;
            }
            if (j < text.size() && run_cps >= 2) {
                emit_word(text.substr(start, prev_boundary - start));
                i = prev_boundary;
                continue;
            }
            emit_word(text.substr(start, j - start));
            i = j;
            continue;
        }

        emit_word(text.substr(start, cur.bytes));
        i += cur.bytes;
    }
}


} // namespace

// ============================================================
// Streaming pretokenize + BPE encode
// ============================================================

void Tokenizer::encode_gpt2_bpe(std::string_view full, std::vector<int>& out_ids) const {
    if (full.empty()) return;

    BpeScratch scratch;
    BpeWordCache word_cache(full.size());

    auto encode_plain_word = [&](std::string_view word) {
        if (word.empty()) return;
        if (word.size() == 1) {
            const uint32_t sym = byte_to_sym_[static_cast<unsigned char>(word[0])];
            if (sym != kUnknownSymbol) {
                const int tok_id = sym_to_token_id_[sym];
                if (tok_id >= 0) {
                    out_ids.push_back(tok_id);
                }
            }
            return;
        }
        auto encode_uncached = [&](std::string_view piece) {
            if (ignore_merges_ && !sentencepiece_bpe_ && !piece.empty()) {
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
                scratch.ignore_merges_buf.clear();
                scratch.ignore_merges_buf.reserve(piece.size() * 2);
                for (unsigned char b : piece) {
                    scratch.ignore_merges_buf += kByteToUnicode[b];
                }
                auto direct = token_to_id_.find(scratch.ignore_merges_buf);
                if (direct != token_to_id_.end()) {
                    out_ids.push_back(direct->second);
                    return;
                }
            }
            bpe_encode(piece, out_ids, scratch);
        };
        if (word_cache.enabled() && word.size() <= BpeWordCache::kMaxWordBytes) {
            const uint64_t h = hash_string_view(word);
            if (word_cache.append_if_hit(word, h, out_ids)) {
                return;
            }
            const size_t before = out_ids.size();
            encode_uncached(word);
            const size_t emitted = out_ids.size() - before;
            word_cache.insert(word, h, emitted > 0 ? (out_ids.data() + before) : nullptr, emitted);
            return;
        }
        encode_uncached(word);
    };

    // Split on added/special tokens before regex pretokenization (matching
    // HuggingFace tokenizers AddedVocabulary semantics). This guarantees no
    // regex branch (space+punct, whitespace backtracking, letters, etc.) can
    // consume across a special-token boundary or see the start of a special
    // token as trailing non-whitespace for `\s+(?!\S)`.
    size_t plain_begin = 0;
    size_t pos = 0;
    while (pos < full.size()) {
        const SpecialTokenEntry* matched = nullptr;
        const unsigned char first_byte = static_cast<unsigned char>(full[pos]);
        if (special_first_byte_[first_byte]) {
            for (const auto& entry : special_token_buckets_[first_byte]) {
                if (pos + entry.text.size() <= full.size() &&
                    full.compare(pos, entry.text.size(), entry.text) == 0) {
                    matched = &entry;
                    break;
                }
            }
        }
        if (matched) {
            if (pos > plain_begin) {
                const std::string_view seg = full.substr(plain_begin, pos - plain_begin);
                if (o200k_pretokenize_) {
                    pretokenize_plain_segment_o200k_stream(seg, encode_plain_word);
                } else {
                    pretokenize_plain_segment_stream(seg, encode_plain_word);
                }
            }
            out_ids.push_back(matched->id);
            pos += matched->text.size();
            plain_begin = pos;
        } else {
            ++pos;
        }
    }
    if (plain_begin < full.size()) {
        const std::string_view seg = full.substr(plain_begin);
        if (o200k_pretokenize_) {
            pretokenize_plain_segment_o200k_stream(seg, encode_plain_word);
        } else {
            pretokenize_plain_segment_stream(seg, encode_plain_word);
        }
    }
}

void Tokenizer::encode_sentencepiece_bpe(std::string_view text, std::vector<int>& out_ids) const {
    if (text.empty()) return;

    BpeScratch scratch;
    std::string normalized;
    size_t i = 0;
    size_t plain_begin = 0;

    auto flush_plain = [&](size_t end) {
        if (end <= plain_begin) return;
        normalized.clear();
        const size_t span_len = end - plain_begin;
        if (normalized.capacity() < span_len) {
            normalized.reserve(span_len);
        }
        for (size_t p = plain_begin; p < end; ++p) {
            if (text[p] == ' ') {
                normalized.append("\xe2\x96\x81", 3);
            } else {
                normalized.push_back(text[p]);
            }
        }
        if (!normalized.empty()) {
            bpe_encode(normalized, out_ids, scratch);
        }
    };

    while (i < text.size()) {
        const SpecialTokenEntry* match = nullptr;
        const unsigned char first_byte = static_cast<unsigned char>(text[i]);
        if (special_first_byte_[first_byte]) {
            for (const auto& entry : special_token_buckets_[first_byte]) {
                if (i + entry.text.size() <= text.size() &&
                    text.compare(i, entry.text.size(), entry.text) == 0) {
                    match = &entry;
                    break;
                }
            }
        }
        if (match) {
            flush_plain(i);
            out_ids.push_back(match->id);
            i += match->text.size();
            plain_begin = i;
        } else {
            ++i;
        }
    }
    flush_plain(text.size());
}

// ============================================================
// BPE encode: O(L log L) integer-indexed linked list + min-heap
// ============================================================

void Tokenizer::bpe_encode(std::string_view word,
                           std::vector<int>& out_ids,
                           BpeScratch& scratch) const {
    if (word.empty()) return;

    using BpeNode = BpeScratch::BpeNode;
    using HeapEntry = BpeScratch::HeapEntry;

    auto& nodes = scratch.nodes;
    nodes.clear();
    if (nodes.capacity() < word.size()) {
        nodes.reserve(word.size());
    }

    if (sentencepiece_bpe_) {
        std::string& utf8_key = scratch.utf8_key;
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
        struct HeapEntryGreater {
            bool operator()(const HeapEntry& a, const HeapEntry& b) const noexcept {
                if (a.rank != b.rank) return a.rank > b.rank;
                return a.left > b.left;
            }
        };
        constexpr HeapEntryGreater heap_cmp{};

        auto& heap = scratch.heap_storage;
        heap.clear();
        if (heap.capacity() < nodes.size()) {
            heap.reserve(nodes.size());
        }

        auto push_pair = [&](int32_t left_idx, int32_t right_idx) {
            if (left_idx < 0 || right_idx < 0) return;
            const BpeNode& left = nodes[static_cast<size_t>(left_idx)];
            const BpeNode& right = nodes[static_cast<size_t>(right_idx)];
            if (left.sym == kUnknownSymbol || right.sym == kUnknownSymbol) return;
            auto it = pair_merges_.find(pack_pair(left.sym, right.sym));
            if (it == pair_merges_.end()) return;
            heap.push_back(HeapEntry{
                it->second.rank,
                left_idx,
                right_idx,
                left.version,
                right.version,
                it->second.merged_sym,
            });
            std::push_heap(heap.begin(), heap.end(), heap_cmp);
        };

        for (size_t i = 0; i + 1 < nodes.size(); ++i) {
            push_pair(static_cast<int32_t>(i), static_cast<int32_t>(i + 1));
        }

        while (!heap.empty()) {
            const HeapEntry top = heap.front();
            std::pop_heap(heap.begin(), heap.end(), heap_cmp);
            heap.pop_back();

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
    std::vector<int> ids;
    if (tekken_bpe_) {
        pretokenize_tekken(text, ids);
        return ids;
    }
    if (text.empty()) {
        return ids;
    }
    ids.reserve(text.size() / 4 + 16);
    if (sentencepiece_bpe_) {
        encode_sentencepiece_bpe(text, ids);
    } else {
        encode_gpt2_bpe(text, ids);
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

    static const std::array<int16_t, 512> kUnicodeToByte = [] {
        std::array<int16_t, 512> table{};
        table.fill(-1);
        for (const auto& [byte_val, utf8] : byte_to_unicode()) {
            const Utf8Char ch = decode_utf8_char(utf8, 0);
            if (ch.bytes == utf8.size() && ch.cp < table.size()) {
                table[ch.cp] = static_cast<int16_t>(byte_val);
            }
        }
        return table;
    }();

    std::string result;
    result.reserve(token.size());

    size_t i = 0;
    while (i < token.size()) {
        const unsigned char c0 = static_cast<unsigned char>(token[i]);
        if (c0 < 0x80) {
            const int16_t mapped = kUnicodeToByte[c0];
            result.push_back(mapped >= 0 ? static_cast<char>(mapped) : token[i]);
            ++i;
            continue;
        }
        if (c0 >= 0xC2 && (c0 & 0xE0) == 0xC0 && i + 1 < token.size()) {
            const unsigned char c1 = static_cast<unsigned char>(token[i + 1]);
            if ((c1 & 0xC0) == 0x80) {
                const uint32_t cp =
                    (static_cast<uint32_t>(c0 & 0x1Fu) << 6) | static_cast<uint32_t>(c1 & 0x3Fu);
                if (cp < kUnicodeToByte.size() && kUnicodeToByte[cp] >= 0) {
                    result.push_back(static_cast<char>(kUnicodeToByte[cp]));
                    i += 2;
                    continue;
                }
            }
        }
        result.push_back(token[i]);
        ++i;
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
    if (start >= text.size()) return 0;
    // Matches branches 1 & 2:
    //   [^\r\n\p{L}\p{N}]? U* L+
    //   [^\r\n\p{L}\p{N}]? U+ L*
    auto try_from = [&](size_t pos) -> size_t {
        size_t cur = pos;
        size_t branch1_end = 0;
        size_t branch2_end = 0;
        bool has_leading_upper = false;
        bool seen_pure_lower = false;
        while (cur < text.size()) {
            const Utf8Char ch = decode_utf8_char(text, cur);
            const bool is_u = is_tekken_upper_like(ch.cp);
            const bool is_l = is_tekken_lower_like(ch.cp);
            if (!is_u && !is_l) break;
            const bool is_pure_upper = is_u && !is_l;
            const bool is_pure_lower = !is_u && is_l;
            if (seen_pure_lower && is_pure_upper) break;
            if (cur == pos && is_u) {
                has_leading_upper = true;
            }
            if (is_pure_lower) {
                seen_pure_lower = true;
            }
            cur += ch.bytes;
            if (is_l) {
                branch1_end = cur;
            }
            if (has_leading_upper) {
                branch2_end = cur;
            }
        }
        return branch1_end > 0 ? branch1_end : branch2_end;
    };

    const Utf8Char first = decode_utf8_char(text, start);
    if (is_tekken_not_crlf_ln(first.cp)) {
        return try_from(start + first.bytes);
    }
    return try_from(start);
}

} // namespace

bool Tokenizer::load_tekken_json(const std::string& tekken_path) {
    try {
        simdjson::padded_string tj_padded;
        const auto load_err = simdjson::padded_string::load(tekken_path).get(tj_padded);
        if (load_err != simdjson::SUCCESS) {
            AILA_LOG_ERROR("[Tokenizer] Cannot open tekken.json: %s (%s)",
                           tekken_path.c_str(), simdjson::error_message(load_err));
            return false;
        }

        simdjson::dom::parser parser;
        simdjson::dom::element root = parser.parse(tj_padded);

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
        tekken_byte_ranks_.fill(-1);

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
                    const int rank_int = static_cast<int>(rank);
                    if (bytes.size() == 1) {
                        tekken_byte_ranks_[static_cast<unsigned char>(bytes[0])] = rank_int;
                    }
                    tekken_bytes_to_rank_.emplace(std::move(bytes), rank_int);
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

void Tokenizer::pretokenize_tekken(std::string_view text, std::vector<int>& out_ids) const {
    if (text.empty()) return;

    auto split_plain = [&](std::string_view seg) {
        size_t i = 0;
        while (i < seg.size()) {
            // 1 & 2: optional non-crlf/letter/digit + letter run
            const size_t l_end = match_tekken_letters(seg, i);
            if (l_end > i) {
                tekken_bpe_encode(seg.substr(i, l_end - i), out_ids);
                i = l_end;
                continue;
            }
            const Utf8Char cur = decode_utf8_char(seg, i);
            // 3: right-aligned 3-digit grouping in O(D) without heap allocations
            if (is_digit_cp(cur.cp)) {
                size_t scan = i;
                size_t count = 0;
                while (scan < seg.size()) {
                    const Utf8Char dc = decode_utf8_char(seg, scan);
                    if (!is_digit_cp(dc.cp)) break;
                    scan += dc.bytes;
                    ++count;
                }
                const size_t run_end = scan;
                size_t pos = i;
                size_t group_size = (count % 3 == 0) ? 3 : (count % 3);
                while (pos < run_end) {
                    size_t chunk_end = pos;
                    for (size_t k = 0; k < group_size && chunk_end < run_end; ++k) {
                        chunk_end += decode_utf8_char(seg, chunk_end).bytes;
                    }
                    tekken_bpe_encode(seg.substr(pos, chunk_end - pos), out_ids);
                    pos = chunk_end;
                    group_size = 3;
                }
                i = run_end;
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
                tekken_bpe_encode(seg.substr(i, j - i), out_ids);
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
                    tekken_bpe_encode(seg.substr(i, last_nl_end - i), out_ids);
                    i = last_nl_end;
                } else if (j < seg.size() && last_ws_start > i) {
                    // \s+(?!\S): leave the final whitespace char for the next token
                    tekken_bpe_encode(seg.substr(i, last_ws_start - i), out_ids);
                    i = last_ws_start;
                } else {
                    tekken_bpe_encode(seg.substr(i, j - i), out_ids);
                    i = j;
                }
                continue;
            }
            // Fallback single codepoint
            tekken_bpe_encode(seg.substr(i, cur.bytes), out_ids);
            i += cur.bytes;
        }
    };

    size_t i = 0;
    size_t plain_begin = 0;
    while (i < text.size()) {
        const SpecialTokenEntry* match = nullptr;
        const unsigned char first_byte = static_cast<unsigned char>(text[i]);
        if (special_first_byte_[first_byte]) {
            for (const auto& entry : special_token_buckets_[first_byte]) {
                if (i + entry.text.size() <= text.size() &&
                    text.compare(i, entry.text.size(), entry.text) == 0) {
                    match = &entry;
                    break;
                }
            }
        }
        if (match) {
            if (i > plain_begin) split_plain(text.substr(plain_begin, i - plain_begin));
            out_ids.push_back(match->id);
            i += match->text.size();
            plain_begin = i;
        } else {
            ++i;
        }
    }
    if (plain_begin < text.size()) split_plain(text.substr(plain_begin));
}

void Tokenizer::tekken_bpe_encode(std::string_view piece, std::vector<int>& out_ids) const {
    if (piece.empty()) return;
    if (piece.size() == 1) {
        const int r = tekken_byte_ranks_[static_cast<unsigned char>(piece[0])];
        if (r >= 0) {
            out_ids.push_back(r + tekken_num_special_tokens_);
        }
        return;
    }

    std::string probe_key;
    probe_key.assign(piece.data(), piece.size());
    auto full_it = tekken_bytes_to_rank_.find(probe_key);
    if (full_it != tekken_bytes_to_rank_.end()) {
        out_ids.push_back(full_it->second + tekken_num_special_tokens_);
        return;
    }

    struct TekkenNode {
        int32_t prev = -1;
        int32_t next = -1;
        int32_t rank = -1;
        uint32_t version = 0;
        size_t byte_offset = 0;
        size_t byte_len = 0;
        bool alive = true;
    };

    std::vector<TekkenNode> nodes;
    nodes.reserve(piece.size());
    for (size_t i = 0; i < piece.size(); ++i) {
        const int32_t idx = static_cast<int32_t>(i);
        nodes.push_back(TekkenNode{
            idx - 1,
            (i + 1 < piece.size()) ? (idx + 1) : -1,
            tekken_byte_ranks_[static_cast<unsigned char>(piece[i])],
            0,
            i,
            1,
            true,
        });
    }

    struct HeapEntry {
        int32_t rank;
        int32_t left;
        int32_t right;
        uint32_t left_version;
        uint32_t right_version;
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
        const TekkenNode& left = nodes[static_cast<size_t>(left_idx)];
        const TekkenNode& right = nodes[static_cast<size_t>(right_idx)];
        probe_key.assign(piece.data() + left.byte_offset, left.byte_len + right.byte_len);
        auto it = tekken_bytes_to_rank_.find(probe_key);
        if (it == tekken_bytes_to_rank_.end()) return;
        heap.push(HeapEntry{
            it->second,
            left_idx,
            right_idx,
            left.version,
            right.version,
        });
    };

    for (size_t i = 0; i + 1 < nodes.size(); ++i) {
        push_pair(static_cast<int32_t>(i), static_cast<int32_t>(i + 1));
    }

    while (!heap.empty()) {
        const HeapEntry top = heap.top();
        heap.pop();

        TekkenNode& left = nodes[static_cast<size_t>(top.left)];
        TekkenNode& right = nodes[static_cast<size_t>(top.right)];
        if (!left.alive || !right.alive) continue;
        if (left.next != top.right) continue;
        if (left.version != top.left_version || right.version != top.right_version) continue;

        left.byte_len += right.byte_len;
        left.rank = top.rank;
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

    for (int32_t idx = 0; idx >= 0; idx = nodes[static_cast<size_t>(idx)].next) {
        const TekkenNode& node = nodes[static_cast<size_t>(idx)];
        if (node.rank >= 0) {
            out_ids.push_back(node.rank + tekken_num_special_tokens_);
        }
    }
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
