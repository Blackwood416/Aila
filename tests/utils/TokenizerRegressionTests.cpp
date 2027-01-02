// Regression tests for the server-side BPE tokenizer (P1 prefix-reuse fixes):
//   1. '#'-prefixed merge rules must be loaded; only "#version" is a comment.
//   2. A non-newline whitespace run followed by a non-whitespace character
//      leaves its final character to the next pretokenize branch (the
//      reference `\s+(?!\S)` backtracking), so "   **" keeps a ' ' for ' **'.
// Both bugs previously broke server prefix reuse after long generations:
// re-encoding '###' produced three '#' and '   **' produced 'ĠĠĠ'+'**'.
#include "utils/Tokenizer.hpp"

#include <atomic>
#include <cctype>
#include <chrono>
#include <climits>
#include <cstdio>
#include <filesystem>
#include <fstream>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

int current_pid() {
#ifdef _WIN32
    return ::_getpid();
#else
    return static_cast<int>(::getpid());
#endif
}

void write_file(const std::filesystem::path& path, const std::string& content) {
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("cannot write " + path.string());
    }
    out << content;
}

// Byte-level pieces: space -> U+0120 (Ġ); '*'/'-'/'#'/'a' map to themselves.
std::filesystem::path make_fixture() {
    const auto dir = std::filesystem::temp_directory_path() /
                     ("aila-tokenizer-regression-" + std::to_string(current_pid()));
    std::filesystem::create_directories(dir);
    write_file(dir / "vocab.json",
               "{\"#\":0,\"##\":1,\"###\":2,\"*\":3,\"**\":4,\"-\":5,"
               "\"\u0120\":6,\"\u0120\u0120\":7,\"\u0120\u0120\u0120\":8,"
               "\"\u0120-\":9,\"\u0120**\":10,\"a\":11}");
    write_file(dir / "merges.txt",
               "#version: 0.2\n"
               "# #\n"
               "## #\n"
               "* *\n"
               "\u0120 \u0120\n"
               "\u0120\u0120 \u0120\n"
               "\u0120 -\n");
    return dir;
}

int find_id(const Tokenizer& tokenizer, const std::string& piece) {
    for (int id = 0; id < tokenizer.vocab_size(); ++id) {
        if (tokenizer.raw_token(id) == piece) {
            return id;
        }
    }
    return -1;
}

std::string ids_to_string(const std::vector<int>& ids) {
    std::string out;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i) out += ",";
        out += std::to_string(ids[i]);
    }
    return out;
}

// Reference O(L^2) BPE routine mirroring the original string-scanning encoder
// (leftmost tie-breaking via strict `it->second < best_rank`).
std::vector<std::string> reference_bpe_encode(
    const std::vector<std::string>& tokens,
    const std::unordered_map<std::string, int>& merge_rank) {
    if (tokens.size() <= 1) return tokens;
    std::vector<std::string> word(tokens);
    while (word.size() > 1) {
        int best_rank = INT_MAX;
        int best_idx = -1;
        for (size_t i = 0; i + 1 < word.size(); ++i) {
            std::string pair_key = word[i] + " " + word[i + 1];
            auto it = merge_rank.find(pair_key);
            if (it != merge_rank.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = static_cast<int>(i);
            }
        }
        if (best_idx < 0) break;
        std::vector<std::string> new_word;
        for (size_t i = 0; i < word.size();) {
            if (static_cast<int>(i) == best_idx) {
                new_word.push_back(word[i] + word[i + 1]);
                i += 2;
            } else {
                new_word.push_back(word[i]);
                i += 1;
            }
        }
        word = std::move(new_word);
    }
    return word;
}

std::vector<std::string> split_utf8_chars(const std::string& s) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c0 = static_cast<unsigned char>(s[i]);
        size_t len = 1;
        if (c0 < 0x80) {
            len = 1;
        } else if ((c0 & 0xE0) == 0xC0 && i + 1 < s.size()) {
            len = 2;
        } else if ((c0 & 0xF0) == 0xE0 && i + 2 < s.size()) {
            len = 3;
        } else if ((c0 & 0xF8) == 0xF0 && i + 3 < s.size()) {
            len = 4;
        }
        out.push_back(s.substr(i, len));
        i += len;
    }
    return out;
}

std::vector<int> reference_encode_chunk(
    const std::vector<std::string>& initial_pieces,
    const std::unordered_map<std::string, int>& vocab,
    const std::unordered_map<std::string, int>& merge_rank,
    bool sentencepiece_bpe) {
    const auto bpe_tokens = reference_bpe_encode(initial_pieces, merge_rank);
    std::vector<int> ids;
    for (const auto& tok : bpe_tokens) {
        auto it = vocab.find(tok);
        if (it != vocab.end()) {
            ids.push_back(it->second);
        } else if (sentencepiece_bpe) {
            static constexpr char hex[] = "0123456789ABCDEF";
            for (const unsigned char byte : tok) {
                std::string fallback = "<0x00>";
                fallback[3] = hex[(byte >> 4) & 0xF];
                fallback[4] = hex[byte & 0xF];
                auto byte_it = vocab.find(fallback);
                if (byte_it != vocab.end()) {
                    ids.push_back(byte_it->second);
                }
            }
        }
    }
    return ids;
}

std::string json_escape(const std::string& s) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        if (c == '\\' || c == '"') {
            out.push_back('\\');
            out.push_back(static_cast<char>(c));
        } else if (c < 0x20) {
            out += "\\u00";
            out.push_back(kHex[(c >> 4) & 0xF]);
            out.push_back(kHex[c & 0xF]);
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    return out;
}

std::string base64_encode_bytes(const std::string& src) {
    static constexpr char kAlpha[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((src.size() + 2) / 3) * 4);
    size_t i = 0;
    while (i < src.size()) {
        const uint32_t b0 = static_cast<unsigned char>(src[i++]);
        const bool has1 = i < src.size();
        const uint32_t b1 = has1 ? static_cast<unsigned char>(src[i++]) : 0;
        const bool has2 = i < src.size();
        const uint32_t b2 = has2 ? static_cast<unsigned char>(src[i++]) : 0;
        const uint32_t triple = (b0 << 16) | (b1 << 8) | b2;
        out.push_back(kAlpha[(triple >> 18) & 0x3Fu]);
        out.push_back(kAlpha[(triple >> 12) & 0x3Fu]);
        out.push_back(has1 ? kAlpha[(triple >> 6) & 0x3Fu] : '=');
        out.push_back(has2 ? kAlpha[triple & 0x3Fu] : '=');
    }
    return out;
}

// Reference O(L^2) Tekken BPE encoder mirroring the original Tokenizer::tekken_bpe_encode.
std::vector<int> reference_tekken_bpe_encode(
    const std::string& piece,
    const std::unordered_map<std::string, int>& bytes_to_rank,
    int num_special) {
    if (piece.empty()) return {};
    auto full_it = bytes_to_rank.find(piece);
    if (full_it != bytes_to_rank.end()) {
        return {full_it->second + num_special};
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
            auto it = bytes_to_rank.find(merged);
            if (it != bytes_to_rank.end() && it->second < best_rank) {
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
        auto it = bytes_to_rank.find(p);
        if (it != bytes_to_rank.end()) {
            out.push_back(it->second + num_special);
        }
    }
    return out;
}

// Reference O(N^2) Tekken pretokenizer mirroring the original match_tekken_letters
// and d_ends digit grouping for exact parity verification.
struct RefUtf8Char {
    uint32_t cp = 0;
    size_t bytes = 1;
};

RefUtf8Char ref_decode_utf8(std::string_view text, size_t offset) {
    RefUtf8Char out{};
    if (offset >= text.size()) return out;
    const unsigned char c0 = static_cast<unsigned char>(text[offset]);
    out.cp = c0;
    out.bytes = 1;
    if (c0 < 0x80) return out;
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

bool ref_is_newline(uint32_t cp) { return cp == '\n' || cp == '\r'; }
bool ref_is_ws(uint32_t cp) {
    switch (cp) {
    case '\t': case '\n': case '\v': case '\f': case '\r': case ' ': return true;
    default: break;
    }
    return cp == 0x0085 || cp == 0x00A0 || cp == 0x1680 || cp == 0x2028 ||
           cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}
bool ref_is_mark(uint32_t cp) {
    return (cp >= 0x0300 && cp <= 0x036F) || (cp >= 0x1AB0 && cp <= 0x1AFF) ||
           (cp >= 0x1DC0 && cp <= 0x1DFF) || (cp >= 0x20D0 && cp <= 0x20FF) ||
           (cp >= 0xFE20 && cp <= 0xFE2F);
}
bool ref_is_digit(uint32_t cp) {
    return (cp >= '0' && cp <= '9') || (cp >= 0x0660 && cp <= 0x0669) ||
           (cp >= 0x06F0 && cp <= 0x06F9) || (cp >= 0x0966 && cp <= 0x096F) ||
           (cp >= 0xFF10 && cp <= 0xFF19);
}
bool ref_is_punct_sym(uint32_t cp) {
    if (cp < 0x80) return std::ispunct(static_cast<unsigned char>(cp)) != 0;
    return (cp >= 0x2000 && cp <= 0x206F) || (cp >= 0x20A0 && cp <= 0x214F) ||
           (cp >= 0x2190 && cp <= 0x27BF) || (cp >= 0x2E00 && cp <= 0x2E7F) ||
           (cp >= 0x3000 && cp <= 0x303F) || (cp >= 0xFE10 && cp <= 0xFE1F) ||
           (cp >= 0xFE30 && cp <= 0xFE6F) || (cp >= 0xFF01 && cp <= 0xFF0F) ||
           (cp >= 0xFF1A && cp <= 0xFF20) || (cp >= 0xFF3B && cp <= 0xFF40) ||
           (cp >= 0xFF5B && cp <= 0xFF65) || (cp >= 0x1F300 && cp <= 0x1FAFF);
}
bool ref_is_letter(uint32_t cp) {
    if (cp < 0x80) return std::isalpha(static_cast<unsigned char>(cp)) != 0;
    if (ref_is_ws(cp) || ref_is_newline(cp) || ref_is_digit(cp) ||
        ref_is_mark(cp) || ref_is_punct_sym(cp)) return false;
    return cp >= 0x80;
}
bool ref_is_letter_or_mark(uint32_t cp) { return ref_is_letter(cp) || ref_is_mark(cp); }
bool ref_is_tekken_upper(uint32_t cp) {
    return (cp >= 'A' && cp <= 'Z') || (cp >= 0x80 && ref_is_letter(cp)) || ref_is_mark(cp);
}
bool ref_is_tekken_lower(uint32_t cp) {
    return (cp >= 'a' && cp <= 'z') || (cp >= 0x80 && ref_is_letter(cp)) || ref_is_mark(cp);
}
bool ref_is_tekken_not_crlf_ln(uint32_t cp) {
    return !ref_is_newline(cp) && !ref_is_letter_or_mark(cp) && !ref_is_digit(cp);
}
bool ref_is_tekken_punct(uint32_t cp) {
    return !ref_is_ws(cp) && !ref_is_letter_or_mark(cp) && !ref_is_digit(cp);
}

size_t ref_match_tekken_letters(std::string_view text, size_t start) {
    auto try_from = [&](size_t pos) -> size_t {
        if (pos >= text.size()) return 0;
        std::vector<size_t> ends;
        std::vector<uint32_t> cps;
        size_t cur = pos;
        while (cur < text.size()) {
            const RefUtf8Char ch = ref_decode_utf8(text, cur);
            if (!ref_is_tekken_upper(ch.cp) && !ref_is_tekken_lower(ch.cp)) break;
            cps.push_back(ch.cp);
            cur += ch.bytes;
            ends.push_back(cur);
        }
        if (cps.empty()) return 0;
        const size_t n = cps.size();
        for (size_t len = n; len >= 1; --len) {
            if (!ref_is_tekken_lower(cps[len - 1])) continue;
            size_t split = len - 1;
            while (split > 0 && ref_is_tekken_lower(cps[split - 1])) --split;
            bool ok = true;
            for (size_t k = 0; k < split; ++k) {
                if (!ref_is_tekken_upper(cps[k])) { ok = false; break; }
            }
            if (ok) return ends[len - 1];
        }
        size_t u = 0;
        while (u < n && ref_is_tekken_upper(cps[u])) ++u;
        if (u > 0) {
            size_t end = u;
            while (end < n && ref_is_tekken_lower(cps[end])) ++end;
            return ends[end - 1];
        }
        return 0;
    };
    const size_t direct = try_from(start);
    const RefUtf8Char first = ref_decode_utf8(text, start);
    if (ref_is_tekken_not_crlf_ln(first.cp)) {
        const size_t with_prefix = try_from(start + first.bytes);
        if (with_prefix > 0) return with_prefix;
    }
    return direct;
}

std::vector<int> reference_tekken_encode(
    std::string_view text,
    const std::unordered_map<std::string, int>& bytes_to_rank,
    const std::unordered_map<std::string, int>& specials,
    int num_special) {
    std::vector<std::string> sp_order;
    for (const auto& [k, _] : specials) {
        if (!k.empty()) sp_order.push_back(k);
    }
    std::sort(sp_order.begin(), sp_order.end(), [](const std::string& a, const std::string& b) {
        if (a.size() != b.size()) return a.size() > b.size();
        return a < b;
    });

    std::vector<std::string> pieces;
    auto split_plain = [&](std::string_view seg) {
        size_t i = 0;
        while (i < seg.size()) {
            const size_t l_end = ref_match_tekken_letters(seg, i);
            if (l_end > i) {
                pieces.emplace_back(seg.substr(i, l_end - i));
                i = l_end;
                continue;
            }
            const RefUtf8Char cur = ref_decode_utf8(seg, i);
            if (ref_is_digit(cur.cp)) {
                size_t scan = i;
                size_t count = 0;
                std::vector<size_t> d_ends;
                while (scan < seg.size()) {
                    const RefUtf8Char dc = ref_decode_utf8(seg, scan);
                    if (!ref_is_digit(dc.cp)) break;
                    scan += dc.bytes;
                    d_ends.push_back(scan);
                    ++count;
                }
                const size_t take = (count % 3 == 0) ? 3 : (count % 3);
                pieces.emplace_back(seg.substr(i, d_ends[take - 1] - i));
                i = d_ends[take - 1];
                continue;
            }
            if (ref_is_tekken_punct(cur.cp) ||
                (cur.cp == ' ' && i + cur.bytes < seg.size() &&
                 ref_is_tekken_punct(ref_decode_utf8(seg, i + cur.bytes).cp))) {
                size_t j = (cur.cp == ' ') ? (i + cur.bytes) : i;
                while (j < seg.size()) {
                    const RefUtf8Char pc = ref_decode_utf8(seg, j);
                    if (!ref_is_tekken_punct(pc.cp)) break;
                    j += pc.bytes;
                }
                while (j < seg.size()) {
                    const RefUtf8Char nc = ref_decode_utf8(seg, j);
                    if (nc.cp != '\r' && nc.cp != '\n' && nc.cp != '/') break;
                    j += nc.bytes;
                }
                pieces.emplace_back(seg.substr(i, j - i));
                i = j;
                continue;
            }
            if (ref_is_ws(cur.cp)) {
                size_t j = i;
                size_t last_nl_end = 0;
                size_t last_ws_start = i;
                while (j < seg.size()) {
                    const RefUtf8Char wc = ref_decode_utf8(seg, j);
                    if (!ref_is_ws(wc.cp)) break;
                    last_ws_start = j;
                    j += wc.bytes;
                    if (ref_is_newline(wc.cp)) last_nl_end = j;
                }
                if (last_nl_end > i) {
                    pieces.emplace_back(seg.substr(i, last_nl_end - i));
                    i = last_nl_end;
                } else if (j < seg.size() && last_ws_start > i) {
                    pieces.emplace_back(seg.substr(i, last_ws_start - i));
                    i = last_ws_start;
                } else {
                    pieces.emplace_back(seg.substr(i, j - i));
                    i = j;
                }
                continue;
            }
            pieces.emplace_back(seg.substr(i, cur.bytes));
            i += cur.bytes;
        }
    };

    size_t i = 0;
    size_t plain_begin = 0;
    while (i < text.size()) {
        const std::string* match = nullptr;
        for (const auto& tok : sp_order) {
            if (i + tok.size() <= text.size() && text.compare(i, tok.size(), tok) == 0) {
                match = &tok;
                break;
            }
        }
        if (match) {
            if (i > plain_begin) split_plain(text.substr(plain_begin, i - plain_begin));
            pieces.push_back(*match);
            i += match->size();
            plain_begin = i;
        } else {
            ++i;
        }
    }
    if (plain_begin < text.size()) split_plain(text.substr(plain_begin));

    std::vector<int> out;
    for (const auto& piece : pieces) {
        auto sp_it = specials.find(piece);
        if (sp_it != specials.end()) {
            out.push_back(sp_it->second);
            continue;
        }
        auto sub = reference_tekken_bpe_encode(piece, bytes_to_rank, num_special);
        out.insert(out.end(), sub.begin(), sub.end());
    }
    return out;
}

// o200k Split pre-tokenizer dialect (Muse Glimmer / o200k_base): case-aware
// letter runs, digit runs of up to three digits, contractions that stay
// inside the word, and model.ignore_merges. Every vocab entry below is only
// reachable through one specific piece boundary, so the expected encode()
// results pin the dialect rather than just the BPE merge order.
std::filesystem::path make_o200k_fixture() {
    const auto dir = std::filesystem::temp_directory_path() /
                     ("aila-tokenizer-o200k-" + std::to_string(current_pid()));
    std::filesystem::create_directories(dir);
    write_file(dir / "tokenizer.json", R"JSON({
  "version": "1.0",
  "added_tokens": [
    {"id": 41, "content": "<|eot|>", "special": true},
    {"id": 42, "content": "<|end_of_text|>", "special": true},
    {"id": 43, "content": "<|finetune_right_pad|>", "special": true},
    {"id": 44, "content": "<|begin_of_text|>", "special": true}
  ],
  "normalizer": null,
  "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
    {"type": "Split",
     "pattern": {"Regex": "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},
     "behavior": "Isolated", "invert": false},
    {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}
  ]},
  "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
  "model": {"type": "BPE", "ignore_merges": true, "dropout": null, "unk_token": null,
    "continuing_subword_prefix": null, "end_of_word_suffix": null, "fuse_unk": false,
    "byte_fallback": false,
    "vocab": {
      "H": 0, "e": 1, "l": 2, "o": 3, "W": 4, "r": 5, "d": 6,
      "He": 7, "Hel": 8, "Hell": 9, "Hello": 10,
      "Wo": 11, "Wor": 12, "Worl": 13, "World": 14, "HelloWorld": 15,
      "n": 16, "'": 17, "t": 18, "do": 19, "don": 20, "'t": 21, "don't": 22,
      "1": 23, "2": 24, "3": 25, "4": 26, "5": 27, "6": 28, "7": 29,
      "12": 30, "123": 31, "45": 32, "456": 33,
      "\u0120": 34, "\u010a": 35, "\u010a\u0120\u010a": 36, "\u0120\u010a": 37,
      "x": 38, "\u0120x": 39, "i": 40
    },
    "merges": [
      ["H", "e"], ["He", "l"], ["Hel", "l"], ["Hell", "o"],
      ["W", "o"], ["Wo", "r"], ["Wor", "l"], ["Worl", "d"],
      ["Hello", "World"],
      ["d", "o"], ["do", "n"], ["'", "t"], ["don", "'t"],
      ["1", "2"], ["12", "3"], ["4", "5"], ["45", "6"],
      ["\u0120", "x"]
    ]}
})JSON");
    // No added_tokens_decoder: the loader must still read the special-token
    // text fields, which is what resolves bos/eos/pad for this family.
    write_file(dir / "tokenizer_config.json",
               "{\"bos_token\":\"<|begin_of_text|>\","
               "\"eos_token\":\"<|end_of_text|>\","
               "\"pad_token\":\"<|finetune_right_pad|>\"}");
    return dir;
}

// Minimal byte-level BPE tokenizer.json with a configurable Split pattern so
// the o200k dialect detection can be exercised from every angle: regex shape
// (object vs bare string), invert, ByteLevel use_regex / add_prefix_space,
// the Muse marker vocabulary in added_tokens and model.ignore_merges.
// `split_regex_json` is the already JSON-escaped Split regex.
std::filesystem::path make_split_fixture(const std::string& name,
                                         const std::string& split_regex_json,
                                         bool pattern_as_string,
                                         bool invert,
                                         bool byte_level_use_regex,
                                         bool add_prefix_space,
                                         bool ignore_merges,
                                         const std::string& added_tokens_json,
                                         const std::string& vocab_json,
                                         const std::string& merges_json,
                                         const std::string& tokenizer_config_json) {
    const auto dir = std::filesystem::temp_directory_path() /
                     ("aila-tokenizer-" + name + "-" + std::to_string(current_pid()));
    std::filesystem::create_directories(dir);
    const std::string pattern = pattern_as_string
                                    ? ("\"" + split_regex_json + "\"")
                                    : ("{\"Regex\": \"" + split_regex_json + "\"}");
    std::string json = "{\"version\": \"1.0\", \"added_tokens\": [" + added_tokens_json + "],";
    json += " \"normalizer\": null, \"pre_tokenizer\": {\"type\": \"Sequence\", \"pretokenizers\": [";
    json += "{\"type\": \"Split\", \"pattern\": " + pattern + ", \"behavior\": \"Isolated\", \"invert\": ";
    json += invert ? "true" : "false";
    json += "}, {\"type\": \"ByteLevel\", \"add_prefix_space\": ";
    json += add_prefix_space ? "true" : "false";
    json += ", \"trim_offsets\": true, \"use_regex\": ";
    json += byte_level_use_regex ? "true" : "false";
    json += "}]}, \"decoder\": {\"type\": \"ByteLevel\", \"add_prefix_space\": true, "
            "\"trim_offsets\": true, \"use_regex\": true},";
    json += " \"model\": {\"type\": \"BPE\", \"ignore_merges\": ";
    json += ignore_merges ? "true" : "false";
    json += ", \"dropout\": null, \"unk_token\": null, \"continuing_subword_prefix\": null,"
            " \"end_of_word_suffix\": null, \"fuse_unk\": false, \"byte_fallback\": false,";
    json += " \"vocab\": {" + vocab_json + "}, \"merges\": [" + merges_json + "]}}";
    write_file(dir / "tokenizer.json", json);
    if (!tokenizer_config_json.empty()) {
        write_file(dir / "tokenizer_config.json", tokenizer_config_json);
    }
    return dir;
}

// The reference o200k Split regex (Muse Glimmer) and the Qwen/GPT-4o one,
// both in JSON-escaped form as they appear in tokenizer.json.
constexpr const char* kO200kSplitRegexJson =
    R"([^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+)";
constexpr const char* kQwenSplitRegexJson =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+)";

// Digit-chain vocab: every digit chain up to "1234567" is reachable through
// merges, so "1234567" encodes as one token when it is a single piece (plain
// path), as {123} + single digits under the o200k \p{N}{1,3} grouping, and as
// seven single digits when only \p{N} applies.
constexpr const char* kDigitVocabJson =
    "\"1\": 0, \"2\": 1, \"3\": 2, \"4\": 3, \"5\": 4, \"6\": 5, \"7\": 6, "
    "\"12\": 7, \"123\": 8, \"1234\": 9, \"12345\": 10, \"123456\": 11, \"1234567\": 12";
constexpr const char* kDigitMergesJson =
    "[\"1\", \"2\"], [\"12\", \"3\"], [\"123\", \"4\"], [\"1234\", \"5\"], "
    "[\"12345\", \"6\"], [\"123456\", \"7\"]";

// Letter vocab where "abc" is a token but no merge produces it: with
// ignore_merges the piece "abc" is emitted verbatim (4), without it BPE falls
// back to {"ab","c"} (3,2).
constexpr const char* kLetterVocabJson =
    "\"a\": 0, \"b\": 1, \"c\": 2, \"ab\": 3, \"abc\": 4";
constexpr const char* kLetterMergesJson = "[\"a\", \"b\"]";

// o200k fixture without model.ignore_merges, and a plain GPT-2 style
// vocab.json/merges.txt directory (no tokenizer.json, no tokenizer_config) to
// check that reloading resets the dialect and the eos/eot fallback.
std::filesystem::path make_o200k_no_ignore_merges_fixture() {
    return make_split_fixture("o200k-noim", kO200kSplitRegexJson, false, false, false,
                              false, false, "", kLetterVocabJson, kLetterMergesJson, "");
}

std::filesystem::path make_plain_digits_fixture() {
    const auto dir = std::filesystem::temp_directory_path() /
                     ("aila-tokenizer-plain-" + std::to_string(current_pid()));
    std::filesystem::create_directories(dir);
    write_file(dir / "vocab.json",
               std::string("{\"1\": 0, \"2\": 1, \"3\": 2, \"4\": 3, \"5\": 4, \"6\": 5, \"7\": 6, ") +
                   "\"12\": 7, \"123\": 8, \"1234\": 9, \"12345\": 10, \"123456\": 11, "
                   "\"1234567\": 12}");
    write_file(dir / "merges.txt",
               "#version: 0.2\n1 2\n12 3\n123 4\n1234 5\n12345 6\n123456 7\n");
    return dir;
}

// o200k dialect with a Unicode vocab: every vocab key is a byte-level mapped
// UTF-8 token that is only reachable through the reference piece boundaries
// (NFD letter+mark run, marks as symbols, Latin Extended-B, Georgian,
// Deseret, Adlam, Cherokee, \p{N} digit runs with No/Nl/Nd, White_Space).
std::filesystem::path make_unicode_o200k_fixture() {
    const std::string vocab =
        // "U+0438\u0306" (NFD), "a\u0301b", "!!\u0341", "\u0301\u0301"
        "\"\\u00d0\\u00b8\\u00cc\\u0128\": 0, \"\\u0061\\u00cc\\u0123\\u0062\": 1, "
        "\"\\u0021\\u0021\\u00cd\\u0123\": 2, \"\\u00cc\\u0123\\u00cc\\u0123\": 3, "
        // "a\u01c1", "a", "\u01c5b" (titlecase ǅ joins the following Ll run)
        "\"\\u0061\\u00c7\\u0123\": 4, \"\\u0061\": 5, \"\\u00c7\\u0127\\u0062\": 6, "
        // Georgian mkhedruli, Georgian asomtavruli
        "\"\\u00e1\\u0125\\u0132\\u00e1\\u0125\\u0133\\u00e1\\u0125\\u0134\": 7, "
        "\"\\u00e1\\u0124\\u0142\\u00e1\\u0124\\u00a1\\u00e1\\u0124\\u00a2\": 8, "
        // Deseret Lu+Ll then Lu, Adlam Lu+Ll then Lu
        "\"\\u00f0\\u0132\\u0132\\u0122\\u00f0\\u0132\\u0132\\u00a8\": 9, "
        "\"\\u00f0\\u0132\\u0132\\u0123\": 10, "
        "\"\\u00f0\\u0140\\u00a4\\u0122\\u00f0\\u0140\\u00a4\\u00a2\": 11, "
        "\"\\u00f0\\u0140\\u00a4\\u0123\": 12, "
        // Cherokee, "\u00b2\u00b2\u00b2", "\u00b2", "\u2167\u2167", "\u06f0\u06f1\u06f2", "\u06f3"
        "\"\\u00e1\\u0130\\u0142\\u00ea\\u0143\\u00b0\\u00ea\\u0143\\u00b1\": 13, "
        "\"\\u00c2\\u00b2\\u00c2\\u00b2\\u00c2\\u00b2\": 14, \"\\u00c2\\u00b2\": 15, "
        "\"\\u00e2\\u0127\\u00a7\\u00e2\\u0127\\u00a7\": 16, "
        "\"\\u00db\\u00b0\\u00db\\u00b1\\u00db\\u00b2\": 17, \"\\u00db\\u00b3\": 18, "
        // "\u2003b", Arabic word, "x", "y"
        "\"\\u00e2\\u0122\\u0125\\u0062\": 19, "
        "\"\\u00d8\\u00a7\\u00d9\\u0126\\u00d8\\u00b9\\u00d8\\u00b1\\u00d8\\u00a8\\u00d9\\u012c\\u00d8\\u00a9\": 20, "
        "\"\\u0078\": 21, \"\\u0079\": 22";
    return make_split_fixture("unicode-o200k", kO200kSplitRegexJson, false, false, false,
                              false, true, "", vocab, "", "");
}

} // namespace

int main() {
    int failures = 0;
    const auto check = [&](const char* name, bool ok, const std::string& detail) {
        std::printf("%s %s%s\n", ok ? "PASS" : "FAIL", name,
                    detail.empty() ? "" : (" (" + detail + ")").c_str());
        if (!ok) {
            ++failures;
        }
    };

    std::filesystem::path dir;
    try {
        dir = make_fixture();
        Tokenizer tokenizer;
        if (!tokenizer.load(dir.string())) {
            std::printf("FAIL tokenizer load\n");
            std::filesystem::remove_all(dir);
            return 1;
        }

        const int hash = find_id(tokenizer, "#");
        const int hash2 = find_id(tokenizer, "##");
        const int hash3 = find_id(tokenizer, "###");
        const int star2 = find_id(tokenizer, "**");
        const int space = find_id(tokenizer, "\u0120");
        const int space2 = find_id(tokenizer, "\u0120\u0120");
        const int space3 = find_id(tokenizer, "\u0120\u0120\u0120");
        const int space_dash = find_id(tokenizer, "\u0120-");

        check("vocab fixture", hash == 0 && hash2 == 1 && hash3 == 2 && star2 == 4 &&
                                   space == 6 && space2 == 7 && space3 == 8 && space_dash == 9,
              "ids=" + std::to_string(hash) + "/" + std::to_string(hash2) + "/" +
                  std::to_string(hash3) + "/" + std::to_string(star2));

        // '#'-prefixed merge rules ("# #", "## #") must be loaded.
        const auto triple = tokenizer.encode("###");
        check("encode(\"###\") merges to one token",
              triple == std::vector<int>{hash3}, ids_to_string(triple));

        // "   **" -> ["  ", " **"] -> [ĠĠ, Ġ, **].
        const auto spaces_stars = tokenizer.encode("   **");
        check("encode(\"   **\") keeps final space for punctuation",
              spaces_stars == std::vector<int>{space2, space, star2},
              ids_to_string(spaces_stars));

        // "  -" -> [" ", " -"] -> [Ġ, Ġ-].
        const auto spaces_dash = tokenizer.encode("  -");
        check("encode(\"  -\") keeps final space for punctuation",
              spaces_dash == std::vector<int>{space, space_dash},
              ids_to_string(spaces_dash));

        // Two spaces followed by a letter stay one whitespace token + " a".
        const int letter_a = find_id(tokenizer, "a");
        const auto spaces_letter = tokenizer.encode("  a");
        check("encode(\"  a\") leaves final space for the word",
              spaces_letter == std::vector<int>{space, space, letter_a},
              ids_to_string(spaces_letter));

        std::filesystem::remove_all(dir);
        dir.clear();

        // P1-6: Added tokens with "special": false must decode to their text
        // (e.g. <tool_response>, <|fim_prefix|>, <tool_call>), while true
        // special tokens (e.g. <|im_end|>) remain skipped unless <think>/<asr_text>.
        dir = std::filesystem::temp_directory_path() /
              ("aila-tokenizer-added-" + std::to_string(current_pid()));
        std::filesystem::create_directories(dir);
        write_file(dir / "vocab.json", "{\"a\":0,\"b\":1}");
        write_file(dir / "merges.txt", "#version: 0.2\n");
        write_file(dir / "tokenizer.json",
                   "{\"added_tokens\":["
                   "{\"id\":2,\"content\":\"<|im_end|>\",\"special\":true},"
                   "{\"id\":3,\"content\":\"<think>\",\"special\":true},"
                   "{\"id\":4,\"content\":\"<tool_call>\",\"special\":false},"
                   "{\"id\":5,\"content\":\"<tool_response>\",\"special\":false},"
                   "{\"id\":6,\"content\":\"<|fim_prefix|>\",\"special\":false}"
                   "]}");
        write_file(dir / "tokenizer_config.json",
                   "{\"added_tokens_decoder\":{"
                   "\"7\":{\"content\":\"<|fim_suffix|>\",\"special\":false},"
                   "\"8\":{\"content\":\"<|endoftext|>\",\"special\":true}"
                   "}}");
        Tokenizer added_tok;
        if (!added_tok.load(dir.string())) {
            std::printf("FAIL added_tok load\n");
            std::filesystem::remove_all(dir);
            return 1;
        }
        check("decode special:true EOS returns empty",
              added_tok.decode(2).empty() && added_tok.decode(8).empty(),
              added_tok.decode(2) + "/" + added_tok.decode(8));
        check("decode special:true <think> preserved",
              added_tok.decode(3) == "<think>",
              added_tok.decode(3));
        check("decode special:false added tokens return text",
              added_tok.decode(4) == "<tool_call>" &&
                  added_tok.decode(5) == "<tool_response>" &&
                  added_tok.decode(6) == "<|fim_prefix|>" &&
                  added_tok.decode(7) == "<|fim_suffix|>",
              added_tok.decode(4) + "|" + added_tok.decode(5) + "|" +
                  added_tok.decode(6) + "|" + added_tok.decode(7));
        const auto encoded_added = added_tok.encode("<tool_response>a<|fim_prefix|>");
        check("encode special:false added tokens remain atomic",
              encoded_added == std::vector<int>{5, 0, 6},
              ids_to_string(encoded_added));

        std::filesystem::remove_all(dir);
        dir.clear();

        // Issue #47: special tokens immediately following trailing spaces or
        // space+punctuation must remain atomic instead of being consumed by
        // the ` ?[^\s\p{L}\p{M}\p{N}]+` branch or split by `\s+(?!\S)`.
        dir = std::filesystem::temp_directory_path() /
              ("aila-tokenizer-issue47-" + std::to_string(current_pid()));
        std::filesystem::create_directories(dir);
        write_file(dir / "vocab.json",
                   "{\"Hello\":0,\"user\":1,\"\u010a\":2,\"\u0120\":3,"
                   "\"\u0120\u0120\":4,\"!\":5,\"\u0120!\":6,\".\":7,"
                   "\"\u0120.\":8,\"?\":9,\"\u0120?\":10,\"'\":11,"
                   "\"<\":12,\"|\":13,\"i\":14,\"m\":15,\"_\":16,\"e\":17,"
                   "\"n\":18,\"d\":19,\">\":20,"
                   "\"H\":25,\"l\":26,\"o\":27,\"u\":28,\"s\":29,\"r\":30,"
                   "\"He\":31,\"Hel\":32,\"Hell\":33,\"us\":34,\"use\":35}");
        write_file(dir / "merges.txt",
                   "#version: 0.2\n"
                   "H e\n"
                   "He l\n"
                   "Hel l\n"
                   "Hell o\n"
                   "u s\n"
                   "us e\n"
                   "use r\n"
                   "\u0120 \u0120\n"
                   "\u0120 !\n"
                   "\u0120 .\n"
                   "\u0120 ?\n");
        write_file(dir / "tokenizer.json",
                   "{\"added_tokens\":["
                   "{\"id\":21,\"content\":\"<|im_start|>\",\"special\":true},"
                   "{\"id\":22,\"content\":\"<|im_end|>\",\"special\":true},"
                   "{\"id\":23,\"content\":\"<|fim_prefix|>\",\"special\":false}"
                   "]}");
        Tokenizer boundary_tok;
        if (!boundary_tok.load(dir.string())) {
            std::printf("FAIL boundary_tok load\n");
            std::filesystem::remove_all(dir);
            return 1;
        }
        const auto trailing_space = boundary_tok.encode("<|im_start|>user\nHello <|im_end|>\n");
        check("Issue #47: trailing space preserves <|im_end|>",
              trailing_space == std::vector<int>{21, 1, 2, 0, 3, 22, 2},
              ids_to_string(trailing_space));
        const auto trailing_double_space = boundary_tok.encode("<|im_start|>user\nHello  <|im_end|>\n");
        check("Issue #47: trailing double space stays one token before <|im_end|>",
              trailing_double_space == std::vector<int>{21, 1, 2, 0, 4, 22, 2},
              ids_to_string(trailing_double_space));
        const auto space_bang = boundary_tok.encode("<|im_start|>user\nHello !<|im_end|>\n");
        check("Issue #47: space + '!' preserves <|im_end|>",
              space_bang == std::vector<int>{21, 1, 2, 0, 6, 22, 2},
              ids_to_string(space_bang));
        const auto space_dot = boundary_tok.encode("<|im_start|>user\nHello .<|im_end|>\n");
        check("Issue #47: space + '.' preserves <|im_end|>",
              space_dot == std::vector<int>{21, 1, 2, 0, 8, 22, 2},
              ids_to_string(space_dot));
        const auto space_qbang = boundary_tok.encode("<|im_start|>user\nHello ?!<|im_end|>\n");
        check("Issue #47: space + '?!' preserves <|im_end|>",
              space_qbang == std::vector<int>{21, 1, 2, 0, 10, 5, 22, 2},
              ids_to_string(space_qbang));
        const auto no_space_bang = boundary_tok.encode("<|im_start|>user\nHello!<|im_end|>\n");
        check("Issue #47: '!' without space preserves <|im_end|>",
              no_space_bang == std::vector<int>{21, 1, 2, 0, 5, 22, 2},
              ids_to_string(no_space_bang));
        const auto apostrophe = boundary_tok.encode("Hello'<|im_end|>");
        check("Issue #47: apostrophe before <|im_end|> preserves <|im_end|>",
              apostrophe == std::vector<int>{0, 11, 22},
              ids_to_string(apostrophe));
        const auto adjacent = boundary_tok.encode("Hello <|im_end|><|im_start|>");
        check("Issue #47: adjacent special tokens after space remain atomic",
              adjacent == std::vector<int>{0, 3, 22, 21},
              ids_to_string(adjacent));
        const auto non_special_added = boundary_tok.encode("Hello !<|fim_prefix|>");
        check("Issue #47: space+punct before special:false added token",
              non_special_added == std::vector<int>{0, 6, 23},
              ids_to_string(non_special_added));
        boundary_tok.register_special_token("<custom_end>", 24);
        const auto dynamic_special = boundary_tok.encode("Hello <custom_end>");
        check("Issue #47: register_special_token updates first-byte index",
              dynamic_special == std::vector<int>{0, 3, 24},
              ids_to_string(dynamic_special));

        std::filesystem::remove_all(dir);
        dir.clear();

        // Min-heap BPE equivalence tests:
        // 1. Tie-breaking chains, duplicate merge rules (last-write-wins), and
        //    merge-only intermediate pieces in byte-level BPE mode.
        dir = std::filesystem::temp_directory_path() /
              ("aila-tokenizer-bpe-equiv-" + std::to_string(current_pid()));
        std::filesystem::create_directories(dir);
        {
            const std::unordered_map<std::string, int> vocab = {
                {"a", 0}, {"aa", 1}, {"aaa", 2}, {"aaaa", 3},
                {"b", 4}, {"ab", 5}, {"ba", 6}, {"aba", 7}, {"bab", 8},
                {"abab", 9}, {"x", 10}, {"y", 11}, {"z", 12}, {"xyz", 13},
                {"c", 14}, {"d", 15}, {"cd", 16}, {"dc", 17}, {"cdc", 18},
            };
            // Deliberately include a duplicate rule ("a a") to verify
            // last-write-wins precedence and a merge-only intermediate ("x y" -> "xy").
            const std::vector<std::pair<std::string, std::string>> merge_list = {
                {"a", "a"},    // rank 0 (overwritten at rank 5)
                {"aa", "a"},   // rank 1
                {"a", "b"},    // rank 2
                {"b", "a"},    // rank 3
                {"ab", "ab"},  // rank 4
                {"a", "a"},    // rank 5 (overwrites rank 0 -> last-write-wins)
                {"aa", "aa"},  // rank 6
                {"ab", "a"},   // rank 7
                {"ba", "b"},   // rank 8
                {"x", "y"},    // rank 9 (merge-only intermediate "xy")
                {"xy", "z"},   // rank 10 -> "xyz"
                {"c", "d"},    // rank 11
                {"cd", "c"},   // rank 12
                {"d", "c"},    // rank 13
            };

            std::unordered_map<std::string, int> ref_ranks;
            std::string merges_txt = "#version: 0.2\n";
            for (size_t r = 0; r < merge_list.size(); ++r) {
                ref_ranks[merge_list[r].first + " " + merge_list[r].second] = static_cast<int>(r);
                merges_txt += merge_list[r].first + " " + merge_list[r].second + "\n";
            }

            std::string vocab_json = "{";
            bool first = true;
            for (const auto& [k, v] : vocab) {
                if (!first) vocab_json += ",";
                first = false;
                vocab_json += "\"" + json_escape(k) + "\":" + std::to_string(v);
            }
            vocab_json += "}";

            write_file(dir / "vocab.json", vocab_json);
            write_file(dir / "merges.txt", merges_txt);

            Tokenizer eq_tok;
            if (!eq_tok.load(dir.string())) {
                std::printf("FAIL eq_tok load\n");
                std::filesystem::remove_all(dir);
                return 1;
            }

            std::vector<std::string> cases = {
                "a", "aa", "aaa", "aaaa", "aaaaa", "aaaaaa", "aaaaaaa",
                "aaaaaaaa", "aaaaaaaaa", "aaaaaaaaaa", "aaaaaaaaaaaaaaa",
                "ababa", "babab", "abababab", "aabbaaabbb",
                "xyz", "xy", "xyzxyz", "cdcdcdcd", "dccdcd",
            };
            bool all_match = true;
            std::string mismatch_detail;
            for (const auto& text : cases) {
                std::vector<std::string> pieces;
                for (char ch : text) {
                    pieces.emplace_back(1, ch);
                }
                const auto expected = reference_encode_chunk(pieces, vocab, ref_ranks, false);
                const auto actual = eq_tok.encode(text);
                if (actual != expected) {
                    all_match = false;
                    mismatch_detail = text + ": got [" + ids_to_string(actual) +
                                      "] expected [" + ids_to_string(expected) + "]";
                    break;
                }
            }
            check("BPE min-heap matches reference O(L^2) on tie-breaking/duplicate/intermediate chains",
                  all_match, mismatch_detail);
        }
        std::filesystem::remove_all(dir);
        dir.clear();

        // 2. SentencePiece BPE mode via tokenizer.json: tie-breaking, unknown UTF-8
        //    <0xXX> byte fallback, merge-only intermediates, and special tokens.
        dir = std::filesystem::temp_directory_path() /
              ("aila-tokenizer-sp-bpe-" + std::to_string(current_pid()));
        std::filesystem::create_directories(dir);
        {
            const std::string sp = "\xe2\x96\x81"; // U+2581
            std::unordered_map<std::string, int> vocab;
            int next_id = 0;
            auto add_vocab = [&](const std::string& tok) {
                if (vocab.find(tok) == vocab.end()) {
                    vocab[tok] = next_id++;
                }
            };
            add_vocab(sp);
            for (char c = 'a'; c <= 'z'; ++c) add_vocab(std::string(1, c));
            for (char c = '0'; c <= '9'; ++c) add_vocab(std::string(1, c));
            add_vocab(".");
            add_vocab(",");
            add_vocab(":");
            add_vocab("-");
            add_vocab("_");

            const std::vector<std::pair<std::string, std::string>> merges = {
                {"a", "a"},
                {"aa", "a"},
                {sp, "t"}, {sp + "t", "h"}, {sp + "th", "e"},
                {sp, "a"}, {sp + "a", "n"}, {sp + "an", "d"},
                {"i", "n"}, {"in", "g"}, {"e", "r"}, {"o", "n"}, {"r", "e"},
                {sp, "p"}, {sp + "p", "r"}, {sp + "pr", "o"},
                {sp + "pro", "m"}, {sp + "prom", "p"}, {sp + "promp", "t"},
                {"t", "o"}, {"to", "k"}, {"tok", "e"}, {"toke", "n"},
                {"s", "e"}, {"se", "r"}, {"ser", "v"}, {"serv", "er"},
                {"l", "a"}, {"la", "t"}, {"lat", "e"}, {"late", "n"}, {"laten", "c"}, {"latenc", "y"},
                {sp, "s"}, {sp + "s", "t"}, {sp + "st", "r"},
                {sp + "str", "e"}, {sp + "stre", "a"}, {sp + "strea", "m"},
                // Merge-only intermediate: "p" + "q" -> "pq" (omitted from vocab),
                // then "pq" + "r" -> "pqr" (in vocab).
                {"p", "q"},
                {"pq", "r"},
            };
            for (const auto& m : merges) {
                const std::string merged = m.first + m.second;
                if (merged != "pq") {
                    add_vocab(merged);
                }
            }
            static constexpr char hex[] = "0123456789ABCDEF";
            for (int b = 0; b < 256; ++b) {
                std::string fb = "<0x00>";
                fb[3] = hex[(b >> 4) & 0xF];
                fb[4] = hex[b & 0xF];
                add_vocab(fb);
            }
            const int bos_id = next_id++;
            const int eos_id = next_id++;

            std::string vocab_json = "{";
            bool first = true;
            for (const auto& [k, v] : vocab) {
                if (!first) vocab_json += ",";
                first = false;
                vocab_json += "\"" + json_escape(k) + "\":" + std::to_string(v);
            }
            vocab_json += "}";

            std::string merges_json = "[";
            for (size_t i = 0; i < merges.size(); ++i) {
                if (i > 0) merges_json += ",";
                merges_json += "[\"" + json_escape(merges[i].first) + "\",\"" +
                               json_escape(merges[i].second) + "\"]";
            }
            merges_json += "]";

            std::string tj =
                "{\"normalizer\":{\"type\":\"Replace\",\"pattern\":{\"String\":\" \"},\"content\":\"" + sp + "\"},"
                "\"model\":{\"type\":\"BPE\",\"vocab\":" + vocab_json + ",\"merges\":" + merges_json + "},"
                "\"added_tokens\":["
                "{\"id\":" + std::to_string(bos_id) + ",\"content\":\"<bos>\",\"special\":true},"
                "{\"id\":" + std::to_string(eos_id) + ",\"content\":\"<eos>\",\"special\":true}"
                "]}";
            write_file(dir / "tokenizer.json", tj);

            Tokenizer sp_tok;
            if (!sp_tok.load(dir.string())) {
                std::printf("FAIL sp_tok load\n");
                std::filesystem::remove_all(dir);
                return 1;
            }

            std::unordered_map<std::string, int> sp_ref_ranks;
            for (size_t r = 0; r < merges.size(); ++r) {
                sp_ref_ranks[merges[r].first + " " + merges[r].second] = static_cast<int>(r);
            }

            const std::vector<std::string> sp_cases = {
                "the prompt token server latency and streaming",
                "aaaaaaaaaaa the aaaaaaa",
                "hello \xf0\x9f\x98\x80 world \xe9\xbe\x8d caf\xc3\xa9",
                "pqr pq pqr",
            };
            bool sp_all_match = true;
            std::string sp_mismatch;
            for (const auto& text : sp_cases) {
                std::string normalized;
                for (char ch : text) {
                    if (ch == ' ') {
                        normalized += sp;
                    } else {
                        normalized.push_back(ch);
                    }
                }
                const auto pieces = split_utf8_chars(normalized);
                const auto expected = reference_encode_chunk(pieces, vocab, sp_ref_ranks, true);
                const auto actual = sp_tok.encode(text);
                if (actual != expected) {
                    sp_all_match = false;
                    sp_mismatch = text + ": got [" + ids_to_string(actual) +
                                  "] expected [" + ids_to_string(expected) + "]";
                    break;
                }
            }
            check("SentencePiece BPE matches reference O(L^2) with UTF-8 byte fallback and intermediates",
                  sp_all_match, sp_mismatch);

            // Round-trip decode of unknown UTF-8 byte fallback.
            const std::string fallback_text = "the \xf0\x9f\x98\x80 server \xe9\xbe\x8d";
            const auto fallback_ids = sp_tok.encode(fallback_text);
            check("SentencePiece UTF-8 byte fallback round-trips via decode",
                  sp_tok.decode(fallback_ids) == fallback_text,
                  sp_tok.decode(fallback_ids));

            // Special tokens remain atomic in SentencePiece mode.
            const auto with_special = sp_tok.encode("<bos>the prompt<eos>");
            check("SentencePiece special tokens remain atomic",
                  !with_special.empty() && with_special.front() == bos_id &&
                      with_special.back() == eos_id,
                  ids_to_string(with_special));

            // 3. Benchmark & near-linear scaling test: 4 KB vs 16 KB SentencePiece prompt.
            const std::string sp_unit = "the prompt token server latency and streaming in on re ";
            std::string sp_4k;
            std::string sp_16k;
            while (sp_4k.size() < 4096) sp_4k += sp_unit;
            sp_4k.resize(4096);
            while (sp_16k.size() < 16384) sp_16k += sp_unit;
            sp_16k.resize(16384);

            // Warmup
            const auto warm_4k = sp_tok.encode(sp_4k);
            const auto warm_16k = sp_tok.encode(sp_16k);

            auto measure_ms = [](auto&& fn, int iters) {
                const auto t0 = std::chrono::steady_clock::now();
                size_t total = 0;
                for (int i = 0; i < iters; ++i) {
                    total += fn().size();
                }
                const auto t1 = std::chrono::steady_clock::now();
                const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
                return std::pair<double, size_t>{ms, total / static_cast<size_t>(iters)};
            };

            const auto [sp4_ms, sp4_cnt] = measure_ms([&]() { return sp_tok.encode(sp_4k); }, 3);
            const auto [sp16_ms, sp16_cnt] = measure_ms([&]() { return sp_tok.encode(sp_16k); }, 3);
            const double sp_ratio = (sp4_ms > 1e-6) ? (sp16_ms / sp4_ms) : 0.0;

            char bench_detail[256];
            std::snprintf(bench_detail, sizeof(bench_detail),
                          "4KB=%.3fms(%zu tok), 16KB=%.3fms(%zu tok), ratio=%.2fx",
                          sp4_ms, sp4_cnt, sp16_ms, sp16_cnt, sp_ratio);
            // Quadratic O(L^2) scales by ~16x from 4KB to 16KB; O(L log L) scales by ~4x.
            check("SentencePiece 16KB prompt scales near-linearly (O(L log L))",
                  sp4_cnt == warm_4k.size() && sp16_cnt == warm_16k.size() &&
                      sp_ratio < 9.0 && sp16_ms < 2000.0,
                  bench_detail);

            // 4. Concurrent encode stress test on one shared const Tokenizer instance.
            const Tokenizer& shared_sp = sp_tok;
            const std::vector<std::string> thread_inputs = {
                sp_4k,
                "aaaaaaaaaaaaaaa the prompt \xf0\x9f\x98\x80 server latency \xe9\xbe\x8d",
                "<bos>the prompt token server and streaming<eos>",
                "pqr pq aaaaaa the latency",
            };
            std::vector<std::vector<int>> expected_outputs;
            expected_outputs.reserve(thread_inputs.size());
            for (const auto& inp : thread_inputs) {
                expected_outputs.push_back(shared_sp.encode(inp));
            }

            std::atomic<bool> race_mismatch{false};
            std::vector<std::thread> workers;
            constexpr int kNumThreads = 8;
            constexpr int kItersPerThread = 25;
            for (int t = 0; t < kNumThreads; ++t) {
                workers.emplace_back([&, t]() {
                    for (int iter = 0; iter < kItersPerThread; ++iter) {
                        const size_t idx = static_cast<size_t>(t + iter) % thread_inputs.size();
                        const auto got = shared_sp.encode(thread_inputs[idx]);
                        if (got != expected_outputs[idx]) {
                            race_mismatch.store(true, std::memory_order_relaxed);
                            return;
                        }
                    }
                });
            }
            for (auto& w : workers) {
                w.join();
            }
            check("Concurrent encode across 8 threads on shared const Tokenizer",
                  !race_mismatch.load(),
                  std::to_string(kNumThreads) + " threads x " + std::to_string(kItersPerThread) + " iters");
        }
        std::filesystem::remove_all(dir);
        dir.clear();

        // 5. 4 KB unsplit byte-level BPE run benchmark + equivalence check.
        dir = std::filesystem::temp_directory_path() /
              ("aila-tokenizer-byte-4k-" + std::to_string(current_pid()));
        std::filesystem::create_directories(dir);
        {
            std::unordered_map<std::string, int> vocab;
            int next_id = 0;
            auto add_vocab = [&](const std::string& tok) {
                if (vocab.find(tok) == vocab.end()) {
                    vocab[tok] = next_id++;
                }
            };
            for (char c = 'a'; c <= 'z'; ++c) add_vocab(std::string(1, c));
            const std::vector<std::pair<std::string, std::string>> merges = {
                {"a", "b"}, {"ab", "c"}, {"abc", "d"},
                {"e", "f"}, {"ef", "g"}, {"efg", "h"},
                {"i", "j"}, {"ij", "k"}, {"ijk", "l"},
                {"m", "n"}, {"mn", "o"}, {"mno", "p"},
                {"q", "r"}, {"qr", "s"}, {"qrs", "t"},
                {"u", "v"}, {"uv", "w"}, {"uvw", "x"},
                {"y", "z"}, {"abcd", "efgh"}, {"ijkl", "mnop"},
            };
            for (const auto& m : merges) add_vocab(m.first + m.second);

            std::string vocab_json = "{";
            bool first = true;
            for (const auto& [k, v] : vocab) {
                if (!first) vocab_json += ",";
                first = false;
                vocab_json += "\"" + json_escape(k) + "\":" + std::to_string(v);
            }
            vocab_json += "}";

            std::string merges_txt = "#version: 0.2\n";
            std::unordered_map<std::string, int> ref_ranks;
            for (size_t r = 0; r < merges.size(); ++r) {
                merges_txt += merges[r].first + " " + merges[r].second + "\n";
                ref_ranks[merges[r].first + " " + merges[r].second] = static_cast<int>(r);
            }

            write_file(dir / "vocab.json", vocab_json);
            write_file(dir / "merges.txt", merges_txt);

            Tokenizer byte_tok;
            if (!byte_tok.load(dir.string())) {
                std::printf("FAIL byte_tok load\n");
                std::filesystem::remove_all(dir);
                return 1;
            }

            const std::string unit = "abcdefghijklmnopqrstuvwxyz";
            std::string byte_4k;
            while (byte_4k.size() < 4096) byte_4k += unit;
            byte_4k.resize(4096);

            // Verify equivalence on a 260-char prefix against reference O(L^2).
            const std::string sample = byte_4k.substr(0, 260);
            std::vector<std::string> sample_pieces;
            for (char ch : sample) sample_pieces.emplace_back(1, ch);
            const auto ref_sample = reference_encode_chunk(sample_pieces, vocab, ref_ranks, false);
            check("Byte-level unsplit run matches reference O(L^2)",
                  byte_tok.encode(sample) == ref_sample,
                  std::to_string(ref_sample.size()) + " tokens");

            const auto t0 = std::chrono::steady_clock::now();
            const auto encoded_4k = byte_tok.encode(byte_4k);
            const auto t1 = std::chrono::steady_clock::now();
            const double byte4k_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            char byte_detail[128];
            std::snprintf(byte_detail, sizeof(byte_detail), "%.3fms (%zu tokens)",
                          byte4k_ms, encoded_4k.size());
            check("Byte-level 4KB unsplit run encodes in O(L log L)",
                  !encoded_4k.empty() && byte4k_ms < 1000.0,
                  byte_detail);
        }
        std::filesystem::remove_all(dir);
        dir.clear();

        // 6. Dense precomputed decode table parity across GPT-2 BPE, SentencePiece,
        //    Tekken, out-of-range IDs, register_special_token, and reload.
        {
            // 6a. GPT-2/Qwen BPE with visible/hidden special tokens and dynamic registration.
            dir = std::filesystem::temp_directory_path() /
                  ("aila-tokenizer-decode-bpe-" + std::to_string(current_pid()));
            std::filesystem::create_directories(dir);
            write_file(dir / "vocab.json",
                       "{\"hello\":0,\"\xC4\xA0world\":1,\"!\":2,\"<think>\":3,\"<|hidden|>\":4,\"<added_tag>\":5}");
            write_file(dir / "merges.txt", "#version: 0.2\n");
            write_file(dir / "tokenizer_config.json",
                       "{\"added_tokens_decoder\":{"
                       "\"3\":{\"content\":\"<think>\",\"special\":true},"
                       "\"4\":{\"content\":\"<|hidden|>\",\"special\":true},"
                       "\"5\":{\"content\":\"<added_tag>\",\"special\":false}"
                       "}}");

            Tokenizer tok;
            check("Decode-table GPT-2 BPE tokenizer loads", tok.load(dir.string()), "gpt2");
            check("decode_view matches decode for regular BPE tokens",
                  tok.decode_view(0) == "hello" && tok.decode(0) == "hello" &&
                  tok.decode_view(1) == " world" && tok.decode(1) == " world" &&
                  tok.decode_view(2) == "!" && tok.decode(2) == "!", "regular");
            check("decode_view preserves visible special tokens and hides normal specials",
                  tok.decode_view(3) == "<think>" && tok.decode_view(4).empty() &&
                  tok.decode_view(5) == "<added_tag>", "specials");
            check("decode_view handles negative and out-of-range IDs safely",
                  tok.decode_view(-1).empty() && tok.decode_view(999).empty() &&
                  tok.decode(-5).empty() && tok.decode(999).empty(), "oob");
            check("batch decode concatenates precomputed views accurately",
                  tok.decode(std::vector<int>{3, 0, 1, 4, 5, 2, 999, -1}) ==
                  "<think>hello world<added_tag>!", "batch");

            // Dynamic register_special_token updates existing token and ignores OOB safely.
            tok.register_special_token("!", 2);
            tok.register_special_token("<|future_oob|>", 12345);
            check("register_special_token updates decoded table and handles OOB IDs",
                  tok.decode_view(2).empty() && tok.decode(2).empty() &&
                  tok.decode_view(12345).empty() &&
                  tok.decode(std::vector<int>{0, 1, 2}) == "hello world", "dynamic");

            std::filesystem::remove_all(dir);
            dir.clear();

            // 6b. SentencePiece dialect reload onto the SAME Tokenizer instance.
            dir = std::filesystem::temp_directory_path() /
                  ("aila-tokenizer-decode-sp-" + std::to_string(current_pid()));
            std::filesystem::create_directories(dir);
            write_file(dir / "tokenizer.json",
                       "{\"model\":{\"type\":\"BPE\","
                       "\"vocab\":{\"<0x41>\":0,\"\xE2\x96\x81hi\":1,\"<eos>\":2},"
                       "\"merges\":[]},"
                       "\"normalizer\":{\"type\":\"Replace\",\"pattern\":{\"String\":\" \"},\"content\":\"\xE2\x96\x81\"},"
                       "\"added_tokens\":[{\"id\":2,\"content\":\"<eos>\",\"special\":true}]}");
            check("Reloading SentencePiece tokenizer clears stale decode table",
                  tok.load(dir.string()), "reload");
            check("SentencePiece byte fallback and metaspace decode_view parity",
                  tok.decode_view(0) == "A" && tok.decode(0) == "A" &&
                  tok.decode_view(1) == " hi" && tok.decode(1) == " hi" &&
                  tok.decode_view(2).empty() && tok.decode_view(3).empty() &&
                  tok.decode(std::vector<int>{0, 1, 2}) == "A hi", "sentencepiece");
            std::filesystem::remove_all(dir);
            dir.clear();

            // 6c. Tekken dialect reload onto the SAME Tokenizer instance.
            dir = std::filesystem::temp_directory_path() /
                  ("aila-tokenizer-decode-tekken-" + std::to_string(current_pid()));
            std::filesystem::create_directories(dir);
            // "aGk=" -> "hi", "IQ==" -> "!"
            write_file(dir / "tekken.json",
                       "{\"config\":{\"default_num_special_tokens\":4,\"default_vocab_size\":6},"
                       "\"special_tokens\":["
                       "{\"rank\":1,\"token_str\":\"<s>\",\"is_control\":true},"
                       "{\"rank\":3,\"token_str\":\"[VIS]\",\"is_control\":false}"
                       "],"
                       "\"vocab\":["
                       "{\"rank\":0,\"token_bytes\":\"aGk=\"},"
                       "{\"rank\":1,\"token_bytes\":\"IQ==\"}"
                       "]}");
            check("Reloading Tekken tokenizer populates decoded table",
                  tok.load(dir.string()), "reload");
            check("Tekken decode_view parity for control, visible special, and byte vocab",
                  tok.decode_view(1).empty() &&
                  tok.decode_view(3) == "[VIS]" &&
                  tok.decode_view(4) == "hi" &&
                  tok.decode_view(5) == "!" &&
                  tok.decode(std::vector<int>{1, 3, 4, 5}) == "[VIS]hi!", "tekken");
            std::filesystem::remove_all(dir);
            dir.clear();
        }

        // 7. Tekken O(L log L) BPE + O(N) pretokenization parity, edge cases,
        //    concurrency, and scaling tests.
        {
            dir = std::filesystem::temp_directory_path() /
                  ("aila-tokenizer-tekken-opt-" + std::to_string(current_pid()));
            std::filesystem::create_directories(dir);

            constexpr int kNumSpecial = 16;
            std::unordered_map<std::string, int> tekken_vocab;
            std::vector<std::pair<int, std::string>> vocab_entries;
            int next_rank = 0;
            auto add_tekken_bytes = [&](const std::string& bytes) {
                if (tekken_vocab.find(bytes) == tekken_vocab.end()) {
                    tekken_vocab[bytes] = next_rank;
                    vocab_entries.emplace_back(next_rank, bytes);
                    ++next_rank;
                }
            };

            // Add all 256 single bytes first.
            for (int b = 0; b < 256; ++b) {
                add_tekken_bytes(std::string(1, static_cast<char>(b)));
            }
            // Add multi-byte merge tokens (including tie-breaking chains, UTF-8,
            // digits, and prefixed words).
            const std::vector<std::string> multi_tokens = {
                "aa", "aaa", "aaaa",
                "ab", "ba", "aba", "bab", "abab",
                "cd", "dc", "cdc",
                "he", "hel", "hell", "hello", " hello",
                "Wo", "Wor", "Worl", "World",
                "AB", "ABC", " ABC",
                "A\xC3\xA9", "A\xC3\xA9""B", "\xC3\xA9""B", "\xC3\xA9",
                "e\xCC\x81", "\xCC\x81",
                "12", "123", "456", "789", "012", "345", "678",
                "\xD9\xA1\xD9\xA2", "\xD9\xA3\xD9\xA4\xD9\xA5",
                "bc", "bcd", "abcd", "ef", "efg", "efgh", "abcdefgh",
                "ij", "ijk", "ijkl", "mn", "mno", "mnop", "ijklmnop",
            };
            for (const auto& t : multi_tokens) {
                add_tekken_bytes(t);
            }

            const std::unordered_map<std::string, int> specials = {
                {"<s>", 1},
                {"</s>", 2},
                {"[INST]", 3},
                {"[/INST]", 4},
                {"[VIS]", 5},
            };

            std::string tekken_json =
                "{\"config\":{\"default_num_special_tokens\":" + std::to_string(kNumSpecial) +
                ",\"default_vocab_size\":" + std::to_string(kNumSpecial + next_rank + 16) +
                "},\"special_tokens\":["
                "{\"rank\":1,\"token_str\":\"<s>\",\"is_control\":true},"
                "{\"rank\":2,\"token_str\":\"</s>\",\"is_control\":true},"
                "{\"rank\":3,\"token_str\":\"[INST]\",\"is_control\":true},"
                "{\"rank\":4,\"token_str\":\"[/INST]\",\"is_control\":true},"
                "{\"rank\":5,\"token_str\":\"[VIS]\",\"is_control\":false}"
                "],\"vocab\":[";
            for (size_t idx = 0; idx < vocab_entries.size(); ++idx) {
                if (idx > 0) tekken_json += ",";
                tekken_json += "{\"rank\":" + std::to_string(vocab_entries[idx].first) +
                               ",\"token_bytes\":\"" +
                               base64_encode_bytes(vocab_entries[idx].second) + "\"}";
            }
            tekken_json += "]}";
            write_file(dir / "tekken.json", tekken_json);

            Tokenizer tekken_tok;
            check("Tekken parity fixture loads", tekken_tok.load(dir.string()), "tekken");

            // 7a. Exact parity against O(L^2) reference encoder + pretokenizer.
            const std::vector<std::string> parity_cases = {
                "",
                "a",
                "aaaaaaaaaaaaaaa",
                "abababab",
                "cdcdcdcd",
                "helloWorld",
                "ABC",
                " ABC",
                "ABCdef",
                "aB",
                "aBa",
                // Ambiguous non-ASCII letters (upper_like && lower_like) before uppercase
                "A\xC3\xA9""B",
                "A\xC3\xA9""Ba",
                "A\xC3\xA9""BaC",
                " \xC3\xA9""B",
                ".A\xC3\xA9""B",
                "caf\xC3\xA9""Bar",
                // Combining marks
                "e\xCC\x81""B",
                "A\xCC\x81""B",
                "a\xCC\x81""bC",
                // ASCII digit runs 1..10
                "1", "12", "123", "1234", "12345", "123456", "1234567", "1234567890",
                "abc12345def",
                // Multi-byte UTF-8 digits (Arabic-Indic + Fullwidth)
                "\xD9\xA1\xD9\xA2\xD9\xA3\xD9\xA4\xD9\xA5",
                "\xEF\xBC\x91\xEF\xBC\x92\xEF\xBC\x93\xEF\xBC\x94",
                // Special token boundaries, whitespace, and punctuation
                "<s>[INST]hello World 12345![/INST]</s>",
                "hello  [INST]   !!/\n\n  [VIS]A\xC3\xA9""B",
                "<s></s>[INST][/INST]",
            };
            bool tekken_all_match = true;
            std::string tekken_mismatch;
            for (const auto& text : parity_cases) {
                const auto expected = reference_tekken_encode(text, tekken_vocab, specials, kNumSpecial);
                const auto actual = tekken_tok.encode(text);
                if (actual != expected) {
                    tekken_all_match = false;
                    tekken_mismatch = text + ": got [" + ids_to_string(actual) +
                                      "] expected [" + ids_to_string(expected) + "]";
                    break;
                }
            }
            check("Tekken O(L log L) BPE and O(N) pretokenization match O(L^2) reference",
                  tekken_all_match, tekken_mismatch);

            // Verify AéB splits at Aé + B (Branch 1 wins over Branch 2) rather than
            // emitting the whole 4-byte "AéB" token.
            const auto aeb_ids = tekken_tok.encode("A\xC3\xA9""B");
            const int id_ae = tekken_vocab.at("A\xC3\xA9") + kNumSpecial;
            const int id_B = tekken_vocab.at("B") + kNumSpecial;
            check("Tekken match_tekken_letters Branch 1 wins at A\\xC3\\xA9 before B",
                  aeb_ids == std::vector<int>{id_ae, id_B},
                  ids_to_string(aeb_ids));

            // 7b. Scaling assertion: 4,096-byte mergeable Tekken piece.
            const std::string piece_unit = "abcdefghijklmnop";
            std::string tekken_4k;
            while (tekken_4k.size() < 4096) tekken_4k += piece_unit;
            tekken_4k.resize(4096);

            const std::string prefix_256 = tekken_4k.substr(0, 256);
            const auto ref_prefix_256 =
                reference_tekken_encode(prefix_256, tekken_vocab, specials, kNumSpecial);
            check("Tekken 256-byte mergeable prefix matches O(L^2) reference",
                  tekken_tok.encode(prefix_256) == ref_prefix_256,
                  std::to_string(ref_prefix_256.size()) + " tokens");

            const auto t_bpe0 = std::chrono::steady_clock::now();
            const auto enc_4k = tekken_tok.encode(tekken_4k);
            const auto t_bpe1 = std::chrono::steady_clock::now();
            const double tekken_4k_ms =
                std::chrono::duration<double, std::milli>(t_bpe1 - t_bpe0).count();
            // 4096 bytes = 256 * 16 bytes -> 512 tokens ("abcdefgh" + "ijklmnop").
            char tekken_4k_detail[128];
            std::snprintf(tekken_4k_detail, sizeof(tekken_4k_detail), "%.3fms (%zu tokens)",
                          tekken_4k_ms, enc_4k.size());
            check("Tekken 4,096-byte mergeable piece encodes in O(L log L)",
                  enc_4k.size() == 512 && tekken_4k_ms < 1000.0,
                  tekken_4k_detail);

            // 7c. Scaling assertion: 16,384-digit run (right-aligned 3-digit grouping).
            // 16384 = 1 + 5461 * 3 -> 5462 chunks ("1", then 5461 x "123"/"456"/...).
            std::string digits_16k;
            digits_16k.reserve(16384);
            digits_16k.push_back('1');
            for (int g = 0; g < 5461; ++g) {
                digits_16k += "123";
            }
            const auto t_dig0 = std::chrono::steady_clock::now();
            const auto enc_digits = tekken_tok.encode(digits_16k);
            const auto t_dig1 = std::chrono::steady_clock::now();
            const double digits_16k_ms =
                std::chrono::duration<double, std::milli>(t_dig1 - t_dig0).count();
            const int id_1 = tekken_vocab.at("1") + kNumSpecial;
            const int id_123 = tekken_vocab.at("123") + kNumSpecial;
            bool digits_shape_ok = (enc_digits.size() == 5462 &&
                                    enc_digits.front() == id_1 &&
                                    enc_digits.back() == id_123);
            char digits_detail[128];
            std::snprintf(digits_detail, sizeof(digits_detail), "%.3fms (%zu tokens)",
                          digits_16k_ms, enc_digits.size());
            check("Tekken 16,384-digit run groups in O(D) without quadratic churn",
                  digits_shape_ok && digits_16k_ms < 1000.0,
                  digits_detail);

            // 7d. Multi-threaded const Tokenizer::encode stress test.
            const Tokenizer& shared_tekken = tekken_tok;
            const std::vector<std::string> tekken_thread_inputs = {
                tekken_4k,
                digits_16k,
                "<s>[INST]A\xC3\xA9""BaC helloWorld 1234567 e\xCC\x81""B[/INST]</s>",
                "aaaaaaaaaaaaaaa abababab \xD9\xA1\xD9\xA2\xD9\xA3\xD9\xA4\xD9\xA5",
            };
            std::vector<std::vector<int>> tekken_expected;
            tekken_expected.reserve(tekken_thread_inputs.size());
            for (const auto& inp : tekken_thread_inputs) {
                tekken_expected.push_back(shared_tekken.encode(inp));
            }
            std::atomic<bool> tekken_race{false};
            std::vector<std::thread> tekken_workers;
            constexpr int kTekkenThreads = 8;
            constexpr int kTekkenIters = 15;
            for (int t = 0; t < kTekkenThreads; ++t) {
                tekken_workers.emplace_back([&, t]() {
                    for (int iter = 0; iter < kTekkenIters; ++iter) {
                        const size_t idx =
                            static_cast<size_t>(t + iter) % tekken_thread_inputs.size();
                        if (shared_tekken.encode(tekken_thread_inputs[idx]) != tekken_expected[idx]) {
                            tekken_race.store(true, std::memory_order_relaxed);
                            return;
                        }
                    }
                });
            }
            for (auto& w : tekken_workers) {
                w.join();
            }
            check("Concurrent Tekken encode across 8 threads on shared const Tokenizer",
                  !tekken_race.load(),
                  std::to_string(kTekkenThreads) + " threads x " + std::to_string(kTekkenIters) + " iters");

            std::filesystem::remove_all(dir);
            dir.clear();

            // 7e. Partial Tekken vocabulary missing single-byte entries + reload reset
            //     onto the SAME Tokenizer instance.
            dir = std::filesystem::temp_directory_path() /
                  ("aila-tokenizer-tekken-partial-" + std::to_string(current_pid()));
            std::filesystem::create_directories(dir);
            // Only 'a' (rank 0) and "xy" (rank 1) are present; 'b', 'x', 'y' are missing.
            write_file(dir / "tekken.json",
                       "{\"config\":{\"default_num_special_tokens\":4,\"default_vocab_size\":8},"
                       "\"special_tokens\":[],"
                       "\"vocab\":["
                       "{\"rank\":0,\"token_bytes\":\"YQ==\"},"
                       "{\"rank\":1,\"token_bytes\":\"eHk=\"}"
                       "]}");
            check("Reloading partial Tekken tokenizer resets tekken_byte_ranks_",
                  tekken_tok.load(dir.string()), "partial-reload");
            const auto partial_single_missing = tekken_tok.encode("b");
            const auto partial_mixed = tekken_tok.encode("abxyb");
            check("Partial Tekken vocab skips missing single bytes and merges present pairs",
                  partial_single_missing.empty() &&
                      partial_mixed == std::vector<int>{4, 5},
                  "b=[" + ids_to_string(partial_single_missing) + "] abxyb=[" +
                      ids_to_string(partial_mixed) + "]");

            std::filesystem::remove_all(dir);
            dir.clear();
        }

        // 8. Streaming GPT-2 BPE, first-byte special-token buckets, reusable BpeScratch,
        //    bounded per-call word cache, SentencePiece span reuse, reload, and 8-thread
        //    GPT-2 BPE concurrency parity tests.
        {
            dir = std::filesystem::temp_directory_path() /
                  ("aila-tokenizer-stream-bpe-" + std::to_string(current_pid()));
            std::filesystem::create_directories(dir);

            const std::string g_space = "\xC4\xA0"; // U+0120 (' ')
            const std::string g_nl = "\xC4\x8A";    // U+010A ('\n')
            auto byte_to_gpt2 = [&](char c) -> std::string {
                if (c == ' ') return g_space;
                if (c == '\n') return g_nl;
                return std::string(1, c);
            };

            std::unordered_map<std::string, int> vocab;
            int next_id = 0;
            auto add_vocab = [&](const std::string& tok) {
                if (vocab.find(tok) == vocab.end()) {
                    vocab[tok] = next_id++;
                }
            };
            add_vocab(g_space);
            add_vocab(g_nl);
            for (char c = 'a'; c <= 'z'; ++c) add_vocab(std::string(1, c));
            for (char c = '0'; c <= '9'; ++c) add_vocab(std::string(1, c));
            for (char c : std::string("<>/=\"_-!@[]|")) add_vocab(std::string(1, c));

            const std::vector<std::pair<std::string, std::string>> merges = {
                {"a", "l"}, {"al", "p"}, {"alp", "h"}, {"alph", "a"},
                {"b", "e"}, {"be", "t"}, {"bet", "a"},
                {"r", "o"}, {"ro", "o"}, {"roo", "t"},
                {"i", "t"}, {"it", "e"}, {"ite", "m"},
                {"n", "a"}, {"na", "m"}, {"nam", "e"},
                {"v", "a"}, {"va", "l"}, {"val", "u"}, {"valu", "e"},
                {g_space, "alpha"}, {g_space, "beta"}, {g_space, "item"},
                {g_space, "i"}, {g_space + "i", "d"},
                {"<", "/"}, {"=", "\""}, {"\"", ">"}, {"!", "!"},
                {"a", "a"}, {"aa", "a"}, {"aaa", "a"},
                {"t", "o"}, {"to", "k"}, {"tok", "e"}, {"toke", "n"},
            };
            for (const auto& m : merges) {
                add_vocab(m.first + m.second);
            }

            std::unordered_map<std::string, int> ref_ranks;
            std::string merges_txt = "#version: 0.2\n";
            for (size_t r = 0; r < merges.size(); ++r) {
                ref_ranks[merges[r].first + " " + merges[r].second] = static_cast<int>(r);
                merges_txt += merges[r].first + " " + merges[r].second + "\n";
            }

            std::string vocab_json = "{";
            bool first = true;
            for (const auto& [k, v] : vocab) {
                if (!first) vocab_json += ",";
                first = false;
                vocab_json += "\"" + json_escape(k) + "\":" + std::to_string(v);
            }
            vocab_json += "}";

            const int id_im_start = next_id++;
            const int id_im_end = next_id++;
            const int id_tool_call = next_id++;
            const int id_tool_call_v2 = next_id++;
            const int id_bos = next_id++;
            const int id_eos = next_id++;

            write_file(dir / "vocab.json", vocab_json);
            write_file(dir / "merges.txt", merges_txt);
            write_file(dir / "tokenizer.json",
                       "{\"added_tokens\":["
                       "{\"id\":" + std::to_string(id_im_start) + ",\"content\":\"<|im_start|>\",\"special\":true},"
                       "{\"id\":" + std::to_string(id_im_end) + ",\"content\":\"<|im_end|>\",\"special\":true},"
                       "{\"id\":" + std::to_string(id_tool_call) + ",\"content\":\"<tool_call>\",\"special\":false},"
                       "{\"id\":" + std::to_string(id_tool_call_v2) + ",\"content\":\"<tool_call_v2>\",\"special\":false},"
                       "{\"id\":" + std::to_string(id_bos) + ",\"content\":\"[BOS]\",\"special\":true},"
                       "{\"id\":" + std::to_string(id_eos) + ",\"content\":\"[EOS]\",\"special\":true}"
                       "]}");

            Tokenizer stream_tok;
            check("Streaming GPT-2 BPE fixture loads", stream_tok.load(dir.string()), "stream-bpe");

            auto ref_encode_word = [&](std::string_view w) -> std::vector<int> {
                std::vector<std::string> pieces;
                pieces.reserve(w.size());
                for (char ch : w) pieces.push_back(byte_to_gpt2(ch));
                return reference_encode_chunk(pieces, vocab, ref_ranks, false);
            };
            auto append_vec = [](std::vector<int>& dst, const std::vector<int>& src) {
                dst.insert(dst.end(), src.begin(), src.end());
            };

            // 8a. Repeated words (1-byte, cached 2..64B, uncached >64B) vs O(L^2) reference.
            const std::string exact_64(64, 'a');
            const std::string over_64(80, 'a');
            std::string repeated_prompt;
            std::vector<int> expected_repeated;
            for (int rep = 0; rep < 12; ++rep) {
                repeated_prompt += "alpha beta item ! " + exact_64 + " " + over_64 + "\n";
                append_vec(expected_repeated, ref_encode_word("alpha"));
                append_vec(expected_repeated, ref_encode_word(" beta"));
                append_vec(expected_repeated, ref_encode_word(" item"));
                append_vec(expected_repeated, ref_encode_word(" !"));
                append_vec(expected_repeated, ref_encode_word(" " + exact_64));
                append_vec(expected_repeated, ref_encode_word(" " + over_64));
                append_vec(expected_repeated, ref_encode_word("\n"));
            }
            const auto actual_repeated = stream_tok.encode(repeated_prompt);
            check("Streaming GPT-2 BPE matches O(L^2) reference on repeated/64B/>64B words",
                  actual_repeated == expected_repeated,
                  "got=" + std::to_string(actual_repeated.size()) +
                      " expected=" + std::to_string(expected_repeated.size()));

            // 8b. Cache-cap stress (>4,096 unique words + post-cap repeats) vs O(L^2) reference.
            std::string many_unique_prompt;
            std::vector<int> expected_many_unique;
            many_unique_prompt.reserve(4500 * 10);
            for (int w = 0; w < 4300; ++w) {
                std::string word = "w";
                int x = w;
                for (int d = 0; d < 4; ++d) {
                    word.push_back(static_cast<char>('a' + (x % 26)));
                    x /= 26;
                }
                if (w > 0) {
                    many_unique_prompt.push_back(' ');
                    append_vec(expected_many_unique, ref_encode_word(" " + word));
                } else {
                    append_vec(expected_many_unique, ref_encode_word(word));
                }
                many_unique_prompt += word;
            }
            // Repeat both an early (cached) word and a late (uncached) word after hitting cap.
            many_unique_prompt += " waaaa wjjag alpha alpha";
            append_vec(expected_many_unique, ref_encode_word(" waaaa"));
            append_vec(expected_many_unique, ref_encode_word(" wjjag"));
            append_vec(expected_many_unique, ref_encode_word(" alpha"));
            append_vec(expected_many_unique, ref_encode_word(" alpha"));
            const auto actual_many_unique = stream_tok.encode(many_unique_prompt);
            check("Streaming GPT-2 BPE matches O(L^2) reference beyond 4,096-word cache cap",
                  actual_many_unique == expected_many_unique,
                  "got=" + std::to_string(actual_many_unique.size()) +
                      " expected=" + std::to_string(expected_many_unique.size()));

            // 8c. '<'-heavy XML prompt with overlapping '<'-prefixed special tokens.
            const std::string xml_prompt =
                "[BOS]<|im_start|><root><item id=\"1\"><name>alpha</name><value>beta</value></item>"
                "<tool_call_v2><tool_call><item id=\"2\"><name>alpha</name></item></root><|im_end|>[EOS]";
            std::vector<int> expected_xml;
            expected_xml.push_back(id_bos);
            expected_xml.push_back(id_im_start);
            for (const std::string& piece : std::vector<std::string>{
                     "<root", "><", "item", " id", "=\"", "1", "\"><", "name", ">", "alpha",
                     "</", "name", "><", "value", ">", "beta", "</", "value", "></", "item", ">"}) {
                append_vec(expected_xml, ref_encode_word(piece));
            }
            expected_xml.push_back(id_tool_call_v2);
            expected_xml.push_back(id_tool_call);
            for (const std::string& piece : std::vector<std::string>{
                     "<item", " id", "=\"", "2", "\"><", "name", ">", "alpha",
                     "</", "name", "></", "item", "></", "root", ">"}) {
                append_vec(expected_xml, ref_encode_word(piece));
            }
            expected_xml.push_back(id_im_end);
            expected_xml.push_back(id_eos);
            const auto actual_xml = stream_tok.encode(xml_prompt);
            check("Streaming GPT-2 BPE matches O(L^2) reference on '<'-heavy XML and overlapping specials",
                  actual_xml == expected_xml,
                  "got=" + ids_to_string(actual_xml) + " expected=" + ids_to_string(expected_xml));

            // 8d. Dynamic register_special_token updates existing '<' bucket and new '@' bucket.
            const int id_tool_v2_ext = next_id++;
            const int id_at_custom = next_id++;
            stream_tok.register_special_token("<tool_call_v2_ext>", id_tool_v2_ext);
            stream_tok.register_special_token("@custom", id_at_custom);
            const auto dyn_ids = stream_tok.encode("<tool_call_v2_ext><tool_call_v2>@custom alpha");
            std::vector<int> expected_dyn = {id_tool_v2_ext, id_tool_call_v2, id_at_custom};
            append_vec(expected_dyn, ref_encode_word(" alpha"));
            check("register_special_token updates first-byte special buckets dynamically",
                  dyn_ids == expected_dyn,
                  ids_to_string(dyn_ids));

            // 8e. 8-thread concurrent GPT-2 BPE encode with special tokens, XML, and repeated words.
            const Tokenizer& shared_gpt2 = stream_tok;
            const std::vector<std::string> gpt2_thread_inputs = {
                repeated_prompt,
                xml_prompt,
                "<|im_start|>alpha beta item alpha beta item <tool_call_v2_ext> @custom <|im_end|>",
                many_unique_prompt,
            };
            std::vector<std::vector<int>> gpt2_expected;
            gpt2_expected.reserve(gpt2_thread_inputs.size());
            for (const auto& inp : gpt2_thread_inputs) {
                gpt2_expected.push_back(shared_gpt2.encode(inp));
            }
            std::atomic<bool> gpt2_race{false};
            std::vector<std::thread> gpt2_workers;
            constexpr int kGpt2Threads = 8;
            constexpr int kGpt2Iters = 20;
            for (int t = 0; t < kGpt2Threads; ++t) {
                gpt2_workers.emplace_back([&, t]() {
                    for (int iter = 0; iter < kGpt2Iters; ++iter) {
                        const size_t idx =
                            static_cast<size_t>(t + iter) % gpt2_thread_inputs.size();
                        if (shared_gpt2.encode(gpt2_thread_inputs[idx]) != gpt2_expected[idx]) {
                            gpt2_race.store(true, std::memory_order_relaxed);
                            return;
                        }
                    }
                });
            }
            for (auto& w : gpt2_workers) {
                w.join();
            }
            check("Concurrent GPT-2 BPE encode across 8 threads on shared const Tokenizer",
                  !gpt2_race.load(),
                  std::to_string(kGpt2Threads) + " threads x " + std::to_string(kGpt2Iters) + " iters");

            // 8f. Reload onto the SAME Tokenizer clears stale special_token_buckets_.
            auto dir_reload = std::filesystem::temp_directory_path() /
                              ("aila-tokenizer-stream-reload-" + std::to_string(current_pid()));
            std::filesystem::create_directories(dir_reload);
            write_file(dir_reload / "vocab.json", vocab_json);
            write_file(dir_reload / "merges.txt", merges_txt);
            // Reload with NO added_tokens at all.
            check("Reloading GPT-2 BPE tokenizer clears stale special_token_buckets_",
                  stream_tok.load(dir_reload.string()), "reload");
            const auto after_reload = stream_tok.encode("<tool_call_v2_ext>@custom");
            bool contains_stale_special = false;
            for (int tid : after_reload) {
                if (tid == id_tool_v2_ext || tid == id_at_custom || tid == id_tool_call_v2) {
                    contains_stale_special = true;
                    break;
                }
            }
            check("Reloaded tokenizer no longer matches previously registered special tokens",
                  !after_reload.empty() && !contains_stale_special,
                  ids_to_string(after_reload));

            std::filesystem::remove_all(dir_reload);
            std::filesystem::remove_all(dir);
            dir.clear();

            // 8g. SentencePiece multi-span normalization buffer reuse with byte fallback.
            dir = std::filesystem::temp_directory_path() /
                  ("aila-tokenizer-sp-multispan-" + std::to_string(current_pid()));
            std::filesystem::create_directories(dir);
            const std::string sp = "\xe2\x96\x81";
            std::unordered_map<std::string, int> sp_vocab;
            int sp_next = 0;
            auto add_sp = [&](const std::string& tok) {
                if (sp_vocab.find(tok) == sp_vocab.end()) sp_vocab[tok] = sp_next++;
            };
            add_sp(sp);
            for (char c = 'a'; c <= 'z'; ++c) add_sp(std::string(1, c));
            const std::vector<std::pair<std::string, std::string>> sp_merges = {
                {"t", "h"}, {"th", "e"}, {sp, "the"},
                {"a", "b"}, {"ab", "c"}, {sp, "abc"},
            };
            for (const auto& m : sp_merges) add_sp(m.first + m.second);
            static constexpr char hex[] = "0123456789ABCDEF";
            for (int b = 0; b < 256; ++b) {
                std::string fb = "<0x00>";
                fb[3] = hex[(b >> 4) & 0xF];
                fb[4] = hex[b & 0xF];
                add_sp(fb);
            }
            const int sp_tag = sp_next++;
            const int sp_tag_long = sp_next++;
            std::string sp_vj = "{";
            bool sp_first = true;
            for (const auto& [k, v] : sp_vocab) {
                if (!sp_first) sp_vj += ",";
                sp_first = false;
                sp_vj += "\"" + json_escape(k) + "\":" + std::to_string(v);
            }
            sp_vj += "}";
            std::string sp_mj = "[";
            for (size_t i = 0; i < sp_merges.size(); ++i) {
                if (i > 0) sp_mj += ",";
                sp_mj += "[\"" + json_escape(sp_merges[i].first) + "\",\"" +
                         json_escape(sp_merges[i].second) + "\"]";
            }
            sp_mj += "]";
            write_file(dir / "tokenizer.json",
                       "{\"normalizer\":{\"type\":\"Replace\",\"pattern\":{\"String\":\" \"},\"content\":\"" + sp + "\"},"
                       "\"model\":{\"type\":\"BPE\",\"vocab\":" + sp_vj + ",\"merges\":" + sp_mj + "},"
                       "\"added_tokens\":["
                       "{\"id\":" + std::to_string(sp_tag) + ",\"content\":\"<tag>\",\"special\":true},"
                       "{\"id\":" + std::to_string(sp_tag_long) + ",\"content\":\"<tag_long>\",\"special\":true}"
                       "]}");
            Tokenizer sp_multi;
            check("SentencePiece multi-span fixture loads", sp_multi.load(dir.string()), "sp-multi");

            std::unordered_map<std::string, int> sp_ranks;
            for (size_t r = 0; r < sp_merges.size(); ++r) {
                sp_ranks[sp_merges[r].first + " " + sp_merges[r].second] = static_cast<int>(r);
            }
            auto ref_sp_span = [&](const std::string& raw) {
                std::string norm;
                for (char ch : raw) {
                    if (ch == ' ') norm += sp;
                    else norm.push_back(ch);
                }
                return reference_encode_chunk(split_utf8_chars(norm), sp_vocab, sp_ranks, true);
            };
            const std::string span1 = "the abc the abc \xf0\x9f\x98\x80 the abc";
            const std::string span2 = "a";
            const std::string span3 = " \xe9\xbe\x8d the";
            const std::string multi_prompt = span1 + "<tag_long>" + span2 + "<tag>" + span3;
            std::vector<int> expected_sp_multi;
            append_vec(expected_sp_multi, ref_sp_span(span1));
            expected_sp_multi.push_back(sp_tag_long);
            append_vec(expected_sp_multi, ref_sp_span(span2));
            expected_sp_multi.push_back(sp_tag);
            append_vec(expected_sp_multi, ref_sp_span(span3));
            const auto actual_sp_multi = sp_multi.encode(multi_prompt);
            check("SentencePiece reused normalization buffer matches O(L^2) across multi-spans + fallback",
                  actual_sp_multi == expected_sp_multi &&
                      sp_multi.decode(actual_sp_multi) == (span1 + span2 + span3),
                  "got=" + std::to_string(actual_sp_multi.size()) +
                      " expected=" + std::to_string(expected_sp_multi.size()));

            std::filesystem::remove_all(dir);
            dir.clear();
        }

        // 9. Single-pass tokenizer.json / vocab.json loader & direct GPT-2 decode-table parity.
        {
            const std::string sp = "\xe2\x96\x81";

            // 9a. Reordered tokenizer.json keys: added_tokens and normalizer appear BEFORE model,
            //     merges appears BEFORE vocab inside model, extra top-level keys are skipped, and
            //     added_tokens overrides an existing model.vocab entry identically to canonical order.
            auto dir_canon = std::filesystem::temp_directory_path() /
                             ("aila-tokenizer-order-canon-" + std::to_string(current_pid()));
            auto dir_reord = std::filesystem::temp_directory_path() /
                             ("aila-tokenizer-order-reord-" + std::to_string(current_pid()));
            std::filesystem::create_directories(dir_canon);
            std::filesystem::create_directories(dir_reord);

            const std::string vocab_obj =
                "{\"" + sp + "\":0,\"h\":1,\"i\":2,\"hi\":3,\"" + sp + "hi\":4,\"<override>\":5}";
            const std::string merges_arr =
                "[\"h i\",[\"" + sp + "\",\"hi\"]]";
            const std::string added_arr =
                "[{\"id\":5,\"content\":\"<override>\",\"special\":true},"
                "{\"id\":7,\"content\":\"<custom>\",\"special\":false}]";
            const std::string norm_obj =
                "{\"content\":\"" + sp + "\",\"pattern\":{\"String\":\" \"},\"type\":\"Replace\"}";

            write_file(dir_canon / "tokenizer.json",
                       "{\"version\":\"1.0\","
                       "\"normalizer\":" + norm_obj + ","
                       "\"model\":{\"type\":\"BPE\",\"vocab\":" + vocab_obj + ",\"merges\":" + merges_arr + "},"
                       "\"added_tokens\":" + added_arr + "}");

            write_file(dir_reord / "tokenizer.json",
                       "{\"added_tokens\":" + added_arr + ","
                       "\"decoder\":{\"type\":\"ByteFallback\"},"
                       "\"normalizer\":" + norm_obj + ","
                       "\"pre_tokenizer\":null,"
                       "\"model\":{\"merges\":" + merges_arr + ",\"type\":\"BPE\",\"vocab\":" + vocab_obj + "},"
                       "\"version\":\"1.0\"}");

            Tokenizer tok_canon;
            Tokenizer tok_reord;
            check("Canonical and reordered tokenizer.json both load",
                  tok_canon.load(dir_canon.string()) && tok_reord.load(dir_reord.string()),
                  "load");

            const std::string probe_text = "hi hi<override><custom> hi";
            const auto ids_canon = tok_canon.encode(probe_text);
            const auto ids_reord = tok_reord.encode(probe_text);
            check("Reordered tokenizer.json matches canonical encode/decode and added_tokens override",
                  ids_canon == ids_reord &&
                      ids_reord == std::vector<int>({3, 4, 5, 7, 4}) &&
                      tok_reord.decode(ids_reord) == tok_canon.decode(ids_canon) &&
                      tok_reord.decode(5).empty() &&
                      tok_reord.decode(7) == "<custom>" &&
                      tok_reord.vocab_size() == 8,
                  "ids=" + ids_to_string(ids_reord));

            std::filesystem::remove_all(dir_canon);
            std::filesystem::remove_all(dir_reord);

            // 9b. Normalizer Sequence (normalizers array) enables SentencePiece BPE, while null
            //     and non-matching Replace normalizers stay in GPT-2 BPE mode.
            auto dir_seq = std::filesystem::temp_directory_path() /
                           ("aila-tokenizer-norm-seq-" + std::to_string(current_pid()));
            auto dir_null = std::filesystem::temp_directory_path() /
                            ("aila-tokenizer-norm-null-" + std::to_string(current_pid()));
            std::filesystem::create_directories(dir_seq);
            std::filesystem::create_directories(dir_null);

            write_file(dir_seq / "tokenizer.json",
                       "{\"normalizer\":{\"type\":\"Sequence\",\"normalizers\":["
                       "{\"type\":\"NFC\"},"
                       "{\"pattern\":{\"Regex\":\"x\"},\"type\":\"Replace\",\"content\":\"y\"},"
                       "{\"content\":\"" + sp + "\",\"type\":\"Replace\",\"pattern\":{\"String\":\" \"}}"
                       "]},"
                       "\"model\":{\"type\":\"BPE\",\"vocab\":" + vocab_obj + ",\"merges\":" + merges_arr + "},"
                       "\"added_tokens\":[]}");

            write_file(dir_null / "tokenizer.json",
                       "{\"normalizer\":null,"
                       "\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0,\"b\":1,\"\xc4\xa0\":2},\"merges\":[]},"
                       "\"added_tokens\":[]}");

            Tokenizer tok_seq;
            Tokenizer tok_null;
            check("Normalizer Sequence and null normalizer fixtures load",
                  tok_seq.load(dir_seq.string()) && tok_null.load(dir_null.string()),
                  "load");
            check("Normalizer Sequence activates SentencePiece BPE mode",
                  tok_seq.encode(" hi") == std::vector<int>({4}) && tok_seq.decode(4) == " hi",
                  ids_to_string(tok_seq.encode(" hi")));
            check("Null normalizer preserves GPT-2 BPE mode",
                  tok_null.encode(" a") == std::vector<int>({2, 0}) && tok_null.decode(2) == " ",
                  ids_to_string(tok_null.encode(" a")));

            std::filesystem::remove_all(dir_seq);
            std::filesystem::remove_all(dir_null);

            // 9c. Legacy vocab.json + merges.txt alongside tokenizer.json: legacy model is used
            //     while tokenizer.json normalizer and added_tokens are applied and model is skipped.
            auto dir_legacy = std::filesystem::temp_directory_path() /
                              ("aila-tokenizer-legacy-plus-tj-" + std::to_string(current_pid()));
            std::filesystem::create_directories(dir_legacy);

            write_file(dir_legacy / "vocab.json",
                       "{\"" + sp + "\":0,\"a\":1,\"b\":2,\"ab\":3,\"" + sp + "ab\":4}");
            write_file(dir_legacy / "merges.txt",
                       "#version: 0.2\n"
                       "a b\n" +
                       sp + " ab\n");
            // Conflicting model inside tokenizer.json must be ignored in legacy mode.
            write_file(dir_legacy / "tokenizer.json",
                       "{\"added_tokens\":[{\"id\":9,\"content\":\"<leg_sp>\",\"special\":true}],"
                       "\"model\":{\"type\":\"BPE\",\"vocab\":{\"WRONG\":0,\"a\":99},\"merges\":[]},"
                       "\"normalizer\":{\"type\":\"Sequence\",\"normalizers\":["
                       "{\"type\":\"Replace\",\"pattern\":{\"String\":\" \"},\"content\":\"" + sp + "\"}]}}");

            Tokenizer tok_legacy;
            check("Legacy vocab.json + merges.txt with tokenizer.json loads",
                  tok_legacy.load(dir_legacy.string()), "load");
            const auto legacy_ids = tok_legacy.encode("ab ab<leg_sp>");
            check("Legacy mode keeps vocab.json/merges.txt and applies tokenizer.json normalizer+added_tokens",
                  legacy_ids == std::vector<int>({3, 4, 9}) &&
                      tok_legacy.decode(legacy_ids) == "ab ab" &&
                      tok_legacy.token_id("WRONG") == -1 &&
                      tok_legacy.special_token_id("<leg_sp>") == 9,
                  ids_to_string(legacy_ids));

            std::filesystem::remove_all(dir_legacy);

            // 9d. GPT-2 direct 512-entry decode table parity across all 256 mapped bytes plus
            //     unmapped 1-byte, 2-byte (U+00AD, U+0180, Cyrillic), 3-byte, and 4-byte UTF-8.
            auto dir_dec = std::filesystem::temp_directory_path() /
                           ("aila-tokenizer-decode-lut-" + std::to_string(current_pid()));
            std::filesystem::create_directories(dir_dec);

            std::unordered_map<uint8_t, std::string> ref_b2u;
            std::unordered_map<std::string, uint8_t> ref_u2b;
            {
                std::vector<int> bs;
                for (int i = 33; i <= 126; ++i) bs.push_back(i);
                for (int i = 161; i <= 172; ++i) bs.push_back(i);
                for (int i = 174; i <= 255; ++i) bs.push_back(i);
                std::vector<int> cs(bs.begin(), bs.end());
                int n = 0;
                for (int b = 0; b < 256; ++b) {
                    if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
                        bs.push_back(b);
                        cs.push_back(256 + n++);
                    }
                }
                for (size_t i = 0; i < bs.size(); ++i) {
                    const uint8_t bv = static_cast<uint8_t>(bs[i]);
                    const int cp = cs[i];
                    std::string u;
                    if (cp < 0x80) {
                        u.push_back(static_cast<char>(cp));
                    } else {
                        u.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                        u.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    }
                    ref_b2u[bv] = u;
                    ref_u2b[u] = bv;
                }
            }
            auto ref_decode = [&](const std::string& tok) {
                std::string out;
                size_t i = 0;
                while (i < tok.size()) {
                    bool matched = false;
                    for (int len = 4; len >= 1; --len) {
                        if (i + static_cast<size_t>(len) <= tok.size()) {
                            auto it = ref_u2b.find(tok.substr(i, static_cast<size_t>(len)));
                            if (it != ref_u2b.end()) {
                                out.push_back(static_cast<char>(it->second));
                                i += static_cast<size_t>(len);
                                matched = true;
                                break;
                            }
                        }
                    }
                    if (!matched) {
                        out.push_back(tok[i]);
                        ++i;
                    }
                }
                return out;
            };

            std::vector<std::string> dec_tokens;
            dec_tokens.reserve(270);
            for (int b = 0; b < 256; ++b) {
                dec_tokens.push_back(ref_b2u[static_cast<uint8_t>(b)]);
            }
            // Mixed mapped + unmapped tokens:
            // - raw space / newline / control bytes (1-byte misses)
            // - U+00AD (\xC2\xAD, soft hyphen: 2-byte cp=173, unmapped in GPT-2 table)
            // - U+0180 (\xC6\x80, 2-byte cp=384, unmapped < 512)
            // - U+0410 (\xD0\x90, 2-byte cp=1040, >= 512)
            // - U+2581 (\xE2\x96\x81, 3-byte) and U+1F600 (\xF0\x9F\x98\x80, 4-byte)
            dec_tokens.push_back(" ");
            dec_tokens.push_back("\n\t\x01\x7f");
            dec_tokens.push_back("\xc2\xad");
            dec_tokens.push_back("\xc6\x80");
            dec_tokens.push_back("\xd0\x90");
            dec_tokens.push_back("\xe2\x96\x81");
            dec_tokens.push_back("\xf0\x9f\x98\x80");
            dec_tokens.push_back(ref_b2u[' '] + "A\xc2\xad" + ref_b2u['\n'] + "\xc6\x80\xd0\x90\xf0\x9f\x98\x80!");

            std::string dec_vocab = "{";
            for (size_t i = 0; i < dec_tokens.size(); ++i) {
                if (i > 0) dec_vocab += ",";
                dec_vocab += "\"" + json_escape(dec_tokens[i]) + "\":" + std::to_string(i);
            }
            dec_vocab += "}";
            write_file(dir_dec / "vocab.json", dec_vocab);
            write_file(dir_dec / "merges.txt", "#version: 0.2\n");

            Tokenizer tok_dec;
            check("GPT-2 decode-table parity fixture loads", tok_dec.load(dir_dec.string()), "load");

            bool all_bytes_ok = true;
            std::string byte_err;
            for (int b = 0; b < 256; ++b) {
                const std::string got = tok_dec.decode(b);
                if (got.size() != 1 || static_cast<unsigned char>(got[0]) != static_cast<unsigned char>(b)) {
                    all_bytes_ok = false;
                    byte_err = "byte=" + std::to_string(b);
                    break;
                }
            }
            check("GPT-2 512-entry decode table maps all 256 bytes accurately", all_bytes_ok, byte_err);

            bool all_unmapped_ok = true;
            std::string unmapped_err;
            for (size_t i = 256; i < dec_tokens.size(); ++i) {
                const std::string expected = ref_decode(dec_tokens[i]);
                const std::string actual = tok_dec.decode(static_cast<int>(i));
                if (actual != expected || tok_dec.decode_view(static_cast<int>(i)) != expected) {
                    all_unmapped_ok = false;
                    unmapped_err = "id=" + std::to_string(i);
                    break;
                }
            }
            check("GPT-2 512-entry decode table matches reference u2b on unmapped 1/2/3/4-byte UTF-8",
                  all_unmapped_ok, unmapped_err);

            std::filesystem::remove_all(dir_dec);
        }
    } catch (const std::exception& e) {
        std::printf("FAIL exception: %s\n", e.what());
        if (!dir.empty()) {
            std::filesystem::remove_all(dir);
        }
        return 1;
    }

    // o200k dialect (Muse Glimmer): case-aware letter runs, digit runs of up
    // to three, contractions inside the word, ignore_merges, and the
    // whitespace/newline backtracking of the o200k Split pattern.
    {
        const auto o200k_dir = make_o200k_fixture();
        Tokenizer o200k;
        const bool loaded = o200k.load(o200k_dir.string());
        check("o200k: fixture loads", loaded, o200k_dir.string());
        if (loaded) {
            check("o200k: vocab size counts added tokens",
                  o200k.vocab_size() == 45, std::to_string(o200k.vocab_size()));
            check("o200k: bos/eos/pad resolved from tokenizer_config",
                  o200k.bos_id() == 44 && o200k.eos_id() == 42 && o200k.pad_id() == 43,
                  std::to_string(o200k.bos_id()) + "/" + std::to_string(o200k.eos_id()) +
                      "/" + std::to_string(o200k.pad_id()));
            check("o200k: <|eot|> stops generation, <|end_of_text|> too",
                  o200k.is_eos(42) && o200k.is_eos(41) && !o200k.is_eos(43) &&
                      !o200k.is_eos(44),
                  "");

            // Case-aware split: without it "HelloWorld" would be one piece and
            // ignore_merges would return the single token 15.
            const auto camel = o200k.encode("HelloWorld");
            check("o200k: CamelCase splits on the case boundary",
                  camel == std::vector<int>{10, 14}, ids_to_string(camel));
            // Digit runs hold one to three digits: \p{N}{1,3}.
            const auto digits = o200k.encode("1234567");
            check("o200k: digits group up to three per piece",
                  digits == std::vector<int>{31, 33, 29}, ids_to_string(digits));
            // Contraction belongs to the word, so the merged token is reachable.
            const auto contraction = o200k.encode("don't");
            check("o200k: contraction stays inside the word",
                  contraction == std::vector<int>{22}, ids_to_string(contraction));
            // Whitespace: \s*[\r\n]+ keeps the space between the newlines in
            // one piece ("\n \n"), and the following " x" is one piece.
            const auto newlines = o200k.encode("\n \n x");
            check("o200k: whitespace backtracking matches \\s*[\\r\\n]+",
                  newlines == std::vector<int>{36, 39}, ids_to_string(newlines));
            // Added tokens stay atomic and decode as skipped special tokens.
            const auto special = o200k.encode("Hello<|eot|>Hello");
            check("o200k: added token stays atomic",
                  special == std::vector<int>{10, 41, 10}, ids_to_string(special));
            check("o200k: special tokens decode to empty",
                  o200k.decode(41).empty() && o200k.decode(42).empty(),
                  o200k.decode(41) + "|" + o200k.decode(42));
            check("o200k: decode round-trip", o200k.decode(o200k.encode("Hello x")) == "Hello x",
                  o200k.decode(o200k.encode("Hello x")));
        }
        std::filesystem::remove_all(o200k_dir);
    }

    // --- o200k dialect detection from tokenizer.json metadata ---
    {
        struct Variant {
            const char* name;
            const char* split_regex;
            bool pattern_as_string;
            bool invert;
            bool byte_level_use_regex;
            bool add_prefix_space;
            const char* added_tokens;
            std::vector<int> expected;
        };
        // "1234567" encodes as {123} + single digits under the o200k
        // \p{N}{1,3} grouping, and as seven single digits otherwise.
        const std::vector<int> o200k_digits = {8, 3, 4, 5, 6};
        const std::vector<int> plain_digits = {0, 1, 2, 3, 4, 5, 6};
        const std::vector<Variant> variants = {
            {"o200k-object", kO200kSplitRegexJson, false, false, false, false, "", o200k_digits},
            {"o200k-string", kO200kSplitRegexJson, true, false, false, false, "", o200k_digits},
            {"o200k-invert", kO200kSplitRegexJson, false, true, false, false, "", plain_digits},
            {"o200k-useregex", kO200kSplitRegexJson, false, false, true, false, "", plain_digits},
            {"o200k-prefixspace", kO200kSplitRegexJson, false, false, false, true, "", o200k_digits},
            {"qwen-regex", kQwenSplitRegexJson, false, false, false, false, "", plain_digits},
            {"markers-start-message", kQwenSplitRegexJson, false, false, false, false,
             "{\"id\": 13, \"content\": \"<|start|>\", \"special\": true},"
             "{\"id\": 14, \"content\": \"<|message|>\", \"special\": true}",
             o200k_digits},
            {"markers-begin-eot", kQwenSplitRegexJson, false, false, false, false,
             "{\"id\": 13, \"content\": \"<|begin_of_text|>\", \"special\": true},"
             "{\"id\": 14, \"content\": \"<|eot|>\", \"special\": true}",
             o200k_digits},
        };
        for (const auto& variant : variants) {
            const auto variant_dir = make_split_fixture(
                variant.name, variant.split_regex, variant.pattern_as_string, variant.invert,
                variant.byte_level_use_regex, variant.add_prefix_space, true,
                variant.added_tokens, kDigitVocabJson, kDigitMergesJson, "");
            Tokenizer variant_tok;
            const bool loaded = variant_tok.load(variant_dir.string());
            const auto ids = variant_tok.encode("1234567");
            const std::string tag = std::string("dialect ") + variant.name;
            check((tag + ": loads").c_str(), loaded, variant_dir.string());
            check((tag + ": 1234567 pieces").c_str(), ids == variant.expected, ids_to_string(ids));
            std::filesystem::remove_all(variant_dir);
        }
        // ignore_merges=true without a recognised o200k dialect only warns; the
        // pre-tokenized pieces are still emitted verbatim when in the vocab.
        const auto im_dir = make_split_fixture(
            "ignore-merges-qwen", kQwenSplitRegexJson, false, false, false, false, true, "",
            kLetterVocabJson, kLetterMergesJson, "");
        Tokenizer im_tok;
        const bool im_loaded = im_tok.load(im_dir.string());
        const auto im_abc = im_tok.encode("abc");
        check("ignore_merges: non-o200k tokenizer still loads", im_loaded, im_dir.string());
        check("ignore_merges: piece emitted verbatim without the o200k dialect",
              im_abc == std::vector<int>{4}, ids_to_string(im_abc));
        std::filesystem::remove_all(im_dir);
    }

    // --- model.ignore_merges: on vs off and the one-character piece path ---
    {
        const auto on_dir = make_split_fixture(
            "ignore-merges-on", kO200kSplitRegexJson, false, false, false, false, true, "",
            kLetterVocabJson, kLetterMergesJson, "");
        const auto off_dir = make_o200k_no_ignore_merges_fixture();
        Tokenizer on_tok;
        Tokenizer off_tok;
        check("ignore_merges: fixtures load",
              on_tok.load(on_dir.string()) && off_tok.load(off_dir.string()), "");
        const auto on_abc = on_tok.encode("abc");
        check("ignore_merges=true emits the pre-tokenized piece verbatim",
              on_abc == std::vector<int>{4}, ids_to_string(on_abc));
        const auto on_ab = on_tok.encode("ab");
        check("ignore_merges=true emits a joined multi-character piece",
              on_ab == std::vector<int>{3}, ids_to_string(on_ab));
        const auto on_a = on_tok.encode("a");
        check("ignore_merges=true emits a one-character piece directly",
              on_a == std::vector<int>{0}, ids_to_string(on_a));
        const auto off_abc = off_tok.encode("abc");
        check("ignore_merges=false still runs BPE on the pieces",
              off_abc == std::vector<int>{3, 2}, ids_to_string(off_abc));
        const auto off_a = off_tok.encode("a");
        check("ignore_merges=false one-character piece stays single",
              off_a == std::vector<int>{0}, ids_to_string(off_a));
        std::filesystem::remove_all(on_dir);
        std::filesystem::remove_all(off_dir);
    }

    // --- eos/eot fallback is independent of the o200k dialect ---
    {
        // No o200k regex and no Muse marker pair: only added <|eot|> /
        // <|end_of_text|> and the tokenizer_config eos_token.
        const auto fb_dir = make_split_fixture(
            "eot-fallback", kQwenSplitRegexJson, false, false, false, false, false,
            "{\"id\": 13, \"content\": \"<|eot|>\", \"special\": true},"
            "{\"id\": 14, \"content\": \"<|end_of_text|>\", \"special\": true},"
            "{\"id\": 15, \"content\": \"<|finetune_right_pad|>\", \"special\": true}",
            kDigitVocabJson, kDigitMergesJson,
            "{\"bos_token\": null, \"eos_token\": \"<|end_of_text|>\", "
            "\"pad_token\": \"<|finetune_right_pad|>\"}");
        Tokenizer fb_tok;
        const bool fb_loaded = fb_tok.load(fb_dir.string());
        check("eot fallback: fixture loads", fb_loaded, fb_dir.string());
        check("eot fallback: <|eot|> stops generation", fb_tok.is_eos(13), "");
        check("eot fallback: eos_token resolves to <|end_of_text|>",
              fb_tok.is_eos(14) && fb_tok.eos_id() == 14, std::to_string(fb_tok.eos_id()));
        check("eot fallback: pad resolved", fb_tok.pad_id() == 15, std::to_string(fb_tok.pad_id()));
        const auto fb_digits = fb_tok.encode("1234567");
        check("eot fallback: dialect stayed off (\\p{N} single digit)",
              fb_digits == std::vector<int>{0, 1, 2, 3, 4, 5, 6}, ids_to_string(fb_digits));
        std::filesystem::remove_all(fb_dir);
    }

    // --- eos/eot resolution for Qwen and Gemma style tokenizers ---
    {
        // Qwen: <|im_end|> wins as eos, <|endoftext|> as eot, and the new
        // <|eot|> fallback never fires because both already resolved.
        const auto qwen_dir = make_split_fixture(
            "eos-qwen", kQwenSplitRegexJson, false, false, false, false, false,
            "{\"id\": 20, \"content\": \"<|im_start|>\", \"special\": true},"
            "{\"id\": 21, \"content\": \"<|im_end|>\", \"special\": true},"
            "{\"id\": 22, \"content\": \"<|endoftext|>\", \"special\": true}",
            kDigitVocabJson, kDigitMergesJson,
            "{\"eos_token\": \"<|im_end|>\"}");
        Tokenizer qwen_tok;
        const bool qwen_loaded = qwen_tok.load(qwen_dir.string());
        check("eos/qwen: fixture loads", qwen_loaded, qwen_dir.string());
        check("eos/qwen: im_end stays eos, endoftext stays eot",
              qwen_tok.eos_id() == 21 && qwen_tok.is_eos(21) && qwen_tok.is_eos(22) &&
                  !qwen_tok.is_eos(20),
              "eos=" + std::to_string(qwen_tok.eos_id()));
        std::filesystem::remove_all(qwen_dir);

        // Gemma: no ChatML markers, eos_token is <eos>; the eos_token fallback
        // resolves it, and no stop token is invented beyond it.
        const auto gemma_dir = make_split_fixture(
            "eos-gemma", kQwenSplitRegexJson, false, false, false, false, false,
            "{\"id\": 1, \"content\": \"<eos>\", \"special\": true},"
            "{\"id\": 2, \"content\": \"<bos>\", \"special\": true},"
            "{\"id\": 3, \"content\": \"<start_of_turn>\", \"special\": true},"
            "{\"id\": 4, \"content\": \"<end_of_turn>\", \"special\": true}",
            kDigitVocabJson, kDigitMergesJson,
            "{\"bos_token\": \"<bos>\", \"eos_token\": \"<eos>\"}");
        Tokenizer gemma_tok;
        const bool gemma_loaded = gemma_tok.load(gemma_dir.string());
        check("eos/gemma: fixture loads", gemma_loaded, gemma_dir.string());
        check("eos/gemma: eos_token <eos> resolves, turn markers unchanged",
              gemma_tok.eos_id() == 1 && gemma_tok.bos_id() == 2 && gemma_tok.is_eos(1) &&
                  !gemma_tok.is_eos(3) && !gemma_tok.is_eos(4),
              "eos=" + std::to_string(gemma_tok.eos_id()) +
                  " bos=" + std::to_string(gemma_tok.bos_id()));
        std::filesystem::remove_all(gemma_dir);
    }

    // --- reload resets the o200k dialect and the eos/eot fallback ---
    {
        const auto o200k_dir = make_o200k_fixture();
        const auto plain_dir = make_plain_digits_fixture();
        Tokenizer reload;
        const bool first = reload.load(o200k_dir.string());
        const auto first_digits = reload.encode("1234567");
        check("reload: o200k fixture loads", first, o200k_dir.string());
        check("reload: o200k dialect active before reload",
              first_digits == std::vector<int>{31, 33, 29}, ids_to_string(first_digits));
        check("reload: o200k eos/eot resolved before reload",
              reload.eos_id() == 42 && reload.is_eos(41) && reload.is_eos(42),
              "eos=" + std::to_string(reload.eos_id()));
        const bool second = reload.load(plain_dir.string());
        const auto second_digits = reload.encode("1234567");
        check("reload: plain fixture loads", second, plain_dir.string());
        check("reload: o200k dialect off after reload",
              second_digits == std::vector<int>{0, 1, 2, 3, 4, 5, 6},
              ids_to_string(second_digits));
        check("reload: eos fallback cleared after reload",
              reload.eos_id() < 0 && reload.bos_id() < 0 && !reload.is_eos(41) && !reload.is_eos(42),
              "eos=" + std::to_string(reload.eos_id()));
        std::filesystem::remove_all(o200k_dir);
        std::filesystem::remove_all(plain_dir);
    }

    // --- Unicode classification edge cases on the o200k path ---
    {
        const auto uni_dir = make_unicode_o200k_fixture();
        Tokenizer uni_tok;
        const bool uni_loaded = uni_tok.load(uni_dir.string());
        check("unicode: fixture loads", uni_loaded, uni_dir.string());
        struct UnicodeCase {
            const char* name;
            const char* text;
            std::vector<int> ids;
        };
        const std::vector<UnicodeCase> cases = {
            {"NFD letter + combining mark stays one piece", "\u0438\u0306", {0}},
            {"marks stay inside a lower-case run", "a\u0301b", {1}},
            {"marks are symbols, not letters (!!+U+0341)", "!!\u0341", {2}},
            {"lone marks form one piece", "\u0301\u0301", {3}},
            {"Latin Extended-B stays in the letter run", "a\u01c1", {4}},
            {"titlecase letter joins the following Ll run", "a\u01c5b", {5, 6}},
            {"Georgian mkhedruli is one caseless run", "\u10d0\u10d1\u10d2", {7}},
            {"Georgian asomtavruli is one caseless run", "\u10a0\u10a1\u10a2", {8}},
            {"Deseret splits U+l then U", "\U00010400\U00010428\U00010401", {9, 10}},
            {"Adlam splits U+l then U", "\U0001e900\U0001e922\U0001e901", {11, 12}},
            {"Cherokee upper+lower+lower is one run", "\u13a0\uab70\uab71", {13}},
            {"\\p{No} superscripts group up to three", "\u00b2\u00b2\u00b2\u00b2", {14, 15}},
            {"\\p{Nl} Roman numerals stay in the digit run", "\u2167\u2167", {16}},
            {"\\p{Nd} Arabic-Indic digits group up to three", "\u06f0\u06f1\u06f2\u06f3", {17, 18}},
            {"U+2003 is White_Space (prefix stays with the word)", "a\u2003b", {5, 19}},
            {"Arabic letters are one run", "\u0627\u0644\u0639\u0631\u0628\u064a\u0629", {20}},
            {"superscript between letters is its own \\p{N} piece", "x\u00b2y", {21, 15, 22}},
        };
        for (const auto& item : cases) {
            const auto ids = uni_tok.encode(item.text);
            check((std::string("unicode: ") + item.name).c_str(), ids == item.ids,
                  ids_to_string(ids));
        }
        std::filesystem::remove_all(uni_dir);
    }

    if (failures) {
        std::printf("%d failure(s)\n", failures);
        return 1;
    }
    std::printf("Tokenizer regression checks PASSED\n");
    return 0;
}
