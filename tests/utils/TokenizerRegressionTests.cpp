// Regression tests for the server-side BPE tokenizer (P1 prefix-reuse fixes):
//   1. '#'-prefixed merge rules must be loaded; only "#version" is a comment.
//   2. A non-newline whitespace run followed by a non-whitespace character
//      leaves its final character to the next pretokenize branch (the
//      reference `\s+(?!\S)` backtracking), so "   **" keeps a ' ' for ' **'.
// Both bugs previously broke server prefix reuse after long generations:
// re-encoding '###' produced three '#' and '   **' produced 'ĠĠĠ'+'**'.
#include "utils/Tokenizer.hpp"

#include <atomic>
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
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c == '\\' || c == '"') {
            out.push_back('\\');
        }
        out.push_back(c);
    }
    return out;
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
    } catch (const std::exception& e) {
        std::printf("FAIL exception: %s\n", e.what());
        if (!dir.empty()) {
            std::filesystem::remove_all(dir);
        }
        return 1;
    }

    if (failures) {
        std::printf("%d failure(s)\n", failures);
        return 1;
    }
    std::printf("Tokenizer regression checks PASSED\n");
    return 0;
}
