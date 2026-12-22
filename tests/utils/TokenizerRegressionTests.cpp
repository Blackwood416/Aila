// Regression tests for the server-side BPE tokenizer (P1 prefix-reuse fixes):
//   1. '#'-prefixed merge rules must be loaded; only "#version" is a comment.
//   2. A non-newline whitespace run followed by a non-whitespace character
//      leaves its final character to the next pretokenize branch (the
//      reference `\s+(?!\S)` backtracking), so "   **" keeps a ' ' for ' **'.
// Both bugs previously broke server prefix reuse after long generations:
// re-encoding '###' produced three '#' and '   **' produced 'ĠĠĠ'+'**'.
#include "utils/Tokenizer.hpp"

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
