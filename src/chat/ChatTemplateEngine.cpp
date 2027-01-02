#include "chat/ChatTemplateEngine.hpp"

#include "base/EnvUtils.hpp"
#include "templates/jinja/lexer.h"
#include "templates/jinja/parser.h"
#include "templates/jinja/runtime.h"
#include "templates/jinja/value.h"
#include "simdjson.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <list>
#include <memory>
#include <mutex>
#include <string_view>
#include <unordered_map>
#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

namespace aila::chat {
namespace {

constexpr size_t kMaxCachedTemplates = 64;
constexpr size_t kMaxPinnedSessionDates = 1024;

std::string format_local_ymd(std::time_t t) {
    std::tm tm_buf{};
#if defined(_WIN32)
    if (localtime_s(&tm_buf, &t) != 0) return {};
#else
    if (!localtime_r(&t, &tm_buf)) return {};
#endif
    char buf[16]{};
    if (std::strftime(buf, sizeof(buf), "%Y-%m-%d", &tm_buf) == 0) return {};
    return std::string(buf);
}

bool parse_ymd_to_time(const std::string& ymd, std::time_t& out) {
    if (ymd.size() != 10 || ymd[4] != '-' || ymd[7] != '-') return false;
    int y = 0, m = 0, d = 0;
    if (std::sscanf(ymd.c_str(), "%4d-%2d-%2d", &y, &m, &d) != 3) return false;
    if (y < 1970 || y > 2200 || m < 1 || m > 12 || d < 1 || d > 31) return false;
    std::tm tm_buf{};
    tm_buf.tm_year = y - 1900;
    tm_buf.tm_mon = m - 1;
    tm_buf.tm_mday = d;
    tm_buf.tm_hour = 12; // Midday avoids DST boundary shifts.
    tm_buf.tm_isdst = -1;
    const std::time_t res = std::mktime(&tm_buf);
    if (res == static_cast<std::time_t>(-1)) return false;
    out = res;
    return true;
}

std::filesystem::path session_dates_path() {
#if defined(_WIN32)
    char* local = nullptr;
    size_t len = 0;
    if (_dupenv_s(&local, &len, "LOCALAPPDATA") == 0 && local && local[0] != '\0') {
        std::filesystem::path p(local);
        std::free(local);
        return p / "Aila" / "session_dates.json";
    }
    if (local) std::free(local);
#else
    if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg && xdg[0] != '\0') {
        return std::filesystem::path(xdg) / "aila" / "session_dates.json";
    }
    if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
        return std::filesystem::path(home) / ".cache" / "aila" / "session_dates.json";
    }
#endif
    return {};
}

// Persistent LRU pin of strftime_now('%Y-%m-%d') per conversation prefix hash
// (adapted from jesdga95/basalt SessionDates, MIT License) so KV prefix caches
// stay valid across midnight and server restarts.
class SessionDateStore {
public:
    std::time_t resolve(uint64_t key, std::time_t now) {
        const std::string mode = aila::env::read_string("AILA_PIN_CURRENT_DATE", "auto");
        if (mode == "0" || mode == "off" || mode == "false" || mode == "none") {
            return now;
        }
        if (mode != "auto" && mode != "1" && mode != "on" && mode != "true" && !mode.empty()) {
            std::time_t forced{};
            if (parse_ymd_to_time(mode, forced)) return forced;
        }

        std::lock_guard<std::mutex> lock(mu_);
        ensure_loaded_locked();
        auto it = map_.find(key);
        if (it != map_.end()) {
            lru_.splice(lru_.begin(), lru_, it->second.lru_it);
            std::time_t pinned{};
            if (parse_ymd_to_time(it->second.ymd, pinned)) return pinned;
        }
        const std::string today = format_local_ymd(now);
        if (today.empty()) return now;
        lru_.push_front(key);
        map_[key] = Entry{today, lru_.begin()};
        while (lru_.size() > kMaxPinnedSessionDates) {
            const uint64_t old_k = lru_.back();
            lru_.pop_back();
            map_.erase(old_k);
        }
        persist_locked();
        std::time_t pinned{};
        return parse_ymd_to_time(today, pinned) ? pinned : now;
    }

private:
    struct Entry {
        std::string ymd;
        std::list<uint64_t>::iterator lru_it;
    };

    void ensure_loaded_locked() {
        if (loaded_) return;
        loaded_ = true;
        path_ = session_dates_path();
        if (path_.empty()) return;
        std::ifstream in(path_, std::ios::binary);
        if (!in.is_open()) return;
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        try {
            simdjson::dom::parser p;
            simdjson::dom::object obj = p.parse(text).get_object();
            for (auto [k_sv, v_el] : obj) {
                std::string k_str(k_sv);
                std::string_view v_sv;
                if (v_el.get_string().get(v_sv) != simdjson::SUCCESS) continue;
                std::string v_str(v_sv);
                std::time_t dummy{};
                if (!parse_ymd_to_time(v_str, dummy)) continue;
                uint64_t key = 0;
                if (std::sscanf(k_str.c_str(), "%llx", reinterpret_cast<unsigned long long*>(&key)) != 1) continue;
                if (map_.count(key)) continue;
                lru_.push_back(key);
                auto it = std::prev(lru_.end());
                map_[key] = Entry{v_str, it};
                if (lru_.size() >= kMaxPinnedSessionDates) break;
            }
        } catch (...) {
        }
    }

    void persist_locked() {
        if (path_.empty()) return;
        try {
            std::filesystem::create_directories(path_.parent_path());
            static std::atomic<uint64_t> s_tmp_seq{0};
#if defined(_WIN32)
            const unsigned long long pid = static_cast<unsigned long long>(_getpid());
#else
            const unsigned long long pid = static_cast<unsigned long long>(getpid());
#endif
            const uint64_t seq = s_tmp_seq.fetch_add(1, std::memory_order_relaxed);
            auto tmp = path_;
            tmp += ".tmp." + std::to_string(pid) + "." + std::to_string(seq);
            {
                std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
                if (!out.is_open()) return;
                out << '{';
                bool first = true;
                for (uint64_t k : lru_) {
                    auto it = map_.find(k);
                    if (it == map_.end()) continue;
                    if (!first) out << ',';
                    first = false;
                    char hex[24]{};
                    std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(k));
                    out << '"' << hex << "\":\"" << it->second.ymd << '"';
                }
                out << '}';
            }
            std::error_code ec;
            std::filesystem::rename(tmp, path_, ec);
            if (ec) {
                std::filesystem::remove(path_, ec);
                std::filesystem::rename(tmp, path_, ec);
                if (ec) {
                    std::error_code rm_ec;
                    std::filesystem::remove(tmp, rm_ec);
                }
            }
        } catch (...) {
        }
    }

    std::mutex mu_;
    bool loaded_ = false;
    std::filesystem::path path_;
    std::list<uint64_t> lru_;
    std::unordered_map<uint64_t, Entry> map_;
};

SessionDateStore& shared_session_dates() {
    static SessionDateStore s_store;
    return s_store;
}

uint64_t session_date_key(const ChatRequest& req) {
    uint64_t h = 14695981039346656037ULL;
    auto mix_sv = [&](std::string_view sv) {
        for (unsigned char c : sv) {
            h ^= static_cast<uint64_t>(c);
            h *= 1099511628211ULL;
        }
        h ^= 0xffULL;
        h *= 1099511628211ULL;
    };
    auto mix_msg = [&](const ChatMessage& m) {
        for (const auto& part : m.content) {
            mix_sv(part.text);
            mix_sv(part.uri);
        }
    };
    if (!req.messages.empty()) {
        const auto& m0 = req.messages.front();
        mix_msg(m0);
        if ((m0.role == ChatRole::System || m0.role == ChatRole::Developer) && req.messages.size() >= 2) {
            mix_msg(req.messages[1]);
        }
    }
    return h;
}

uint64_t fnv1a_hash(std::string_view text) {
    uint64_t hash = 14695981039346656037ULL;
    for (unsigned char ch : text) {
        hash ^= static_cast<uint64_t>(ch);
        hash *= 1099511628211ULL;
    }
    return hash;
}

struct CompiledTemplate {
    uint64_t hash = 0;
    std::shared_ptr<std::string> source;
    std::shared_ptr<const jinja::program> program;
    bool has_generation_prompt_guard = false;
};

class CompiledTemplateCache {
public:
    std::shared_ptr<const CompiledTemplate> get_or_compile(std::string_view template_source) {
        const uint64_t hash = fnv1a_hash(template_source);
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (auto found = find_locked(hash, template_source)) {
                ++stats_.hits;
                return found;
            }
            ++stats_.misses;
        }

        auto owned_source = std::make_shared<std::string>(template_source);
        jinja::lexer lex;
        jinja::lexer_result lexed = lex.tokenize(*owned_source);
        auto parsed = std::make_shared<jinja::program>(jinja::parse_from_tokens(lexed));

        auto entry = std::make_shared<CompiledTemplate>();
        entry->hash = hash;
        entry->source = std::move(owned_source);
        entry->program = std::move(parsed);
        entry->has_generation_prompt_guard =
            entry->source->find("add_generation_prompt") != std::string::npos;

        std::lock_guard<std::mutex> lock(mu_);
        ++stats_.parses;
        if (auto existing = find_locked(hash, *entry->source)) {
            return existing;
        }
        if (lru_.size() >= kMaxCachedTemplates) {
            const auto& victim = lru_.back();
            auto range = index_.equal_range(victim->hash);
            for (auto it = range.first; it != range.second; ++it) {
                if (it->second == std::prev(lru_.end())) {
                    index_.erase(it);
                    break;
                }
            }
            lru_.pop_back();
            ++stats_.evictions;
        }
        lru_.push_front(entry);
        index_.emplace(hash, lru_.begin());
        stats_.entries = lru_.size();
        return entry;
    }

    ChatTemplateCacheStats stats() const {
        std::lock_guard<std::mutex> lock(mu_);
        ChatTemplateCacheStats out = stats_;
        out.entries = lru_.size();
        out.capacity = kMaxCachedTemplates;
        return out;
    }

    void clear() {
        std::lock_guard<std::mutex> lock(mu_);
        lru_.clear();
        index_.clear();
        stats_ = ChatTemplateCacheStats{};
        stats_.capacity = kMaxCachedTemplates;
    }

private:
    using ListType = std::list<std::shared_ptr<const CompiledTemplate>>;

    std::shared_ptr<const CompiledTemplate> find_locked(uint64_t hash, std::string_view source) {
        auto range = index_.equal_range(hash);
        for (auto it = range.first; it != range.second; ++it) {
            auto list_it = it->second;
            if ((*list_it)->source && *(*list_it)->source == source) {
                if (list_it != lru_.begin()) {
                    lru_.splice(lru_.begin(), lru_, list_it);
                }
                return *list_it;
            }
        }
        return nullptr;
    }

    mutable std::mutex mu_;
    ListType lru_;
    std::unordered_multimap<uint64_t, ListType::iterator> index_;
    ChatTemplateCacheStats stats_{};
};

CompiledTemplateCache& shared_template_cache() {
    static CompiledTemplateCache cache;
    return cache;
}

void set_error(std::string* error, const std::string& message) {
    if (error) {
        *error = message;
    }
}

jinja::value mk_string(const std::string& text) {
    return jinja::mk_val<jinja::value_string>(text);
}

jinja::value mk_input_string(const std::string& text) {
    auto value = jinja::mk_val<jinja::value_string>(text);
    value->mark_input();
    return value;
}

jinja::value element_to_jinja(simdjson::dom::element elem) {
    if (elem.is_null()) {
        return jinja::mk_val<jinja::value_none>();
    }

    bool b = false;
    if (elem.get_bool().get(b) == simdjson::SUCCESS) {
        return jinja::mk_val<jinja::value_bool>(b);
    }

    int64_t i64 = 0;
    if (elem.get_int64().get(i64) == simdjson::SUCCESS) {
        return jinja::mk_val<jinja::value_int>(i64);
    }

    double dbl = 0.0;
    if (elem.get_double().get(dbl) == simdjson::SUCCESS) {
        return jinja::mk_val<jinja::value_float>(dbl);
    }

    std::string_view sv;
    if (elem.get_string().get(sv) == simdjson::SUCCESS) {
        return mk_string(std::string(sv));
    }

    simdjson::dom::array arr;
    if (elem.get_array().get(arr) == simdjson::SUCCESS) {
        auto value_arr = jinja::mk_val<jinja::value_array>();
        for (auto item : arr) {
            value_arr->push_back(element_to_jinja(item));
        }
        return value_arr;
    }

    simdjson::dom::object obj;
    if (elem.get_object().get(obj) == simdjson::SUCCESS) {
        auto value_obj = jinja::mk_val<jinja::value_object>();
        for (auto field : obj) {
            value_obj->insert(std::string(field.key), element_to_jinja(field.value));
        }
        return value_obj;
    }

    return mk_string("");
}

jinja::value json_text_to_jinja_or_string(const std::string& json_text,
                                          simdjson::dom::parser& parser) {
    simdjson::dom::element elem;
    if (parser.parse(json_text).get(elem) == simdjson::SUCCESS) {
        return element_to_jinja(elem);
    }
    return mk_string(json_text);
}

jinja::value mk_content_value(const ChatMessage& msg) {
    if (msg.content.size() == 1 && msg.content[0].type == ContentType::Text) {
        return mk_input_string(msg.content[0].text);
    }

    auto arr = jinja::mk_val<jinja::value_array>();
    for (const auto& part : msg.content) {
        auto obj = jinja::mk_val<jinja::value_object>();
        if (part.type == ContentType::Text) {
            obj->insert("type", mk_string("text"));
            obj->insert("text", mk_input_string(part.text));
        } else if (part.type == ContentType::Image) {
            obj->insert("type", mk_string("image"));
            obj->insert("image", mk_input_string(part.uri));
        } else if (part.type == ContentType::Video) {
            obj->insert("type", mk_string("video"));
            obj->insert("video", mk_input_string(part.uri));
        } else if (part.type == ContentType::Audio) {
            obj->insert("type", mk_string("audio"));
            obj->insert("audio", mk_input_string(part.uri));
        }
        arr->push_back(obj);
    }
    return arr;
}

jinja::value mk_messages(const ChatRequest& request, simdjson::dom::parser& parser) {
    auto arr = jinja::mk_val<jinja::value_array>();
    for (const auto& msg : request.messages) {
        auto obj = jinja::mk_val<jinja::value_object>();
        obj->insert("role", mk_string(role_to_string(msg.role)));
        obj->insert("content", mk_content_value(msg));

        if (!msg.reasoning_content.empty()) {
            obj->insert("reasoning_content", mk_input_string(msg.reasoning_content));
        }
        if (!msg.name.empty()) {
            obj->insert("name", mk_string(msg.name));
        }
        if (!msg.tool_call_id.empty()) {
            obj->insert("tool_call_id", mk_string(msg.tool_call_id));
        }
        if (!msg.tool_calls.empty()) {
            auto calls = jinja::mk_val<jinja::value_array>();
            for (const auto& call : msg.tool_calls) {
                auto call_obj = jinja::mk_val<jinja::value_object>();
                call_obj->insert("id", mk_string(call.id));
                call_obj->insert("type", mk_string(call.type.empty() ? std::string("function") : call.type));
                auto fn = jinja::mk_val<jinja::value_object>();
                fn->insert("name", mk_string(call.function.name));
                fn->insert("arguments", json_text_to_jinja_or_string(call.function.arguments_json, parser));
                call_obj->insert("function", fn);
                calls->push_back(call_obj);
            }
            obj->insert("tool_calls", calls);
        }
        arr->push_back(obj);
    }
    return arr;
}

jinja::value mk_tools(const std::vector<ChatTool>& tools, simdjson::dom::parser& parser) {
    auto arr = jinja::mk_val<jinja::value_array>();
    for (const auto& tool : tools) {
        auto tool_obj = jinja::mk_val<jinja::value_object>();
        tool_obj->insert("type", mk_string(tool.type.empty() ? std::string("function") : tool.type));

        auto fn = jinja::mk_val<jinja::value_object>();
        fn->insert("name", mk_string(tool.name));
        fn->insert("description", mk_string(tool.description));
        fn->insert("parameters", json_text_to_jinja_or_string(tool.parameters_json, parser));
        tool_obj->insert("function", fn);

        arr->push_back(tool_obj);
    }
    return arr;
}

std::string tool_choice_to_string(const ChatRequest& request) {
    switch (request.tool_choice) {
    case ToolChoice::None:
        return "none";
    case ToolChoice::Required:
        return "required";
    case ToolChoice::Function:
        return "function";
    case ToolChoice::Auto:
    default:
        return "auto";
    }
}

} // namespace

ChatTemplateCacheStats ChatTemplateEngine::cache_stats() {
    return shared_template_cache().stats();
}

void ChatTemplateEngine::clear_cache_for_testing() {
    shared_template_cache().clear();
}

bool ChatTemplateEngine::render(const ChatTemplateRenderInput& input,
                                ChatTemplateRenderOutput& output,
                                std::string* error_message) const {
    output = ChatTemplateRenderOutput{};
    if (!input.request) {
        set_error(error_message, "ChatTemplateEngine input.request is null");
        return false;
    }
    const std::string_view template_source = !input.template_source_view.empty()
        ? input.template_source_view
        : std::string_view(input.template_source);
    if (template_source.empty()) {
        set_error(error_message, "ChatTemplateEngine template_source is empty");
        return false;
    }

    try {
        const auto compiled = shared_template_cache().get_or_compile(template_source);
        jinja::context ctx(compiled->source);
        ctx.current_time = shared_session_dates().resolve(
            session_date_key(*input.request), ctx.current_time);

        simdjson::dom::parser json_parser;
        const auto& tools = input.tools_override ? *input.tools_override : input.request->tools;
        ctx.set_val("messages", mk_messages(*input.request, json_parser));
        ctx.set_val("tools", mk_tools(tools, json_parser));
        ctx.set_val("tool_choice", mk_string(tool_choice_to_string(*input.request)));
        ctx.set_val("tool_choice_function_name", mk_string(input.request->tool_choice_function_name));
        ctx.set_val("bos_token", mk_string(input.bos_token));
        ctx.set_val("eos_token", mk_string(input.eos_token));
        ctx.set_val("add_generation_prompt", jinja::mk_val<jinja::value_bool>(input.add_generation_prompt));

        const auto& opts = input.template_options_override
            ? *input.template_options_override
            : input.request->template_options;
        ctx.set_val("enable_thinking", jinja::mk_val<jinja::value_bool>(opts.enable_thinking.value_or(true)));
        if (opts.reasoning_effort.has_value() && !opts.reasoning_effort->empty()) {
            ctx.set_val("reasoning_effort", mk_string(*opts.reasoning_effort));
        }
        ctx.set_val("preserve_thinking", jinja::mk_val<jinja::value_bool>(opts.preserve_thinking));
        ctx.set_val("auto_disable_thinking_with_tools",
                    jinja::mk_val<jinja::value_bool>(opts.auto_disable_thinking_with_tools));
        ctx.set_val("max_tool_arg_chars", jinja::mk_val<jinja::value_int>(opts.max_tool_arg_chars));
        ctx.set_val("max_tool_response_chars", jinja::mk_val<jinja::value_int>(opts.max_tool_response_chars));

        jinja::runtime runtime(ctx);
        jinja::value_array results = runtime.execute(*compiled->program);
        jinja::value_string parts = jinja::runtime::gather_string_parts(results);
        output.text = jinja::render_string_parts(parts);
        output.has_generation_prompt_guard = compiled->has_generation_prompt_guard;
        return true;
    } catch (const std::exception& e) {
        set_error(error_message, std::string("Jinja render failed: ") + e.what());
        return false;
    }
}

} // namespace aila::chat
