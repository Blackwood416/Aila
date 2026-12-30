#pragma once

#include "base/EnvUtils.hpp"

#include <cctype>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace aila::pipeline {

// Pure-CPU Pipeline Parallelism configuration parsed from CLI/server/env or
// injected directly by callers and unit tests.
struct PipelineConfig {
    std::vector<int> device_indices;
    std::vector<int> layer_splits;
    int prefill_micro_chunk = -1; // -1 = auto, 0 = disabled, >0 = explicit micro-chunk rows
#ifdef _WIN32
    bool allow_shared_context = false;
#else
    bool allow_shared_context = true;
#endif
    bool allow_virtual_pp = false;
    bool allow_unsupported_gpu = false;
    bool allow_igpu = false;
    bool skip_pcie_probe = false;
    bool enable_profile = false;
    bool enable_pingpong = true;
    bool enable_spec_pingpong = true;

    bool IsMultiStageRequested() const noexcept { return device_indices.size() >= 2; }

    static bool ParseUnsignedCsv(std::string_view raw,
                                 int min_value,
                                 int max_value,
                                 const char* label,
                                 std::vector<int>& out,
                                 std::string* error = nullptr) {
        out.clear();
        if (raw.empty()) return true;
        size_t pos = 0;
        while (pos <= raw.size()) {
            const size_t sep = raw.find(',', pos);
            std::string_view tok = (sep == std::string_view::npos)
                ? raw.substr(pos)
                : raw.substr(pos, sep - pos);
            while (!tok.empty() && (tok.front() == ' ' || tok.front() == '\t')) tok.remove_prefix(1);
            while (!tok.empty() && (tok.back() == ' ' || tok.back() == '\t')) tok.remove_suffix(1);
            if (tok.empty()) {
                if (error) *error = std::string("Invalid ") + label + " list: " + std::string(raw);
                out.clear();
                return false;
            }
            uint64_t val = 0;
            for (char ch : tok) {
                if (ch < '0' || ch > '9') {
                    if (error) *error = std::string("Invalid ") + label + " entry '" + std::string(tok) + "'";
                    out.clear();
                    return false;
                }
                val = val * 10u + static_cast<uint64_t>(ch - '0');
                if (val > static_cast<uint64_t>(max_value)) {
                    if (error) *error = std::string(label) + " value out of range: " + std::string(tok);
                    out.clear();
                    return false;
                }
            }
            if (static_cast<int>(val) < min_value) {
                if (error) *error = std::string(label) + " value below minimum: " + std::string(tok);
                out.clear();
                return false;
            }
            out.push_back(static_cast<int>(val));
            if (sep == std::string_view::npos) break;
            pos = sep + 1;
        }
        return true;
    }

    static bool ParseDeviceList(std::string_view raw,
                                std::vector<int>& out,
                                std::string* error = nullptr) {
        return ParseUnsignedCsv(raw, 0, 64, "AILA_PP_DEVICES", out, error);
    }

    static bool ParseSplitList(std::string_view raw,
                               std::vector<int>& out,
                               std::string* error = nullptr) {
        return ParseUnsignedCsv(raw, 1, 1024, "AILA_PP_SPLIT", out, error);
    }

    // Lenient parser accepting comma or whitespace separators (compatible with Context startup).
    static std::vector<int> ParseDeviceListLenient(std::string_view raw) {
        std::vector<int> out;
        size_t pos = 0;
        while (pos < raw.size()) {
            while (pos < raw.size() && (raw[pos] == ',' || raw[pos] == ' ' || raw[pos] == '\t')) ++pos;
            size_t end = pos;
            while (end < raw.size() && raw[end] != ',' && raw[end] != ' ' && raw[end] != '\t') ++end;
            if (end > pos) {
                try {
                    const int v = std::stoi(std::string(raw.substr(pos, end - pos)));
                    if (v >= 0) out.push_back(v);
                } catch (...) {}
            }
            pos = end;
        }
        return out;
    }

    static PipelineConfig FromEnv(std::string* error = nullptr) {
        PipelineConfig cfg{};
        const std::string devs_raw = aila::env::read_string("AILA_PP_DEVICES", "");
        if (!devs_raw.empty()) {
            std::string err;
            if (!ParseDeviceList(devs_raw, cfg.device_indices, &err)) {
                if (error) *error = err;
            }
        }
        const std::string split_raw = aila::env::read_string("AILA_PP_SPLIT", "");
        if (!split_raw.empty()) {
            std::string err;
            if (!ParseSplitList(split_raw, cfg.layer_splits, &err)) {
                if (error && error->empty()) *error = err;
            }
        }
        cfg.prefill_micro_chunk = aila::env::read_int("AILA_PP_PREFILL_MICRO_CHUNK", -1);
#ifdef _WIN32
        constexpr bool kDefaultSharedCtx = false;
#else
        constexpr bool kDefaultSharedCtx = true;
#endif
        cfg.allow_shared_context = aila::env::read_flag("AILA_PP_SHARED_CTX", kDefaultSharedCtx);
        cfg.allow_virtual_pp = aila::env::read_flag("AILA_ALLOW_VIRTUAL_PP", false);
        cfg.allow_unsupported_gpu = aila::env::read_flag("AILA_ALLOW_UNSUPPORTED_GPU", false);
        cfg.allow_igpu = aila::env::read_flag("AILA_ALLOW_IGPU", false);
        cfg.skip_pcie_probe = aila::env::read_flag("AILA_SKIP_PCIE_PROBE", false);
        cfg.enable_profile = aila::env::read_flag("AILA_PP_PROFILE", false);
        cfg.enable_pingpong = aila::env::read_flag("AILA_PP_PINGPONG", true);
        cfg.enable_spec_pingpong = aila::env::read_flag("AILA_PP_SPEC_PINGPONG", true);
        return cfg;
    }
};

} // namespace aila::pipeline
