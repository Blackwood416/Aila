#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace aila::multigpu {

enum class GpuArch {
    Dg2,
    Xe2Battlemage,
    IntelIntegrated,
    IntelOther,
    NonIntel,
    Unknown,
};

inline const char* GpuArchName(GpuArch arch) noexcept {
    switch (arch) {
        case GpuArch::Dg2: return "DG2/Xe-HPG";
        case GpuArch::Xe2Battlemage: return "Xe2/Battlemage";
        case GpuArch::IntelIntegrated: return "Intel iGPU";
        case GpuArch::IntelOther: return "Intel dGPU (Other)";
        case GpuArch::NonIntel: return "Non-Intel";
        case GpuArch::Unknown: default: return "Unknown";
    }
}

// Classifies a GPU based on PCI vendor/device IDs and integrated flag.
// DG2/Xe-HPG family covers 0x5690..0x56cf (A770, A770M, A750, A580, A380,
// A370M, A350M, A310, Pro A30M-A60, Flex 140/170).
// Xe2/Battlemage family covers 0xe200..0xe2ff (B580 0xe20b, B570, Pro B).
inline GpuArch ClassifyGpuArch(uint32_t vendor_id, uint32_t device_id, bool integrated) noexcept {
    if (vendor_id == 0) return GpuArch::Unknown;
    if (vendor_id != 0x8086u) return GpuArch::NonIntel;
    if (integrated) return GpuArch::IntelIntegrated;
    if (device_id >= 0x5690u && device_id <= 0x56cfu) return GpuArch::Dg2;
    if ((device_id & 0xFF00u) == 0xE200u) return GpuArch::Xe2Battlemage;
    return GpuArch::IntelOther;
}

struct GpuDeviceProfile {
    int l0_index = -1;
    uint32_t vendor_id = 0;
    uint32_t device_id = 0;
    uint64_t vram_bytes = 0;
    bool integrated = false;
    int driver_index = -1;
    std::string name;
    GpuArch arch = GpuArch::Unknown;
};

struct TopologyCheckResult {
    bool ok = true;
    std::string error;
    std::vector<std::string> warnings;
};

struct PcieBandwidthSample {
    int l0_index = -1;
    std::string name;
    double h2d_gbps = 0.0;
    double d2h_gbps = 0.0;
};

inline constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;
inline constexpr uint64_t kMinMultiGpuDg2VramBytes = 7ull * kGiB;
inline constexpr double kHeterogeneousVramRatio = 1.20;
inline constexpr double kLowPcieBandwidthGbps = 4.0;
inline constexpr double kAsymmetricPcieRatio = 2.5;
inline constexpr uint64_t kMinRamTwoWorkersBytes = 32ull * kGiB;
inline constexpr uint64_t kMinRamThreePlusWorkersBytes = 48ull * kGiB;

inline std::string FormatPciId(uint32_t vendor_id, uint32_t device_id) {
    std::ostringstream oss;
    oss << "0x" << std::hex << std::setw(4) << std::setfill('0') << vendor_id
        << ":0x" << std::setw(4) << std::setfill('0') << device_id;
    return oss.str();
}

inline std::string FormatGiB(uint64_t bytes) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2) << (static_cast<double>(bytes) / static_cast<double>(kGiB)) << " GiB";
    return oss.str();
}

inline std::vector<int> CollectSupportedDg2Indices(const std::vector<GpuDeviceProfile>& all_gpus) {
    std::vector<int> out;
    for (const auto& g : all_gpus) {
        if (!g.integrated && g.arch == GpuArch::Dg2 && g.l0_index >= 0) {
            out.push_back(g.l0_index);
        }
    }
    return out;
}

inline std::string JoinIndices(const std::vector<int>& idxs) {
    std::ostringstream oss;
    for (size_t i = 0; i < idxs.size(); ++i) {
        if (i > 0) oss << ",";
        oss << idxs[i];
    }
    return oss.str();
}

inline std::string FormatDeviceTable(const std::vector<GpuDeviceProfile>& all_gpus) {
    std::ostringstream oss;
    oss << "Detected Level Zero GPU devices (" << all_gpus.size() << "):\n";
    for (const auto& g : all_gpus) {
        const char* status = "UNSUPPORTED";
        if (g.integrated || g.arch == GpuArch::IntelIntegrated) {
            status = "SKIP (iGPU)";
        } else if (g.arch == GpuArch::Dg2) {
            status = "SUPPORTED";
        }
        oss << "  [" << g.l0_index << "] " << (g.name.empty() ? "(unnamed)" : g.name)
            << " | " << FormatPciId(g.vendor_id, g.device_id)
            << " | " << GpuArchName(g.arch)
            << " | " << FormatGiB(g.vram_bytes);
        if (g.driver_index >= 0) {
            oss << " | drv#" << g.driver_index;
        }
        oss << " | " << status << "\n";
    }
    const auto dg2 = CollectSupportedDg2Indices(all_gpus);
    if (!dg2.empty()) {
        oss << "Supported DG2 index(es): " << JoinIndices(dg2);
    } else {
        oss << "Supported DG2 index(es): none";
    }
    return oss.str();
}

inline std::string FormatDg2Suggestion(const std::vector<GpuDeviceProfile>& all_gpus) {
    const auto dg2 = CollectSupportedDg2Indices(all_gpus);
    if (dg2.empty()) {
        return " No supported DG2 discrete GPU was detected.";
    }
    if (dg2.size() == 1) {
        return " Use single-GPU '--llm-device-selector level_zero:" + std::to_string(dg2[0]) + "'.";
    }
    return " Available DG2 device index(es): " + JoinIndices(dg2) +
           " (e.g. '--pp-devices " + std::to_string(dg2[0]) + "," + std::to_string(dg2[1]) +
           "' or '--dp-devices " + std::to_string(dg2[0]) + "," + std::to_string(dg2[1]) + "').";
}

inline TopologyCheckResult ValidateSingleDevice(
    const GpuDeviceProfile& dev,
    const std::vector<GpuDeviceProfile>& all_gpus,
    bool allow_unsupported_gpu = false,
    bool allow_igpu = false) {
    TopologyCheckResult res;
    const bool is_igpu = dev.integrated || dev.arch == GpuArch::IntelIntegrated;
    if (is_igpu && !allow_igpu) {
        res.ok = false;
        res.error = "Selected GPU [" + std::to_string(dev.l0_index) + "] '" + dev.name + "' (" +
                    FormatPciId(dev.vendor_id, dev.device_id) + ") is an integrated GPU (iGPU), "
                    "which is not supported for Aila DG2 AOT or multi-GPU inference." +
                    FormatDg2Suggestion(all_gpus) +
                    " Set AILA_ALLOW_IGPU=1 to override at your own risk.\n" +
                    FormatDeviceTable(all_gpus);
        return res;
    }
    if (dev.arch == GpuArch::NonIntel && !allow_unsupported_gpu) {
        res.ok = false;
        res.error = "Selected GPU [" + std::to_string(dev.l0_index) + "] '" + dev.name + "' (" +
                    FormatPciId(dev.vendor_id, dev.device_id) + ") is a non-Intel GPU and is not supported by Aila." +
                    FormatDg2Suggestion(all_gpus) +
                    " Set AILA_ALLOW_UNSUPPORTED_GPU=1 to override for experimental testing.\n" +
                    FormatDeviceTable(all_gpus);
        return res;
    }
    if ((dev.arch == GpuArch::Xe2Battlemage || dev.arch == GpuArch::IntelOther) && !allow_unsupported_gpu) {
        res.ok = false;
        const std::string arch_note = (dev.arch == GpuArch::Xe2Battlemage)
            ? "Xe2/Battlemage is not yet an officially supported Aila inference platform (Dev-AOT/Release binaries target DG2 only)."
            : "This Intel GPU architecture is not DG2 and is not officially supported (Dev-AOT/Release binaries target DG2 only).";
        res.error = "Selected GPU [" + std::to_string(dev.l0_index) + "] '" + dev.name + "' (" +
                    FormatPciId(dev.vendor_id, dev.device_id) + ", " + GpuArchName(dev.arch) +
                    ") is unsupported: " + arch_note +
                    FormatDg2Suggestion(all_gpus) +
                    " Set AILA_ALLOW_UNSUPPORTED_GPU=1 to override for JIT/development testing.\n" +
                    FormatDeviceTable(all_gpus);
        return res;
    }
    if (is_igpu && allow_igpu) {
        res.warnings.push_back(
            "Selected GPU [" + std::to_string(dev.l0_index) + "] '" + dev.name +
            "' is an iGPU (allowed via AILA_ALLOW_IGPU=1); performance and stability are unsupported.");
    }
    if ((dev.arch == GpuArch::Xe2Battlemage || dev.arch == GpuArch::IntelOther || dev.arch == GpuArch::NonIntel) &&
        allow_unsupported_gpu) {
        res.warnings.push_back(
            "Selected GPU [" + std::to_string(dev.l0_index) + "] '" + dev.name + "' (" +
            GpuArchName(dev.arch) + ") is unsupported (allowed via AILA_ALLOW_UNSUPPORTED_GPU=1).");
    }
    if (dev.arch == GpuArch::Dg2 && dev.vram_bytes > 0 && dev.vram_bytes < kMinMultiGpuDg2VramBytes) {
        res.warnings.push_back(
            "Selected DG2 GPU [" + std::to_string(dev.l0_index) + "] '" + dev.name + "' has limited VRAM (" +
            FormatGiB(dev.vram_bytes) + "); large models may fail to fit or fall back heavily to host RAM.");
    }
    return res;
}

inline TopologyCheckResult ValidatePpTopology(
    const std::vector<int>& requested_l0_indices,
    const std::vector<GpuDeviceProfile>& all_gpus,
    bool allow_unsupported_gpu = false,
    bool allow_igpu = false,
    bool allow_virtual_pp = false) {
    TopologyCheckResult res;
    if (requested_l0_indices.size() < 2) {
        res.ok = false;
        res.error = "Pipeline parallelism requires at least 2 device indices.";
        return res;
    }
    if (all_gpus.empty()) {
        res.ok = false;
        res.error = "Pipeline parallelism found no Level Zero GPU devices.";
        return res;
    }

    auto find_by_index = [&](int idx) -> const GpuDeviceProfile* {
        for (const auto& g : all_gpus) {
            if (g.l0_index == idx) return &g;
        }
        return nullptr;
    };

    std::vector<const GpuDeviceProfile*> selected;
    selected.reserve(requested_l0_indices.size());
    std::set<int> seen;
    bool has_duplicate = false;
    for (int idx : requested_l0_indices) {
        const GpuDeviceProfile* g = find_by_index(idx);
        if (!g) {
            res.ok = false;
            res.error = "Requested PP device index " + std::to_string(idx) +
                        " is out of range or unavailable." +
                        FormatDg2Suggestion(all_gpus) + "\n" +
                        FormatDeviceTable(all_gpus);
            return res;
        }
        if (!seen.insert(idx).second) has_duplicate = true;
        selected.push_back(g);
    }

    if (has_duplicate && !allow_virtual_pp) {
        res.ok = false;
        res.error = "Duplicate GPU index in --pp-devices / AILA_PP_DEVICES (" +
                    JoinIndices(requested_l0_indices) +
                    "). Virtual multi-stage PP on the same physical GPU is disabled by default; "
                    "set AILA_ALLOW_VIRTUAL_PP=1 only for debugging.\n" +
                    FormatDeviceTable(all_gpus);
        return res;
    }
    if (has_duplicate && allow_virtual_pp) {
        res.warnings.push_back(
            "Virtual multi-stage PP enabled on duplicate GPU index(es): " +
            JoinIndices(requested_l0_indices) + " (AILA_ALLOW_VIRTUAL_PP=1).");
    }

    for (const auto* g : selected) {
        const auto single = ValidateSingleDevice(*g, all_gpus, allow_unsupported_gpu, allow_igpu);
        if (!single.ok) {
            res.ok = false;
            res.error = single.error;
            return res;
        }
        for (const auto& w : single.warnings) {
            res.warnings.push_back(w);
        }
    }

    // Cross-architecture PP is always rejected, even with AILA_ALLOW_UNSUPPORTED_GPU=1.
    std::set<GpuArch> archs;
    for (const auto* g : selected) {
        if (g->arch != GpuArch::Unknown) archs.insert(g->arch);
    }
    if (archs.size() > 1) {
        res.ok = false;
        res.error = "Cross-architecture PP is not supported (even with AILA_ALLOW_UNSUPPORTED_GPU=1): "
                    "selected devices mix multiple GPU architectures (" +
                    JoinIndices(requested_l0_indices) + ")." +
                    FormatDg2Suggestion(all_gpus) + "\n" +
                    FormatDeviceTable(all_gpus);
        return res;
    }

    // Enforce multi-GPU minimum VRAM threshold for small DG2 cards (e.g. A380 6 GiB).
    if (!allow_unsupported_gpu) {
        for (const auto* g : selected) {
            if (g->arch == GpuArch::Dg2 && g->vram_bytes > 0 && g->vram_bytes < kMinMultiGpuDg2VramBytes) {
                res.ok = false;
                res.error = "Selected DG2 GPU [" + std::to_string(g->l0_index) + "] '" + g->name +
                            "' has only " + FormatGiB(g->vram_bytes) +
                            " VRAM (< 7.00 GiB minimum for multi-GPU PP stages)." +
                            FormatDg2Suggestion(all_gpus) +
                            " Set AILA_ALLOW_UNSUPPORTED_GPU=1 to override at your own risk.\n" +
                            FormatDeviceTable(all_gpus);
                return res;
            }
        }
    }

    if (selected.size() >= 3 && !has_duplicate) {
        res.warnings.push_back(
            "Experimental 3+ GPU PP topology (" + std::to_string(selected.size()) +
            " stages). Architecture supports N-stage PP, but only dual-A770 has been validated; "
            "monitor host RAM usage and consider ordering higher-bandwidth PCIe cards adjacent.");
    }

    uint64_t min_vram = 0;
    uint64_t max_vram = 0;
    bool all_vram_valid = true;
    for (const auto* g : selected) {
        if (g->vram_bytes == 0) {
            all_vram_valid = false;
            break;
        }
        min_vram = (min_vram == 0) ? g->vram_bytes : (std::min)(min_vram, g->vram_bytes);
        max_vram = (std::max)(max_vram, g->vram_bytes);
    }
    if (all_vram_valid && min_vram > 0 &&
        static_cast<double>(max_vram) / static_cast<double>(min_vram) > kHeterogeneousVramRatio) {
        res.warnings.push_back(
            "Heterogeneous VRAM detected across PP stages (min=" + FormatGiB(min_vram) +
            ", max=" + FormatGiB(max_vram) +
            "); auto layer split will weight stages by VRAM (override explicitly with --pp-split / AILA_PP_SPLIT).");
    }

    std::set<int> drivers;
    for (const auto* g : selected) {
        if (g->driver_index >= 0) drivers.insert(g->driver_index);
    }
    if (drivers.size() > 1) {
        res.warnings.push_back(
            "Selected PP devices span multiple Level Zero drivers (sameDrv=no); "
            "cross-stage activation transfer will fall back to the HostPinned CPU memcpy bridge.");
    }

    return res;
}

// Computes PP layer splits aligned to 4-layer Hybrid blocks when possible.
// Preserves the historical even split (and 2-stage +4/-4 speculative tail shift)
// when VRAM is homogeneous (max/min <= 1.20) or unavailable.
// Uses VRAM-weighted Hamilton (largest remainder) allocation when max/min > 1.20.
inline std::vector<int> ComputeVramWeightedPpSplit(
    int total_layers,
    const std::vector<uint64_t>& stage_vram_bytes,
    bool has_speculative_tail,
    int layer_alignment = 4) {
    const int stages = static_cast<int>(stage_vram_bytes.size());
    std::vector<int> split(static_cast<size_t>(std::max(0, stages)), 0);
    if (stages <= 0 || total_layers <= 0) return split;
    if (stages == 1) {
        split[0] = total_layers;
        return split;
    }

    bool all_valid = true;
    uint64_t min_vram = 0;
    uint64_t max_vram = 0;
    for (uint64_t v : stage_vram_bytes) {
        if (v == 0) {
            all_valid = false;
            break;
        }
        min_vram = (min_vram == 0) ? v : (std::min)(min_vram, v);
        max_vram = (std::max)(max_vram, v);
    }
    const bool heterogeneous = all_valid && min_vram > 0 &&
        (static_cast<double>(max_vram) / static_cast<double>(min_vram) > kHeterogeneousVramRatio);

    const int align = (layer_alignment > 1) ? layer_alignment : 1;
    const bool use_blocks = (align > 1) && (total_layers % align == 0) && ((total_layers / align) >= stages);
    const int granularity = use_blocks ? align : 1;
    const int total_units = total_layers / granularity;

    if (!heterogeneous) {
        const int base = total_units / stages;
        const int rem = total_units % stages;
        for (int s = 0; s < stages; ++s) {
            split[static_cast<size_t>(s)] = (base + (s < rem ? 1 : 0)) * granularity;
        }
        if (use_blocks && stages == 2 && has_speculative_tail && total_units >= 6 && rem == 0) {
            split[0] += align;
            split[1] -= align;
        }
        return split;
    }

    std::vector<double> weights(static_cast<size_t>(stages), 0.0);
    double weight_sum = 0.0;
    for (int s = 0; s < stages; ++s) {
        double w = static_cast<double>(stage_vram_bytes[static_cast<size_t>(s)]);
        if (s == stages - 1) {
            w *= has_speculative_tail ? 0.85 : 0.92;
        }
        weights[static_cast<size_t>(s)] = w;
        weight_sum += w;
    }

    std::vector<int> units(static_cast<size_t>(stages), 1);
    int remaining = total_units - stages;
    if (remaining > 0 && weight_sum > 0.0) {
        std::vector<double> ideal(static_cast<size_t>(stages), 0.0);
        std::vector<double> frac(static_cast<size_t>(stages), 0.0);
        int assigned = 0;
        for (int s = 0; s < stages; ++s) {
            ideal[static_cast<size_t>(s)] = (weights[static_cast<size_t>(s)] / weight_sum) * static_cast<double>(total_units);
            const int extra = (std::max)(0, static_cast<int>(std::floor(ideal[static_cast<size_t>(s)])) - 1);
            units[static_cast<size_t>(s)] += extra;
            assigned += extra;
            frac[static_cast<size_t>(s)] = ideal[static_cast<size_t>(s)] - std::floor(ideal[static_cast<size_t>(s)]);
        }
        int left = remaining - assigned;
        while (left < 0) {
            int drop_idx = -1;
            double lowest_frac = 2.0;
            for (int s = 0; s < stages; ++s) {
                if (units[static_cast<size_t>(s)] > 1 && frac[static_cast<size_t>(s)] < lowest_frac) {
                    lowest_frac = frac[static_cast<size_t>(s)];
                    drop_idx = s;
                }
            }
            if (drop_idx < 0) break;
            units[static_cast<size_t>(drop_idx)] -= 1;
            frac[static_cast<size_t>(drop_idx)] = 2.0;
            ++left;
        }
        std::vector<int> order(static_cast<size_t>(stages));
        for (int s = 0; s < stages; ++s) order[static_cast<size_t>(s)] = s;
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return frac[static_cast<size_t>(a)] > frac[static_cast<size_t>(b)];
        });
        for (int i = 0; i < left; ++i) {
            units[static_cast<size_t>(order[static_cast<size_t>(i % stages)])] += 1;
        }
    }

    for (int s = 0; s < stages; ++s) {
        split[static_cast<size_t>(s)] = units[static_cast<size_t>(s)] * granularity;
    }
    return split;
}

inline std::vector<std::string> EvaluatePcieAsymmetry(
    const std::vector<PcieBandwidthSample>& samples,
    std::string_view mode) {
    std::vector<std::string> warnings;
    std::vector<PcieBandwidthSample> valid;
    for (const auto& s : samples) {
        if (s.h2d_gbps > 0.0 && s.d2h_gbps > 0.0) {
            valid.push_back(s);
        }
    }
    if (valid.empty()) return warnings;

    auto eff_bw = [](const PcieBandwidthSample& s) {
        return (std::min)(s.h2d_gbps, s.d2h_gbps);
    };

    bool has_low = false;
    double min_bw = eff_bw(valid[0]);
    double max_bw = min_bw;
    int slow_idx = valid[0].l0_index;
    for (const auto& s : valid) {
        const double bw = eff_bw(s);
        if (bw < kLowPcieBandwidthGbps) has_low = true;
        if (bw < min_bw) {
            min_bw = bw;
            slow_idx = s.l0_index;
        }
        if (bw > max_bw) max_bw = bw;
    }
    const bool asymmetric = (valid.size() >= 2 && min_bw > 0.0 && (max_bw / min_bw) > kAsymmetricPcieRatio);
    if (!has_low && !asymmetric) return warnings;

    std::ostringstream detail;
    detail << std::fixed << std::setprecision(2);
    for (size_t i = 0; i < valid.size(); ++i) {
        if (i > 0) detail << ", ";
        detail << "GPU[" << valid[i].l0_index << "] H2D=" << valid[i].h2d_gbps
               << "/D2H=" << valid[i].d2h_gbps << " GB/s";
    }

    std::string advice;
    if (mode == "pd") {
        advice = "PD state handoff latency is dominated by the slowest PCIe link; "
                 "place the faster GPU as D-worker (or prefer DP mode for asymmetric slots).";
    } else if (mode == "pp") {
        advice = "PP cross-stage prefill activation transfer may bottleneck on the slow link; "
                 "for 3+ GPUs place high-bandwidth cards adjacent, or prefer DP mode if latency spikes.";
    } else if (mode == "dp") {
        advice = "DP performs minimal cross-GPU transfer during steady-state inference, "
                 "so it is generally the preferred mode for asymmetric PCIe topologies.";
    } else {
        advice = "Host-pinned transfers may be bottlenecked by a chipset/narrow PCIe link.";
    }

    std::ostringstream msg;
    if (asymmetric) {
        msg << "Asymmetric PCIe bandwidth detected (ratio="
            << std::fixed << std::setprecision(2) << (max_bw / min_bw)
            << "x, slowest GPU[" << slow_idx << "]): " << detail.str() << ". " << advice;
    } else {
        msg << "Low PCIe host bandwidth detected (< "
            << std::fixed << std::setprecision(1) << kLowPcieBandwidthGbps
            << " GB/s, GPU[" << slow_idx << "]): " << detail.str() << ". " << advice;
    }
    warnings.push_back(msg.str());
    return warnings;
}

inline TopologyCheckResult ValidateServerMultiGpuSelectors(
    const std::vector<std::string>& dp_selectors,
    const std::vector<std::string>& pd_prefill_selectors,
    const std::vector<std::string>& pd_decode_selectors,
    bool allow_duplicate_devices = false) {
    TopologyCheckResult res;
    if (!dp_selectors.empty()) {
        std::set<std::string> seen;
        for (const auto& sel : dp_selectors) {
            if (!seen.insert(sel).second) {
                if (!allow_duplicate_devices) {
                    res.ok = false;
                    res.error = "Duplicate device selector '" + sel +
                                "' in --dp-devices. Running multiple DP workers on the same GPU causes VRAM contention/OOM; "
                                "set AILA_ALLOW_DUPLICATE_DEVICES=1 only for testing.";
                    return res;
                }
                res.warnings.push_back(
                    "Duplicate device selector '" + sel + "' in --dp-devices (allowed via AILA_ALLOW_DUPLICATE_DEVICES=1).");
            }
        }
    }
    if (!pd_prefill_selectors.empty() || !pd_decode_selectors.empty()) {
        std::set<std::string> p_seen;
        for (const auto& sel : pd_prefill_selectors) {
            if (!p_seen.insert(sel).second) {
                if (!allow_duplicate_devices) {
                    res.ok = false;
                    res.error = "Duplicate device selector '" + sel +
                                "' in --pd-prefill-devices. Set AILA_ALLOW_DUPLICATE_DEVICES=1 only for testing.";
                    return res;
                }
                res.warnings.push_back(
                    "Duplicate device selector '" + sel + "' in --pd-prefill-devices (allowed via AILA_ALLOW_DUPLICATE_DEVICES=1).");
            }
        }
        std::set<std::string> d_seen;
        for (const auto& sel : pd_decode_selectors) {
            if (!d_seen.insert(sel).second) {
                if (!allow_duplicate_devices) {
                    res.ok = false;
                    res.error = "Duplicate device selector '" + sel +
                                "' in --pd-decode-devices. Set AILA_ALLOW_DUPLICATE_DEVICES=1 only for testing.";
                    return res;
                }
                res.warnings.push_back(
                    "Duplicate device selector '" + sel + "' in --pd-decode-devices (allowed via AILA_ALLOW_DUPLICATE_DEVICES=1).");
            }
            if (p_seen.count(sel) != 0) {
                if (!allow_duplicate_devices) {
                    res.ok = false;
                    res.error = "Overlapping device selector '" + sel +
                                "' between --pd-prefill-devices and --pd-decode-devices. "
                                "Sharing the same GPU between P-worker and D-worker causes VRAM contention/OOM; "
                                "set AILA_ALLOW_DUPLICATE_DEVICES=1 only for testing.";
                    return res;
                }
                res.warnings.push_back(
                    "Overlapping P/D device selector '" + sel + "' (allowed via AILA_ALLOW_DUPLICATE_DEVICES=1).");
            }
        }
    }
    return res;
}

inline std::vector<std::string> EvaluateHostRamForMultiGpu(
    uint64_t total_ram_bytes,
    size_t worker_count,
    bool ple_host_ram,
    std::string_view mode) {
    std::vector<std::string> warnings;
    if (total_ram_bytes == 0 || worker_count < 2) return warnings;
    const uint64_t threshold = (worker_count >= 3) ? kMinRamThreePlusWorkersBytes : kMinRamTwoWorkersBytes;
    if (total_ram_bytes < threshold) {
        std::ostringstream oss;
        oss << "Low host physical RAM for " << mode << " mode (" << worker_count << " workers): detected "
            << FormatGiB(total_ram_bytes) << ", recommended >= " << FormatGiB(threshold);
        if (ple_host_ram) {
            oss << " (especially with --ple-host-ram enabled)";
        }
        oss << ". Risk of heavy paging or OOM under long contexts.";
        warnings.push_back(oss.str());
    }
    return warnings;
}

} // namespace aila::multigpu
