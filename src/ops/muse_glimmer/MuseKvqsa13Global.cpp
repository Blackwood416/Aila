// Clean-room Apache-2.0 Muse Glimmer 1.5-30B 13-Global-Layer KVQSA Sparse Attention
// adapter for Intel Arc A770 (DG2, SYCL). Reuses exact 4x128 block-size-4 math
// (rope_theta=0, rms_eps=1e-5, ReLU-sum block score, 1024-bin deterministic cutoff).
#include "MuseKvqsa13Global.hpp"
#include "MuseGlimmerBnb4L0Ops.hpp"
#include "base/EnvUtils.hpp"
#include "base/Profiling.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace ops {
namespace {

constexpr int kProjQDim = MuseKvqsa13Global::kHeads * MuseKvqsa13Global::kDim; // 512
constexpr int kProjKDim = MuseKvqsa13Global::kDim;                              // 128
constexpr int kProjQKDim = kProjQDim + kProjKDim;                              // 640
constexpr int kBlockSize = MuseKvqsa13Global::kBlockSize;                       // 4
constexpr int kPageSize = MuseKvqsa13Global::kPageSize;                         // 64
constexpr int kRawRing = MuseKvqsa13Global::kRawRing;                           // 64
constexpr int kHistBins = MuseKvqsa13Global::kHistBins;                         // 1024
constexpr int kCompactWgs = 32;
constexpr uint32_t kBinBaseBits = 0x3D000000u;                                 // 0.03125f

bool kvqsa_fast_compact_enabled() noexcept {
    static const bool v = aila::env::read_flag("AILA_MUSE_KVQSA_FAST_COMPACT", true);
    return v;
}

int kvqsa_prefill_subrows() noexcept {
    static const int v = std::max(64, std::min(768, aila::env::read_int_raw("AILA_MUSE_KVQSA_PREFILL_SUBROWS", 768)));
    return v;
}

bool kvqsa_prof_enabled() noexcept {
    static const bool v = aila::env::read_flag("AILA_MUSE_KVQSA_PROF", false);
    return v;
}
constexpr uint32_t kBinShift = 17u;                                            // 64 bins/octave
constexpr float kLog2e = 1.4426950408889634f;
constexpr std::array<int, 13> kMuseGlobalLayers = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51};

inline uint32_t qsa_score_bin(float sv) {
    const float s = (sv > 0.0f) ? sv : 0.0f;
    uint32_t u = 0;
    std::memcpy(&u, &s, sizeof(u));
    if (u <= kBinBaseBits) return 0u;
    const uint32_t d = (u - kBinBaseBits) >> kBinShift;
    return (d >= static_cast<uint32_t>(kHistBins)) ? static_cast<uint32_t>(kHistBins - 1) : d;
}

inline float qsa_hist_cutoff(const uint32_t* hist, int top_k) {
    if (top_k <= 0) {
        uint32_t inf_b = 0x7F800000u;
        float inf_f = 0.0f;
        std::memcpy(&inf_f, &inf_b, sizeof(inf_f));
        return inf_f;
    }
    uint32_t cum = 0u, th = 0u, bin_cnt = 0u, tie_budget = 0u;
    const uint32_t target = static_cast<uint32_t>(top_k);
    for (int bin = kHistBins - 1; bin >= 0; --bin) {
        const uint32_t c = hist[bin];
        if (cum + c >= target) {
            th = static_cast<uint32_t>(bin);
            bin_cnt = c;
            tie_budget = target - cum;
            break;
        }
        cum += c;
    }
    if (bin_cnt == 0u) return 0.0f;
    uint32_t lo_b = (th == 0u) ? 0u : (kBinBaseBits + (th << kBinShift));
    float lo_f = 0.0f;
    std::memcpy(&lo_f, &lo_b, sizeof(lo_f));
    if (tie_budget >= bin_cnt || th == static_cast<uint32_t>(kHistBins - 1)) return lo_f;
    uint32_t hi_b = kBinBaseBits + ((th + 1u) << kBinShift);
    float hi_f = 0.0f;
    std::memcpy(&hi_f, &hi_b, sizeof(hi_f));
    const float drop_frac = static_cast<float>(bin_cnt - tie_budget) / static_cast<float>(bin_cnt);
    return lo_f + drop_frac * (hi_f - lo_f);
}

struct TensorEntry {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off0 = 0;
    uint64_t off1 = 0;
};

// Minimal JSON parser tailored to safetensors header object:
// { "__metadata__": {...}, "name": {"dtype":"F32","shape":[...],"data_offsets":[a,b]}, ... }
void skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
}
std::string parse_str(const std::string& s, size_t& i) {
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '"') throw std::runtime_error("KVQSA safetensors: expected string");
    ++i;
    std::string out;
    while (i < s.size() && s[i] != '"') {
        if (s[i] == '\\' && i + 1 < s.size()) { ++i; out.push_back(s[i++]); }
        else out.push_back(s[i++]);
    }
    if (i >= s.size()) throw std::runtime_error("KVQSA safetensors: unterminated string");
    ++i;
    return out;
}
void skip_value(const std::string& s, size_t& i) {
    skip_ws(s, i);
    if (i >= s.size()) return;
    if (s[i] == '"') { (void)parse_str(s, i); return; }
    if (s[i] == '{') {
        ++i; int depth = 1;
        while (i < s.size() && depth > 0) {
            if (s[i] == '"') (void)parse_str(s, i);
            else if (s[i] == '{') { ++depth; ++i; }
            else if (s[i] == '}') { --depth; ++i; }
            else ++i;
        }
        return;
    }
    if (s[i] == '[') {
        ++i; int depth = 1;
        while (i < s.size() && depth > 0) {
            if (s[i] == '"') (void)parse_str(s, i);
            else if (s[i] == '[') { ++depth; ++i; }
            else if (s[i] == ']') { --depth; ++i; }
            else ++i;
        }
        return;
    }
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;
}
uint64_t parse_u64(const std::string& s, size_t& i) {
    skip_ws(s, i);
    uint64_t v = 0;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
        v = v * 10u + static_cast<uint64_t>(s[i++] - '0');
    }
    return v;
}

std::unordered_map<std::string, TensorEntry> parse_st_header(const std::string& hdr) {
    std::unordered_map<std::string, TensorEntry> out;
    size_t i = 0;
    skip_ws(hdr, i);
    if (i >= hdr.size() || hdr[i] != '{') throw std::runtime_error("KVQSA safetensors: invalid header");
    ++i;
    while (i < hdr.size()) {
        skip_ws(hdr, i);
        if (i < hdr.size() && hdr[i] == '}') break;
        std::string key = parse_str(hdr, i);
        skip_ws(hdr, i);
        if (i < hdr.size() && hdr[i] == ':') ++i;
        if (key == "__metadata__") {
            skip_value(hdr, i);
        } else {
            TensorEntry e;
            skip_ws(hdr, i);
            if (i >= hdr.size() || hdr[i] != '{') throw std::runtime_error("KVQSA safetensors: expected obj");
            ++i;
            while (i < hdr.size()) {
                skip_ws(hdr, i);
                if (i < hdr.size() && hdr[i] == '}') { ++i; break; }
                std::string fk = parse_str(hdr, i);
                skip_ws(hdr, i);
                if (i < hdr.size() && hdr[i] == ':') ++i;
                if (fk == "dtype") {
                    e.dtype = parse_str(hdr, i);
                } else if (fk == "shape") {
                    skip_ws(hdr, i); if (hdr[i] == '[') ++i;
                    while (i < hdr.size()) {
                        skip_ws(hdr, i);
                        if (hdr[i] == ']') { ++i; break; }
                        e.shape.push_back(static_cast<int64_t>(parse_u64(hdr, i)));
                        skip_ws(hdr, i);
                        if (i < hdr.size() && hdr[i] == ',') ++i;
                    }
                } else if (fk == "data_offsets") {
                    skip_ws(hdr, i); if (hdr[i] == '[') ++i;
                    e.off0 = parse_u64(hdr, i);
                    skip_ws(hdr, i); if (hdr[i] == ',') ++i;
                    e.off1 = parse_u64(hdr, i);
                    skip_ws(hdr, i); if (hdr[i] == ']') ++i;
                } else {
                    skip_value(hdr, i);
                }
                skip_ws(hdr, i);
                if (i < hdr.size() && hdr[i] == ',') ++i;
            }
            out.emplace(std::move(key), std::move(e));
        }
        skip_ws(hdr, i);
        if (i < hdr.size() && hdr[i] == ',') ++i;
    }
    return out;
}

std::vector<float> read_f32_tensor(std::ifstream& ifs, uint64_t data_base,
                                   const TensorEntry& e, const std::string& name,
                                   const std::vector<int64_t>& expect_shape) {
    if (e.dtype != "F32") throw std::runtime_error("KVQSA: expected F32 for " + name);
    if (e.shape != expect_shape) throw std::runtime_error("KVQSA: shape mismatch for " + name);
    size_t elems = 1;
    for (int64_t d : expect_shape) elems *= static_cast<size_t>(d);
    const size_t bytes = elems * sizeof(float);
    if (e.off1 - e.off0 != bytes) throw std::runtime_error("KVQSA: byte size mismatch for " + name);
    std::vector<float> buf(elems);
    ifs.seekg(static_cast<std::streamoff>(data_base + e.off0));
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(bytes))) {
        throw std::runtime_error("KVQSA: read failed for " + name);
    }
    return buf;
}

} // namespace

MuseKvqsa13Global::SessionState::~SessionState() {
    if (!q) return;
    for (auto* p : k_blk) if (p) sycl::free(p, *q);
    for (auto* p : k_raw_ring) if (p) sycl::free(p, *q);
    if (proj_f) sycl::free(proj_f, *q);
    if (q_h) sycl::free(q_h, *q);
    if (q_h_prefill) sycl::free(q_h_prefill, *q);
    if (gather_k) sycl::free(gather_k, *q);
    if (gather_v) sycl::free(gather_v, *q);
    if (gather_ks) sycl::free(gather_ks, *q);
    if (gather_vs) sycl::free(gather_vs, *q);
    if (scores) sycl::free(scores, *q);
    if (hist) sycl::free(hist, *q);
    if (active_blocks) sycl::free(active_blocks, *q);
    if (active_count) sycl::free(active_count, *q);
    if (compact_wg_counts) sycl::free(compact_wg_counts, *q);
    if (compact_cutoff) sycl::free(compact_cutoff, *q);
    if (prof_ts) sycl::free(prof_ts, *q);
}

MuseKvqsa13Global::SessionState::SessionState(SessionState&& o) noexcept
    : max_blocks(o.max_blocks), n_global(o.n_global), max_pages(o.max_pages),
      k_blk(std::move(o.k_blk)), k_raw_ring(std::move(o.k_raw_ring)),
      proj_f(o.proj_f), proj_rows_cap(o.proj_rows_cap), q_h(o.q_h),
      q_h_prefill(o.q_h_prefill), q_h_prefill_cap(o.q_h_prefill_cap),
      gather_k(o.gather_k), gather_v(o.gather_v),
      gather_ks(o.gather_ks), gather_vs(o.gather_vs),
      gather_cap(o.gather_cap), gather_kv_heads(o.gather_kv_heads),
      scores(o.scores), hist(o.hist), active_blocks(o.active_blocks),
      active_count(o.active_count),
      compact_wg_counts(o.compact_wg_counts), compact_cutoff(o.compact_cutoff),
      prof_ts(o.prof_ts), ts_ns_per_tick(o.ts_ns_per_tick),
      active_cap(o.active_cap), q(o.q) {
    o.q = nullptr; o.proj_f = nullptr; o.q_h = nullptr; o.q_h_prefill = nullptr; o.q_h_prefill_cap = 0;
    o.gather_k = nullptr; o.gather_v = nullptr; o.gather_ks = nullptr; o.gather_vs = nullptr;
    o.gather_cap = 0; o.gather_kv_heads = 0; o.scores = nullptr;
    o.hist = nullptr; o.active_blocks = nullptr; o.active_count = nullptr;
    o.compact_wg_counts = nullptr; o.compact_cutoff = nullptr;
    o.prof_ts = nullptr; o.ts_ns_per_tick = 0.0;
}

MuseKvqsa13Global::SessionState& MuseKvqsa13Global::SessionState::operator=(SessionState&& o) noexcept {
    if (this != &o) {
        this->~SessionState();
        new (this) SessionState(std::move(o));
    }
    return *this;
}

MuseKvqsa13Global::~MuseKvqsa13Global() {
    if (!q_) return;
    for (auto* p : w_qk_) if (p) sycl::free(p, *q_);
    for (auto* p : norms_) if (p) sycl::free(p, *q_);
}

int MuseKvqsa13Global::GlobalIndex(int layer) const noexcept {
    if (layer < 0 || layer >= static_cast<int>(layer_to_global_.size())) return -1;
    return layer_to_global_[static_cast<size_t>(layer)];
}

std::unique_ptr<MuseKvqsa13Global> MuseKvqsa13Global::Load(
    sycl::queue& q,
    const std::string& path,
    int hidden_size,
    int layer_begin,
    int layer_end,
    int top_k_blocks,
    int min_sparse_pos,
    int sink_pages,
    int recent_pages) {
    if (path.empty()) return nullptr;
    std::filesystem::path fp(path);
    if (std::filesystem::is_directory(fp)) {
        fp /= "muse_kvqsa_13global.safetensors";
    }
    std::ifstream ifs(fp, std::ios::binary);
    if (!ifs) throw std::runtime_error("KVQSA: cannot open " + fp.string());
    uint64_t hdr_len = 0;
    ifs.read(reinterpret_cast<char*>(&hdr_len), 8);
    if (hdr_len == 0 || hdr_len > (64ull << 20)) {
        throw std::runtime_error("KVQSA: invalid safetensors header length");
    }
    std::string hdr_str(hdr_len, '\0');
    ifs.read(hdr_str.data(), static_cast<std::streamsize>(hdr_len));
    const uint64_t data_base = 8u + hdr_len;
    const auto entries = parse_st_header(hdr_str);

    std::unique_ptr<MuseKvqsa13Global> self(new MuseKvqsa13Global());
    self->q_ = &q;
    self->hidden_ = hidden_size;
    self->layer_begin_ = layer_begin;
    self->layer_end_ = layer_end;
    self->top_k_blocks_ = std::clamp(top_k_blocks, 16, 8192);
    self->min_sparse_pos_ = std::max(512, min_sparse_pos);
    self->sink_pages_ = std::max(0, sink_pages);
    self->recent_pages_ = std::max(0, recent_pages);
    self->layer_to_global_.assign(52, -1);

    size_t vram = 0;
    for (int l : kMuseGlobalLayers) {
        if (l < layer_begin || l >= layer_end) continue;
        const int gi = self->n_global_++;
        self->layer_to_global_[static_cast<size_t>(l)] = gi;

        const std::string pfx = "model.language_model.layers." + std::to_string(l) +
                                ".self_attn._qsa_indexer.";
        auto get_e = [&](const std::string& suf) -> const TensorEntry& {
            auto it = entries.find(pfx + suf);
            if (it == entries.end()) throw std::runtime_error("KVQSA: missing tensor " + pfx + suf);
            return it->second;
        };
        auto qp = read_f32_tensor(ifs, data_base, get_e("q_proj.weight"), pfx + "q_proj.weight", {kProjQDim, hidden_size});
        auto kp = read_f32_tensor(ifs, data_base, get_e("k_proj.weight"), pfx + "k_proj.weight", {kProjKDim, hidden_size});
        auto qn = read_f32_tensor(ifs, data_base, get_e("q_norm"), pfx + "q_norm", {kDim});
        auto kn = read_f32_tensor(ifs, data_base, get_e("k_norm"), pfx + "k_norm", {kDim});
        auto bn = read_f32_tensor(ifs, data_base, get_e("k_block_norm"), pfx + "k_block_norm", {kDim});

        std::vector<bf16> w_qk_host(static_cast<size_t>(kProjQKDim) * static_cast<size_t>(hidden_size));
        for (size_t i = 0; i < qp.size(); ++i) w_qk_host[i] = bf16(qp[i]);
        for (size_t i = 0; i < kp.size(); ++i) w_qk_host[qp.size() + i] = bf16(kp[i]);

        bf16* w_dev = sycl::malloc_device<bf16>(w_qk_host.size(), q);
        float* n_dev = sycl::malloc_device<float>(3 * kDim, q);
        if (!w_dev || !n_dev) throw std::runtime_error("KVQSA: device alloc failed");
        q.memcpy(w_dev, w_qk_host.data(), w_qk_host.size() * sizeof(bf16));
        q.memcpy(n_dev + 0 * kDim, qn.data(), kDim * sizeof(float));
        q.memcpy(n_dev + 1 * kDim, kn.data(), kDim * sizeof(float));
        q.memcpy(n_dev + 2 * kDim, bn.data(), kDim * sizeof(float));
        q.wait();
        self->w_qk_.push_back(w_dev);
        self->norms_.push_back(n_dev);
        vram += w_qk_host.size() * sizeof(bf16) + 3 * kDim * sizeof(float);
    }
    self->weight_vram_bytes_ = vram;
    AILA_LOG_INFO("[KVQSA-13Global] Loaded %d global layers in [%d,%d) from %s (top_k=%d min_pos=%d sink_p=%d recent_p=%d vram=%.1f MiB)",
                  self->n_global_, layer_begin, layer_end, fp.string().c_str(),
                  self->top_k_blocks_, self->min_sparse_pos_,
                  self->sink_pages_, self->recent_pages_,
                  static_cast<double>(vram) / (1024.0 * 1024.0));
    return self;
}

std::unique_ptr<MuseKvqsa13Global::SessionState> MuseKvqsa13Global::CreateSessionState(
    sycl::queue& q, int max_seq_len) const {
    auto st = std::make_unique<SessionState>();
    st->q = &q;
    st->n_global = n_global_;
    st->max_blocks = (max_seq_len + kBlockSize - 1) / kBlockSize + 4;
    st->max_pages = (max_seq_len + kPageSize - 1) / kPageSize + 2;
    st->proj_rows_cap = 1024;
    st->active_cap = top_k_blocks_ + (sink_pages_ + recent_pages_) * (kPageSize / kBlockSize) + 128;

    st->k_blk.resize(static_cast<size_t>(n_global_), nullptr);
    st->k_raw_ring.resize(static_cast<size_t>(n_global_), nullptr);
    for (int gi = 0; gi < n_global_; ++gi) {
        st->k_blk[static_cast<size_t>(gi)] =
            sycl::malloc_device<sycl::half>(static_cast<size_t>(st->max_blocks) * kDim, q);
        st->k_raw_ring[static_cast<size_t>(gi)] =
            sycl::malloc_device<float>(static_cast<size_t>(kRawRing) * kDim, q);
        q.memset(st->k_raw_ring[static_cast<size_t>(gi)], 0, static_cast<size_t>(kRawRing) * kDim * sizeof(float));
    }
    st->proj_f = sycl::malloc_device<float>(static_cast<size_t>(st->proj_rows_cap) * kProjQKDim, q);
    st->q_h = sycl::malloc_device<sycl::half>(16 * kHeads * kDim, q);
    st->scores = sycl::malloc_device<float>(static_cast<size_t>(st->max_blocks), q);
    st->hist = sycl::malloc_device<uint32_t>(kHistBins, q);
    q.memset(st->hist, 0, kHistBins * sizeof(uint32_t));
    st->active_blocks = sycl::malloc_device<int32_t>(static_cast<size_t>(st->active_cap), q);
    st->active_count = sycl::malloc_device<int32_t>(1, q);
    st->compact_wg_counts = sycl::malloc_device<uint32_t>(kCompactWgs, q);
    st->compact_cutoff = sycl::malloc_device<float>(1, q);
    if (kvqsa_prof_enabled() && n_global_ > 0) {
        st->prof_ts = sycl::malloc_host<uint64_t>(static_cast<size_t>(n_global_) * 7u, q);
        if (st->prof_ts) std::memset(st->prof_ts, 0, static_cast<size_t>(n_global_) * 7u * sizeof(uint64_t));
        try {
            auto zdev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_device());
            ze_device_properties_t props{ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES};
            if (zeDeviceGetProperties(zdev, &props) == ZE_RESULT_SUCCESS && props.timerResolution > 0) {
                st->ts_ns_per_tick = (props.timerResolution > 1000000ULL)
                    ? (1e9 / static_cast<double>(props.timerResolution))
                    : static_cast<double>(props.timerResolution);
            }
        } catch (...) {}
    }
    q.wait();
    return st;
}

void MuseKvqsa13Global::PrefillKeys(sycl::queue& q, SessionState& st, int gi,
                                    int start_pos, int rows, const bf16* normed_x) {
    if (gi < 0 || gi >= n_global_ || rows <= 0) return;
    if (rows > st.proj_rows_cap) {
        q.wait();
        if (st.proj_f) sycl::free(st.proj_f, q);
        st.proj_rows_cap = rows;
        st.proj_f = sycl::malloc_device<float>(static_cast<size_t>(rows) * kProjQKDim, q);
    }
    const bf16* wk = w_qk_[static_cast<size_t>(gi)] + static_cast<size_t>(kProjQDim) * static_cast<size_t>(hidden_);
    const float* k_norm = norms_[static_cast<size_t>(gi)] + kDim;
    const float* b_norm = norms_[static_cast<size_t>(gi)] + 2 * kDim;
    float* proj_k = st.proj_f;
    float* k_ring = st.k_raw_ring[static_cast<size_t>(gi)];
    sycl::half* k_blk = st.k_blk[static_cast<size_t>(gi)];
    const int H = hidden_;
    const float eps = eps_;
    const int max_b = st.max_blocks;

    // 1. C12-2e: Coalesced vec8 2x2-tiled proj_k[r, d] = sum_h normed_x[r, h] * wk[d, h] -> FP32.
    //    WG = 8 SGs (128 threads), each SG computes 2 rows x 2 output channels (4 accs -> 0 spills)
    //    so all 8 SGs share the same 2 normed_x rows in L1 cache.
    if ((H & 7) == 0 && (kDim & 15) == 0) {
        const int n8 = H >> 3;
        const int n_row_tiles = (rows + 1) / 2;
        const int n_col_tiles = kDim / 16;
        q.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(n_row_tiles) * static_cast<size_t>(n_col_tiles) * 128u, 128u),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const int wg = static_cast<int>(it.get_group(0));
                const int sg_id = static_cast<int>(it.get_sub_group().get_group_linear_id()); // 0..7
                const int lane = static_cast<int>(it.get_sub_group().get_local_linear_id());  // 0..15
                const int ct = wg % n_col_tiles;
                const int rt = wg / n_col_tiles;
                const int r0 = rt * 2;
                const int d0 = ct * 16 + sg_id * 2;
                const bool has_r1 = (r0 + 1 < rows);

                const bf16* x0 = normed_x + static_cast<size_t>(r0) * static_cast<size_t>(H);
                const bf16* x1 = normed_x + static_cast<size_t>(r0 + (has_r1 ? 1 : 0)) * static_cast<size_t>(H);
                const bf16* w0 = wk + static_cast<size_t>(d0) * static_cast<size_t>(H);
                const bf16* w1 = wk + static_cast<size_t>(d0 + 1) * static_cast<size_t>(H);

                float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
                using v8 = sycl::vec<bf16, 8>;
                for (int i = lane; i < n8; i += 16) {
                    const int off = i * 8;
                    const v8 xv0 = *reinterpret_cast<const v8*>(x0 + off);
                    const v8 xv1 = *reinterpret_cast<const v8*>(x1 + off);
                    const v8 wv0 = *reinterpret_cast<const v8*>(w0 + off);
                    const v8 wv1 = *reinterpret_cast<const v8*>(w1 + off);
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const float xf0 = float(xv0[e]), xf1 = float(xv1[e]);
                        const float wf0 = float(wv0[e]), wf1 = float(wv1[e]);
                        a00 = sycl::fma(xf0, wf0, a00);
                        a01 = sycl::fma(xf0, wf1, a01);
                        a10 = sycl::fma(xf1, wf0, a10);
                        a11 = sycl::fma(xf1, wf1, a11);
                    }
                }
                const auto sg = it.get_sub_group();
                a00 = sycl::reduce_over_group(sg, a00, sycl::plus<float>{});
                a01 = sycl::reduce_over_group(sg, a01, sycl::plus<float>{});
                a10 = sycl::reduce_over_group(sg, a10, sycl::plus<float>{});
                a11 = sycl::reduce_over_group(sg, a11, sycl::plus<float>{});
                if (lane == 0) {
                    proj_k[static_cast<size_t>(r0) * kDim + d0 + 0] = a00;
                    proj_k[static_cast<size_t>(r0) * kDim + d0 + 1] = a01;
                    if (has_r1) {
                        proj_k[static_cast<size_t>(r0 + 1) * kDim + d0 + 0] = a10;
                        proj_k[static_cast<size_t>(r0 + 1) * kDim + d0 + 1] = a11;
                    }
                }
            });
    } else {
        q.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(rows) * kDim * 16u, 16u),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const int gid = static_cast<int>(it.get_group(0));
                const int r = gid / kDim;
                const int d = gid % kDim;
                const int lane = static_cast<int>(it.get_local_id(0));
                const bf16* xr = normed_x + static_cast<size_t>(r) * static_cast<size_t>(H);
                const bf16* wd = wk + static_cast<size_t>(d) * static_cast<size_t>(H);
                float acc = 0.0f;
                for (int h = lane; h < H; h += 16) acc += float(xr[h]) * float(wd[h]);
                acc = sycl::reduce_over_group(it.get_sub_group(), acc, sycl::plus<float>());
                if (lane == 0) proj_k[static_cast<size_t>(r) * kDim + d] = acc;
            });
    }

    // 2. RMSNorm proj_k with k_norm (1 SG=16 per row)
    q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(rows) * 16u, 16u),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int r = static_cast<int>(it.get_group(0));
            const int lane = static_cast<int>(it.get_local_id(0));
            float* row = proj_k + static_cast<size_t>(r) * kDim;
            float v[8], ss = 0.0f;
            for (int i = 0; i < 8; ++i) { v[i] = row[lane + i * 16]; ss += v[i] * v[i]; }
            const float inv = sycl::rsqrt(sycl::reduce_over_group(it.get_sub_group(), ss, sycl::plus<float>()) / float(kDim) + eps);
            for (int i = 0; i < 8; ++i) {
                const int d = lane + i * 16;
                row[d] = (v[i] * inv) * k_norm[d];
            }
        });

    // 3. Mean-pool & RMSNorm (k_block_norm) closed 4-token blocks into k_blk
    const int b_first = start_pos / kBlockSize;
    const int b_last = (start_pos + rows) / kBlockSize;
    const int n_closed = std::max(0, b_last - b_first);
    if (n_closed > 0) {
        q.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(n_closed) * 16u, 16u),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const int b = b_first + static_cast<int>(it.get_group(0));
                if (b < 0 || b >= max_b) return;
                const int lane = static_cast<int>(it.get_local_id(0));
                float m[8]{};
                for (int o = 0; o < kBlockSize; ++o) {
                    const int t = b * kBlockSize + o;
                    const float* src = (t >= start_pos)
                        ? (proj_k + static_cast<size_t>(t - start_pos) * kDim)
                        : (k_ring + static_cast<size_t>(t & (kRawRing - 1)) * kDim);
                    for (int i = 0; i < 8; ++i) m[i] += src[lane + i * 16];
                }
                float ss = 0.0f;
                for (int i = 0; i < 8; ++i) { m[i] *= 0.25f; ss += m[i] * m[i]; }
                const float inv = sycl::rsqrt(sycl::reduce_over_group(it.get_sub_group(), ss, sycl::plus<float>()) / float(kDim) + eps);
                sycl::half* dst = k_blk + static_cast<size_t>(b) * kDim;
                for (int i = 0; i < 8; ++i) {
                    const int d = lane + i * 16;
                    dst[d] = static_cast<sycl::half>((m[i] * inv) * b_norm[d]);
                }
            });
    }

    // 4. Write tail (up to kRawRing) normed K rows into k_raw_ring
    const int n_keep = std::min(rows, kRawRing);
    const int r_beg = rows - n_keep;
    q.parallel_for(
        sycl::range<1>(static_cast<size_t>(n_keep) * kDim),
        [=](sycl::id<1> idx) {
            const int i = static_cast<int>(idx[0]);
            const int rr = i / kDim;
            const int d = i % kDim;
            const int r = r_beg + rr;
            const int t = start_pos + r;
            k_ring[static_cast<size_t>(t & (kRawRing - 1)) * kDim + d] = proj_k[static_cast<size_t>(r) * kDim + d];
        });
}

bool MuseKvqsa13Global::DecodeUpdateAndSelect(sycl::queue& q, SessionState& st, int gi,
                                              int pos, const bf16* normed_x,
                                              int* out_num_cand_blocks) {
    if (gi < 0 || gi >= n_global_) return false;
    const bf16* wqk = w_qk_[static_cast<size_t>(gi)];
    const float* q_norm = norms_[static_cast<size_t>(gi)];
    const float* k_norm = q_norm + kDim;
    const float* b_norm = q_norm + 2 * kDim;
    float* proj = st.proj_f;
    sycl::half* q_h = st.q_h;
    float* k_ring = st.k_raw_ring[static_cast<size_t>(gi)];
    sycl::half* k_blk = st.k_blk[static_cast<size_t>(gi)];
    const int H = hidden_;
    const float eps = eps_;
    const int max_b = st.max_blocks;

    // 1. Project [Q(512) | K(128)] for 1 decode row (640 SGs of 16)
    q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(kProjQKDim) * 16u, 16u),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int o = static_cast<int>(it.get_group(0));
            const int lane = static_cast<int>(it.get_local_id(0));
            const bf16* wo = wqk + static_cast<size_t>(o) * static_cast<size_t>(H);
            float acc = 0.0f;
            for (int h = lane; h < H; h += 16) acc += float(normed_x[h]) * float(wo[h]);
            acc = sycl::reduce_over_group(it.get_sub_group(), acc, sycl::plus<float>());
            if (lane == 0) proj[o] = acc;
        });

    // 2. RMSNorm 4 Q heads + 1 K head, write K to seam ring, close block if (pos&3)==3
    q.parallel_for(
        sycl::nd_range<1>(5u * 16u, 16u),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int h = static_cast<int>(it.get_group(0));
            const int lane = static_cast<int>(it.get_local_id(0));
            const float* src = proj + h * kDim;
            float v[8], ss = 0.0f;
            for (int i = 0; i < 8; ++i) { v[i] = src[lane + i * 16]; ss += v[i] * v[i]; }
            const float inv = sycl::rsqrt(sycl::reduce_over_group(it.get_sub_group(), ss, sycl::plus<float>()) / float(kDim) + eps);
            if (h < kHeads) {
                sycl::half* dst = q_h + h * kDim;
                for (int i = 0; i < 8; ++i) {
                    const int d = lane + i * 16;
                    dst[d] = static_cast<sycl::half>((v[i] * inv) * q_norm[d]);
                }
            } else {
                float* rdst = k_ring + static_cast<size_t>(pos & (kRawRing - 1)) * kDim;
                for (int i = 0; i < 8; ++i) {
                    const int d = lane + i * 16;
                    rdst[d] = (v[i] * inv) * k_norm[d];
                }
            }
        });

    if ((pos & (kBlockSize - 1)) == (kBlockSize - 1)) {
        const int b = pos / kBlockSize;
        if (b >= 0 && b < max_b) {
            q.parallel_for(
                sycl::nd_range<1>(16u, 16u),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    const int lane = static_cast<int>(it.get_local_id(0));
                    float m[8]{};
                    for (int o = 0; o < kBlockSize; ++o) {
                        const int t = b * kBlockSize + o;
                        const float* src = k_ring + static_cast<size_t>(t & (kRawRing - 1)) * kDim;
                        for (int i = 0; i < 8; ++i) m[i] += src[lane + i * 16];
                    }
                    float ss = 0.0f;
                    for (int i = 0; i < 8; ++i) { m[i] *= 0.25f; ss += m[i] * m[i]; }
                    const float inv = sycl::rsqrt(sycl::reduce_over_group(it.get_sub_group(), ss, sycl::plus<float>()) / float(kDim) + eps);
                    sycl::half* dst = k_blk + static_cast<size_t>(b) * kDim;
                    for (int i = 0; i < 8; ++i) {
                        const int d = lane + i * 16;
                        dst[d] = static_cast<sycl::half>((m[i] * inv) * b_norm[d]);
                    }
                });
        }
    }

    if (pos < min_sparse_pos_) return false;
    const int seam_page = (pos + 1) / kPageSize;
    const int sk = std::min(sink_pages_, seam_page);
    const int rc = std::max(sk, seam_page - recent_pages_);
    const int b_lo = sk * (kPageSize / kBlockSize);
    const int b_hi = std::min(max_b, rc * (kPageSize / kBlockSize));
    const int n_cand = b_hi - b_lo;
    if (out_num_cand_blocks) *out_num_cand_blocks = n_cand;
    if (n_cand <= top_k_blocks_) return false;

    float* scores = st.scores;
    uint32_t* hist = st.hist;
    int32_t* active_blocks = st.active_blocks;
    int32_t* active_count = st.active_count;
    const int top_k = top_k_blocks_;
    const int active_cap = st.active_cap;

    q.memset(hist, 0, kHistBins * sizeof(uint32_t));

    // 3. Score candidate blocks [b_lo, b_hi) + 1024-bin histogram (32 WGs x 256 threads = 512 SGs)
    constexpr int kWgThreads = 256;
    constexpr int kSgsPerWg = kWgThreads / 16;
    constexpr int kWgs = 32;
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<uint32_t, 1> wg_hist(kHistBins, cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(kWgs * kWgThreads, kWgThreads),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const int lid = static_cast<int>(it.get_local_id(0));
                const int wg = static_cast<int>(it.get_group(0));
                for (int i = lid; i < kHistBins; i += kWgThreads) wg_hist[i] = 0u;
                sycl::group_barrier(it.get_group());

                const int sg_id = wg * kSgsPerWg + (lid >> 4);
                const int tot_sg = kWgs * kSgsPerWg;
                const int lane = lid & 15;
                auto sg = it.get_sub_group();

                float q0[8], q1[8], q2[8], q3[8];
                for (int i = 0; i < 8; ++i) {
                    const int d = lane + i * 16;
                    q0[i] = static_cast<float>(q_h[0 * kDim + d]);
                    q1[i] = static_cast<float>(q_h[1 * kDim + d]);
                    q2[i] = static_cast<float>(q_h[2 * kDim + d]);
                    q3[i] = static_cast<float>(q_h[3 * kDim + d]);
                }
                for (int b = b_lo + sg_id; b < b_hi; b += tot_sg) {
                    const sycl::half* kb = k_blk + static_cast<size_t>(b) * kDim;
                    float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    for (int i = 0; i < 8; ++i) {
                        const float kv = static_cast<float>(kb[lane + i * 16]);
                        d0 += q0[i] * kv; d1 += q1[i] * kv;
                        d2 += q2[i] * kv; d3 += q3[i] * kv;
                    }
                    d0 = sycl::reduce_over_group(sg, d0, sycl::plus<float>());
                    d1 = sycl::reduce_over_group(sg, d1, sycl::plus<float>());
                    d2 = sycl::reduce_over_group(sg, d2, sycl::plus<float>());
                    d3 = sycl::reduce_over_group(sg, d3, sycl::plus<float>());
                    if (lane == 0) {
                        const float sc = sycl::fmax(0.0f, d0) + sycl::fmax(0.0f, d1) +
                                         sycl::fmax(0.0f, d2) + sycl::fmax(0.0f, d3);
                        scores[b] = sc;
                        const uint32_t bin = qsa_score_bin(sc);
                        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                         sycl::memory_scope::work_group,
                                         sycl::access::address_space::local_space>(wg_hist[bin]).fetch_add(1u);
                    }
                }
                sycl::group_barrier(it.get_group());
                for (int i = lid; i < kHistBins; i += kWgThreads) {
                    const uint32_t c = wg_hist[i];
                    if (c > 0u) {
                        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                         sycl::memory_scope::device,
                                         sycl::access::address_space::global_space>(hist[i]).fetch_add(c);
                    }
                }
            });
    });

    // 4. Compact pinned sink + top-K middle + pinned recent + tail-page blocks
    const int n_full_blocks_to_seam = seam_page * (kPageSize / kBlockSize);
    const int total_full_blocks = (pos + 1) / kBlockSize;
    q.single_task([=]() {
        const float cutoff = qsa_hist_cutoff(hist, top_k);
        int out_n = 0;
        for (int b = 0; b < b_lo && out_n < active_cap; ++b) active_blocks[out_n++] = b;
        int picked = 0;
        for (int b = b_lo; b < b_hi && picked < top_k && out_n < active_cap; ++b) {
            if (scores[b] >= cutoff) {
                active_blocks[out_n++] = b;
                ++picked;
            }
        }
        for (int b = b_hi; b < n_full_blocks_to_seam && out_n < active_cap; ++b) active_blocks[out_n++] = b;
        for (int b = n_full_blocks_to_seam; b < total_full_blocks && out_n < active_cap; ++b) active_blocks[out_n++] = b;
        *active_count = out_n;
    });
    return true;
}

bool MuseKvqsa13Global::SparseAttentionDecodeInt8D128(
    sycl::queue& q,
    const SessionState& st,
    const bf16* q_ptr,
    const int8_t* k_i8,
    const int8_t* v_i8,
    const float* k_scale,
    const float* v_scale,
    const bf16* gate_ptr,
    bf16* out_ptr,
    int pos,
    int num_heads,
    int num_kv_heads,
    int cache_rows) const {
    if (num_heads != num_kv_heads * 16) return false;
    const int32_t* active_blocks = st.active_blocks;
    const int32_t* active_count = st.active_count;
    const int tail_start = ((pos + 1) / kBlockSize) * kBlockSize;
    const int tail_end = pos + 1;
    const float scale_log2e = (1.0f / std::sqrt(128.0f)) * kLog2e;

    // 1 WG = 16 SGs (16 Q heads sharing 1 KV head), 1 SG = 16 lanes (8 dims/lane)
    q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(num_kv_heads) * 256u, 256u),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int kv_h = static_cast<int>(it.get_group(0));
            const auto sg = it.get_sub_group();
            const int sg_id = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int head = kv_h * 16 + sg_id;
            const int d_base = lane * 8;

            const size_t q_off = static_cast<size_t>(head) * kDim + d_base;
            float qf[8], acc[8]{};
            for (int e = 0; e < 8; ++e) qf[e] = static_cast<float>(q_ptr[q_off + e]) * scale_log2e;

            const size_t kv_base = static_cast<size_t>(kv_h) * static_cast<size_t>(cache_rows);
            const int8_t* k_h = k_i8 + kv_base * kDim + d_base;
            const int8_t* v_h = v_i8 + kv_base * kDim + d_base;
            const float* ks_h = k_scale + kv_base;
            const float* vs_h = v_scale + kv_base;

            float m = -1.0e30f;
            float l = 0.0f;

            auto visit_tok = [&](int t) {
                const size_t toff = static_cast<size_t>(t) * kDim;
                const float ks = ks_h[t];
                const float vs = vs_h[t];
                float dot = 0.0f;
                for (int e = 0; e < 8; ++e) dot += qf[e] * static_cast<float>(k_h[toff + e]);
                dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * ks;
                const float new_m = sycl::fmax(m, dot);
                const float alpha = sycl::native::exp2(m - new_m);
                const float p = sycl::native::exp2(dot - new_m);
                l = l * alpha + p;
                const float pv = p * vs;
                for (int e = 0; e < 8; ++e) acc[e] = acc[e] * alpha + pv * static_cast<float>(v_h[toff + e]);
                m = new_m;
            };

            const int nb = *active_count;
            for (int i = 0; i < nb; ++i) {
                const int b0 = active_blocks[i] * kBlockSize;
                for (int o = 0; o < kBlockSize; ++o) visit_tok(b0 + o);
            }
            for (int t = tail_start; t < tail_end; ++t) visit_tok(t);

            const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
            for (int e = 0; e < 8; ++e) {
                float ov = acc[e] * inv_l;
                if (gate_ptr) {
                    const float g = static_cast<float>(gate_ptr[q_off + e]);
                    ov *= 1.0f / (1.0f + sycl::native::exp2(-g * kLog2e));
                }
                out_ptr[q_off + e] = bf16(ov);
            }
        });
    return true;
}

// =========================================================================
// C12-2c v3: Sparse KVQSA Prefill Attention (O(T) global attn for >=16K)
// =========================================================================
bool MuseKvqsa13Global::PrefillSparseAttentionInt8D128(
    sycl::queue& q,
    SessionState& st,
    int gi,
    const bf16* normed_x,
    const bf16* q_ptr,
    const int8_t* k_i8,
    const int8_t* v_i8,
    const float* k_scale,
    const float* v_scale,
    const bf16* gate_ptr,
    bf16* out_ptr,
    int rows,
    int start_pos,
    int num_heads,
    int num_kv_heads,
    int cache_rows,
    bool kv_on_host) const {
    if (gi < 0 || gi >= n_global_ || rows <= 0 || num_heads != num_kv_heads * 16) return false;
    if (start_pos < min_sparse_pos_) return false;
    const int seam_page = start_pos / kPageSize;
    const int sk = (sink_pages_ < seam_page) ? sink_pages_ : seam_page;
    const int rc = (seam_page - recent_pages_ > sk) ? (seam_page - recent_pages_) : sk;
    const int b_lo = sk * (kPageSize / kBlockSize);
    const int b_hi_raw = rc * (kPageSize / kBlockSize);
    const int b_hi = (b_hi_raw < st.max_blocks) ? b_hi_raw : st.max_blocks;
    if (b_hi - b_lo <= top_k_blocks_) return false;
    if (((reinterpret_cast<std::uintptr_t>(q_ptr) |
          reinterpret_cast<std::uintptr_t>(k_i8) |
          reinterpret_cast<std::uintptr_t>(v_i8) |
          reinterpret_cast<std::uintptr_t>(out_ptr)) & 15u) != 0) {
        return false;
    }

    if (rows > st.proj_rows_cap) {
        q.wait();
        if (st.proj_f) sycl::free(st.proj_f, q);
        st.proj_rows_cap = rows;
        st.proj_f = sycl::malloc_device<float>(static_cast<size_t>(rows) * kProjQKDim, q);
    }
    if (rows > st.q_h_prefill_cap) {
        q.wait();
        if (st.q_h_prefill) sycl::free(st.q_h_prefill, q);
        st.q_h_prefill_cap = rows;
        st.q_h_prefill = sycl::malloc_device<sycl::half>(static_cast<size_t>(rows) * kHeads * kDim, q);
    }

    const bf16* wq = w_qk_[static_cast<size_t>(gi)];
    const float* q_norm = norms_[static_cast<size_t>(gi)];
    float* proj_q = st.proj_f;
    sycl::half* q_hp = st.q_h_prefill;
    const sycl::half* k_blk = st.k_blk[static_cast<size_t>(gi)];
    float* scores = st.scores;
    uint32_t* hist = st.hist;
    int32_t* active_blocks = st.active_blocks;
    int32_t* active_count = st.active_count;
    const int H = hidden_;
    const float eps = eps_;
    const int top_k = top_k_blocks_;
    const int active_cap = st.active_cap;
    const int kSubRows = kvqsa_prefill_subrows();
    const bool fast_compact = kvqsa_fast_compact_enabled() && st.compact_wg_counts && st.compact_cutoff;
    const bool prof_pf = kvqsa_prof_enabled();
    double prof_score_ms = 0.0, prof_compact_ms = 0.0, prof_attn_ms = 0.0;
    const int max_recent_tail = recent_pages_ * kPageSize + rows + kBlockSize;
    const int need_gather = kv_on_host ? (active_cap * kBlockSize + max_recent_tail) : 0;
    if (kv_on_host && (st.gather_cap < need_gather || st.gather_kv_heads != num_kv_heads)) {
        q.wait();
        if (st.gather_k) sycl::free(st.gather_k, q);
        if (st.gather_v) sycl::free(st.gather_v, q);
        if (st.gather_ks) sycl::free(st.gather_ks, q);
        if (st.gather_vs) sycl::free(st.gather_vs, q);
        const int gcap = ((need_gather + 511) / 512) * 512;
        st.gather_k = sycl::malloc_device<int8_t>(static_cast<size_t>(num_kv_heads) * gcap * kDim, q);
        st.gather_v = sycl::malloc_device<int8_t>(static_cast<size_t>(num_kv_heads) * gcap * kDim, q);
        st.gather_ks = sycl::malloc_device<float>(static_cast<size_t>(num_kv_heads) * gcap, q);
        st.gather_vs = sycl::malloc_device<float>(static_cast<size_t>(num_kv_heads) * gcap, q);
        st.gather_cap = gcap;
        st.gather_kv_heads = num_kv_heads;
    }

    // 1. Project Q[rows, 512] with 2x2 vec8 tiled kernel (0 spills, L1 normed_x reuse).
    if ((H & 7) == 0 && (kProjQDim & 15) == 0) {
        const int n8 = H >> 3;
        const int n_row_tiles = (rows + 1) / 2;
        const int n_col_tiles = kProjQDim / 16;
        q.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(n_row_tiles) * static_cast<size_t>(n_col_tiles) * 128u, 128u),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const int wg = static_cast<int>(it.get_group(0));
                const int sg_id = static_cast<int>(it.get_sub_group().get_group_linear_id());
                const int lane = static_cast<int>(it.get_sub_group().get_local_linear_id());
                const int ct = wg % n_col_tiles;
                const int rt = wg / n_col_tiles;
                const int r0 = rt * 2;
                const int d0 = ct * 16 + sg_id * 2;
                const bool has_r1 = (r0 + 1 < rows);
                const bf16* x0 = normed_x + static_cast<size_t>(r0) * static_cast<size_t>(H);
                const bf16* x1 = normed_x + static_cast<size_t>(r0 + (has_r1 ? 1 : 0)) * static_cast<size_t>(H);
                const bf16* w0 = wq + static_cast<size_t>(d0) * static_cast<size_t>(H);
                const bf16* w1 = wq + static_cast<size_t>(d0 + 1) * static_cast<size_t>(H);
                float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
                using v8 = sycl::vec<bf16, 8>;
                for (int i = lane; i < n8; i += 16) {
                    const int off = i * 8;
                    const v8 xv0 = *reinterpret_cast<const v8*>(x0 + off);
                    const v8 xv1 = *reinterpret_cast<const v8*>(x1 + off);
                    const v8 wv0 = *reinterpret_cast<const v8*>(w0 + off);
                    const v8 wv1 = *reinterpret_cast<const v8*>(w1 + off);
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const float xf0 = float(xv0[e]), xf1 = float(xv1[e]);
                        const float wf0 = float(wv0[e]), wf1 = float(wv1[e]);
                        a00 = sycl::fma(xf0, wf0, a00);
                        a01 = sycl::fma(xf0, wf1, a01);
                        a10 = sycl::fma(xf1, wf0, a10);
                        a11 = sycl::fma(xf1, wf1, a11);
                    }
                }
                const auto sg = it.get_sub_group();
                a00 = sycl::reduce_over_group(sg, a00, sycl::plus<float>{});
                a01 = sycl::reduce_over_group(sg, a01, sycl::plus<float>{});
                a10 = sycl::reduce_over_group(sg, a10, sycl::plus<float>{});
                a11 = sycl::reduce_over_group(sg, a11, sycl::plus<float>{});
                if (lane == 0) {
                    proj_q[static_cast<size_t>(r0) * kProjQDim + d0 + 0] = a00;
                    proj_q[static_cast<size_t>(r0) * kProjQDim + d0 + 1] = a01;
                    if (has_r1) {
                        proj_q[static_cast<size_t>(r0 + 1) * kProjQDim + d0 + 0] = a10;
                        proj_q[static_cast<size_t>(r0 + 1) * kProjQDim + d0 + 1] = a11;
                    }
                }
            });
    } else {
        return false;
    }

    // 2. RMSNorm 4 Q heads per row -> FP16 q_hp[rows, 4, 128]
    q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(rows) * kHeads * 16u, 16u),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int gid = static_cast<int>(it.get_group(0));
            const int r = gid / kHeads;
            const int h = gid % kHeads;
            const int lane = static_cast<int>(it.get_local_id(0));
            const float* src = proj_q + static_cast<size_t>(r) * kProjQDim + h * kDim;
            float v[8], ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                v[i] = src[lane + i * 16];
                ss = sycl::fma(v[i], v[i], ss);
            }
            const float inv = sycl::rsqrt(
                sycl::reduce_over_group(it.get_sub_group(), ss, sycl::plus<float>{}) * (1.0f / 128.0f) + eps);
            sycl::half* dst = q_hp + (static_cast<size_t>(r) * kHeads + h) * kDim;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = lane + i * 16;
                dst[d] = static_cast<sycl::half>((v[i] * inv) * q_norm[d]);
            }
        });

    // 3. Process in sub-chunks of 64 rows (exact page_size=64, high recall + low score_hist count).
    const int recent_tok_start = b_hi * kBlockSize;
    const float scale_log2e = (1.0f / std::sqrt(128.0f)) * kLog2e;
    int8_t* gk_ptr = st.gather_k;
    int8_t* gv_ptr = st.gather_v;
    float* gks_ptr = st.gather_ks;
    float* gvs_ptr = st.gather_vs;
    const int gcap = st.gather_cap;
    for (int r0 = 0; r0 < rows; r0 += kSubRows) {
        const int r_cnt = std::min(kSubRows, rows - r0);
        const auto tp0 = prof_pf ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        // 3a. Score candidate blocks [b_lo, b_hi) + 1024-bin histogram (128 WGs x 16 SGs).
        q.submit([&](sycl::handler& cgh) {
            auto wg_hist = sycl::local_accessor<uint32_t, 1>(kHistBins, cgh);
            cgh.parallel_for(
                sycl::nd_range<1>(128u * 256u, 256u),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    const int lid = static_cast<int>(it.get_local_id(0));
                    const int wg = static_cast<int>(it.get_group(0));
                    for (int i = lid; i < kHistBins; i += 256) wg_hist[i] = 0u;
                    sycl::group_barrier(it.get_group());
                    const int sg_id = wg * 16 + (lid >> 4);
                    const int tot_sg = 128 * 16;
                    const int lane = lid & 15;
                    auto sg = it.get_sub_group();
                    const int d0b = lane * 8;
                    const sycl::half* q_sub = q_hp + static_cast<size_t>(r0) * kHeads * kDim + d0b;

                    for (int b = b_lo + sg_id; b < b_hi; b += tot_sg) {
                        const auto kv = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(
                            k_blk + static_cast<size_t>(b) * kDim + d0b);
                        float fv[8];
#pragma unroll
                        for (int i = 0; i < 8; ++i) fv[i] = float(kv[i]);
                        float best_sc = 0.0f;
                        for (int rr = 0; rr < r_cnt; ++rr) {
                            const sycl::half* qr = q_sub + static_cast<size_t>(rr) * kHeads * kDim;
                            const auto h0 = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(qr + 0 * kDim);
                            const auto h1 = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(qr + 1 * kDim);
                            const auto h2 = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(qr + 2 * kDim);
                            const auto h3 = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(qr + 3 * kDim);
                            float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                d0 = sycl::fma(float(h0[i]), fv[i], d0);
                                d1 = sycl::fma(float(h1[i]), fv[i], d1);
                                d2 = sycl::fma(float(h2[i]), fv[i], d2);
                                d3 = sycl::fma(float(h3[i]), fv[i], d3);
                            }
                            d0 = sycl::reduce_over_group(sg, d0, sycl::plus<float>{});
                            d1 = sycl::reduce_over_group(sg, d1, sycl::plus<float>{});
                            d2 = sycl::reduce_over_group(sg, d2, sycl::plus<float>{});
                            d3 = sycl::reduce_over_group(sg, d3, sycl::plus<float>{});
                            const float sc = sycl::fmax(0.0f, d0) + sycl::fmax(0.0f, d1) +
                                             sycl::fmax(0.0f, d2) + sycl::fmax(0.0f, d3);
                            best_sc = sycl::fmax(best_sc, sc);
                        }
                        if (lane == 0) {
                            scores[b] = best_sc;
                            const uint32_t bin = qsa_score_bin(best_sc);
                            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                             sycl::memory_scope::work_group,
                                             sycl::access::address_space::local_space>(wg_hist[bin]).fetch_add(1u);
                        }
                    }
                    sycl::group_barrier(it.get_group());
                    for (int i = lid; i < kHistBins; i += 256) {
                        const uint32_t c = wg_hist[i];
                        if (c > 0u) {
                            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                             sycl::memory_scope::device,
                                             sycl::access::address_space::global_space>(hist[i]).fetch_add(c);
                        }
                    }
                });
        });

        if (prof_pf) {
            q.wait();
            prof_score_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        }
        const auto tp1 = prof_pf ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        // 3b. Parallel ordered compaction of [0, b_lo) + top_k in [b_lo, b_hi) + hist reset.
        if (fast_compact) {
            uint32_t* wg_counts = st.compact_wg_counts;
            float* cut_ptr = st.compact_cutoff;
            const int n_cand = b_hi - b_lo;
            const int slice = (((n_cand + kCompactWgs - 1) / kCompactWgs) + 255) & ~255;
            q.submit([&](sycl::handler& cgh) {
                auto s_cut = sycl::local_accessor<float, 1>(1, cgh);
                cgh.parallel_for(
                    sycl::nd_range<1>(static_cast<size_t>(kCompactWgs) * 256u, 256u),
                    [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                        auto grp = it.get_group();
                        const int wg = static_cast<int>(it.get_group(0));
                        const int lid = static_cast<int>(it.get_local_id(0));
                        if (lid == 0) {
                            const float c = qsa_hist_cutoff(hist, top_k);
                            s_cut[0] = c;
                            if (wg == 0) *cut_ptr = c;
                        }
                        if (wg == 0) {
                            for (int b = lid; b < b_lo; b += 256) {
                                if (b < active_cap) active_blocks[b] = b;
                            }
                        }
                        sycl::group_barrier(grp);
                        const float cutoff = s_cut[0];
                        const int s0 = b_lo + wg * slice;
                        const int s1 = (s0 + slice < b_hi) ? (s0 + slice) : b_hi;
                        int hits = 0;
                        for (int b = s0 + lid; b < s1; b += 256) {
                            if (scores[b] >= cutoff) ++hits;
                        }
                        const int wg_hits = sycl::reduce_over_group(grp, hits, sycl::plus<int>{});
                        if (lid == 0) wg_counts[wg] = static_cast<uint32_t>(wg_hits);
                    });
            });
            q.submit([&](sycl::handler& cgh) {
                cgh.parallel_for(
                    sycl::nd_range<1>(static_cast<size_t>(kCompactWgs) * 256u, 256u),
                    [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                        auto grp = it.get_group();
                        const int wg = static_cast<int>(it.get_group(0));
                        const int lid = static_cast<int>(it.get_local_id(0));
                        if (wg == 0) {
                            for (int i = lid; i < kHistBins; i += 256) hist[i] = 0u;
                        }
                        int base_picked = 0;
                        int tot_all = 0;
                        for (int j = 0; j < kCompactWgs; ++j) {
                            const int c = static_cast<int>(wg_counts[j]);
                            if (j < wg) base_picked += c;
                            tot_all += c;
                        }
                        const int base_sink = (b_lo < active_cap) ? b_lo : active_cap;
                        if (wg == 0 && lid == 0) {
                            const int room = active_cap - base_sink;
                            const int take = (tot_all < top_k) ? tot_all : top_k;
                            const int add = (take < room) ? take : ((room > 0) ? room : 0);
                            *active_count = base_sink + add;
                        }
                        if (base_picked >= top_k || base_sink + base_picked >= active_cap) return;
                        const float cutoff = *cut_ptr;
                        const int s0 = b_lo + wg * slice;
                        const int s1 = (s0 + slice < b_hi) ? (s0 + slice) : b_hi;
                        int cur_picked = base_picked;
                        int cur_out = base_sink + base_picked;
                        for (int b0 = s0; b0 < s1; b0 += 256) {
                            if (cur_picked >= top_k || cur_out >= active_cap) break;
                            const int b = b0 + lid;
                            const int hit = (b < s1 && scores[b] >= cutoff) ? 1 : 0;
                            const int off = sycl::exclusive_scan_over_group(grp, hit, sycl::plus<int>{});
                            const int tot = sycl::reduce_over_group(grp, hit, sycl::plus<int>{});
                            if (hit && cur_picked + off < top_k && cur_out + off < active_cap) {
                                active_blocks[cur_out + off] = b;
                            }
                            cur_picked += tot;
                            cur_out += tot;
                        }
                    });
            });
        } else {
            q.submit([&](sycl::handler& cgh) {
                auto s_state = sycl::local_accessor<int, 1>(2, cgh);
                auto s_cut = sycl::local_accessor<float, 1>(1, cgh);
                cgh.parallel_for(
                    sycl::nd_range<1>(256u, 256u),
                    [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                        auto grp = it.get_group();
                        const int lid = static_cast<int>(it.get_local_id(0));
                        if (lid == 0) {
                            s_cut[0] = qsa_hist_cutoff(hist, top_k);
                            s_state[0] = (b_lo < active_cap) ? b_lo : active_cap;
                            s_state[1] = 0;
                        }
                        for (int i = lid; i < kHistBins; i += 256) hist[i] = 0u;
                        for (int b = lid; b < b_lo; b += 256) {
                            if (b < active_cap) active_blocks[b] = b;
                        }
                        sycl::group_barrier(grp);
                        const float cutoff = s_cut[0];
                        for (int b0 = b_lo; b0 < b_hi; b0 += 256) {
                            const int cur_picked = s_state[1];
                            const int cur_out = s_state[0];
                            if (cur_picked >= top_k || cur_out >= active_cap) break;
                            const int b = b0 + lid;
                            const int hit = (b < b_hi && scores[b] >= cutoff) ? 1 : 0;
                            const int off = sycl::exclusive_scan_over_group(grp, hit, sycl::plus<int>{});
                            const int tot = sycl::reduce_over_group(grp, hit, sycl::plus<int>{});
                            if (hit && cur_picked + off < top_k && cur_out + off < active_cap) {
                                active_blocks[cur_out + off] = b;
                            }
                            if (lid == 0) {
                                const int take = (tot < (top_k - cur_picked)) ? tot : (top_k - cur_picked);
                                const int room = active_cap - cur_out;
                                const int add = (take < room) ? take : room;
                                s_state[1] = cur_picked + add;
                                s_state[0] = cur_out + add;
                            }
                            sycl::group_barrier(grp);
                        }
                        if (lid == 0) *active_count = s_state[0];
                    });
            });
        }
        if (prof_pf) {
            q.wait();
            prof_compact_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp1).count();
        }
        const auto tp2 = prof_pf ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

        // 3b2. C12-2c v4: When KV resides in Host RAM, gather selected blocks + recent/chunk tail ONCE
        //      into a tiny (~2 MiB) VRAM buffer so all 16*r_cnt query threads hit VRAM/L2 at 450 GB/s.
        const int sub_end_tok = start_pos + r0 + r_cnt; // exclusive
        const int n_recent_sub = sub_end_tok - recent_tok_start;
        if (kv_on_host) {
            const int blk_slot_cap = active_cap;
            const int tail_base_slot = blk_slot_cap * kBlockSize;
            const int n_wgs = blk_slot_cap + (n_recent_sub + kBlockSize - 1) / kBlockSize;
            q.parallel_for(
                sycl::nd_range<1>(static_cast<size_t>(n_wgs) * static_cast<size_t>(num_kv_heads) * 64u, 64u),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    const int gid = static_cast<int>(it.get_group(0));
                    const int kv_h = gid % num_kv_heads;
                    const int idx = gid / num_kv_heads;
                    const int lid = static_cast<int>(it.get_local_id(0)); // 0..63
                    const int o = lid >> 4;                               // 0..3 tokens in block
                    const int lane = lid & 15;                            // 0..15 -> 8 bytes/lane = 128 B
                    const size_t src_base = static_cast<size_t>(kv_h) * static_cast<size_t>(cache_rows);
                    const size_t dst_base = static_cast<size_t>(kv_h) * static_cast<size_t>(gcap);
                    int src_t = -1;
                    int dst_t = -1;
                    if (idx < blk_slot_cap) {
                        if (idx < *active_count) {
                            src_t = active_blocks[idx] * kBlockSize + o;
                            dst_t = idx * kBlockSize + o;
                        }
                    } else {
                        const int off = (idx - blk_slot_cap) * kBlockSize + o;
                        if (off < n_recent_sub) {
                            src_t = recent_tok_start + off;
                            dst_t = tail_base_slot + off;
                        }
                    }
                    if (src_t < 0 || dst_t >= gcap) return;
                    const size_t sb = (src_base + static_cast<size_t>(src_t)) * 128u + lane * 8;
                    const size_t db = (dst_base + static_cast<size_t>(dst_t)) * 128u + lane * 8;
                    *reinterpret_cast<sycl::vec<int8_t, 8>*>(gk_ptr + db) =
                        *reinterpret_cast<const sycl::vec<int8_t, 8>*>(k_i8 + sb);
                    *reinterpret_cast<sycl::vec<int8_t, 8>*>(gv_ptr + db) =
                        *reinterpret_cast<const sycl::vec<int8_t, 8>*>(v_i8 + sb);
                    if (lane == 0) {
                        gks_ptr[dst_base + dst_t] = k_scale[src_base + src_t];
                        gvs_ptr[dst_base + dst_t] = v_scale[src_base + src_t];
                    }
                });
        }

        // 3c. ESIMD dp4a sparse prefill attention (1 WG = 16 Q heads sharing 1 KV head, 0 SLM/barriers).
        //     Attends to active_blocks[0..nb) + dense causal [recent_tok_start, start_pos + r].
        const int r_base = r0;
        const bool has_gate = (gate_ptr != nullptr);
        const int8_t* ak_ptr = kv_on_host ? gk_ptr : k_i8;
        const int8_t* av_ptr = kv_on_host ? gv_ptr : v_i8;
        const float* aks_ptr = kv_on_host ? gks_ptr : k_scale;
        const float* avs_ptr = kv_on_host ? gvs_ptr : v_scale;
        const int a_stride = kv_on_host ? gcap : cache_rows;
        const int tail_slot_base = active_cap * kBlockSize;
        q.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(r_cnt) * static_cast<size_t>(num_kv_heads) * 16u, 16u),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                namespace esimd = sycl::ext::intel::esimd;
                constexpr auto kA16 = esimd::properties{esimd::alignment<16>};
                const int gid = static_cast<int>(it.get_group(0));
                const int tid = static_cast<int>(it.get_local_linear_id());
                const int kv_h = gid % num_kv_heads;
                const int r = r_base + (gid / num_kv_heads);
                const int head = kv_h * 16 + tid;
                const int my_hi = start_pos + r;

                const size_t q_off = (static_cast<size_t>(r) * static_cast<size_t>(num_heads) + head) * 128u;
                esimd::simd<float, 128> qf = esimd::convert<float>(esimd::block_load<bf16, 128>(q_ptr + q_off, kA16));
                const float amax = esimd::hmax<float>(esimd::abs<float>(qf));
                const float q_sc = ((amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 1.0f) * scale_log2e;
                const float q_inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                esimd::simd<int8_t, 128> q_s8 = esimd::convert<int8_t>(
                    esimd::max<float>(-127.0f, esimd::min<float>(127.0f, esimd::rnde<float>(qf * q_inv))));
                const esimd::simd<int32_t, 32> q_i32 = q_s8.template bit_cast_view<int32_t>().read();
                const esimd::simd<int32_t, 32> zero32(0);

                const size_t kv_base = static_cast<size_t>(kv_h) * static_cast<size_t>(a_stride);
                const int8_t* k_h = ak_ptr + kv_base * 128u;
                const int8_t* v_h = av_ptr + kv_base * 128u;
                const float* ks_h = aks_ptr + kv_base;
                const float* vs_h = avs_ptr + kv_base;

                esimd::simd<float, 128> acc(0.0f);
                float m = -1.0e30f;
                float l = 0.0f;

                auto visit_tok = [&](int t) SYCL_ESIMD_FUNCTION {
                    const esimd::simd<int32_t, 32> ki = esimd::block_load<int32_t, 32>(
                        reinterpret_cast<const int32_t*>(k_h + static_cast<size_t>(t) * 128u), kA16);
                    const esimd::simd<int32_t, 32> dp = esimd::dp4a<int32_t>(zero32, q_i32, ki);
                    const float s = static_cast<float>(esimd::reduce<int32_t>(dp, std::plus<>{})) * ks_h[t] * q_sc;
                    const float nm = (l == 0.0f) ? s : ((s > m) ? s : m);
                    const float alpha = (l == 0.0f) ? 0.0f : esimd::exp2(m - nm);
                    const float p = esimd::exp2(esimd::max<float>(s - nm, -126.0f));
                    l = l * alpha + p;
                    m = nm;
                    const float pv = p * vs_h[t];
                    esimd::simd<int32_t, 32> vi = esimd::block_load<int32_t, 32>(
                        reinterpret_cast<const int32_t*>(v_h + static_cast<size_t>(t) * 128u), kA16);
                    const esimd::simd<int8_t, 128> vq = vi.template bit_cast_view<int8_t>().read();
                    acc = acc * alpha + pv * esimd::convert<float>(vq);
                };

                const int nb = *active_count;
                if (kv_on_host) {
                    const int n_tok = nb * kBlockSize;
                    for (int t = 0; t < n_tok; ++t) visit_tok(t);
                    const int tail_end = tail_slot_base + (my_hi - recent_tok_start);
                    for (int t = tail_slot_base; t <= tail_end; ++t) visit_tok(t);
                } else {
                    for (int i = 0; i < nb; ++i) {
                        const int tok0 = active_blocks[i] * kBlockSize;
                        visit_tok(tok0 + 0);
                        visit_tok(tok0 + 1);
                        visit_tok(tok0 + 2);
                        visit_tok(tok0 + 3);
                    }
                    for (int t = recent_tok_start; t <= my_hi; ++t) {
                        visit_tok(t);
                    }
                }

                const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
                esimd::simd<float, 128> ov = acc * inv_l;
                if (has_gate) {
                    esimd::simd<float, 128> gv = esimd::convert<float>(esimd::block_load<bf16, 128>(gate_ptr + q_off, kA16));
                    ov *= 1.0f / (1.0f + esimd::exp2(-gv * kLog2e));
                }
                esimd::block_store<bf16, 128>(out_ptr + q_off, esimd::convert<bf16>(ov), kA16);
            });
        if (prof_pf) {
            q.wait();
            prof_attn_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp2).count();
        }
    }
    if (prof_pf && gi == 0) {
        std::fprintf(stderr,
            "[KVQSA PrefillProf] gi=%d pos=%d rows=%d sub=%d fast_c=%d score=%.2fms compact=%.2fms attn=%.2fms\n",
            gi, start_pos, rows, kSubRows, fast_compact ? 1 : 0, prof_score_ms, prof_compact_ms, prof_attn_ms);
    }
    return true;
}

// =========================================================================
// C12-2b: L0 Graph-Safe KVQSA-13Global Decode + Split-K=16 ESIMD dp4a
// =========================================================================
namespace {

namespace esimd = sycl::ext::intel::esimd;
constexpr int kKvqsaSplitK = 16;
constexpr int kKvqsaD = 128;
constexpr auto kKvqsaA16 = esimd::properties{esimd::alignment<16>};

inline void kvqsa_l0_check(ze_result_t r, const char* what) {
    if (r != ZE_RESULT_SUCCESS) {
        std::ostringstream oss;
        oss << "MuseKvqsa13Global L0: " << what << " failed (ze_result=" << static_cast<int>(r) << ")";
        throw std::runtime_error(oss.str());
    }
}

struct KvqsaKernelKey {
    ze_context_handle_t zctx = nullptr;
    ze_device_handle_t zdev = nullptr;
    const char* name = nullptr;
    bool operator==(const KvqsaKernelKey& o) const noexcept {
        return zctx == o.zctx && zdev == o.zdev && std::strcmp(name, o.name) == 0;
    }
};
struct KvqsaKernelHash {
    size_t operator()(const KvqsaKernelKey& k) const noexcept {
        size_t h = std::hash<uintptr_t>{}(reinterpret_cast<uintptr_t>(k.zctx));
        h ^= std::hash<uintptr_t>{}(reinterpret_cast<uintptr_t>(k.zdev)) + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= std::hash<std::string_view>{}(k.name) + 0x9e3779b9u + (h << 6) + (h >> 2);
        return h;
    }
};
struct CachedKvqsaKernel {
    std::unique_ptr<sycl::kernel_bundle<sycl::bundle_state::executable>> bundle;
    ze_kernel_handle_t zk = nullptr;
};

template <typename KernelT>
ze_kernel_handle_t get_or_load_kvqsa_l0(aurex::Context& actx, const char* name, int expected_args) {
    static std::mutex mu;
    static std::unordered_map<KvqsaKernelKey, std::unique_ptr<CachedKvqsaKernel>, KvqsaKernelHash> cache;
    const KvqsaKernelKey key{actx.ze_context(), actx.ze_device(), name};
    std::lock_guard<std::mutex> lk(mu);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second->zk;

    auto bundle = sycl::get_kernel_bundle<sycl::bundle_state::executable>(
        actx.sycl_queue().get_context(), {actx.sycl_queue().get_device()},
        {sycl::get_kernel_id<KernelT>()});
    sycl::kernel sk = bundle.get_kernel(sycl::get_kernel_id<KernelT>());
    ze_kernel_handle_t zk = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(sk);
    ze_kernel_properties_t props{};
    props.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
    kvqsa_l0_check(zeKernelGetProperties(zk, &props), "zeKernelGetProperties");
    if (expected_args > 0 && static_cast<int>(props.numKernelArgs) != expected_args) {
        std::ostringstream oss;
        oss << "MuseKvqsa13Global: kernel " << name << " arg mismatch (got="
            << props.numKernelArgs << ", expected=" << expected_args << ")";
        throw std::runtime_error(oss.str());
    }
    if (props.spillMemSize != 0 || props.privateMemSize != 0) {
        AILA_LOG_WARN("[KVQSA-13Global] kernel %s spill=%u priv=%u",
                      name, props.spillMemSize, props.privateMemSize);
    }
    auto entry = std::make_unique<CachedKvqsaKernel>();
    entry->bundle = std::make_unique<sycl::kernel_bundle<sycl::bundle_state::executable>>(std::move(bundle));
    entry->zk = zk;
    cache.emplace(key, std::move(entry));
    return zk;
}

// 1. Coalesced vec8 BF16 [Q(512)|K(128)] projection for 1 decode row (grid=640, wg=16).
struct KvqsaProjQkVec8CtrlKernel {
    const bf16* normed_x;
    const bf16* wqk;
    float* proj;
    int H;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int o = static_cast<int>(it.get_group(0));
        const int lane = static_cast<int>(it.get_local_id(0));
        const bf16* wo = wqk + static_cast<size_t>(o) * static_cast<size_t>(H);
        const int n8 = H >> 3;
        float acc = 0.0f;
        for (int i = lane; i < n8; i += 16) {
            const auto xv = *reinterpret_cast<const sycl::vec<bf16, 8>*>(normed_x + i * 8);
            const auto wv = *reinterpret_cast<const sycl::vec<bf16, 8>*>(wo + i * 8);
#pragma unroll
            for (int e = 0; e < 8; ++e) acc = sycl::fma(float(xv[e]), float(wv[e]), acc);
        }
        acc = sycl::reduce_over_group(it.get_sub_group(), acc, sycl::plus<float>{});
        if (lane == 0) proj[o] = acc;
    }
};

// 2. RMSNorm 4 Q heads (fp16) + 1 K head (fp32 into seam ring) (grid=5, wg=16).
struct KvqsaNormRingCtrlKernel {
    const float* proj;
    const float* norms; // [q_norm(128), k_norm(128), b_norm(128)]
    sycl::half* q_h;
    float* k_ring;
    const aurex::GraphControl* d_ctrl;
    float eps;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int h = static_cast<int>(it.get_group(0));
        const int lane = static_cast<int>(it.get_local_id(0));
        const int pos = d_ctrl->step;
        const float* src = proj + h * kKvqsaD;
        float v[8], ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = src[lane + i * 16];
            ss = sycl::fma(v[i], v[i], ss);
        }
        const float inv = sycl::rsqrt(sycl::reduce_over_group(it.get_sub_group(), ss, sycl::plus<float>{}) * (1.0f / 128.0f) + eps);
        if (h < 4) {
            const float* qn = norms;
            sycl::half* dst = q_h + h * kKvqsaD;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = lane + i * 16;
                dst[d] = static_cast<sycl::half>((v[i] * inv) * qn[d]);
            }
        } else {
            const float* kn = norms + kKvqsaD;
            float* rdst = k_ring + static_cast<size_t>(pos & (kRawRing - 1)) * kKvqsaD;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = lane + i * 16;
                rdst[d] = (v[i] * inv) * kn[d];
            }
        }
    }
};

// 3. Close 4-token block into k_blk if (pos & 3) == 3 (grid=1, wg=16).
struct KvqsaCloseBlockCtrlKernel {
    const float* norms;
    const float* k_ring;
    sycl::half* k_blk;
    const aurex::GraphControl* d_ctrl;
    int max_b;
    float eps;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int pos = d_ctrl->step;
        if ((pos & (kBlockSize - 1)) != (kBlockSize - 1)) return;
        const int b = pos / kBlockSize;
        if (b < 0 || b >= max_b) return;
        const int lane = static_cast<int>(it.get_local_id(0));
        const float* bn = norms + 2 * kKvqsaD;
        float m[8]{};
#pragma unroll
        for (int o = 0; o < kBlockSize; ++o) {
            const int t = b * kBlockSize + o;
            const float* src = k_ring + static_cast<size_t>(t & (kRawRing - 1)) * kKvqsaD;
#pragma unroll
            for (int i = 0; i < 8; ++i) m[i] += src[lane + i * 16];
        }
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            m[i] *= 0.25f;
            ss = sycl::fma(m[i], m[i], ss);
        }
        const float inv = sycl::rsqrt(sycl::reduce_over_group(it.get_sub_group(), ss, sycl::plus<float>{}) * (1.0f / 128.0f) + eps);
        sycl::half* dst = k_blk + static_cast<size_t>(b) * kKvqsaD;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = lane + i * 16;
            dst[d] = static_cast<sycl::half>((m[i] * inv) * bn[d]);
        }
    }
};

// 4. Score candidate blocks [b_lo, b_hi) + 1024-bin SLM histogram (grid=32*256, wg=256).
struct KvqsaScoreHistCtrlKernel {
    const sycl::half* q_h;
    const sycl::half* k_blk;
    float* scores;
    uint32_t* hist;
    const aurex::GraphControl* d_ctrl;
    int max_b;
    int min_sparse_pos;
    int sink_pages;
    int recent_pages;
    int top_k;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int pos = d_ctrl->step;
        if (pos < min_sparse_pos) return;
        const int seam_page = (pos + 1) / kPageSize;
        const int sk = (sink_pages < seam_page) ? sink_pages : seam_page;
        const int rc = (seam_page - recent_pages > sk) ? (seam_page - recent_pages) : sk;
        const int b_lo = sk * (kPageSize / kBlockSize);
        const int b_hi_raw = rc * (kPageSize / kBlockSize);
        const int b_hi = (b_hi_raw < max_b) ? b_hi_raw : max_b;
        if (b_hi - b_lo <= top_k) return;

        auto& wg_hist = *sycl::ext::oneapi::group_local_memory_for_overwrite<uint32_t[kHistBins]>(it.get_group());
        const int lid = static_cast<int>(it.get_local_id(0));
        const int wg = static_cast<int>(it.get_group(0));
        for (int i = lid; i < kHistBins; i += 256) wg_hist[i] = 0u;
        sycl::group_barrier(it.get_group());

        const int sg_id = wg * 16 + (lid >> 4);
        const int tot_sg = 32 * 16;
        const int lane = lid & 15;
        auto sg = it.get_sub_group();

        float q0[8], q1[8], q2[8], q3[8];
        const int d0b = lane * 8;
        const auto h0 = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(q_h + 0 * kKvqsaD + d0b);
        const auto h1 = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(q_h + 1 * kKvqsaD + d0b);
        const auto h2 = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(q_h + 2 * kKvqsaD + d0b);
        const auto h3 = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(q_h + 3 * kKvqsaD + d0b);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            q0[i] = float(h0[i]); q1[i] = float(h1[i]);
            q2[i] = float(h2[i]); q3[i] = float(h3[i]);
        }

        for (int b = b_lo + sg_id; b < b_hi; b += tot_sg) {
            const auto kv = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(
                k_blk + static_cast<size_t>(b) * kKvqsaD + d0b);
            float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float fv = float(kv[i]);
                d0 = sycl::fma(q0[i], fv, d0);
                d1 = sycl::fma(q1[i], fv, d1);
                d2 = sycl::fma(q2[i], fv, d2);
                d3 = sycl::fma(q3[i], fv, d3);
            }
            d0 = sycl::reduce_over_group(sg, d0, sycl::plus<float>{});
            d1 = sycl::reduce_over_group(sg, d1, sycl::plus<float>{});
            d2 = sycl::reduce_over_group(sg, d2, sycl::plus<float>{});
            d3 = sycl::reduce_over_group(sg, d3, sycl::plus<float>{});
            if (lane == 0) {
                const float sc = sycl::fmax(0.0f, d0) + sycl::fmax(0.0f, d1) +
                                 sycl::fmax(0.0f, d2) + sycl::fmax(0.0f, d3);
                scores[b] = sc;
                const uint32_t bin = qsa_score_bin(sc);
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                 sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space>(wg_hist[bin]).fetch_add(1u);
            }
        }
        sycl::group_barrier(it.get_group());
        for (int i = lid; i < kHistBins; i += 256) {
            const uint32_t c = wg_hist[i];
            if (c > 0u) {
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                 sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>(hist[i]).fetch_add(c);
            }
        }
    }
};

// 5. Deterministic parallel compaction + hist zeroing for next step (grid=1*256, wg=256).
struct KvqsaCompactCtrlKernel {
    const float* scores;
    uint32_t* hist;
    int32_t* active_blocks;
    int32_t* active_count;
    const aurex::GraphControl* d_ctrl;
    int max_b;
    int min_sparse_pos;
    int sink_pages;
    int recent_pages;
    int top_k;
    int active_cap;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        auto grp = it.get_group();
        const int lid = static_cast<int>(it.get_local_id(0));
        auto& s_state = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[4]>(grp);
        auto& s_cut = *sycl::ext::oneapi::group_local_memory_for_overwrite<float>(grp);

        const int pos = d_ctrl->step;
        const int seam_page = (pos + 1) / kPageSize;
        const int sk = (sink_pages < seam_page) ? sink_pages : seam_page;
        const int rc = (seam_page - recent_pages > sk) ? (seam_page - recent_pages) : sk;
        const int b_lo = sk * (kPageSize / kBlockSize);
        const int b_hi_raw = rc * (kPageSize / kBlockSize);
        const int b_hi = (b_hi_raw < max_b) ? b_hi_raw : max_b;
        const int n_cand = b_hi - b_lo;
        const bool active = (pos >= min_sparse_pos) && (n_cand > top_k);

        if (lid == 0) {
            s_cut = active ? qsa_hist_cutoff(hist, top_k) : 0.0f;
            s_state[0] = 0; // out_n
            s_state[1] = 0; // picked
        }
        sycl::group_barrier(grp);

        // Always reset hist for next step (saves a separate memset launch!).
        if (active) {
            for (int i = lid; i < kHistBins; i += 256) hist[i] = 0u;
        }
        if (!active) {
            if (lid == 0) *active_count = -1; // dense fallback sentinel
            return;
        }

        const float cutoff = s_cut;
        // Sink blocks [0, b_lo)
        for (int b = lid; b < b_lo; b += 256) {
            if (b < active_cap) active_blocks[b] = b;
        }
        if (lid == 0) s_state[0] = (b_lo < active_cap) ? b_lo : active_cap;
        sycl::group_barrier(grp);

        // Parallel ordered compaction over [b_lo, b_hi)
        for (int b0 = b_lo; b0 < b_hi; b0 += 256) {
            const int cur_picked = s_state[1];
            const int cur_out = s_state[0];
            if (cur_picked >= top_k || cur_out >= active_cap) break;
            const int b = b0 + lid;
            const int hit = (b < b_hi && scores[b] >= cutoff) ? 1 : 0;
            const int off = sycl::exclusive_scan_over_group(grp, hit, sycl::plus<int>{});
            const int tot = sycl::reduce_over_group(grp, hit, sycl::plus<int>{});
            if (hit && cur_picked + off < top_k && cur_out + off < active_cap) {
                active_blocks[cur_out + off] = b;
            }
            if (lid == 0) {
                const int take = (tot < (top_k - cur_picked)) ? tot : (top_k - cur_picked);
                const int room = active_cap - cur_out;
                const int add = (take < room) ? take : room;
                s_state[1] = cur_picked + add;
                s_state[0] = cur_out + add;
            }
            sycl::group_barrier(grp);
        }

        // Append pinned recent + tail-page full blocks [b_hi, total_full_blocks)
        if (lid == 0) {
            const int total_full_blocks = (pos + 1) / kBlockSize;
            int out_n = s_state[0];
            for (int b = b_hi; b < total_full_blocks && out_n < active_cap; ++b) {
                active_blocks[out_n++] = b;
            }
            *active_count = out_n;
        }
    }
};

// 5a. Multi-WG deterministic compaction phase 1: cutoff + sink copy + per-WG hit counts (grid=32*256, wg=256).
struct KvqsaCompactCountCtrlKernel {
    const float* scores;
    const uint32_t* hist;
    int32_t* active_blocks;
    int32_t* active_count;
    uint32_t* wg_counts;
    float* cut_out;
    const aurex::GraphControl* d_ctrl;
    int max_b;
    int min_sparse_pos;
    int sink_pages;
    int recent_pages;
    int top_k;
    int active_cap;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        auto grp = it.get_group();
        const int wg = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(0));
        auto& s_cut = *sycl::ext::oneapi::group_local_memory_for_overwrite<float>(grp);

        const int pos = d_ctrl->step;
        const int seam_page = (pos + 1) / kPageSize;
        const int sk = (sink_pages < seam_page) ? sink_pages : seam_page;
        const int rc = (seam_page - recent_pages > sk) ? (seam_page - recent_pages) : sk;
        const int b_lo = sk * (kPageSize / kBlockSize);
        const int b_hi_raw = rc * (kPageSize / kBlockSize);
        const int b_hi = (b_hi_raw < max_b) ? b_hi_raw : max_b;
        const int n_cand = b_hi - b_lo;
        const bool active = (pos >= min_sparse_pos) && (n_cand > top_k);

        if (!active) {
            if (lid == 0) {
                wg_counts[wg] = 0u;
                if (wg == 0) *active_count = -1;
            }
            return;
        }
        if (lid == 0) {
            const float c = qsa_hist_cutoff(hist, top_k);
            s_cut = c;
            if (wg == 0) *cut_out = c;
        }
        if (wg == 0) {
            for (int b = lid; b < b_lo; b += 256) {
                if (b < active_cap) active_blocks[b] = b;
            }
        }
        sycl::group_barrier(grp);

        const float cutoff = s_cut;
        const int slice = (((n_cand + kCompactWgs - 1) / kCompactWgs) + 255) & ~255;
        const int s0 = b_lo + wg * slice;
        const int s1 = (s0 + slice < b_hi) ? (s0 + slice) : b_hi;
        int hits = 0;
        for (int b = s0 + lid; b < s1; b += 256) {
            if (scores[b] >= cutoff) ++hits;
        }
        const int wg_hits = sycl::reduce_over_group(grp, hits, sycl::plus<int>{});
        if (lid == 0) wg_counts[wg] = static_cast<uint32_t>(wg_hits);
    }
};

// 5b. Multi-WG deterministic compaction phase 2: hist reset + parallel scatter + recent/tail (grid=32*256, wg=256).
struct KvqsaCompactScatterCtrlKernel {
    const float* scores;
    uint32_t* hist;
    int32_t* active_blocks;
    int32_t* active_count;
    const uint32_t* wg_counts;
    const float* cut_in;
    const aurex::GraphControl* d_ctrl;
    int max_b;
    int min_sparse_pos;
    int sink_pages;
    int recent_pages;
    int top_k;
    int active_cap;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        auto grp = it.get_group();
        const int wg = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(0));

        const int pos = d_ctrl->step;
        const int seam_page = (pos + 1) / kPageSize;
        const int sk = (sink_pages < seam_page) ? sink_pages : seam_page;
        const int rc = (seam_page - recent_pages > sk) ? (seam_page - recent_pages) : sk;
        const int b_lo = sk * (kPageSize / kBlockSize);
        const int b_hi_raw = rc * (kPageSize / kBlockSize);
        const int b_hi = (b_hi_raw < max_b) ? b_hi_raw : max_b;
        const int n_cand = b_hi - b_lo;
        const bool active = (pos >= min_sparse_pos) && (n_cand > top_k);
        if (!active) return;

        if (wg == 0) {
            for (int i = lid; i < kHistBins; i += 256) hist[i] = 0u;
        }
        int base_picked = 0;
        int tot_all = 0;
        for (int j = 0; j < kCompactWgs; ++j) {
            const int c = static_cast<int>(wg_counts[j]);
            if (j < wg) base_picked += c;
            tot_all += c;
        }
        const int base_sink = (b_lo < active_cap) ? b_lo : active_cap;
        if (wg == 0 && lid == 0) {
            const int room = active_cap - base_sink;
            const int take = (tot_all < top_k) ? tot_all : top_k;
            const int add = (take < room) ? take : ((room > 0) ? room : 0);
            int out_n = base_sink + add;
            const int total_full_blocks = (pos + 1) / kBlockSize;
            for (int b = b_hi; b < total_full_blocks && out_n < active_cap; ++b) {
                active_blocks[out_n++] = b;
            }
            *active_count = out_n;
        }
        if (base_picked >= top_k || base_sink + base_picked >= active_cap) return;

        const float cutoff = *cut_in;
        const int slice = (((n_cand + kCompactWgs - 1) / kCompactWgs) + 255) & ~255;
        const int s0 = b_lo + wg * slice;
        const int s1 = (s0 + slice < b_hi) ? (s0 + slice) : b_hi;
        int cur_picked = base_picked;
        int cur_out = base_sink + base_picked;
        for (int b0 = s0; b0 < s1; b0 += 256) {
            if (cur_picked >= top_k || cur_out >= active_cap) break;
            const int b = b0 + lid;
            const int hit = (b < s1 && scores[b] >= cutoff) ? 1 : 0;
            const int off = sycl::exclusive_scan_over_group(grp, hit, sycl::plus<int>{});
            const int tot = sycl::reduce_over_group(grp, hit, sycl::plus<int>{});
            if (hit && cur_picked + off < top_k && cur_out + off < active_cap) {
                active_blocks[cur_out + off] = b;
            }
            cur_picked += tot;
            cur_out += tot;
        }
    }
};

// 6. Split-K=16 ESIMD dp4a sparse/dense global INT8 Stage-1 decode attention.
//    Grid: num_kv_heads * kKvqsaSplitK WGs of 16 threads (16 Q heads sharing 1 KV head).
struct KvqsaSparseStage1EsimdDp4aCtrlKernel {
    const bf16* q_ptr;
    const int8_t* k_i8;
    const int8_t* v_i8;
    const float* k_scale;
    const float* v_scale;
    const int32_t* active_blocks;
    const int32_t* active_count;
    float* partial_o;
    float* partial_m;
    float* partial_l;
    const aurex::GraphControl* d_ctrl;
    int cache_rows;
    float scale_log2e;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int gid = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id()); // 0..15 (Q head in KV group)
        const int split = gid % kKvqsaSplitK;
        const int kv_h = gid / kKvqsaSplitK;
        const int head = kv_h * 16 + tid;
        const int pos = d_ctrl->step;

        // Quantize Q[head] once to symmetric INT8 packed in 32 int32s (4x s8 per int32).
        const bf16* qp = q_ptr + static_cast<size_t>(head) * kKvqsaD;
        esimd::simd<float, 128> qf = esimd::convert<float>(esimd::block_load<bf16, 128>(qp, kKvqsaA16));
        const float amax = esimd::hmax<float>(esimd::abs<float>(qf));
        const float q_sc = ((amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 1.0f) * scale_log2e;
        const float q_inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        esimd::simd<int8_t, 128> q_s8 = esimd::convert<int8_t>(
            esimd::max<float>(-127.0f, esimd::min<float>(127.0f, esimd::rnde<float>(qf * q_inv))));
        const esimd::simd<int32_t, 32> q_i32 = q_s8.template bit_cast_view<int32_t>().read();
        const esimd::simd<int32_t, 32> zero32(0);

        const size_t kv_base = static_cast<size_t>(kv_h) * static_cast<size_t>(cache_rows);
        const int8_t* k_h = k_i8 + kv_base * kKvqsaD;
        const int8_t* v_h = v_i8 + kv_base * kKvqsaD;
        const float* ks_h = k_scale + kv_base;
        const float* vs_h = v_scale + kv_base;

        esimd::simd<float, 128> acc(0.0f);
        float m = -1.0e30f;
        float l = 0.0f;

        auto visit_tok = [&](int t) SYCL_ESIMD_FUNCTION {
            const esimd::simd<int32_t, 32> ki = esimd::block_load<int32_t, 32>(
                reinterpret_cast<const int32_t*>(k_h + static_cast<size_t>(t) * kKvqsaD), kKvqsaA16);
            const esimd::simd<int32_t, 32> dp = esimd::dp4a<int32_t>(zero32, q_i32, ki);
            const float s = static_cast<float>(esimd::reduce<int32_t>(dp, std::plus<>{})) * ks_h[t] * q_sc;
            const float nm = (l == 0.0f) ? s : ((s > m) ? s : m);
            const float alpha = (l == 0.0f) ? 0.0f : esimd::exp2(m - nm);
            const float p = esimd::exp2(esimd::max<float>(s - nm, -126.0f));
            l = l * alpha + p;
            m = nm;
            const float pv = p * vs_h[t];
            esimd::simd<int32_t, 32> vi = esimd::block_load<int32_t, 32>(
                reinterpret_cast<const int32_t*>(v_h + static_cast<size_t>(t) * kKvqsaD), kKvqsaA16);
            const esimd::simd<int8_t, 128> vq = vi.template bit_cast_view<int8_t>().read();
            acc = acc * alpha + pv * esimd::convert<float>(vq);
        };

        const int nb = *active_count;
        if (nb >= 0) {
            // Sparse mode: contiguous slice of compacted 4-token blocks
            const int per = (nb + kKvqsaSplitK - 1) / kKvqsaSplitK;
            const int b0 = split * per;
            const int b1 = (b0 + per < nb) ? (b0 + per) : nb;
            for (int i = b0; i < b1; ++i) {
                const int tok0 = active_blocks[i] * kBlockSize;
                visit_tok(tok0 + 0);
                visit_tok(tok0 + 1);
                visit_tok(tok0 + 2);
                visit_tok(tok0 + 3);
            }
            if (split == kKvqsaSplitK - 1) {
                const int tail_start = ((pos + 1) / kBlockSize) * kBlockSize;
                for (int t = tail_start; t <= pos; ++t) visit_tok(t);
            }
        } else {
            // Dense fallback (pos < min_sparse_pos)
            const int total_keys = pos + 1;
            const int per = (total_keys + kKvqsaSplitK - 1) / kKvqsaSplitK;
            const int t0 = split * per;
            const int t1 = (t0 + per < total_keys) ? (t0 + per) : total_keys;
            for (int t = t0; t < t1; ++t) visit_tok(t);
        }

        const size_t ml_idx = static_cast<size_t>(head) * kKvqsaSplitK + split;
        partial_m[ml_idx] = m;
        partial_l[ml_idx] = l;
        esimd::block_store<float, 64>(partial_o + ml_idx * kKvqsaD, acc.template select<64, 1>(0).read(), kKvqsaA16);
        esimd::block_store<float, 64>(partial_o + ml_idx * kKvqsaD + 64, acc.template select<64, 1>(64).read(), kKvqsaA16);
    }
};

} // namespace

bool MuseKvqsa13Global::AppendDecodeL0(
    aurex::Context& actx,
    ze_command_list_handle_t cl,
    SessionState& st,
    int gi,
    const bf16* normed_x,
    const bf16* q_ptr,
    const int8_t* k_i8,
    const int8_t* v_i8,
    const float* k_scale,
    const float* v_scale,
    float* partials,
    const aurex::GraphControl* d_ctrl,
    int num_heads,
    int num_kv_heads,
    int cache_rows) const {
    if (gi < 0 || gi >= n_global_ || num_heads != num_kv_heads * 16) return false;
    if (false) {
        actx.sycl_queue().parallel_for(sycl::nd_range<1>(16, 16), KvqsaProjQkVec8CtrlKernel{});
        actx.sycl_queue().parallel_for(sycl::nd_range<1>(16, 16), KvqsaNormRingCtrlKernel{});
        actx.sycl_queue().parallel_for(sycl::nd_range<1>(16, 16), KvqsaCloseBlockCtrlKernel{});
        actx.sycl_queue().parallel_for(sycl::nd_range<1>(256, 256), KvqsaScoreHistCtrlKernel{});
        actx.sycl_queue().parallel_for(sycl::nd_range<1>(256, 256), KvqsaCompactCtrlKernel{});
        actx.sycl_queue().parallel_for(sycl::nd_range<1>(16, 16), KvqsaSparseStage1EsimdDp4aCtrlKernel{});
    }

    const bf16* wqk = w_qk_[static_cast<size_t>(gi)];
    const float* norms = norms_[static_cast<size_t>(gi)];
    float* proj = st.proj_f;
    sycl::half* q_h = st.q_h;
    float* k_ring = st.k_raw_ring[static_cast<size_t>(gi)];
    sycl::half* k_blk = st.k_blk[static_cast<size_t>(gi)];
    float* scores = st.scores;
    uint32_t* hist = st.hist;
    int32_t* active_blocks = st.active_blocks;
    int32_t* active_count = st.active_count;
    const int H = hidden_;
    const float eps = eps_;
    const int max_b = st.max_blocks;
    const int min_pos = min_sparse_pos_;
    const int sink_p = sink_pages_;
    const int rec_p = recent_pages_;
    const int top_k = top_k_blocks_;
    const int active_cap = st.active_cap;

    auto bar = [&]() { kvqsa_l0_check(zeCommandListAppendBarrier(cl, nullptr, 0, nullptr), "barrier"); };

    // 1. proj_qk
    {
        ze_kernel_handle_t zk = get_or_load_kvqsa_l0<KvqsaProjQkVec8CtrlKernel>(actx, "kvqsa_proj_qk_v8", 4);
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(normed_x), &normed_x), "k1 a0");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(wqk), &wqk), "k1 a1");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(proj), &proj), "k1 a2");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(H), &H), "k1 a3");
        kvqsa_l0_check(zeKernelSetGroupSize(zk, 16, 1, 1), "k1 gs");
        ze_group_count_t g{kProjQKDim, 1, 1};
        kvqsa_l0_check(zeCommandListAppendLaunchKernel(cl, zk, &g, nullptr, 0, nullptr), "k1 launch");
    }
    bar();

    // 2. norm_ring
    {
        ze_kernel_handle_t zk = get_or_load_kvqsa_l0<KvqsaNormRingCtrlKernel>(actx, "kvqsa_norm_ring", 6);
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(proj), &proj), "k2 a0");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(norms), &norms), "k2 a1");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(q_h), &q_h), "k2 a2");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(k_ring), &k_ring), "k2 a3");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(d_ctrl), &d_ctrl), "k2 a4");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(eps), &eps), "k2 a5");
        kvqsa_l0_check(zeKernelSetGroupSize(zk, 16, 1, 1), "k2 gs");
        ze_group_count_t g{5, 1, 1};
        kvqsa_l0_check(zeCommandListAppendLaunchKernel(cl, zk, &g, nullptr, 0, nullptr), "k2 launch");
    }
    bar();

    // 3. close_block (no-op unless (pos&3)==3)
    {
        ze_kernel_handle_t zk = get_or_load_kvqsa_l0<KvqsaCloseBlockCtrlKernel>(actx, "kvqsa_close_blk", 6);
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(norms), &norms), "k3 a0");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(k_ring), &k_ring), "k3 a1");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(k_blk), &k_blk), "k3 a2");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(d_ctrl), &d_ctrl), "k3 a3");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(max_b), &max_b), "k3 a4");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(eps), &eps), "k3 a5");
        kvqsa_l0_check(zeKernelSetGroupSize(zk, 16, 1, 1), "k3 gs");
        ze_group_count_t g{1, 1, 1};
        kvqsa_l0_check(zeCommandListAppendLaunchKernel(cl, zk, &g, nullptr, 0, nullptr), "k3 launch");
    }
    bar();

    // 4. score_hist
    {
        ze_kernel_handle_t zk = get_or_load_kvqsa_l0<KvqsaScoreHistCtrlKernel>(actx, "kvqsa_score_hist", 10);
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(q_h), &q_h), "k4 a0");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(k_blk), &k_blk), "k4 a1");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(scores), &scores), "k4 a2");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(hist), &hist), "k4 a3");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(d_ctrl), &d_ctrl), "k4 a4");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(max_b), &max_b), "k4 a5");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 6, sizeof(min_pos), &min_pos), "k4 a6");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 7, sizeof(sink_p), &sink_p), "k4 a7");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 8, sizeof(rec_p), &rec_p), "k4 a8");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 9, sizeof(top_k), &top_k), "k4 a9");
        kvqsa_l0_check(zeKernelSetGroupSize(zk, 256, 1, 1), "k4 gs");
        ze_group_count_t g{32, 1, 1};
        kvqsa_l0_check(zeCommandListAppendLaunchKernel(cl, zk, &g, nullptr, 0, nullptr), "k4 launch");
    }
    bar();

    // 5. compact + reset hist
    {
        ze_kernel_handle_t zk = get_or_load_kvqsa_l0<KvqsaCompactCtrlKernel>(actx, "kvqsa_compact", 11);
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(scores), &scores), "k5 a0");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(hist), &hist), "k5 a1");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(active_blocks), &active_blocks), "k5 a2");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(active_count), &active_count), "k5 a3");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(d_ctrl), &d_ctrl), "k5 a4");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(max_b), &max_b), "k5 a5");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 6, sizeof(min_pos), &min_pos), "k5 a6");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 7, sizeof(sink_p), &sink_p), "k5 a7");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 8, sizeof(rec_p), &rec_p), "k5 a8");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 9, sizeof(top_k), &top_k), "k5 a9");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 10, sizeof(active_cap), &active_cap), "k5 a10");
        kvqsa_l0_check(zeKernelSetGroupSize(zk, 256, 1, 1), "k5 gs");
        ze_group_count_t g{1, 1, 1};
        kvqsa_l0_check(zeCommandListAppendLaunchKernel(cl, zk, &g, nullptr, 0, nullptr), "k5 launch");
    }
    bar();

    // 6. Split-K=16 ESIMD dp4a Stage-1 sparse/dense INT8 attention
    {
        const size_t total_qh = static_cast<size_t>(num_heads);
        float* partial_o = partials;
        float* partial_m = partials + total_qh * kKvqsaSplitK * kKvqsaD;
        float* partial_l = partial_m + total_qh * kKvqsaSplitK;
        const float scale_log2e = (1.0f / std::sqrt(128.0f)) * kLog2e;
        ze_kernel_handle_t zk = get_or_load_kvqsa_l0<KvqsaSparseStage1EsimdDp4aCtrlKernel>(actx, "kvqsa_s1_dp4a", 13);
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(q_ptr), &q_ptr), "k6 a0");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(k_i8), &k_i8), "k6 a1");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(v_i8), &v_i8), "k6 a2");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(k_scale), &k_scale), "k6 a3");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(v_scale), &v_scale), "k6 a4");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(active_blocks), &active_blocks), "k6 a5");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 6, sizeof(active_count), &active_count), "k6 a6");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 7, sizeof(partial_o), &partial_o), "k6 a7");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 8, sizeof(partial_m), &partial_m), "k6 a8");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 9, sizeof(partial_l), &partial_l), "k6 a9");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 10, sizeof(d_ctrl), &d_ctrl), "k6 a10");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 11, sizeof(cache_rows), &cache_rows), "k6 a11");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 12, sizeof(scale_log2e), &scale_log2e), "k6 a12");
        kvqsa_l0_check(zeKernelSetGroupSize(zk, 16, 1, 1), "k6 gs");
        ze_group_count_t g{static_cast<uint32_t>(num_kv_heads * kKvqsaSplitK), 1, 1};
        kvqsa_l0_check(zeCommandListAppendLaunchKernel(cl, zk, &g, nullptr, 0, nullptr), "k6 launch");
    }
    return true;
}

// =========================================================================
// C12-2d: Multi-row verify (rows in [1..16]) L0 KVQSA-13Global kernels
// =========================================================================
namespace {

// C13-2: 4-row x 1-channel vec8 projection (cuts wqk reads 4x vs 1x1, 4 accs -> 0 spills).
struct KvqsaVerifyProjQkVec8CtrlKernel {
    const bf16* normed_x; // [rows, H]
    const bf16* wqk;      // [640, H]
    float* proj;          // [rows, 640]
    int rows;
    int H;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int gid = static_cast<int>(it.get_group(0));
        const int rt = gid / kProjQKDim;
        const int o = gid % kProjQKDim;
        const int r0 = rt * 4;
        const int r_valid = (rows - r0 < 4) ? (rows - r0) : 4;
        const int lane = static_cast<int>(it.get_local_id(0));
        const bf16* x0 = normed_x + static_cast<size_t>(r0 + 0) * static_cast<size_t>(H);
        const bf16* x1 = normed_x + static_cast<size_t>(r0 + (r_valid > 1 ? 1 : 0)) * static_cast<size_t>(H);
        const bf16* x2 = normed_x + static_cast<size_t>(r0 + (r_valid > 2 ? 2 : 0)) * static_cast<size_t>(H);
        const bf16* x3 = normed_x + static_cast<size_t>(r0 + (r_valid > 3 ? 3 : 0)) * static_cast<size_t>(H);
        const bf16* wo = wqk + static_cast<size_t>(o) * static_cast<size_t>(H);
        const int n8 = H >> 3;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        using v8 = sycl::vec<bf16, 8>;
        for (int i = lane; i < n8; i += 16) {
            const int off = i * 8;
            const v8 wv = *reinterpret_cast<const v8*>(wo + off);
            const v8 xv0 = *reinterpret_cast<const v8*>(x0 + off);
            const v8 xv1 = *reinterpret_cast<const v8*>(x1 + off);
            const v8 xv2 = *reinterpret_cast<const v8*>(x2 + off);
            const v8 xv3 = *reinterpret_cast<const v8*>(x3 + off);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float wf = float(wv[e]);
                a0 = sycl::fma(float(xv0[e]), wf, a0);
                a1 = sycl::fma(float(xv1[e]), wf, a1);
                a2 = sycl::fma(float(xv2[e]), wf, a2);
                a3 = sycl::fma(float(xv3[e]), wf, a3);
            }
        }
        const auto sg = it.get_sub_group();
        a0 = sycl::reduce_over_group(sg, a0, sycl::plus<float>{});
        a1 = sycl::reduce_over_group(sg, a1, sycl::plus<float>{});
        a2 = sycl::reduce_over_group(sg, a2, sycl::plus<float>{});
        a3 = sycl::reduce_over_group(sg, a3, sycl::plus<float>{});
        if (lane == 0) {
            proj[static_cast<size_t>(r0 + 0) * kProjQKDim + o] = a0;
            if (r_valid > 1) proj[static_cast<size_t>(r0 + 1) * kProjQKDim + o] = a1;
            if (r_valid > 2) proj[static_cast<size_t>(r0 + 2) * kProjQKDim + o] = a2;
            if (r_valid > 3) proj[static_cast<size_t>(r0 + 3) * kProjQKDim + o] = a3;
        }
    }
};

struct KvqsaVerifyNormRingCtrlKernel {
    const float* proj;
    const float* norms;
    sycl::half* q_h; // [rows, 4, 128]
    float* k_ring;
    const aurex::GraphControl* d_ctrl;
    float eps;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int gid = static_cast<int>(it.get_group(0));
        const int r = gid / 5;
        const int h = gid % 5;
        const int lane = static_cast<int>(it.get_local_id(0));
        const int pos = d_ctrl->step + r;
        const float* src = proj + static_cast<size_t>(r) * kProjQKDim + h * kKvqsaD;
        float v[8], ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = src[lane + i * 16];
            ss = sycl::fma(v[i], v[i], ss);
        }
        const float inv = sycl::rsqrt(
            sycl::reduce_over_group(it.get_sub_group(), ss, sycl::plus<float>{}) * (1.0f / 128.0f) + eps);
        if (h < 4) {
            const float* qn = norms;
            sycl::half* dst = q_h + (static_cast<size_t>(r) * 4 + h) * kKvqsaD;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = lane + i * 16;
                dst[d] = static_cast<sycl::half>((v[i] * inv) * qn[d]);
            }
        } else {
            const float* kn = norms + kKvqsaD;
            float* rdst = k_ring + static_cast<size_t>(pos & (kRawRing - 1)) * kKvqsaD;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = lane + i * 16;
                rdst[d] = (v[i] * inv) * kn[d];
            }
        }
    }
};

struct KvqsaVerifyCloseBlocksCtrlKernel {
    const float* norms;
    const float* k_ring;
    sycl::half* k_blk;
    const aurex::GraphControl* d_ctrl;
    int rows;
    int max_b;
    float eps;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int pos0 = d_ctrl->step;
        const int b_first = pos0 / kBlockSize;
        const int b_last = (pos0 + rows) / kBlockSize; // exclusive
        const int b = b_first + static_cast<int>(it.get_group(0));
        if (b >= b_last || b < 0 || b >= max_b) return;
        const int lane = static_cast<int>(it.get_local_id(0));
        const float* bn = norms + 2 * kKvqsaD;
        float m[8]{};
#pragma unroll
        for (int o = 0; o < kBlockSize; ++o) {
            const int t = b * kBlockSize + o;
            const float* src = k_ring + static_cast<size_t>(t & (kRawRing - 1)) * kKvqsaD;
#pragma unroll
            for (int i = 0; i < 8; ++i) m[i] += src[lane + i * 16];
        }
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            m[i] *= 0.25f;
            ss = sycl::fma(m[i], m[i], ss);
        }
        const float inv = sycl::rsqrt(
            sycl::reduce_over_group(it.get_sub_group(), ss, sycl::plus<float>{}) * (1.0f / 128.0f) + eps);
        sycl::half* dst = k_blk + static_cast<size_t>(b) * kKvqsaD;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = lane + i * 16;
            dst[d] = static_cast<sycl::half>((m[i] * inv) * bn[d]);
        }
    }
};

// Scores max_{r in [0..rows-1]} score(q[r], k_blk[b]) into scores[b] + 1024-bin histogram.
struct KvqsaVerifyScoreHistCtrlKernel {
    const sycl::half* q_h;
    const sycl::half* k_blk;
    float* scores;
    uint32_t* hist;
    const aurex::GraphControl* d_ctrl;
    int rows;
    int max_b;
    int min_sparse_pos;
    int sink_pages;
    int recent_pages;
    int top_k;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int pos = d_ctrl->step;
        if (pos < min_sparse_pos) return;
        const int seam_page = (pos + 1) / kPageSize;
        const int sk = (sink_pages < seam_page) ? sink_pages : seam_page;
        const int rc = (seam_page - recent_pages > sk) ? (seam_page - recent_pages) : sk;
        const int b_lo = sk * (kPageSize / kBlockSize);
        const int b_hi_raw = rc * (kPageSize / kBlockSize);
        const int b_hi = (b_hi_raw < max_b) ? b_hi_raw : max_b;
        if (b_hi - b_lo <= top_k) return;

        auto& wg_hist = *sycl::ext::oneapi::group_local_memory_for_overwrite<uint32_t[kHistBins]>(it.get_group());
        // C13-2: Cache q_h[rows, 4, 128] (<= 16 KB) in SLM + run 128 WGs (4 WGs/Xe-core = 64/64 threads).
        auto& s_q = *sycl::ext::oneapi::group_local_memory_for_overwrite<sycl::half[16 * 4 * kKvqsaD]>(it.get_group());
        const int lid = static_cast<int>(it.get_local_id(0));
        const int wg = static_cast<int>(it.get_group(0));
        for (int i = lid; i < kHistBins; i += 256) wg_hist[i] = 0u;
        const int q_elems = rows * 4 * kKvqsaD;
        for (int i = lid; i < q_elems; i += 256) s_q[i] = q_h[i];
        sycl::group_barrier(it.get_group());

        const int sg_id = wg * 16 + (lid >> 4);
        const int tot_sg = 128 * 16;
        const int lane = lid & 15;
        auto sg = it.get_sub_group();
        const int d0b = lane * 8;

        for (int b = b_lo + sg_id; b < b_hi; b += tot_sg) {
            const auto kv = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(
                k_blk + static_cast<size_t>(b) * kKvqsaD + d0b);
            float fv[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) fv[i] = float(kv[i]);

            float best_sc = 0.0f;
            for (int r = 0; r < rows; ++r) {
                const sycl::half* qr = &s_q[r * 4 * kKvqsaD + d0b];
                const auto h0 = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(qr + 0 * kKvqsaD);
                const auto h1 = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(qr + 1 * kKvqsaD);
                const auto h2 = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(qr + 2 * kKvqsaD);
                const auto h3 = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(qr + 3 * kKvqsaD);
                float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    d0 = sycl::fma(float(h0[i]), fv[i], d0);
                    d1 = sycl::fma(float(h1[i]), fv[i], d1);
                    d2 = sycl::fma(float(h2[i]), fv[i], d2);
                    d3 = sycl::fma(float(h3[i]), fv[i], d3);
                }
                d0 = sycl::reduce_over_group(sg, d0, sycl::plus<float>{});
                d1 = sycl::reduce_over_group(sg, d1, sycl::plus<float>{});
                d2 = sycl::reduce_over_group(sg, d2, sycl::plus<float>{});
                d3 = sycl::reduce_over_group(sg, d3, sycl::plus<float>{});
                const float sc = sycl::fmax(0.0f, d0) + sycl::fmax(0.0f, d1) +
                                 sycl::fmax(0.0f, d2) + sycl::fmax(0.0f, d3);
                best_sc = sycl::fmax(best_sc, sc);
            }
            if (lane == 0) {
                scores[b] = best_sc;
                const uint32_t bin = qsa_score_bin(best_sc);
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                 sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space>(wg_hist[bin]).fetch_add(1u);
            }
        }
        sycl::group_barrier(it.get_group());
        for (int i = lid; i < kHistBins; i += 256) {
            const uint32_t c = wg_hist[i];
            if (c > 0u) {
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                 sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>(hist[i]).fetch_add(c);
            }
        }
    }
};

// Multi-row Split-K=16 ESIMD dp4a sparse/dense verify Stage-1 INT8 attention.
// Grid: rows * num_kv_heads * kKvqsaSplitK WGs of 16 threads (16 Q heads sharing 1 KV head).
struct KvqsaVerifyStage1EsimdDp4aCtrlKernel {
    const bf16* q_ptr;
    const int8_t* k_i8;
    const int8_t* v_i8;
    const float* k_scale;
    const float* v_scale;
    const int32_t* active_blocks;
    const int32_t* active_count;
    float* partial_o;
    float* partial_m;
    float* partial_l;
    const aurex::GraphControl* d_ctrl;
    int num_heads;
    int num_kv_heads;
    int cache_rows;
    float scale_log2e;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int gid = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int split = gid % kKvqsaSplitK;
        const int tmp = gid / kKvqsaSplitK;
        const int kv_h = tmp % num_kv_heads;
        const int r = tmp / num_kv_heads;
        const int head = kv_h * 16 + tid;
        const int pos0 = d_ctrl->step;
        const int my_hi = pos0 + r;

        const bf16* qp = q_ptr + (static_cast<size_t>(r) * static_cast<size_t>(num_heads) + head) * kKvqsaD;
        esimd::simd<float, 128> qf = esimd::convert<float>(esimd::block_load<bf16, 128>(qp, kKvqsaA16));
        const float amax = esimd::hmax<float>(esimd::abs<float>(qf));
        const float q_sc = ((amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 1.0f) * scale_log2e;
        const float q_inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        esimd::simd<int8_t, 128> q_s8 = esimd::convert<int8_t>(
            esimd::max<float>(-127.0f, esimd::min<float>(127.0f, esimd::rnde<float>(qf * q_inv))));
        const esimd::simd<int32_t, 32> q_i32 = q_s8.template bit_cast_view<int32_t>().read();
        const esimd::simd<int32_t, 32> zero32(0);

        const size_t kv_base = static_cast<size_t>(kv_h) * static_cast<size_t>(cache_rows);
        const int8_t* k_h = k_i8 + kv_base * kKvqsaD;
        const int8_t* v_h = v_i8 + kv_base * kKvqsaD;
        const float* ks_h = k_scale + kv_base;
        const float* vs_h = v_scale + kv_base;

        esimd::simd<float, 128> acc(0.0f);
        float m = -1.0e30f;
        float l = 0.0f;

        auto visit_tok = [&](int t) SYCL_ESIMD_FUNCTION {
            const esimd::simd<int32_t, 32> ki = esimd::block_load<int32_t, 32>(
                reinterpret_cast<const int32_t*>(k_h + static_cast<size_t>(t) * kKvqsaD), kKvqsaA16);
            const esimd::simd<int32_t, 32> dp = esimd::dp4a<int32_t>(zero32, q_i32, ki);
            const float s = static_cast<float>(esimd::reduce<int32_t>(dp, std::plus<>{})) * ks_h[t] * q_sc;
            const float nm = (l == 0.0f) ? s : ((s > m) ? s : m);
            const float alpha = (l == 0.0f) ? 0.0f : esimd::exp2(m - nm);
            const float p = esimd::exp2(esimd::max<float>(s - nm, -126.0f));
            l = l * alpha + p;
            m = nm;
            const float pv = p * vs_h[t];
            esimd::simd<int32_t, 32> vi = esimd::block_load<int32_t, 32>(
                reinterpret_cast<const int32_t*>(v_h + static_cast<size_t>(t) * kKvqsaD), kKvqsaA16);
            const esimd::simd<int8_t, 128> vq = vi.template bit_cast_view<int8_t>().read();
            acc = acc * alpha + pv * esimd::convert<float>(vq);
        };

        const int nb = *active_count;
        if (nb >= 0) {
            const int per = (nb + kKvqsaSplitK - 1) / kKvqsaSplitK;
            const int b0 = split * per;
            const int b1 = (b0 + per < nb) ? (b0 + per) : nb;
            for (int i = b0; i < b1; ++i) {
                const int tok0 = active_blocks[i] * kBlockSize;
                visit_tok(tok0 + 0);
                visit_tok(tok0 + 1);
                visit_tok(tok0 + 2);
                visit_tok(tok0 + 3);
            }
            if (split == kKvqsaSplitK - 1) {
                const int tail_start = ((pos0 + 1) / kBlockSize) * kBlockSize;
                for (int t = tail_start; t <= my_hi; ++t) visit_tok(t);
            }
        } else {
            const int total_keys = my_hi + 1;
            const int per = (total_keys + kKvqsaSplitK - 1) / kKvqsaSplitK;
            const int t0 = split * per;
            const int t1 = (t0 + per < total_keys) ? (t0 + per) : total_keys;
            for (int t = t0; t < t1; ++t) visit_tok(t);
        }

        const size_t ml_stride = static_cast<size_t>(num_heads) * kKvqsaSplitK;
        const size_t ml_idx = static_cast<size_t>(r) * ml_stride +
                              static_cast<size_t>(head) * kKvqsaSplitK + split;
        partial_m[ml_idx] = m;
        partial_l[ml_idx] = l;
        esimd::block_store<float, 64>(partial_o + ml_idx * kKvqsaD, acc.template select<64, 1>(0).read(), kKvqsaA16);
        esimd::block_store<float, 64>(partial_o + ml_idx * kKvqsaD + 64, acc.template select<64, 1>(64).read(), kKvqsaA16);
    }
};

struct KvqsaVerifyStage1EsimdDp4aTreeCtrlKernel {
    const bf16* q_ptr;
    const int8_t* k_i8;
    const int8_t* v_i8;
    const float* k_scale;
    const float* v_scale;
    const int32_t* active_blocks;
    const int32_t* active_count;
    float* partial_o;
    float* partial_m;
    float* partial_l;
    const aurex::GraphControl* d_ctrl;
    int num_heads;
    int num_kv_heads;
    int cache_rows;
    float scale_log2e;
    const MuseTreeVerifyCtrl* d_tree;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int gid = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int split = gid % kKvqsaSplitK;
        const int tmp = gid / kKvqsaSplitK;
        const int kv_h = tmp % num_kv_heads;
        const int r = tmp / num_kv_heads;
        const int head = kv_h * 16 + tid;
        const int pos0 = d_ctrl->step;
        const int my_hi = pos0 + r;
        const bool use_tree = (d_tree != nullptr && d_tree->active != 0);
        const uint16_t anc = use_tree ? d_tree->anc_mask[r] : static_cast<uint16_t>(0xFFFFu);

        const bf16* qp = q_ptr + (static_cast<size_t>(r) * static_cast<size_t>(num_heads) + head) * kKvqsaD;
        esimd::simd<float, 128> qf = esimd::convert<float>(esimd::block_load<bf16, 128>(qp, kKvqsaA16));
        const float amax = esimd::hmax<float>(esimd::abs<float>(qf));
        const float q_sc = ((amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 1.0f) * scale_log2e;
        const float q_inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        esimd::simd<int8_t, 128> q_s8 = esimd::convert<int8_t>(
            esimd::max<float>(-127.0f, esimd::min<float>(127.0f, esimd::rnde<float>(qf * q_inv))));
        const esimd::simd<int32_t, 32> q_i32 = q_s8.template bit_cast_view<int32_t>().read();
        const esimd::simd<int32_t, 32> zero32(0);

        const size_t kv_base = static_cast<size_t>(kv_h) * static_cast<size_t>(cache_rows);
        const int8_t* k_h = k_i8 + kv_base * kKvqsaD;
        const int8_t* v_h = v_i8 + kv_base * kKvqsaD;
        const float* ks_h = k_scale + kv_base;
        const float* vs_h = v_scale + kv_base;

        esimd::simd<float, 128> acc(0.0f);
        float m = -1.0e30f;
        float l = 0.0f;

        auto visit_tok = [&](int t) SYCL_ESIMD_FUNCTION {
            const esimd::simd<int32_t, 32> ki = esimd::block_load<int32_t, 32>(
                reinterpret_cast<const int32_t*>(k_h + static_cast<size_t>(t) * kKvqsaD), kKvqsaA16);
            const esimd::simd<int32_t, 32> dp = esimd::dp4a<int32_t>(zero32, q_i32, ki);
            const float s = static_cast<float>(esimd::reduce<int32_t>(dp, std::plus<>{})) * ks_h[t] * q_sc;
            const float nm = (l == 0.0f) ? s : ((s > m) ? s : m);
            const float alpha = (l == 0.0f) ? 0.0f : esimd::exp2(m - nm);
            const float p = esimd::exp2(esimd::max<float>(s - nm, -126.0f));
            l = l * alpha + p;
            m = nm;
            const float pv = p * vs_h[t];
            esimd::simd<int32_t, 32> vi = esimd::block_load<int32_t, 32>(
                reinterpret_cast<const int32_t*>(v_h + static_cast<size_t>(t) * kKvqsaD), kKvqsaA16);
            const esimd::simd<int8_t, 128> vq = vi.template bit_cast_view<int8_t>().read();
            acc = acc * alpha + pv * esimd::convert<float>(vq);
        };

        const int nb = *active_count;
        if (nb >= 0) {
            const int per = (nb + kKvqsaSplitK - 1) / kKvqsaSplitK;
            const int b0 = split * per;
            const int b1 = (b0 + per < nb) ? (b0 + per) : nb;
            for (int i = b0; i < b1; ++i) {
                const int tok0 = active_blocks[i] * kBlockSize;
                visit_tok(tok0 + 0);
                visit_tok(tok0 + 1);
                visit_tok(tok0 + 2);
                visit_tok(tok0 + 3);
            }
            if (split == kKvqsaSplitK - 1) {
                const int tail_start = ((pos0 + 1) / kBlockSize) * kBlockSize;
                for (int t = tail_start; t <= my_hi; ++t) {
                    if (!use_tree || t < pos0 || (((anc >> (t - pos0)) & 1u) != 0u)) {
                        visit_tok(t);
                    }
                }
            }
        } else {
            const int total_keys = my_hi + 1;
            const int per = (total_keys + kKvqsaSplitK - 1) / kKvqsaSplitK;
            const int t0 = split * per;
            const int t1 = (t0 + per < total_keys) ? (t0 + per) : total_keys;
            for (int t = t0; t < t1; ++t) {
                if (!use_tree || t < pos0 || (((anc >> (t - pos0)) & 1u) != 0u)) {
                    visit_tok(t);
                }
            }
        }

        const size_t ml_stride = static_cast<size_t>(num_heads) * kKvqsaSplitK;
        const size_t ml_idx = static_cast<size_t>(r) * ml_stride +
                              static_cast<size_t>(head) * kKvqsaSplitK + split;
        partial_m[ml_idx] = m;
        partial_l[ml_idx] = l;
        esimd::block_store<float, 64>(partial_o + ml_idx * kKvqsaD, acc.template select<64, 1>(0).read(), kKvqsaA16);
        esimd::block_store<float, 64>(partial_o + ml_idx * kKvqsaD + 64, acc.template select<64, 1>(64).read(), kKvqsaA16);
    }
};

} // namespace

bool MuseKvqsa13Global::AppendVerifyL0(
    aurex::Context& actx,
    ze_command_list_handle_t cl,
    SessionState& st,
    int gi,
    const bf16* normed_x,
    const bf16* q_ptr,
    const int8_t* k_i8,
    const int8_t* v_i8,
    const float* k_scale,
    const float* v_scale,
    float* partials,
    const aurex::GraphControl* d_ctrl,
    int rows,
    int num_heads,
    int num_kv_heads,
    int cache_rows,
    const MuseTreeVerifyCtrl* d_tree) const {
    if (gi < 0 || gi >= n_global_ || rows < 1 || rows > 16 || num_heads != num_kv_heads * 16) return false;
    if (false) {
        actx.sycl_queue().parallel_for(sycl::nd_range<1>(16, 16), KvqsaVerifyProjQkVec8CtrlKernel{});
        actx.sycl_queue().parallel_for(sycl::nd_range<1>(16, 16), KvqsaVerifyNormRingCtrlKernel{});
        actx.sycl_queue().parallel_for(sycl::nd_range<1>(16, 16), KvqsaVerifyCloseBlocksCtrlKernel{});
        actx.sycl_queue().parallel_for(sycl::nd_range<1>(256, 256), KvqsaVerifyScoreHistCtrlKernel{});
        actx.sycl_queue().parallel_for(sycl::nd_range<1>(256, 256), KvqsaCompactCtrlKernel{});
        actx.sycl_queue().parallel_for(sycl::nd_range<1>(256, 256), KvqsaCompactCountCtrlKernel{});
        actx.sycl_queue().parallel_for(sycl::nd_range<1>(256, 256), KvqsaCompactScatterCtrlKernel{});
        actx.sycl_queue().parallel_for(sycl::nd_range<1>(16, 16), KvqsaVerifyStage1EsimdDp4aCtrlKernel{});
        actx.sycl_queue().parallel_for(sycl::nd_range<1>(16, 16), KvqsaVerifyStage1EsimdDp4aTreeCtrlKernel{});
    }

    const bf16* wqk = w_qk_[static_cast<size_t>(gi)];
    const float* norms = norms_[static_cast<size_t>(gi)];
    float* proj = st.proj_f;
    sycl::half* q_h = st.q_h;
    float* k_ring = st.k_raw_ring[static_cast<size_t>(gi)];
    sycl::half* k_blk = st.k_blk[static_cast<size_t>(gi)];
    float* scores = st.scores;
    uint32_t* hist = st.hist;
    int32_t* active_blocks = st.active_blocks;
    int32_t* active_count = st.active_count;
    const int H = hidden_;
    const float eps = eps_;
    const int max_b = st.max_blocks;
    const int min_pos = min_sparse_pos_;
    const int sink_p = sink_pages_;
    const int rec_p = recent_pages_;
    const int top_k = top_k_blocks_;
    const int active_cap = st.active_cap;

    auto bar = [&]() { kvqsa_l0_check(zeCommandListAppendBarrier(cl, nullptr, 0, nullptr), "vbar"); };
    uint64_t* pts = (kvqsa_prof_enabled() && st.prof_ts)
        ? (st.prof_ts + static_cast<size_t>(gi) * 7u)
        : nullptr;
    if (pts) (void)zeCommandListAppendWriteGlobalTimestamp(cl, pts + 0, nullptr, 0, nullptr);

    {
        ze_kernel_handle_t zk = get_or_load_kvqsa_l0<KvqsaVerifyProjQkVec8CtrlKernel>(actx, "kvqsa_v_proj_qk_4x1", 5);
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(normed_x), &normed_x), "vk1 a0");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(wqk), &wqk), "vk1 a1");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(proj), &proj), "vk1 a2");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(rows), &rows), "vk1 a3");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(H), &H), "vk1 a4");
        kvqsa_l0_check(zeKernelSetGroupSize(zk, 16, 1, 1), "vk1 gs");
        ze_group_count_t g{static_cast<uint32_t>(((rows + 3) / 4) * kProjQKDim), 1, 1};
        kvqsa_l0_check(zeCommandListAppendLaunchKernel(cl, zk, &g, nullptr, 0, nullptr), "vk1 launch");
    }
    bar();
    {
        ze_kernel_handle_t zk = get_or_load_kvqsa_l0<KvqsaVerifyNormRingCtrlKernel>(actx, "kvqsa_v_norm_ring", 6);
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(proj), &proj), "vk2 a0");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(norms), &norms), "vk2 a1");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(q_h), &q_h), "vk2 a2");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(k_ring), &k_ring), "vk2 a3");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(d_ctrl), &d_ctrl), "vk2 a4");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(eps), &eps), "vk2 a5");
        kvqsa_l0_check(zeKernelSetGroupSize(zk, 16, 1, 1), "vk2 gs");
        ze_group_count_t g{static_cast<uint32_t>(rows * 5), 1, 1};
        kvqsa_l0_check(zeCommandListAppendLaunchKernel(cl, zk, &g, nullptr, 0, nullptr), "vk2 launch");
    }
    bar();
    {
        ze_kernel_handle_t zk = get_or_load_kvqsa_l0<KvqsaVerifyCloseBlocksCtrlKernel>(actx, "kvqsa_v_close_blk", 7);
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(norms), &norms), "vk3 a0");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(k_ring), &k_ring), "vk3 a1");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(k_blk), &k_blk), "vk3 a2");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(d_ctrl), &d_ctrl), "vk3 a3");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(rows), &rows), "vk3 a4");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(max_b), &max_b), "vk3 a5");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 6, sizeof(eps), &eps), "vk3 a6");
        kvqsa_l0_check(zeKernelSetGroupSize(zk, 16, 1, 1), "vk3 gs");
        ze_group_count_t g{static_cast<uint32_t>((rows + kBlockSize - 1) / kBlockSize + 1), 1, 1};
        kvqsa_l0_check(zeCommandListAppendLaunchKernel(cl, zk, &g, nullptr, 0, nullptr), "vk3 launch");
    }
    bar();
    if (pts) (void)zeCommandListAppendWriteGlobalTimestamp(cl, pts + 1, nullptr, 0, nullptr);
    {
        ze_kernel_handle_t zk = get_or_load_kvqsa_l0<KvqsaVerifyScoreHistCtrlKernel>(actx, "kvqsa_v_score_hist", 11);
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(q_h), &q_h), "vk4 a0");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(k_blk), &k_blk), "vk4 a1");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(scores), &scores), "vk4 a2");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(hist), &hist), "vk4 a3");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(d_ctrl), &d_ctrl), "vk4 a4");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(rows), &rows), "vk4 a5");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 6, sizeof(max_b), &max_b), "vk4 a6");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 7, sizeof(min_pos), &min_pos), "vk4 a7");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 8, sizeof(sink_p), &sink_p), "vk4 a8");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 9, sizeof(rec_p), &rec_p), "vk4 a9");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 10, sizeof(top_k), &top_k), "vk4 a10");
        kvqsa_l0_check(zeKernelSetGroupSize(zk, 256, 1, 1), "vk4 gs");
        ze_group_count_t g{128, 1, 1};
        kvqsa_l0_check(zeCommandListAppendLaunchKernel(cl, zk, &g, nullptr, 0, nullptr), "vk4 launch");
    }
    bar();
    if (pts) (void)zeCommandListAppendWriteGlobalTimestamp(cl, pts + 2, nullptr, 0, nullptr);
    if (kvqsa_fast_compact_enabled() && st.compact_wg_counts && st.compact_cutoff) {
        uint32_t* wg_counts = st.compact_wg_counts;
        float* cut_ptr = st.compact_cutoff;
        {
            ze_kernel_handle_t zk = get_or_load_kvqsa_l0<KvqsaCompactCountCtrlKernel>(actx, "kvqsa_compact_cnt", 13);
            kvqsa_l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(scores), &scores), "vk5a a0");
            kvqsa_l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(hist), &hist), "vk5a a1");
            kvqsa_l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(active_blocks), &active_blocks), "vk5a a2");
            kvqsa_l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(active_count), &active_count), "vk5a a3");
            kvqsa_l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(wg_counts), &wg_counts), "vk5a a4");
            kvqsa_l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(cut_ptr), &cut_ptr), "vk5a a5");
            kvqsa_l0_check(zeKernelSetArgumentValue(zk, 6, sizeof(d_ctrl), &d_ctrl), "vk5a a6");
            kvqsa_l0_check(zeKernelSetArgumentValue(zk, 7, sizeof(max_b), &max_b), "vk5a a7");
            kvqsa_l0_check(zeKernelSetArgumentValue(zk, 8, sizeof(min_pos), &min_pos), "vk5a a8");
            kvqsa_l0_check(zeKernelSetArgumentValue(zk, 9, sizeof(sink_p), &sink_p), "vk5a a9");
            kvqsa_l0_check(zeKernelSetArgumentValue(zk, 10, sizeof(rec_p), &rec_p), "vk5a a10");
            kvqsa_l0_check(zeKernelSetArgumentValue(zk, 11, sizeof(top_k), &top_k), "vk5a a11");
            kvqsa_l0_check(zeKernelSetArgumentValue(zk, 12, sizeof(active_cap), &active_cap), "vk5a a12");
            kvqsa_l0_check(zeKernelSetGroupSize(zk, 256, 1, 1), "vk5a gs");
            ze_group_count_t g{static_cast<uint32_t>(kCompactWgs), 1, 1};
            kvqsa_l0_check(zeCommandListAppendLaunchKernel(cl, zk, &g, nullptr, 0, nullptr), "vk5a launch");
        }
        bar();
        {
            ze_kernel_handle_t zk = get_or_load_kvqsa_l0<KvqsaCompactScatterCtrlKernel>(actx, "kvqsa_compact_sct", 13);
            kvqsa_l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(scores), &scores), "vk5b a0");
            kvqsa_l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(hist), &hist), "vk5b a1");
            kvqsa_l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(active_blocks), &active_blocks), "vk5b a2");
            kvqsa_l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(active_count), &active_count), "vk5b a3");
            kvqsa_l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(wg_counts), &wg_counts), "vk5b a4");
            kvqsa_l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(cut_ptr), &cut_ptr), "vk5b a5");
            kvqsa_l0_check(zeKernelSetArgumentValue(zk, 6, sizeof(d_ctrl), &d_ctrl), "vk5b a6");
            kvqsa_l0_check(zeKernelSetArgumentValue(zk, 7, sizeof(max_b), &max_b), "vk5b a7");
            kvqsa_l0_check(zeKernelSetArgumentValue(zk, 8, sizeof(min_pos), &min_pos), "vk5b a8");
            kvqsa_l0_check(zeKernelSetArgumentValue(zk, 9, sizeof(sink_p), &sink_p), "vk5b a9");
            kvqsa_l0_check(zeKernelSetArgumentValue(zk, 10, sizeof(rec_p), &rec_p), "vk5b a10");
            kvqsa_l0_check(zeKernelSetArgumentValue(zk, 11, sizeof(top_k), &top_k), "vk5b a11");
            kvqsa_l0_check(zeKernelSetArgumentValue(zk, 12, sizeof(active_cap), &active_cap), "vk5b a12");
            kvqsa_l0_check(zeKernelSetGroupSize(zk, 256, 1, 1), "vk5b gs");
            ze_group_count_t g{static_cast<uint32_t>(kCompactWgs), 1, 1};
            kvqsa_l0_check(zeCommandListAppendLaunchKernel(cl, zk, &g, nullptr, 0, nullptr), "vk5b launch");
        }
    } else {
        ze_kernel_handle_t zk = get_or_load_kvqsa_l0<KvqsaCompactCtrlKernel>(actx, "kvqsa_compact", 11);
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(scores), &scores), "vk5 a0");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(hist), &hist), "vk5 a1");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(active_blocks), &active_blocks), "vk5 a2");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(active_count), &active_count), "vk5 a3");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(d_ctrl), &d_ctrl), "vk5 a4");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(max_b), &max_b), "vk5 a5");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 6, sizeof(min_pos), &min_pos), "vk5 a6");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 7, sizeof(sink_p), &sink_p), "vk5 a7");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 8, sizeof(rec_p), &rec_p), "vk5 a8");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 9, sizeof(top_k), &top_k), "vk5 a9");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 10, sizeof(active_cap), &active_cap), "vk5 a10");
        kvqsa_l0_check(zeKernelSetGroupSize(zk, 256, 1, 1), "vk5 gs");
        ze_group_count_t g{1, 1, 1};
        kvqsa_l0_check(zeCommandListAppendLaunchKernel(cl, zk, &g, nullptr, 0, nullptr), "vk5 launch");
    }
    bar();
    if (pts) (void)zeCommandListAppendWriteGlobalTimestamp(cl, pts + 3, nullptr, 0, nullptr);
    {
        const size_t total_qh = static_cast<size_t>(rows) * static_cast<size_t>(num_heads);
        float* partial_o = partials;
        float* partial_m = partials + total_qh * kKvqsaSplitK * kKvqsaD;
        float* partial_l = partial_m + total_qh * kKvqsaSplitK;
        const float scale_log2e = (1.0f / std::sqrt(128.0f)) * kLog2e;
        ze_kernel_handle_t zk = d_tree
            ? get_or_load_kvqsa_l0<KvqsaVerifyStage1EsimdDp4aTreeCtrlKernel>(actx, "kvqsa_v_s1_dp4a_tree", 16)
            : get_or_load_kvqsa_l0<KvqsaVerifyStage1EsimdDp4aCtrlKernel>(actx, "kvqsa_v_s1_dp4a", 15);
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(q_ptr), &q_ptr), "vk6 a0");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(k_i8), &k_i8), "vk6 a1");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(v_i8), &v_i8), "vk6 a2");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(k_scale), &k_scale), "vk6 a3");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(v_scale), &v_scale), "vk6 a4");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(active_blocks), &active_blocks), "vk6 a5");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 6, sizeof(active_count), &active_count), "vk6 a6");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 7, sizeof(partial_o), &partial_o), "vk6 a7");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 8, sizeof(partial_m), &partial_m), "vk6 a8");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 9, sizeof(partial_l), &partial_l), "vk6 a9");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 10, sizeof(d_ctrl), &d_ctrl), "vk6 a10");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 11, sizeof(num_heads), &num_heads), "vk6 a11");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 12, sizeof(num_kv_heads), &num_kv_heads), "vk6 a12");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 13, sizeof(cache_rows), &cache_rows), "vk6 a13");
        kvqsa_l0_check(zeKernelSetArgumentValue(zk, 14, sizeof(scale_log2e), &scale_log2e), "vk6 a14");
        if (d_tree) {
            kvqsa_l0_check(zeKernelSetArgumentValue(zk, 15, sizeof(d_tree), &d_tree), "vk6 a15");
        }
        kvqsa_l0_check(zeKernelSetGroupSize(zk, 16, 1, 1), "vk6 gs");
        ze_group_count_t g{static_cast<uint32_t>(rows * num_kv_heads * kKvqsaSplitK), 1, 1};
        kvqsa_l0_check(zeCommandListAppendLaunchKernel(cl, zk, &g, nullptr, 0, nullptr), "vk6 launch");
    }
    if (pts) {
        bar();
        (void)zeCommandListAppendWriteGlobalTimestamp(cl, pts + 4, nullptr, 0, nullptr);
    }
    return true;
}

} // namespace ops
