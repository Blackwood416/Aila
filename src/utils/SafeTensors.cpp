#include "SafeTensors.hpp"
#include "base/Profiling.hpp"
#include "utils/DeviceException.hpp"
#include <stdexcept>
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <limits>
#include <system_error>
#include <unordered_set>
#include <fstream>
#include <iterator>
#include <chrono>
#include <thread>

// ============================================================
// ModelWeights 实现
// ============================================================

Tensor& ModelWeights::get(const std::string& name) {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        throw std::runtime_error("Weight not found: " + name);
    }
    return it->second;
}

const Tensor& ModelWeights::get(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        throw std::runtime_error("Weight not found: " + name);
    }
    return it->second;
}

bool ModelWeights::has(const std::string& name) const {
    return tensors_.find(name) != tensors_.end();
}

void ModelWeights::put(const std::string& name, Tensor tensor) {
    tensors_.emplace(name, std::move(tensor));
}

void ModelWeights::replace(const std::string& name, Tensor tensor) {
    tensors_.erase(name);
    tensors_.emplace(name, std::move(tensor));
}

void ModelWeights::erase(const std::string& name) {
    tensors_.erase(name);
}

ModelWeightsEraseStats ModelWeights::erase_with_prefix(const std::string& prefix) {
    ModelWeightsEraseStats stats;
    if (prefix.empty()) {
        return stats;
    }

    std::vector<std::string> erased_names;
    for (const auto& pair : tensors_) {
        if (pair.first.rfind(prefix, 0) == 0) {
            stats.bytes += pair.second.size_bytes();
            erased_names.push_back(pair.first);
        }
    }

    stats.count = erased_names.size();
    for (const std::string& name : erased_names) {
        tensors_.erase(name);
    }
    return stats;
}

std::vector<std::string> ModelWeights::names() const {
    std::vector<std::string> result;
    result.reserve(tensors_.size());
    for (const auto& pair : tensors_) {
        result.push_back(pair.first);
    }
    std::sort(result.begin(), result.end());
    return result;
}

bool ModelWeights::has_host(const std::string& name) const {
    return host_index_.find(name) != host_index_.end();
}

HostTensorView ModelWeights::host_view(const std::string& name) const {
    auto it = host_index_.find(name);
    if (it == host_index_.end()) {
        throw std::runtime_error("Host weight not found: " + name);
    }
    const auto& entry = it->second;
    HostTensorView view;
    view.ptr = entry.data_ptr;
    view.shape.assign(entry.meta.shape.dims, entry.meta.shape.dims + entry.meta.shape.ndims);
    view.dtype = entry.meta.dtype;
    view.bytes = entry.meta.byte_offset_end - entry.meta.byte_offset_start;
    view.file_span = entry.file_span;
    return view;
}

std::vector<std::string> ModelWeights::host_names() const {
    std::vector<std::string> names;
    names.reserve(host_index_.size());
    for (const auto& [name, _] : host_index_) {
        names.push_back(name);
    }
    return names;
}

size_t ModelWeights::host_size() const {
    return host_index_.size();
}

size_t ModelWeights::release_unused_shards(const std::vector<std::string>& keep_prefixes) {
    if (mmaps_.empty()) return 0;
    std::vector<bool> keep(mmaps_.size(), false);
    for (const auto& [name, entry] : host_index_) {
        if (entry.shard_index >= keep.size() || keep[entry.shard_index]) continue;
        for (const auto& prefix : keep_prefixes) {
            if (!prefix.empty() && name.rfind(prefix, 0) == 0) {
                keep[entry.shard_index] = true;
                break;
            }
        }
    }
    size_t released = 0;
    for (size_t i = 0; i < mmaps_.size(); ++i) {
        if (!keep[i] && mmaps_[i]) {
            mmaps_[i].reset();
            ++released;
        }
    }
    if (released > 0) {
        for (auto it = host_index_.begin(); it != host_index_.end();) {
            const size_t idx = it->second.shard_index;
            if (idx < keep.size() && !keep[idx]) {
                it = host_index_.erase(it);
            } else {
                ++it;
            }
        }
    }
    return released;
}

size_t ModelWeights::release_shard(size_t shard_index) {
    if (shard_index >= mmaps_.size() || !mmaps_[shard_index]) {
        return 0;
    }
    mmaps_[shard_index].reset();
    for (auto it = host_index_.begin(); it != host_index_.end();) {
        if (it->second.shard_index == shard_index) {
            it = host_index_.erase(it);
        } else {
            ++it;
        }
    }
    return 1;
}


// ============================================================
// DataType -> aila::DType 转换
// ============================================================

aila::DType to_aila_dtype(DataType dt) {
    switch (dt) {
        case DT_F16:  return aila::DType::f16;
        case DT_BF16: return aila::DType::bf16;
        case DT_F32:  return aila::DType::f32;
        case DT_F64:  return aila::DType::f64;
        case DT_U8:   return aila::DType::u8;
        case DT_S8:   return aila::DType::s8;
        case DT_I32:  return aila::DType::s32;
        case DT_U32:  return aila::DType::u32;
        default:
            throw std::runtime_error("Unsupported data type");
    }
}

namespace {

constexpr uint64_t kMaxSafetensorsHeaderBytes = 100ULL * 1024ULL * 1024ULL;

struct SafetensorsHeaderView {
    uint64_t header_size = 0;
    const uint8_t* tensor_data_start = nullptr;
    uint64_t tensor_data_offset = 0;
    size_t remaining_file_bytes = 0;
    std::string json_str;
};

SafetensorsHeaderView parse_safetensors_header_view(const uint8_t* raw_ptr,
                                                    size_t mmap_size,
                                                    const std::string& path) {
    if (raw_ptr == nullptr || mmap_size < 8) {
        throw std::runtime_error("Invalid or truncated safetensors file: " + path);
    }

    uint64_t header_size = 0;
    std::memcpy(&header_size, raw_ptr, sizeof(header_size));

    if (header_size > kMaxSafetensorsHeaderBytes) {
        throw std::runtime_error(
            "Safetensors header exceeds maximum allowed size (" +
            std::to_string(kMaxSafetensorsHeaderBytes) + " bytes) in: " + path);
    }

    const size_t max_header_in_file = mmap_size - 8;
    if (header_size > static_cast<uint64_t>(max_header_in_file)) {
        throw std::runtime_error("Corrupted safetensors header size in: " + path);
    }

    const size_t header_bytes = static_cast<size_t>(header_size);
    SafetensorsHeaderView view;
    view.header_size = header_size;
    view.tensor_data_offset = 8 + header_size;
    view.tensor_data_start = raw_ptr + 8 + header_bytes;
    view.remaining_file_bytes = max_header_in_file - header_bytes;
    view.json_str.assign(reinterpret_cast<const char*>(raw_ptr + 8), header_bytes);
    return view;
}

size_t safetensors_dtype_size(DataType dt) {
    switch (dt) {
        case DT_F16:
        case DT_BF16:
            return 2;
        case DT_F32:
        case DT_I32:
        case DT_U32:
            return 4;
        case DT_F64:
        case DT_I64:
            return 8;
        case DT_U8:
        case DT_S8:
            return 1;
        default:
            return 0;
    }
}

size_t compute_expected_tensor_bytes(const TensorMeta& meta, const std::string& name) {
    if (meta.shape.ndims < 0 || meta.shape.ndims > TensorShape::MAX_DIMS) {
        throw std::runtime_error("Invalid tensor rank for '" + name + "'");
    }

    if (meta.shape.ndims == 0) {
        const size_t elem_size = safetensors_dtype_size(meta.dtype);
        if (elem_size == 0) {
            throw std::runtime_error("Unsupported or unknown dtype for tensor '" + name + "'");
        }
        return elem_size;
    }

    bool has_zero = false;
    for (int i = 0; i < meta.shape.ndims; ++i) {
        const int64_t dim = meta.shape.dims[i];
        if (dim < 0) {
            throw std::runtime_error("Negative tensor dimension for '" + name + "'");
        }
        if (dim == 0) {
            has_zero = true;
        }
    }
    if (has_zero) {
        return 0;
    }

    size_t numel = 1;
    for (int i = 0; i < meta.shape.ndims; ++i) {
        const size_t udim = static_cast<size_t>(meta.shape.dims[i]);
        if (numel > std::numeric_limits<size_t>::max() / udim) {
            throw std::runtime_error("Tensor element count overflow for '" + name + "'");
        }
        numel *= udim;
    }
    if (numel > static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
        throw std::runtime_error("Tensor element count exceeds int64_t range for '" + name + "'");
    }

    const size_t elem_size = safetensors_dtype_size(meta.dtype);
    if (elem_size == 0) {
        throw std::runtime_error("Unsupported or unknown dtype for tensor '" + name + "'");
    }
    if (numel > std::numeric_limits<size_t>::max() / elem_size) {
        throw std::runtime_error("Tensor byte size overflow for '" + name + "'");
    }
    return numel * elem_size;
}

void validate_tensor_meta(const std::string& name,
                          const TensorMeta& meta,
                          size_t remaining_file_bytes) {
    if (meta.byte_offset_start > meta.byte_offset_end) {
        throw std::runtime_error("Invalid data_offsets (start > end) for tensor '" + name + "'");
    }
    if (meta.byte_offset_end > remaining_file_bytes) {
        throw std::runtime_error("Tensor data_offsets exceed mapped file size for '" + name + "'");
    }
    const size_t span_bytes = meta.byte_offset_end - meta.byte_offset_start;
    const size_t expected_bytes = compute_expected_tensor_bytes(meta, name);
    const bool scalar_empty_ok = (meta.shape.ndims == 0 && span_bytes == 0);
    if (span_bytes != expected_bytes && !scalar_empty_ok) {
        throw std::runtime_error(
            "Tensor byte size mismatch for '" + name + "': span is " +
            std::to_string(span_bytes) + " bytes, expected " +
            std::to_string(expected_bytes) + " bytes");
    }
}

void validate_shard_name_lexical(std::string_view shard_name) {
    namespace fs = std::filesystem;

    if (shard_name.empty()) {
        throw std::runtime_error("Invalid safetensors index: empty shard name");
    }
    if (shard_name.find('\0') != std::string_view::npos) {
        throw std::runtime_error("Invalid safetensors index: shard name contains NUL byte");
    }
    if (shard_name.front() == '/' || shard_name.front() == '\\' ||
        (shard_name.size() >= 2 && shard_name[1] == ':')) {
        throw std::runtime_error(
            "Invalid safetensors index: absolute shard path is not allowed: " +
            std::string(shard_name));
    }

    const fs::path shard_path(shard_name);
    if (shard_path.is_absolute() || shard_path.has_root_name() || shard_path.has_root_directory()) {
        throw std::runtime_error(
            "Invalid safetensors index: absolute shard path is not allowed: " +
            std::string(shard_name));
    }

    size_t pos = 0;
    while (pos <= shard_name.size()) {
        const size_t next = shard_name.find_first_of("/\\", pos);
        const std::string_view segment =
            (next == std::string_view::npos)
                ? shard_name.substr(pos)
                : shard_name.substr(pos, next - pos);
        if (segment == "..") {
            throw std::runtime_error(
                "Invalid safetensors index: parent directory traversal in shard path: " +
                std::string(shard_name));
        }
        if (next == std::string_view::npos) {
            break;
        }
        pos = next + 1;
    }
}

bool is_strictly_inside_dir(const std::filesystem::path& base_dir,
                            const std::filesystem::path& target) {
    auto base_it = base_dir.begin();
    auto base_end = base_dir.end();
    auto target_it = target.begin();
    auto target_end = target.end();
    for (; base_it != base_end; ++base_it, ++target_it) {
        if (target_it == target_end || *base_it != *target_it) {
            return false;
        }
    }
    return target_it != target_end;
}

std::filesystem::path canonicalize_model_dir(const std::filesystem::path& dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path canonical_base = fs::canonical(dir, ec);
    if (ec || !fs::is_directory(canonical_base, ec)) {
        throw std::runtime_error("Invalid model directory: " + dir.string());
    }
    return canonical_base;
}

std::filesystem::path resolve_contained_shard_path(const std::filesystem::path& canonical_base_dir,
                                                   const std::string& shard_name) {
    namespace fs = std::filesystem;
    validate_shard_name_lexical(shard_name);

    const fs::path candidate = canonical_base_dir / fs::path(shard_name);
    std::error_code ec;
    fs::path resolved_shard = fs::canonical(candidate, ec);
    if (ec) {
        throw std::runtime_error("Missing safetensors shard: " + candidate.string());
    }
    if (!is_strictly_inside_dir(canonical_base_dir, resolved_shard)) {
        throw std::runtime_error(
            "Safetensors shard escapes model directory: " + shard_name);
    }
    if (!fs::is_regular_file(resolved_shard, ec) || ec) {
        throw std::runtime_error(
            "Safetensors shard is not a regular file: " + resolved_shard.string());
    }
    return resolved_shard;
}

} // namespace

// ============================================================
// 解析 safetensors JSON header
// ============================================================

std::vector<std::string> ParseHeader(const std::string& header,
                                     std::unordered_map<std::string, TensorMeta>& metadata) {
    std::vector<std::string> layer_names;
    try {
        simdjson::padded_string padded_json(header);
        simdjson::ondemand::parser parser;
        simdjson::ondemand::document doc = parser.iterate(padded_json);

        for (auto field : doc.get_object()) {
            std::string_view key = field.unescaped_key();
            if (key == "__metadata__") continue;

            std::string layer_name(key);
            simdjson::ondemand::object tensor_info = field.value().get_object();
            std::string_view dtype = tensor_info["dtype"];

            TensorMeta meta{};
            meta.shape.ndims = 0;

            // dtype 转换
            if (dtype == "F16" || dtype == "float16") {
                meta.dtype = DT_F16;
            } else if (dtype == "BF16" || dtype == "bfloat16") {
                meta.dtype = DT_BF16;
            } else if (dtype == "F32" || dtype == "float32") {
                meta.dtype = DT_F32;
            } else if (dtype == "F64" || dtype == "float64") {
                meta.dtype = DT_F64;
            } else if (dtype == "U8" || dtype == "uint8") {
                meta.dtype = DT_U8;
            } else if (dtype == "S8" || dtype == "int8") {
                meta.dtype = DT_S8;
            } else if (dtype == "I32" || dtype == "int32") {
                meta.dtype = DT_I32;
            } else if (dtype == "U32" || dtype == "uint32") {
                meta.dtype = DT_U32;
            } else if (dtype == "I64" || dtype == "int64") {
                meta.dtype = DT_I64;
            } else {
                meta.dtype = DT_UNKNOWN;
                AILA_LOG_WARN("Unknown dtype: %.*s", (int)dtype.size(), dtype.data());
            }

            for (auto dim_val : tensor_info["shape"].get_array()) {
                int64_t dim = 0;
                if (dim_val.get_int64().get(dim) != simdjson::SUCCESS || dim < 0) {
                    throw std::runtime_error(
                        "Invalid shape dimension for tensor '" + layer_name + "'");
                }
                if (meta.shape.ndims >= TensorShape::MAX_DIMS) {
                    throw std::runtime_error(
                        "Tensor rank exceeds MAX_DIMS (" +
                        std::to_string(TensorShape::MAX_DIMS) + ") for '" + layer_name + "'");
                }
                meta.shape.push_back(dim);
            }

            uint64_t offset_values[2] = {0, 0};
            size_t offset_count = 0;
            for (auto offset_val : tensor_info["data_offsets"].get_array()) {
                if (offset_count >= 2) {
                    throw std::runtime_error(
                        "data_offsets must contain exactly 2 entries for tensor '" +
                        layer_name + "'");
                }
                uint64_t raw_offset = 0;
                if (offset_val.get_uint64().get(raw_offset) != simdjson::SUCCESS ||
                    raw_offset > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
                    throw std::runtime_error(
                        "Invalid data_offsets entry for tensor '" + layer_name + "'");
                }
                offset_values[offset_count++] = raw_offset;
            }
            if (offset_count != 2) {
                throw std::runtime_error(
                    "data_offsets must contain exactly 2 entries for tensor '" +
                    layer_name + "'");
            }
            if (offset_values[0] > offset_values[1]) {
                throw std::runtime_error(
                    "Invalid data_offsets (start > end) for tensor '" + layer_name + "'");
            }

            meta.byte_offset_start = static_cast<size_t>(offset_values[0]);
            meta.byte_offset_end = static_cast<size_t>(offset_values[1]);

            metadata[layer_name] = meta;
            layer_names.push_back(std::move(layer_name));
        }
    } catch (const std::exception& e) {
        metadata.clear();
        AILA_LOG_ERROR("[ParseHeader] Failed: %s", e.what());
        throw std::runtime_error(std::string("Failed to parse safetensors header: ") + e.what());
    }
    return layer_names;
}

// ============================================================
// 将单个 tensor 从 mmap 加载到 GPU, 返回 Tensor 对象
// ============================================================

static Tensor LoadTensorToGPU(const uint8_t* mmap_base_ptr,
                               const TensorMeta& meta,
                               Context& ctx) {
    if (meta.byte_offset_start > meta.byte_offset_end) {
        throw std::runtime_error("Invalid tensor data_offsets (start > end)");
    }
    const size_t size_in_bytes = meta.byte_offset_end - meta.byte_offset_start;
    const size_t expected_bytes = compute_expected_tensor_bytes(meta, "<tensor>");
    const bool scalar_empty_ok = (meta.shape.ndims == 0 && size_in_bytes == 0);
    if (size_in_bytes != expected_bytes && !scalar_empty_ok) {
        throw std::runtime_error(
            "Tensor byte size mismatch: span is " + std::to_string(size_in_bytes) +
            " bytes, expected " + std::to_string(expected_bytes) + " bytes");
    }

    const void* host_src_ptr = mmap_base_ptr + meta.byte_offset_start;

    // 构造 shape vector
    std::vector<int64_t> shape(meta.shape.dims, meta.shape.dims + meta.shape.ndims);
    aila::DType dnnl_dtype = to_aila_dtype(meta.dtype);
    // Use owning tensor so replacement/free lifecycle is correct.
    Tensor t = Tensor::allocate(ctx, shape, dnnl_dtype);
    if (t.size_bytes() != size_in_bytes) {
        throw std::runtime_error(
            "Allocated tensor byte size mismatch: allocated " +
            std::to_string(t.size_bytes()) + " bytes, span is " +
            std::to_string(size_in_bytes) + " bytes");
    }
    ctx.memcpy_h2d(t.data(), host_src_ptr, size_in_bytes);

    return t;
}

Tensor& ModelWeights::upload(const std::string& name, Context& ctx) {
    auto it = tensors_.find(name);
    if (it != tensors_.end()) {
        return it->second;
    }
    auto host_it = host_index_.find(name);
    if (host_it == host_index_.end()) {
        throw std::runtime_error("Host weight not found for upload: " + name);
    }
    const auto& entry = host_it->second;
    const size_t bytes = entry.meta.byte_offset_end - entry.meta.byte_offset_start;
    if (bytes == 0) {
        Tensor t;
        put(name, std::move(t));
        return get(name);
    }
    Tensor t = LoadTensorToGPU(entry.tensor_data_start, entry.meta, ctx);
    put(name, std::move(t));
    return get(name);
}

Tensor& ModelWeights::upload(const std::string& name) {
    if (!ctx_) {
        throw std::runtime_error("No Context set on ModelWeights for upload: " + name);
    }
    return upload(name, *ctx_);
}


// ============================================================
// 主加载函数
// ============================================================

ModelWeights LoadSafetensors(const std::string& path, Context& ctx) {
    ModelWeights weights;

    try {
        // 打开 mmap 文件
        weights.mmap_file_ = std::make_unique<MemoryMappedFile>(path);
        weights.shard_paths_.push_back(path);

        // 解析并校验 header 边界
        const SafetensorsHeaderView header = parse_safetensors_header_view(
            weights.mmap_file_->data(), weights.mmap_file_->size(), path);
        AILA_LOG_INFO("[SafeTensors] Header size: %llu bytes",
                      (unsigned long long)header.header_size);

        const uint8_t* tensor_data_start = header.tensor_data_start;

        std::unordered_map<std::string, TensorMeta> metadata;
        auto layer_names = ParseHeader(header.json_str, metadata);
        AILA_LOG_INFO("[SafeTensors] Found %zu tensors", layer_names.size());

        // 在分配/拷贝 GPU 内存前校验所有 tensor 的偏移与字节大小
        for (const auto& name : layer_names) {
            validate_tensor_meta(name, metadata[name], header.remaining_file_bytes);
        }

        // 加载所有 tensor 到 GPU
        size_t total_bytes = 0;
        int success = 0;
        int fail = 0;
        int skipped = 0;

        for (const auto& name : layer_names) {
            const auto& meta = metadata[name];
            // Tensor allocation/upload uses SYCL here; it does not execute
            // oneDNN primitives. Keep device failures visible to the model
            // lifecycle boundary instead of returning a partial weight set.
            aila::device_failure::RecoverNonDeviceExceptions<
                sycl::exception, aila::memory::AllocationLimitExceeded>([&] {
                const size_t bytes = meta.byte_offset_end - meta.byte_offset_start;
                if (bytes == 0) {
                    // Zero-byte tensors are metadata placeholders (e.g. bnb
                    // quant_state markers); they carry no payload.
                    skipped++;
                    return;
                }
                Tensor t = LoadTensorToGPU(tensor_data_start, meta, ctx);
                total_bytes += bytes;
                weights.put(name, std::move(t));
                success++;
            }, [&](const std::exception& e) {
                AILA_LOG_ERROR("  [FAIL] %s: %s", name.c_str(), e.what());
                fail++;
            });
        }

        AILA_LOG_INFO("[SafeTensors] Loaded %d tensors (%.2f MB) to GPU%s",
                      success, total_bytes / (1024.0 * 1024.0),
                      (fail > 0 ? (" , " + std::to_string(fail) + " failed").c_str() : ""));
        AILA_LOG_INFO("[SafeTensors] Skipped %d zero-byte metadata tensors", skipped);

    } catch (const aila::memory::AllocationLimitExceeded&) {
        throw;
    } catch (const std::exception& e) {
        AILA_LOG_ERROR("[SafeTensors] Load failed: %s", e.what());
        throw;
    }

    return weights;
}

namespace {

std::string read_text_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        return "";
    }
    return std::string((std::istreambuf_iterator<char>(in)),
                       std::istreambuf_iterator<char>());
}

void set_error(std::string* error_message, const std::string& message) {
    if (error_message) {
        *error_message = message;
    }
}

bool read_json_int64(simdjson::dom::element root, const char* key, int64_t& out) {
    simdjson::dom::element elem;
    if (root.at_key(key).get(elem) != simdjson::SUCCESS) {
        return false;
    }
    return elem.get_int64().get(out) == simdjson::SUCCESS;
}

bool read_json_float(simdjson::dom::element root, const char* key, float& out) {
    simdjson::dom::element elem;
    if (root.at_key(key).get(elem) != simdjson::SUCCESS) {
        return false;
    }

    double value = 0.0;
    if (elem.get_double().get(value) == simdjson::SUCCESS) {
        out = static_cast<float>(value);
        return true;
    }

    int64_t int_value = 0;
    if (elem.get_int64().get(int_value) == simdjson::SUCCESS) {
        out = static_cast<float>(int_value);
        return true;
    }
    return false;
}

std::string read_json_string(simdjson::dom::element root, const char* key) {
    simdjson::dom::element elem;
    if (root.at_key(key).get(elem) != simdjson::SUCCESS) {
        return "";
    }
    std::string_view sv;
    if (elem.get_string().get(sv) != simdjson::SUCCESS) {
        return "";
    }
    return std::string(sv);
}

bool infer_bnb_4bit_quant_state(Bnb4BitHostWeightRef& out,
                                int64_t in_features_hint,
                                std::string* error_message) {
    const int64_t packed_numel = out.packed_num_bytes();
    const int64_t absmax_count = out.absmax.valid() ? out.absmax.numel() : 0;
    const int64_t logical_numel = packed_numel * 2;
    if (packed_numel <= 0 || absmax_count <= 0 || logical_numel <= 0) {
        set_error(error_message, "bitsandbytes packed weight or absmax is empty: " + out.name);
        return false;
    }
    if (logical_numel % absmax_count != 0) {
        set_error(error_message, "cannot infer bitsandbytes blocksize from tensor shapes: " + out.name);
        return false;
    }
    const int64_t blocksize = logical_numel / absmax_count;
    if (blocksize <= 0 || blocksize > 4096 || (blocksize & (blocksize - 1)) != 0) {
        set_error(error_message, "invalid inferred bitsandbytes blocksize for weight: " + out.name);
        return false;
    }
    if (in_features_hint <= 0 || logical_numel % in_features_hint != 0) {
        set_error(error_message, "cannot infer bitsandbytes weight shape without a valid in_features hint: " + out.name);
        return false;
    }
    out.quant_state = {};
    out.quant_state.quant_type = "nf4";
    out.quant_state.dtype = "uint8";
    out.quant_state.blocksize = static_cast<int>(blocksize);
    out.quant_state.shape = {logical_numel / in_features_hint, in_features_hint};

    if (out.nested_absmax.valid() && out.nested_quant_map.valid()) {
        const int64_t nested_count = out.nested_absmax.numel();
        if (nested_count <= 0 || absmax_count % nested_count != 0) {
            set_error(error_message, "cannot infer bitsandbytes nested blocksize for weight: " + out.name);
            return false;
        }
        out.quant_state.nested = true;
        out.quant_state.nested_blocksize = static_cast<int>(absmax_count / nested_count);
        out.quant_state.nested_dtype = "uint8";
        out.quant_state.nested_offset = 0.0f;
    }
    return true;
}

bool infer_bnb_4bit_quant_state(Bnb4BitWeightRef& out,
                                int64_t in_features_hint,
                                std::string* error_message) {
    const int64_t packed_numel = out.packed_num_bytes();
    const int64_t absmax_count = out.absmax ? out.absmax->numel() : 0;
    const int64_t logical_numel = packed_numel * 2;
    if (packed_numel <= 0 || absmax_count <= 0 || logical_numel <= 0) {
        set_error(error_message,
                  "bitsandbytes packed weight or absmax is empty: " + out.name);
        return false;
    }
    if (logical_numel % absmax_count != 0) {
        set_error(error_message,
                  "cannot infer bitsandbytes blocksize from tensor shapes: " +
                      out.name);
        return false;
    }
    const int64_t blocksize = logical_numel / absmax_count;
    if (blocksize <= 0 || blocksize > 4096 || (blocksize & (blocksize - 1)) != 0) {
        set_error(error_message,
                  "invalid inferred bitsandbytes blocksize for weight: " + out.name);
        return false;
    }
    if (in_features_hint <= 0 || logical_numel % in_features_hint != 0) {
        set_error(error_message,
                  "cannot infer bitsandbytes weight shape without a valid "
                  "in_features hint: " + out.name);
        return false;
    }

    out.quant_state = {};
    out.quant_state.quant_type = "nf4";
    out.quant_state.dtype = "uint8";
    out.quant_state.blocksize = static_cast<int>(blocksize);
    out.quant_state.shape = {logical_numel / in_features_hint, in_features_hint};

    if (out.nested_absmax != nullptr && out.nested_quant_map != nullptr) {
        const int64_t nested_count = out.nested_absmax->numel();
        if (nested_count <= 0 || absmax_count % nested_count != 0) {
            set_error(error_message,
                      "cannot infer bitsandbytes nested blocksize for weight: " +
                          out.name);
            return false;
        }
        out.quant_state.nested = true;
        out.quant_state.nested_blocksize = static_cast<int>(absmax_count / nested_count);
        out.quant_state.nested_dtype = "uint8";
        out.quant_state.nested_offset = 0.0f;
    }
    return true;
}

std::vector<std::string> parse_sharded_safetensors_index(const std::string& index_path) {
    std::string text = read_text_file(index_path);
    if (text.empty()) {
        throw std::runtime_error("Empty or unreadable safetensors index: " + index_path);
    }

    simdjson::dom::parser parser;
    simdjson::dom::element root = parser.parse(text);

    simdjson::dom::element weight_map_elem;
    if (root.at_key("weight_map").get(weight_map_elem) != simdjson::SUCCESS) {
        throw std::runtime_error("Invalid safetensors index: missing weight_map");
    }

    simdjson::dom::object weight_map;
    if (weight_map_elem.get_object().get(weight_map) != simdjson::SUCCESS) {
        throw std::runtime_error("Invalid safetensors index: weight_map is not an object");
    }

    std::unordered_set<std::string> unique_shards;
    for (auto field : weight_map) {
        std::string_view shard_sv;
        if (field.value.get_string().get(shard_sv) != simdjson::SUCCESS) {
            throw std::runtime_error("Invalid safetensors index: shard name is not a string");
        }
        validate_shard_name_lexical(shard_sv);
        unique_shards.emplace(shard_sv);
    }

    std::vector<std::string> shards(unique_shards.begin(), unique_shards.end());
    std::sort(shards.begin(), shards.end());
    return shards;
}

} // namespace

bool parse_bnb_4bit_quant_state_json(const std::string& json_text,
                                     Bnb4BitQuantState& out,
                                     std::string* error_message) {
    out = {};
    try {
        simdjson::padded_string padded_json(json_text);
        simdjson::dom::parser parser;
        simdjson::dom::element root = parser.parse(padded_json);

        out.quant_type = read_json_string(root, "quant_type");
        out.dtype = read_json_string(root, "dtype");

        int64_t blocksize = 0;
        if (!read_json_int64(root, "blocksize", blocksize)) {
            set_error(error_message, "bitsandbytes quant_state is missing blocksize");
            return false;
        }
        out.blocksize = static_cast<int>(blocksize);

        simdjson::dom::element shape_elem;
        if (root.at_key("shape").get(shape_elem) != simdjson::SUCCESS) {
            set_error(error_message, "bitsandbytes quant_state is missing shape");
            return false;
        }
        out.shape.clear();
        for (auto value : shape_elem.get_array()) {
            int64_t dim = 0;
            if (value.get_int64().get(dim) != simdjson::SUCCESS) {
                set_error(error_message, "bitsandbytes quant_state shape contains a non-integer value");
                return false;
            }
            out.shape.push_back(dim);
        }

        int64_t nested_blocksize = 0;
        if (read_json_int64(root, "nested_blocksize", nested_blocksize)) {
            out.nested = true;
            out.nested_blocksize = static_cast<int>(nested_blocksize);
        }
        std::string nested_dtype = read_json_string(root, "nested_dtype");
        if (!nested_dtype.empty()) {
            out.nested = true;
            out.nested_dtype = nested_dtype;
        }
        float nested_offset = 0.0f;
        if (read_json_float(root, "nested_offset", nested_offset)) {
            out.nested = true;
            out.nested_offset = nested_offset;
        }
        return true;
    } catch (const std::exception& e) {
        set_error(error_message, std::string("parse bitsandbytes quant_state failed: ") + e.what());
        return false;
    }
}

// Bitsandbytes checkpoints exported by recent transformers/bnb store an empty
// `quant_state.bitsandbytes__nf4` tensor and rely on the side tensors
// (absmax / nested_absmax / nested_quant_map / quant_map) to reconstruct the
// quant state. Blocksize and nested blocksize are derived from tensor shapes.


bool LoadBnb4BitWeightRef(Context& ctx,
                          ModelWeights& weights,
                          const std::string& name,
                          Bnb4BitWeightRef& out,
                          std::string* error_message,
                          int64_t in_features_hint) {
    out = {};
    out.name = name;

    if (!weights.has(name)) {
        set_error(error_message, "Missing bitsandbytes packed weight tensor: " + name);
        return false;
    }

    const std::string absmax_name = name + ".absmax";
    const std::string quant_map_name = name + ".quant_map";
    const std::string nested_absmax_name = name + ".nested_absmax";
    const std::string nested_quant_map_name = name + ".nested_quant_map";
    const std::string packed_quant_state_name = name + ".quant_state.bitsandbytes__nf4";

    if (!weights.has(absmax_name) || !weights.has(quant_map_name)) {
        set_error(error_message,
                  "Missing required bitsandbytes side tensors for weight: " + name);
        return false;
    }

    out.packed_weight = &weights.get(name);
    out.absmax = &weights.get(absmax_name);
    out.quant_map = &weights.get(quant_map_name);
    out.packed_quant_state = weights.has(packed_quant_state_name)
                                 ? &weights.get(packed_quant_state_name)
                                 : nullptr;
    if (weights.has(nested_absmax_name)) {
        out.nested_absmax = &weights.get(nested_absmax_name);
    }
    if (weights.has(nested_quant_map_name)) {
        out.nested_quant_map = &weights.get(nested_quant_map_name);
    }

    if (out.packed_weight->dtype() != aila::DType::u8) {
        set_error(error_message, "bitsandbytes packed weight must be uint8: " + name);
        return false;
    }
    if (out.quant_map->dtype() != aila::DType::f32) {
        set_error(error_message, "bitsandbytes quant_map must be float32: " + quant_map_name);
        return false;
    }
    if (out.packed_quant_state &&
        out.packed_quant_state->dtype() != aila::DType::u8) {
        set_error(error_message, "bitsandbytes packed quant_state must be uint8: " + packed_quant_state_name);
        return false;
    }
    if (out.absmax->dtype() != aila::DType::u8 &&
        out.absmax->dtype() != aila::DType::f32) {
        set_error(error_message, "bitsandbytes absmax must be uint8 or float32: " + absmax_name);
        return false;
    }

    if (out.packed_quant_state == nullptr ||
        out.packed_quant_state->numel() == 0) {
        // Modern bnb export: quant_state tensor is empty; derive metadata from
        // the side tensors.
        if (!infer_bnb_4bit_quant_state(out, in_features_hint, error_message)) {
            return false;
        }
    } else {
        std::string packed_state_json(
            static_cast<size_t>(out.packed_quant_state->numel()), '\0');
        ctx.memcpy_d2h(packed_state_json.data(), out.packed_quant_state->data(),
                       packed_state_json.size());
        if (!parse_bnb_4bit_quant_state_json(packed_state_json, out.quant_state,
                                             error_message)) {
            return false;
        }
    }

    if (!out.valid()) {
        set_error(error_message, "Invalid bitsandbytes weight view: " + name);
        return false;
    }
    if (out.quant_state.quant_type != "nf4") {
        set_error(error_message, "Only NF4 bitsandbytes weights are supported: " + name);
        return false;
    }
    if (out.quant_state.blocksize <= 0) {
        set_error(error_message, "bitsandbytes blocksize must be positive: " + name);
        return false;
    }

    const int64_t logical_numel = out.logical_numel();
    if (logical_numel <= 0) {
        set_error(error_message, "bitsandbytes logical weight shape is invalid: " + name);
        return false;
    }
    if (out.packed_num_bytes() * 2 != logical_numel) {
        set_error(error_message, "bitsandbytes packed weight size does not match logical shape: " + name);
        return false;
    }

    const int64_t block_count = (logical_numel + out.quant_state.blocksize - 1) / out.quant_state.blocksize;
    if (out.absmax->numel() != block_count) {
        set_error(error_message, "bitsandbytes absmax length does not match block count: " + name);
        return false;
    }
    if (out.quant_map->numel() < 16) {
        set_error(error_message, "bitsandbytes quant_map must contain at least 16 entries: " + name);
        return false;
    }

    if (out.quant_state.nested) {
        if (out.nested_absmax == nullptr || out.nested_quant_map == nullptr) {
            set_error(error_message, "bitsandbytes nested quantization tensors are missing: " + name);
            return false;
        }
        if (out.nested_absmax->dtype() != aila::DType::f32 ||
            out.nested_quant_map->dtype() != aila::DType::f32) {
            set_error(error_message, "bitsandbytes nested tensors must be float32: " + name);
            return false;
        }
        if (out.quant_state.nested_blocksize <= 0) {
            set_error(error_message, "bitsandbytes nested blocksize must be positive: " + name);
            return false;
        }
        const int64_t nested_block_count =
            (block_count + out.quant_state.nested_blocksize - 1) / out.quant_state.nested_blocksize;
        if (out.nested_absmax->numel() != nested_block_count) {
            set_error(error_message, "bitsandbytes nested_absmax length does not match nested block count: " + name);
            return false;
        }
    } else if (out.absmax->dtype() != aila::DType::f32) {
        set_error(error_message, "Non-nested bitsandbytes absmax must be float32: " + name);
        return false;
    }

    return true;
}

bool LoadBnb4BitHostRef(const ModelWeights& weights,
                        const std::string& name,
                        Bnb4BitHostWeightRef& out,
                        std::string* error_message,
                        int64_t in_features_hint) {
    out = {};
    out.name = name;

    if (!weights.has_host(name)) {
        set_error(error_message, "Missing bitsandbytes packed weight tensor: " + name);
        return false;
    }

    const std::string absmax_name = name + ".absmax";
    const std::string quant_map_name = name + ".quant_map";
    const std::string nested_absmax_name = name + ".nested_absmax";
    const std::string nested_quant_map_name = name + ".nested_quant_map";
    const std::string packed_quant_state_name = name + ".quant_state.bitsandbytes__nf4";

    if (!weights.has_host(absmax_name) || !weights.has_host(quant_map_name)) {
        set_error(error_message, "Missing required bitsandbytes side tensors for weight: " + name);
        return false;
    }

    out.packed_weight = weights.host_view(name);
    out.absmax = weights.host_view(absmax_name);
    out.quant_map = weights.host_view(quant_map_name);
    if (weights.has_host(packed_quant_state_name)) {
        out.packed_quant_state = weights.host_view(packed_quant_state_name);
    }
    if (weights.has_host(nested_absmax_name)) {
        out.nested_absmax = weights.host_view(nested_absmax_name);
    }
    if (weights.has_host(nested_quant_map_name)) {
        out.nested_quant_map = weights.host_view(nested_quant_map_name);
    }

    if (out.packed_weight.dtype != DT_U8) {
        set_error(error_message, "bitsandbytes packed weight must be uint8: " + name);
        return false;
    }
    if (out.quant_map.dtype != DT_F32) {
        set_error(error_message, "bitsandbytes quant_map must be float32: " + quant_map_name);
        return false;
    }
    if (out.packed_quant_state.valid() && out.packed_quant_state.dtype != DT_U8) {
        set_error(error_message, "bitsandbytes packed quant_state must be uint8: " + packed_quant_state_name);
        return false;
    }
    if (out.absmax.dtype != DT_U8 && out.absmax.dtype != DT_F32) {
        set_error(error_message, "bitsandbytes absmax must be uint8 or float32: " + absmax_name);
        return false;
    }

    if (!out.packed_quant_state.valid() || out.packed_quant_state.bytes == 0) {
        if (!infer_bnb_4bit_quant_state(out, in_features_hint, error_message)) {
            return false;
        }
    } else {
        std::string packed_state_json(
            reinterpret_cast<const char*>(out.packed_quant_state.ptr),
            out.packed_quant_state.bytes);
        if (!parse_bnb_4bit_quant_state_json(packed_state_json, out.quant_state,
                                             error_message)) {
            return false;
        }
    }

    if (!out.valid()) {
        set_error(error_message, "Invalid bitsandbytes weight view: " + name);
        return false;
    }
    if (out.quant_state.quant_type != "nf4") {
        set_error(error_message, "Only NF4 bitsandbytes weights are supported: " + name);
        return false;
    }
    if (out.quant_state.blocksize <= 0) {
        set_error(error_message, "bitsandbytes blocksize must be positive: " + name);
        return false;
    }

    const int64_t logical_numel = out.logical_numel();
    if (logical_numel <= 0) {
        set_error(error_message, "bitsandbytes logical weight shape is invalid: " + name);
        return false;
    }
    if (out.packed_num_bytes() * 2 != logical_numel) {
        set_error(error_message, "bitsandbytes packed weight size does not match logical shape: " + name);
        return false;
    }

    const int64_t block_count = (logical_numel + out.quant_state.blocksize - 1) / out.quant_state.blocksize;
    if (out.absmax.numel() != block_count) {
        set_error(error_message, "bitsandbytes absmax length does not match block count: " + name);
        return false;
    }
    if (out.quant_map.numel() < 16) {
        set_error(error_message, "bitsandbytes quant_map must contain at least 16 entries: " + name);
        return false;
    }

    if (out.quant_state.nested) {
        if (!out.nested_absmax.valid() || !out.nested_quant_map.valid()) {
            set_error(error_message, "bitsandbytes nested quantization tensors are missing: " + name);
            return false;
        }
        if (out.nested_absmax.dtype != DT_F32 || out.nested_quant_map.dtype != DT_F32) {
            set_error(error_message, "bitsandbytes nested tensors must be float32: " + name);
            return false;
        }
        if (out.quant_state.nested_blocksize <= 0) {
            set_error(error_message, "bitsandbytes nested blocksize must be positive: " + name);
            return false;
        }
        const int64_t nested_block_count =
            (block_count + out.quant_state.nested_blocksize - 1) / out.quant_state.nested_blocksize;
        if (out.nested_absmax.numel() != nested_block_count) {
            set_error(error_message, "bitsandbytes nested_absmax length does not match nested block count: " + name);
            return false;
        }
    } else if (out.absmax.dtype != DT_F32) {
        set_error(error_message, "Non-nested bitsandbytes absmax must be float32: " + name);
        return false;
    }

    return true;
}

ModelWeights LoadModelWeightsFromDir(const std::string& model_dir, Context& ctx) {
    namespace fs = std::filesystem;

    fs::path dir(model_dir);
    fs::path single = dir / "model.safetensors";
    if (fs::exists(single)) {
        AILA_LOG_INFO("[SafeTensors] Loading single-file weights: %s", single.string().c_str());
        return LoadSafetensors(single.string(), ctx);
    }

    fs::path index = dir / "model.safetensors.index.json";
    if (!fs::exists(index)) {
        throw std::runtime_error("No model.safetensors or model.safetensors.index.json found in: " + model_dir);
    }

    auto shards = parse_sharded_safetensors_index(index.string());
    if (shards.empty()) {
        throw std::runtime_error("No shard entries found in: " + index.string());
    }

    const fs::path canonical_base_dir = canonicalize_model_dir(dir);

    AILA_LOG_INFO("[SafeTensors] Loading sharded weights from %zu shard(s)", shards.size());

    ModelWeights merged;
    for (const auto& shard_name : shards) {
        const fs::path shard_path = resolve_contained_shard_path(canonical_base_dir, shard_name);

        AILA_LOG_INFO("[SafeTensors] Loading shard: %s", shard_path.string().c_str());
        ModelWeights shard_weights = LoadSafetensors(shard_path.string(), ctx);
        auto tensor_names = shard_weights.names();

        for (const auto& name : tensor_names) {
            if (merged.has(name)) {
                merged.replace(name, std::move(shard_weights.get(name)));
            } else {
                merged.put(name, std::move(shard_weights.get(name)));
            }
        }
    }

    AILA_LOG_INFO("[SafeTensors] Sharded load complete: %zu tensors", merged.size());
    return merged;
}


ModelWeights LoadModelWeightsLazy(const std::string& model_dir, Context* ctx, bool include_visual) {
    namespace fs = std::filesystem;
    fs::path dir(model_dir);
    fs::path single = dir / "model.safetensors";

    ModelWeights weights;
    if (ctx) {
        weights.set_context(ctx);
    }

    struct ShardIndexResult {
        std::unique_ptr<MemoryMappedFile> mmap;
        std::string path;
        std::vector<std::pair<std::string, HostTensorEntry>> entries;
        std::string error;
    };

    auto index_shard = [&](const fs::path& shard_path, size_t shard_idx) -> ShardIndexResult {
        ShardIndexResult out;
        try {
            out.mmap = std::make_unique<MemoryMappedFile>(shard_path.string());
            const SafetensorsHeaderView header = parse_safetensors_header_view(
                out.mmap->data(), out.mmap->size(), shard_path.string());
            const uint8_t* tensor_data_start = header.tensor_data_start;
            const uint64_t tensor_data_offset = header.tensor_data_offset;

            std::unordered_map<std::string, TensorMeta> metadata;
            auto layer_names = ParseHeader(header.json_str, metadata);

            out.entries.reserve(layer_names.size());
            for (const auto& name : layer_names) {
                const auto& meta = metadata[name];
                validate_tensor_meta(name, meta, header.remaining_file_bytes);
                if (!include_visual && (name.rfind("model.visual.", 0) == 0 || name.rfind("visual.", 0) == 0 ||
                                        name.rfind("model.vision_tower.", 0) == 0 ||
                                        name.rfind("model.vision_adapter.", 0) == 0 ||
                                        name.rfind("model.vision_projection.", 0) == 0)) {
                    continue;
                }
                HostTensorEntry entry;
                entry.shard_index = shard_idx;
                entry.meta = meta;
                entry.tensor_data_start = tensor_data_start;
                entry.data_ptr = tensor_data_start + meta.byte_offset_start;
                entry.file_span.shard_id = static_cast<int32_t>(shard_idx);
                entry.file_span.absolute_offset = tensor_data_offset + meta.byte_offset_start;
                entry.file_span.bytes = meta.byte_offset_end - meta.byte_offset_start;
                out.entries.emplace_back(name, entry);
            }
            out.path = shard_path.string();
        } catch (const std::exception& ex) {
            out.error = ex.what();
        }
        return out;
    };

    const auto t_idx0 = std::chrono::steady_clock::now();
    if (fs::exists(single)) {
        AILA_LOG_INFO("[SafeTensors] Lazily indexing single-file weights: %s", single.string().c_str());
        ShardIndexResult r = index_shard(single, 0);
        if (!r.error.empty()) throw std::runtime_error(r.error);
        for (auto& kv : r.entries) weights.host_index_[kv.first] = kv.second;
        weights.mmaps_.push_back(std::move(r.mmap));
        weights.shard_paths_.push_back(std::move(r.path));
        const double idx_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_idx0).count();
        AILA_LOG_INFO("[SafeTensors] Lazy index complete: %zu host tensors in %.1f ms",
                      weights.host_size(), idx_ms);
        return weights;
    }

    fs::path index = dir / "model.safetensors.index.json";
    if (!fs::exists(index)) {
        throw std::runtime_error("No model.safetensors or model.safetensors.index.json found in: " + model_dir);
    }

    auto shards = parse_sharded_safetensors_index(index.string());
    if (shards.empty()) {
        throw std::runtime_error("No shard entries found in: " + index.string());
    }

    const fs::path canonical_base_dir = canonicalize_model_dir(dir);

    AILA_LOG_INFO("[SafeTensors] Lazily indexing sharded weights from %zu shard(s)", shards.size());
    std::vector<fs::path> shard_paths(shards.size());
    for (size_t i = 0; i < shards.size(); ++i) {
        shard_paths[i] = resolve_contained_shard_path(canonical_base_dir, shards[i]);
    }
    const size_t n_shards = shard_paths.size();
    std::vector<ShardIndexResult> results(n_shards);
    if (n_shards >= 2) {
        const size_t n_threads = std::min<size_t>(n_shards, 8u);
        std::vector<std::thread> workers;
        workers.reserve(n_threads);
        for (size_t t = 0; t < n_threads; ++t) {
            workers.emplace_back([&, t]() {
                for (size_t i = t; i < n_shards; i += n_threads) {
                    results[i] = index_shard(shard_paths[i], i);
                }
            });
        }
        for (auto& w : workers) w.join();
    } else {
        results[0] = index_shard(shard_paths[0], 0);
    }
    for (size_t i = 0; i < n_shards; ++i) {
        if (!results[i].error.empty()) throw std::runtime_error(results[i].error);
        for (auto& kv : results[i].entries) weights.host_index_[kv.first] = kv.second;
        weights.mmaps_.push_back(std::move(results[i].mmap));
        weights.shard_paths_.push_back(std::move(results[i].path));
    }

    const double idx_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_idx0).count();
    AILA_LOG_INFO("[SafeTensors] Lazy index complete: %zu host tensors indexed across %zu shards in %.1f ms",
                  weights.host_size(), weights.mmaps_.size(), idx_ms);
    return weights;
}

ModelWeights LoadModelWeightsLazy(const std::string& model_dir, Context& ctx, bool include_visual) {
    return LoadModelWeightsLazy(model_dir, &ctx, include_visual);
}


bool LoadMlxAffineWeightRef(Context& ctx,
                            ModelWeights& weights,
                            const std::string& name,
                            MlxAffineWeightRef& out,
                            int bits_hint,
                            int group_size_hint,
                            std::string* error_message) {
    out = {};
    std::string prefix = name;
    constexpr const char* kWeightSuffix = ".weight";
    const size_t suffix_len = 7;
    if (prefix.size() > suffix_len &&
        prefix.compare(prefix.size() - suffix_len, suffix_len, kWeightSuffix) == 0) {
        prefix.resize(prefix.size() - suffix_len);
    }

    const std::string weight_name = prefix + ".weight";
    const std::string scales_name = prefix + ".scales";
    const std::string biases_name = prefix + ".biases";
    out.name = weight_name;

    auto ensure_gpu = [&](const std::string& tensor_name) -> Tensor* {
        if (!weights.has(tensor_name)) {
            if (!weights.has_host(tensor_name)) {
                return nullptr;
            }
            return &weights.upload(tensor_name, ctx);
        }
        return &weights.get(tensor_name);
    };

    Tensor* w = ensure_gpu(weight_name);
    Tensor* s = ensure_gpu(scales_name);
    Tensor* b = ensure_gpu(biases_name);
    if (!w || !s || !b) {
        set_error(error_message, "Missing MLX affine tensors (.weight/.scales/.biases) for: " + prefix);
        return false;
    }
    if (w->dtype() != aila::DType::u32) {
        set_error(error_message, "MLX affine packed weight must be U32: " + weight_name);
        return false;
    }
    if (s->dtype() != b->dtype() ||
        (s->dtype() != aila::DType::bf16 && s->dtype() != aila::DType::f32)) {
        set_error(error_message, "MLX affine scales/biases must share BF16 or F32 dtype: " + prefix);
        return false;
    }
    if (w->ndim() != 2 || s->ndim() != 2 || b->ndim() != 2) {
        set_error(error_message, "MLX affine tensors must be 2D: " + prefix);
        return false;
    }
    if (s->shape(0) != w->shape(0) || b->shape(0) != w->shape(0) || s->shape(1) != b->shape(1)) {
        set_error(error_message, "MLX affine scales/biases shape mismatch: " + prefix);
        return false;
    }

    int resolved_bits = 0;
    int resolved_gs = 0;
    int matches = 0;
    const int bit_candidates[6] = {2, 3, 4, 5, 6, 8};
    const int gs_candidates[3] = {32, 64, 128};
    const int64_t total_bits = w->shape(1) * 32;
    for (int bc : bit_candidates) {
        if (bits_hint > 0 && bc != bits_hint) continue;
        if ((total_bits % bc) != 0) continue;
        const int64_t in_f = total_bits / bc;
        for (int gc : gs_candidates) {
            if (group_size_hint > 0 && gc != group_size_hint) continue;
            if (s->shape(1) * gc == in_f) {
                resolved_bits = bc;
                resolved_gs = gc;
                ++matches;
            }
        }
    }
    if (matches != 1) {
        set_error(error_message,
                  "Could not unambiguously resolve MLX affine (bits, group_size) for: " + prefix);
        return false;
    }

    out.packed_weight = w;
    out.scales = s;
    out.biases = b;
    out.bits = resolved_bits;
    out.group_size = resolved_gs;
    out.out_features = w->shape(0);
    out.in_features = total_bits / resolved_bits;
    return true;
}
