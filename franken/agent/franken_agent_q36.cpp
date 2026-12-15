// franken_agent_q36.cpp — Multi-vendor FrankenStrata expert agent for Qwen3.6 / Ornith (qwen35moe GGUF).
//
// Compiles from one source into:
//   - franken-agent-q36-cpu  (CPU conformance, zero GPU deps)
//   - franken-agent-q36-hip  (Q36_AGENT_GPU + HIP)
//   - franken-agent-q36-cuda (Q36_AGENT_GPU + CUDA)
//   - franken-agent-q36-sycl (Q36_AGENT_SYCL + Intel Arc SYCL)
//
// Opens a monolithic Qwen3.6 / Ornith `.gguf` via strata::GgufFile, verifies
// PackFormat::SingleFile, slices blk.<L>.ffn_{gate,up,down}_exps.weight into
// native [gate|up|down] blobs, and evaluates kind == 3 entries over shared memory.

#include "franken/agent/agent_loop.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"

#if defined(Q36_AGENT_GPU)
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/quantize_act.hpp"
#include <cuda_runtime.h>
#elif defined(Q36_AGENT_SYCL)
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/sycl_queue.hpp"
#endif

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fw = franken::wire;
namespace fi = franken::ipc;
namespace fa = franken::agent;
namespace cpu = strata::kernels::cpu;

struct Q36LayerInfo {
    cpu::NativeFmt fmt{};
    uint64_t g_off = 0, u_off = 0, d_off = 0;
    uint64_t g_sz = 0, d_sz = 0;
    uint64_t up_off = 0, down_off = 0, blob_bytes = 0;
};

bool load_q36_gguf_layout(const std::string& gguf_path,
                          const fw::Geometry& g,
                          const uint64_t* blob_bytes,
                          std::vector<Q36LayerInfo>& out_layers,
                          uint64_t& max_blob,
                          std::string& err) {
    try {
        strata::GgufFile gf(gguf_path);
        const auto get_u32 = [&](const char* k) -> int64_t {
            if (const auto* mv = gf.get(k)) return static_cast<int64_t>(mv->u);
            return 0;
        };
        int64_t n_ff = get_u32("qwen35moe.expert_feed_forward_length");
        if (n_ff <= 0) n_ff = get_u32("qwen3moe.expert_feed_forward_length");
        if (n_ff <= 0) {
            // Infer from blk.0.ffn_gate_exps.weight shape [n_embd, n_ff, n_exp]
            if (const auto* ti = gf.find("blk.0.ffn_gate_exps.weight");
                ti != nullptr && ti->shape.size() >= 2) {
                n_ff = int64_t(ti->shape[1]);
            }
        }
        if (n_ff <= 0) {
            err = "franken-agent-q36: cannot determine expert_feed_forward_length from " + gguf_path;
            return false;
        }

        out_layers.resize(size_t(g.n_layers));
        max_blob = 0;
        for (int32_t l = 0; l < g.n_layers; ++l) {
            const std::string pfx = "blk." + std::to_string(l) + ".";
            const auto* tg = gf.find(pfx + "ffn_gate_exps.weight");
            const auto* tu = gf.find(pfx + "ffn_up_exps.weight");
            const auto* td = gf.find(pfx + "ffn_down_exps.weight");
            if (!tg || !tu || !td) {
                err = "franken-agent-q36: missing ffn_{gate,up,down}_exps.weight at layer " + std::to_string(l);
                return false;
            }
            Q36LayerInfo& li = out_layers[size_t(l)];
            if (!cpu::native_fmt(int(tg->type), int(td->type), g.n_embd, n_ff, li.fmt, err)) {
                return false;
            }
            li.g_off = gf.data_start() + tg->offset;
            li.u_off = gf.data_start() + tu->offset;
            li.d_off = gf.data_start() + td->offset;
            li.g_sz = strata::tensor_payload_bytes(*tg) / uint64_t(g.n_expert);
            li.d_sz = strata::tensor_payload_bytes(*td) / uint64_t(g.n_expert);
            li.up_off = li.fmt.up_off;
            li.down_off = li.fmt.down_off;
            li.blob_bytes = li.fmt.bytes;
            if (li.blob_bytes != blob_bytes[l]) {
                err = "franken-agent-q36: blob_bytes mismatch at layer " + std::to_string(l) +
                      " (local " + std::to_string(li.blob_bytes) + " vs primary " + std::to_string(blob_bytes[l]) + ")";
                return false;
            }
            if (li.blob_bytes > max_blob) max_blob = li.blob_bytes;
        }
        return true;
    } catch (const std::exception& ex) {
        err = std::string("franken-agent-q36: GGUF error: ") + ex.what();
        return false;
    }
}

bool read_q36_blob(const fi::FileReader& reader, const Q36LayerInfo& li, int32_t e,
                   uint8_t* dst, std::string& err) {
    std::memset(dst, 0, size_t(li.blob_bytes));
    return reader.pread_exact(dst, size_t(li.g_sz), li.g_off + uint64_t(e) * li.g_sz, err) &&
           reader.pread_exact(dst + li.up_off, size_t(li.g_sz), li.u_off + uint64_t(e) * li.g_sz, err) &&
           reader.pread_exact(dst + li.down_off, size_t(li.d_sz), li.d_off + uint64_t(e) * li.d_sz, err);
}

#if defined(Q36_AGENT_GPU) || defined(Q36_AGENT_SYCL)

struct Q36GpuMeta {
    unsigned long long ptr[fw::kDefaultMaxEntries];
    int32_t start[fw::kDefaultMaxEntries + 1];
    int32_t dst[fw::kDefaultMaxEntries];
    int32_t tok[fw::kDefaultMaxEntries];
    int32_t count[4];
};

class Q36GpuAgentBackend final : public fa::AgentBackend {
public:
    Q36GpuAgentBackend(int device, std::string gguf_path, uint32_t max_slots, uint32_t reserve_mib)
        : device_(device), gguf_path_(std::move(gguf_path)),
          max_slots_(max_slots), reserve_mib_(reserve_mib) {}
    ~Q36GpuAgentBackend() override { shutdown(); }

    fw::AgentVendor vendor() const override {
#if defined(Q36_AGENT_SYCL)
        return fw::AgentVendor::Sycl;
#elif defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
        return fw::AgentVendor::Hip;
#else
        return fw::AgentVendor::Cuda;
#endif
    }

    bool init(const fw::Geometry& g, const uint64_t* blob_bytes,
              fw::Caps& out_caps, fw::PackIdentity& out_pack, std::string& err) override {
        g_ = g;
        if (!fi::compute_single_file_identity(gguf_path_, out_pack, err)) return false;
        if (!load_q36_gguf_layout(gguf_path_, g, blob_bytes, layers_, max_blob_, err)) return false;
        if (!reader_.open(gguf_path_, err)) return false;

        slot_stride_ = (max_blob_ + 255ull) & ~255ull;
        cap_tok_ = std::min<uint32_t>(g.max_tokens, fw::kDefaultMaxTokens);
        cap_ent_ = std::min<uint32_t>(g.max_entries, fw::kDefaultMaxEntries);
        int64_t max_ff = 0;
        for (const auto& li : layers_) max_ff = std::max(max_ff, li.fmt.n_ff);
        const size_t scratch_b = strata::kernels::native_expert_scratch_bytes(cap_ent_, max_ff);
        const size_t q8_b = size_t(cap_tok_) * size_t(g.n_embd / 32) * fw::kQ8_1BlockBytes;
        const size_t x_b = size_t(cap_tok_) * size_t(g.n_embd) * sizeof(float);
        const size_t out_b = size_t(cap_ent_) * size_t(g.n_embd) * sizeof(float);

        h_x_.resize(size_t(cap_tok_) * size_t(g.n_embd));
        h_q8_.resize(q8_b);
        h_out_.resize(size_t(cap_ent_) * size_t(g.n_embd));
        refill_buf_.resize(size_t(slot_stride_));

        size_t free_b = 0;
#if defined(Q36_AGENT_SYCL)
        q_ = &dpct::get_in_order_queue();
        try {
            d_x_ = sycl::malloc_device<float>(size_t(cap_tok_) * size_t(g.n_embd), *q_);
            d_out_ = sycl::malloc_device<float>(size_t(cap_ent_) * size_t(g.n_embd), *q_);
            d_meta_ = sycl::malloc_device<Q36GpuMeta>(1, *q_);
            d_q8_ = sycl::malloc_device<uint8_t>(q8_b, *q_);
            d_scratch_ = sycl::malloc_device(scratch_b, *q_);
            free_b = q_->get_device().get_info<sycl::info::device::global_mem_size>();
        } catch (const std::exception& ex) {
            err = std::string("franken-agent-q36-sycl: alloc failed: ") + ex.what();
            shutdown();
            return false;
        }
#else
        if (cudaSetDevice(device_) != cudaSuccess ||
            cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithFlags(&refill_stream_, cudaStreamNonBlocking) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&d_x_), x_b) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&d_out_), out_b) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&d_meta_), sizeof(Q36GpuMeta)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&d_q8_), q8_b) != cudaSuccess ||
            cudaMalloc(&d_scratch_, scratch_b) != cudaSuccess) {
            err = "franken-agent-q36: device allocation failed";
            shutdown();
            return false;
        }
        size_t tot_b = 0;
        (void)cudaMemGetInfo(&free_b, &tot_b);
#endif
        const uint64_t reserve_b = uint64_t(std::max<uint32_t>(reserve_mib_, 256)) << 20;
        vram_budget_ = free_b > reserve_b ? uint64_t(free_b) - reserve_b : 0;
        const uint32_t total = uint32_t(g.n_layers * g.n_expert);
        uint32_t est = uint32_t(std::min<uint64_t>(vram_budget_ / std::max<uint64_t>(1, slot_stride_), total));
        if (max_slots_ > 0) est = std::min(est, max_slots_);

        out_caps.max_tokens_per_window = cap_tok_;
        out_caps.max_entries_per_window = cap_ent_;
        out_caps.slot_count = est;
        out_caps.vendor = uint32_t(vendor());
        out_caps.feature_flags = fw::kCapQ8_1Activations | fw::kCapCompactRows;
        return true;
    }

    bool open_fill(const std::vector<std::pair<int32_t, int32_t>>& pairs,
                   std::vector<std::pair<int32_t, int32_t>>& out_loaded,
                   std::string& err) override {
        std::lock_guard<std::mutex> lk(res_mu_);
        const size_t total = size_t(g_.n_layers) * size_t(g_.n_expert);
        slot_of_.assign(total, -1);
        free_slots_.clear();
        out_loaded.clear();
        const uint32_t cap = uint32_t(std::min<uint64_t>(
            pairs.size(),
            max_slots_ > 0 ? std::min<uint64_t>(max_slots_, vram_budget_ / std::max<uint64_t>(1, slot_stride_))
                           : (vram_budget_ / std::max<uint64_t>(1, slot_stride_))));
        if (cap == 0) return true;

#if defined(Q36_AGENT_SYCL)
        if (d_arena_) { sycl::free(d_arena_, *q_); d_arena_ = nullptr; }
        d_arena_ = sycl::malloc_device<uint8_t>(size_t(cap) * size_t(slot_stride_), *q_);
        if (!d_arena_) { err = "franken-agent-q36-sycl: arena alloc failed"; return false; }
#else
        if (cudaSetDevice(device_) != cudaSuccess) { err = "cudaSetDevice failed"; return false; }
        if (d_arena_) { (void)cudaFree(d_arena_); d_arena_ = nullptr; }
        if (cudaMalloc(reinterpret_cast<void**>(&d_arena_), size_t(cap) * size_t(slot_stride_)) != cudaSuccess) {
            err = "franken-agent-q36: arena alloc failed";
            return false;
        }
#endif
        std::vector<uint8_t> bounce(static_cast<size_t>(slot_stride_));
        int32_t next_slot = 0;
        for (const auto& [l, e] : pairs) {
            if (uint32_t(next_slot) >= cap) break;
            if (l < 0 || l >= g_.n_layers || e < 0 || e >= g_.n_expert) continue;
            const size_t idx = size_t(l) * size_t(g_.n_expert) + size_t(e);
            if (slot_of_[idx] >= 0) continue;
            const Q36LayerInfo& li = layers_[size_t(l)];
            if (!read_q36_blob(reader_, li, e, bounce.data(), err)) return false;
#if defined(Q36_AGENT_SYCL)
            q_->memcpy(d_arena_ + size_t(next_slot) * size_t(slot_stride_), bounce.data(), size_t(li.blob_bytes)).wait();
#else
            if (cudaMemcpy(d_arena_ + size_t(next_slot) * size_t(slot_stride_), bounce.data(),
                           size_t(li.blob_bytes), cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "franken-agent-q36: open_fill h2d failed";
                return false;
            }
#endif
            slot_of_[idx] = next_slot++;
            out_loaded.emplace_back(l, e);
        }
        for (uint32_t s = uint32_t(next_slot); s < cap; ++s) free_slots_.push_back(int32_t(s));
        return true;
    }

    bool promote(int32_t layer, int32_t expert, std::string& err) override {
        if (layer < 0 || layer >= g_.n_layers || expert < 0 || expert >= g_.n_expert) return false;
        const size_t idx = size_t(layer) * size_t(g_.n_expert) + size_t(expert);
        int32_t slot = -1;
        {
            std::lock_guard<std::mutex> lk(res_mu_);
            if (slot_of_[idx] >= 0) return true;
            if (free_slots_.empty()) { err = "no free slots"; return false; }
            slot = free_slots_.back();
            free_slots_.pop_back();
        }
        const Q36LayerInfo& li = layers_[size_t(layer)];
        bool ok = read_q36_blob(reader_, li, expert, refill_buf_.data(), err);
        if (ok) {
#if defined(Q36_AGENT_SYCL)
            q_->memcpy(d_arena_ + size_t(slot) * size_t(slot_stride_), refill_buf_.data(), size_t(li.blob_bytes)).wait();
#else
            ok = cudaSetDevice(device_) == cudaSuccess &&
                 cudaMemcpyAsync(d_arena_ + size_t(slot) * size_t(slot_stride_), refill_buf_.data(),
                                 size_t(li.blob_bytes), cudaMemcpyHostToDevice, refill_stream_) == cudaSuccess &&
                 cudaStreamSynchronize(refill_stream_) == cudaSuccess;
#endif
        }
        std::lock_guard<std::mutex> lk(res_mu_);
        if (!ok) { free_slots_.push_back(slot); return false; }
        slot_of_[idx] = slot;
        return true;
    }

    bool demote(int32_t layer, int32_t expert, std::string&) override {
        if (layer < 0 || layer >= g_.n_layers || expert < 0 || expert >= g_.n_expert) return false;
        std::lock_guard<std::mutex> lk(res_mu_);
        const size_t idx = size_t(layer) * size_t(g_.n_expert) + size_t(expert);
        if (slot_of_[idx] < 0) return true;
        free_slots_.push_back(slot_of_[idx]);
        slot_of_[idx] = -1;
        return true;
    }

    bool compute_slot(int32_t layer, int32_t n_tok, int32_t k, const int32_t* ids,
                      const int32_t* kind, const float* x, float* out, std::string& err) override {
        return compute_slot_ex(layer, n_tok, k, ids, kind, x, 0u, out, err);
    }

    bool compute_slot_ex(int32_t layer, int32_t n_tok, int32_t k, const int32_t* ids,
                         const int32_t* kind, const void* x_data, uint32_t desc_flags,
                         float* staging_out, std::string& err) override {
        const int64_t n = int64_t(n_tok) * int64_t(k);
        const bool act_q8_1 = (desc_flags & fw::kDescFlagActQ8_1) != 0;
        const bool compact_out = (desc_flags & fw::kDescFlagCompactOut) != 0;

        int32_t compact_of[fw::kDefaultMaxEntries];
        int32_t n_compact = 0;
        for (int64_t i = 0; i < n; ++i) compact_of[i] = (kind[i] == 3) ? n_compact++ : -1;

        Q36GpuMeta m{};
        row_to_entry_.clear();
        int32_t groups = 0, rows = 0;
        {
            std::lock_guard<std::mutex> lk(res_mu_);
            for (int64_t i = 0; i < n; ++i) {
                if (kind[i] != 3) continue;
                const int32_t e = ids[i];
                bool seen = false;
                for (int64_t j = 0; j < i; ++j) if (kind[j] == 3 && ids[j] == e) { seen = true; break; }
                if (seen) continue;
                const int32_t slot = (e >= 0 && e < g_.n_expert)
                    ? slot_of_[size_t(layer) * size_t(g_.n_expert) + size_t(e)] : -1;
                if (slot < 0) { err = "franken-agent-q36: expert not resident"; return false; }
                m.ptr[groups] = reinterpret_cast<unsigned long long>(d_arena_ + size_t(slot) * size_t(slot_stride_));
                m.start[groups] = rows;
                for (int64_t j = i; j < n; ++j) {
                    if (kind[j] == 3 && ids[j] == e) {
                        m.dst[rows] = compact_out ? compact_of[j] : rows;
                        m.tok[rows] = int32_t(j / k);
                        if (!compact_out) row_to_entry_.push_back(int32_t(j));
                        ++rows;
                    }
                }
                ++groups;
            }
        }
        if (groups == 0) return true;
        m.start[groups] = rows;
        m.count[0] = groups; m.count[1] = rows;

        const Q36LayerInfo& li = layers_[size_t(layer)];
        const auto L = strata::kernels::native_expert_layout(li.fmt.gu_type, li.fmt.d_type, li.fmt.n_embd, li.fmt.n_ff);
        const size_t q8_b = size_t(n_tok) * size_t(g_.n_embd / 32) * fw::kQ8_1BlockBytes;
        const size_t fp32_b = size_t(n_tok) * size_t(g_.n_embd) * sizeof(float);

#if defined(Q36_AGENT_SYCL)
        q_->memcpy(d_meta_, &m, sizeof(Q36GpuMeta));
        if (act_q8_1) {
            q_->memcpy(d_q8_, x_data, q8_b);
        } else {
            q_->memcpy(d_x_, x_data, fp32_b);
            strata::kernels::quantize_q8_1_rows(d_x_, n_tok, g_.n_embd, d_q8_, q_);
        }
        strata::kernels::native_expert_grouped(
            L, d_meta_->ptr, d_meta_->start, d_meta_->count,
            d_meta_->dst, d_meta_->tok, groups, rows,
            d_q8_, d_scratch_, d_out_, q_);
        q_->memcpy(h_out_.data(), d_out_, size_t(rows) * size_t(g_.n_embd) * sizeof(float));
        q_->wait_and_throw();
#else
        (void)cudaMemcpyAsync(d_meta_, &m, sizeof(Q36GpuMeta), cudaMemcpyHostToDevice, stream_);
        if (act_q8_1) {
            (void)cudaMemcpyAsync(d_q8_, x_data, q8_b, cudaMemcpyHostToDevice, stream_);
        } else {
            (void)cudaMemcpyAsync(d_x_, x_data, fp32_b, cudaMemcpyHostToDevice, stream_);
            strata::kernels::quantize_q8_1_rows(d_x_, n_tok, g_.n_embd, d_q8_, stream_);
        }
        strata::kernels::native_expert_grouped(
            L, d_meta_->ptr, d_meta_->start, d_meta_->count,
            d_meta_->dst, d_meta_->tok, groups, rows,
            d_q8_, d_scratch_, d_out_, stream_);
        if (cudaMemcpyAsync(h_out_.data(), d_out_, size_t(rows) * size_t(g_.n_embd) * sizeof(float),
                            cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
            cudaStreamSynchronize(stream_) != cudaSuccess) {
            err = "franken-agent-q36: compute sync failed";
            return false;
        }
#endif
        const size_t row_bytes = size_t(g_.n_embd) * sizeof(float);
        if (compact_out) {
            std::memcpy(staging_out, h_out_.data(), size_t(rows) * row_bytes);
        } else {
            for (int32_t r = 0; r < rows; ++r) {
                std::memcpy(staging_out + size_t(row_to_entry_[size_t(r)]) * size_t(g_.n_embd),
                            h_out_.data() + size_t(r) * size_t(g_.n_embd), row_bytes);
            }
        }
        return true;
    }

    void shutdown() override {
#if defined(Q36_AGENT_SYCL)
        if (q_) {
            try { q_->wait_and_throw(); } catch (...) {}
            auto fp = [&](auto*& p) { if (p) { sycl::free(p, *q_); p = nullptr; } };
            fp(d_arena_); fp(d_x_); fp(d_out_); fp(d_meta_); fp(d_q8_); fp(d_scratch_);
            q_ = nullptr;
        }
#else
        if (stream_) (void)cudaStreamSynchronize(stream_);
        if (refill_stream_) (void)cudaStreamSynchronize(refill_stream_);
        if (d_arena_) (void)cudaFree(d_arena_);
        if (d_x_) (void)cudaFree(d_x_);
        if (d_out_) (void)cudaFree(d_out_);
        if (d_meta_) (void)cudaFree(d_meta_);
        if (d_q8_) (void)cudaFree(d_q8_);
        if (d_scratch_) (void)cudaFree(d_scratch_);
        if (stream_) (void)cudaStreamDestroy(stream_);
        if (refill_stream_) (void)cudaStreamDestroy(refill_stream_);
        d_arena_ = nullptr; d_x_ = d_out_ = nullptr; d_meta_ = nullptr; d_q8_ = nullptr; d_scratch_ = nullptr;
        stream_ = refill_stream_ = nullptr;
#endif
        reader_.close();
    }

private:
    int device_ = 0;
    std::string gguf_path_;
    uint32_t max_slots_ = 0, reserve_mib_ = 1024;
    fw::Geometry g_{};
    uint32_t cap_tok_ = 0, cap_ent_ = 0;
    uint64_t vram_budget_ = 0, max_blob_ = 0, slot_stride_ = 0;
    std::vector<Q36LayerInfo> layers_;
    fi::FileReader reader_;
    std::mutex res_mu_;
    std::vector<int32_t> slot_of_, free_slots_, row_to_entry_;
    std::vector<float> h_x_, h_out_;
    std::vector<uint8_t> h_q8_, refill_buf_;
#if defined(Q36_AGENT_SYCL)
    sycl::queue* q_ = nullptr;
#else
    cudaStream_t stream_ = nullptr, refill_stream_ = nullptr;
#endif
    uint8_t* d_arena_ = nullptr;
    float *d_x_ = nullptr, *d_out_ = nullptr;
    Q36GpuMeta* d_meta_ = nullptr;
    uint8_t* d_q8_ = nullptr;
    void* d_scratch_ = nullptr;
};

#else  // CPU conformance backend

class Q36CpuAgentBackend final : public fa::AgentBackend {
public:
    Q36CpuAgentBackend(std::string gguf_path, uint32_t max_slots, int threads)
        : gguf_path_(std::move(gguf_path)), max_slots_(max_slots), threads_(threads) {}
    ~Q36CpuAgentBackend() override { shutdown(); }

    fw::AgentVendor vendor() const override { return fw::AgentVendor::Cpu; }

    bool init(const fw::Geometry& g, const uint64_t* blob_bytes,
              fw::Caps& out_caps, fw::PackIdentity& out_pack, std::string& err) override {
        g_ = g;
        if (!fi::compute_single_file_identity(gguf_path_, out_pack, err)) return false;
        if (!load_q36_gguf_layout(gguf_path_, g, blob_bytes, layers_, max_blob_, err)) return false;
        if (!reader_.open(gguf_path_, err)) return false;
        pool_ = std::make_unique<cpu::ExpertPool>(threads_, false, true);
        const uint32_t total = uint32_t(g.n_layers * g.n_expert);
        out_caps.max_tokens_per_window = fw::kDefaultMaxTokens;
        out_caps.max_entries_per_window = fw::kDefaultMaxEntries;
        out_caps.slot_count = max_slots_ > 0 ? std::min(max_slots_, total) : total;
        out_caps.vendor = uint32_t(fw::AgentVendor::Cpu);
        out_caps.feature_flags = fw::kCapCompactRows;
        return true;
    }

    bool open_fill(const std::vector<std::pair<int32_t, int32_t>>& pairs,
                   std::vector<std::pair<int32_t, int32_t>>& out_loaded, std::string& err) override {
        std::lock_guard<std::mutex> lk(res_mu_);
        slot_of_.assign(size_t(g_.n_layers) * size_t(g_.n_expert), -1);
        blobs_.clear(); free_slots_.clear(); out_loaded.clear();
        const size_t limit = max_slots_ > 0 ? std::min<size_t>(pairs.size(), size_t(max_slots_)) : pairs.size();
        for (size_t i = 0; i < limit; ++i) {
            const auto [l, e] = pairs[i];
            if (l < 0 || l >= g_.n_layers || e < 0 || e >= g_.n_expert) continue;
            const size_t idx = size_t(l) * size_t(g_.n_expert) + size_t(e);
            if (slot_of_[idx] >= 0) continue;
            auto buf = std::make_unique<std::vector<uint8_t>>(static_cast<size_t>(layers_[size_t(l)].blob_bytes));
            if (!read_q36_blob(reader_, layers_[size_t(l)], e, buf->data(), err)) return false;
            slot_of_[idx] = int32_t(blobs_.size());
            blobs_.push_back(std::move(buf));
            out_loaded.emplace_back(l, e);
        }
        return true;
    }

    bool promote(int32_t layer, int32_t expert, std::string& err) override {
        const size_t idx = size_t(layer) * size_t(g_.n_expert) + size_t(expert);
        { std::lock_guard<std::mutex> lk(res_mu_); if (slot_of_[idx] >= 0) return true; }
        auto buf = std::make_unique<std::vector<uint8_t>>(static_cast<size_t>(layers_[size_t(layer)].blob_bytes));
        if (!read_q36_blob(reader_, layers_[size_t(layer)], expert, buf->data(), err)) return false;
        std::lock_guard<std::mutex> lk(res_mu_);
        if (slot_of_[idx] >= 0) return true;
        if (!free_slots_.empty()) {
            const int32_t s = free_slots_.back(); free_slots_.pop_back();
            blobs_[size_t(s)] = std::move(buf); slot_of_[idx] = s;
        } else if (max_slots_ == 0 || blobs_.size() < size_t(max_slots_)) {
            slot_of_[idx] = int32_t(blobs_.size()); blobs_.push_back(std::move(buf));
        } else { err = "no free slots"; return false; }
        return true;
    }

    bool demote(int32_t layer, int32_t expert, std::string&) override {
        std::lock_guard<std::mutex> lk(res_mu_);
        const size_t idx = size_t(layer) * size_t(g_.n_expert) + size_t(expert);
        if (slot_of_[idx] < 0) return true;
        free_slots_.push_back(slot_of_[idx]); slot_of_[idx] = -1;
        return true;
    }

    bool compute_slot(int32_t layer, int32_t n_tok, int32_t k, const int32_t* ids,
                      const int32_t* kind, const float* x, float* out, std::string& err) override {
        return compute_slot_ex(layer, n_tok, k, ids, kind, x, 0u, out, err);
    }

    bool compute_slot_ex(int32_t layer, int32_t n_tok, int32_t k, const int32_t* ids,
                         const int32_t* kind, const void* x_data, uint32_t desc_flags,
                         float* staging_out, std::string& err) override {
        if ((desc_flags & fw::kDescFlagActQ8_1) != 0) {
            err = "Q36CpuAgentBackend: q8_1 activations not supported";
            return false;
        }
        const bool compact_out = (desc_flags & fw::kDescFlagCompactOut) != 0;
        const float* x = static_cast<const float*>(x_data);
        const cpu::NativeFmt& fmt = layers_[size_t(layer)].fmt;
        const int64_t n = int64_t(n_tok) * int64_t(k);
        if (nact_.size() < size_t(n_tok) * cpu::kNativeActBytes) {
            nact_.resize(size_t(n_tok) * cpu::kNativeActBytes);
        }
        for (int32_t t = 0; t < n_tok; ++t) {
            cpu::native_quant_act(fmt, x + size_t(t) * size_t(g_.n_embd), nact_.data() + size_t(t) * cpu::kNativeActBytes);
        }
        int32_t compact_of[fw::kDefaultMaxEntries];
        int32_t cidx = 0;
        for (int64_t i = 0; i < n; ++i) compact_of[i] = (kind[i] == 3) ? cidx++ : -1;

        jobs_.clear();
        {
            std::lock_guard<std::mutex> lk(res_mu_);
            for (int64_t i = 0; i < n; ++i) {
                if (kind[i] != 3) continue;
                const int32_t e = ids[i];
                bool seen = false;
                for (int64_t j = 0; j < i; ++j) if (kind[j] == 3 && ids[j] == e) { seen = true; break; }
                if (seen) continue;
                const int32_t slot = slot_of_[size_t(layer) * size_t(g_.n_expert) + size_t(e)];
                if (slot < 0) { err = "Q36CpuAgentBackend: expert not resident"; return false; }
                cpu::ExpertJobMulti cur{};
                cur.blob = blobs_[size_t(slot)]->data();
                for (int64_t j = i; j < n; ++j) {
                    if (kind[j] != 3 || ids[j] != e) continue;
                    if (cur.nt == cpu::MAXT) { jobs_.push_back(cur); cur = cpu::ExpertJobMulti{}; cur.blob = blobs_[size_t(slot)]->data(); }
                    const int32_t tok = int32_t(j / k);
                    const int32_t dst_row = compact_out ? compact_of[j] : int32_t(j);
                    cur.nact[cur.nt] = nact_.data() + size_t(tok) * cpu::kNativeActBytes;
                    cur.out[cur.nt] = staging_out + size_t(dst_row) * size_t(g_.n_embd);
                    ++cur.nt;
                }
                if (cur.nt > 0) jobs_.push_back(cur);
            }
        }
        if (!jobs_.empty()) pool_->run_split_multi_native(fmt, jobs_.data(), int(jobs_.size()));
        return true;
    }

    void shutdown() override { pool_.reset(); blobs_.clear(); slot_of_.clear(); reader_.close(); }

private:
    std::string gguf_path_;
    uint32_t max_slots_ = 0;
    int threads_ = 0;
    fw::Geometry g_{};
    uint64_t max_blob_ = 0;
    std::vector<Q36LayerInfo> layers_;
    fi::FileReader reader_;
    std::unique_ptr<cpu::ExpertPool> pool_;
    std::mutex res_mu_;
    std::vector<int32_t> slot_of_, free_slots_;
    std::vector<std::unique_ptr<std::vector<uint8_t>>> blobs_;
    std::vector<uint8_t> nact_;
    std::vector<cpu::ExpertJobMulti> jobs_;
};

#endif

}  // namespace

int main(int argc, char** argv) {
    std::string shm_name, model_path;
    int device = 0, threads = 0;
    uint32_t max_slots = 0, reserve_mib = 1024, wait_ms = 30000;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--shm") shm_name = argv[i + 1];
        else if (a == "--model" || a == "--pack" || a == "--native") model_path = argv[i + 1];
        else if (a == "--device") device = std::stoi(argv[i + 1]);
        else if (a == "--slots") max_slots = uint32_t(std::stoul(argv[i + 1]));
        else if (a == "--reserve-mib") reserve_mib = uint32_t(std::stoul(argv[i + 1]));
        else if (a == "--threads") threads = std::stoi(argv[i + 1]);
        else if (a == "--wait-ms") wait_ms = uint32_t(std::stoul(argv[i + 1]));
        else { std::fprintf(stderr, "franken-agent-q36: unknown arg %s\n", a.c_str()); return 2; }
    }
    if (shm_name.empty() || model_path.empty()) {
        std::fprintf(stderr, "usage: franken-agent-q36 --shm <name> --model <qwen36.gguf> [--device N] [--slots N]\n");
        return 2;
    }
    fa::install_agent_signal_handlers();
#if defined(Q36_AGENT_GPU) || defined(Q36_AGENT_SYCL)
    (void)threads;
    Q36GpuAgentBackend backend(device, model_path, max_slots, reserve_mib);
#else
    (void)device; (void)reserve_mib;
    Q36CpuAgentBackend backend(model_path, max_slots, threads);
#endif
    fa::AgentLoopConfig cfg{};
    cfg.shm_name = shm_name;
    cfg.attach_timeout_ms = wait_ms;
    fa::AgentLoopStats stats{};
    std::string err;
    if (!fa::run_agent_loop(cfg, backend, stats, err)) {
        std::fprintf(stderr, "franken-agent-q36: %s\n", err.c_str());
        return 1;
    }
    return 0;
}
