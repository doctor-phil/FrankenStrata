// franken_agent_ling32.cpp — Multi-vendor FrankenStrata expert agent for Ling-3.2-Air (.strata v1.1).
//
// Compiles from one vendor-neutral source into:
//   - franken-agent-ling32-cpu  (no GPU deps; ling32_core + franken_ipc)
//   - franken-agent-ling32-hip  (LING32_AGENT_GPU + STRATA_USE_HIP)
//   - franken-agent-ling32-cuda (LING32_AGENT_GPU + CUDA)
//   - franken-agent-ling32-sycl (LING32_AGENT_GPU + STRATA_USE_SYCL)
//
// Loads Section 4 routed-expert slabs directly from Ling-3.2-Air-SQ-96.strata,
// verifies SingleFile PackIdentity, and evaluates kind == 3 entries over shared memory
// using Ling-3.2's exact float-activation S_K + SwiGLU + S_xd + FWHT-128 math.

#include "franken/agent/agent_loop.hpp"

#include "ling32_cpu_expert.hpp"
#include "strata/ling32/ling32_file.hpp"

#if defined(LING32_AGENT_GPU)
#include "ling32_kernels.hpp"
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cmath>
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
namespace l32 = strata::ling32;

struct L32ExpertMeta {
    uint64_t file_off = 0;
    int gu_code = 0;
    int dn_code = 0;
    int dn_off = 0;
    int body_bytes = 0;
};

inline float fp16_to_f32(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t ex = (h >> 10) & 0x1Fu;
    const uint32_t man = h & 0x3FFu;
    uint32_t out = 0;
    if (ex == 0) {
        if (man == 0) out = sign;
        else {
            uint32_t m = man;
            int e = 113;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            out = sign | (uint32_t(e) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (ex == 31) {
        out = sign | 0x7F800000u | (man << 13);
    } else {
        out = sign | ((ex + 112u) << 23) | (man << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

inline void fwht128_cpu(float* v, int K) {
    constexpr float kNorm128 = 0.08838834764831844f;
    for (int off = 0; off < K; off += 128) {
        float* b = v + off;
        for (int len = 1; len < 128; len <<= 1) {
            for (int i = 0; i < 128; i += (len << 1)) {
                for (int j = 0; j < len; ++j) {
                    const float x = b[i + j];
                    const float y = b[i + j + len];
                    b[i + j] = x + y;
                    b[i + j + len] = x - y;
                }
            }
        }
        for (int i = 0; i < 128; ++i) b[i] *= kNorm128;
    }
}

inline float swiglu1(float g, float u, float lim, bool post_silu) {
    if (lim > 0.0f) {
        if (post_silu) {
            const float sg = g / (1.0f + std::exp(-g));
            return std::max(-lim, std::min(lim, sg)) * std::max(-lim, std::min(lim, u));
        }
        g = std::max(-lim, std::min(lim, g));
        u = std::max(-lim, std::min(lim, u));
    }
    return (g / (1.0f + std::exp(-g))) * u;
}

#if defined(LING32_AGENT_GPU)

bool ck(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("franken-agent-ling32: ") + what + ": " + cudaGetErrorString(e);
    return false;
}

class Ling32GpuAgentBackend final : public fa::AgentBackend {
public:
    Ling32GpuAgentBackend(int device, std::string model_path, uint32_t max_slots,
                          uint32_t reserve_mib, bool clamp_after_silu)
        : device_(device),
          model_path_(std::move(model_path)),
          max_slots_(max_slots),
          reserve_mib_(reserve_mib),
          clamp_after_silu_(clamp_after_silu) {}

    ~Ling32GpuAgentBackend() override { shutdown(); }

    fw::AgentVendor vendor() const override {
#if defined(STRATA_USE_SYCL)
        return fw::AgentVendor::Sycl;
#elif defined(STRATA_USE_HIP)
        return fw::AgentVendor::Hip;
#else
        return fw::AgentVendor::Cuda;
#endif
    }

    bool init(const fw::Geometry& g,
              const uint64_t* blob_bytes,
              fw::Caps& out_caps,
              fw::PackIdentity& out_pack,
              std::string& err) override {
        g_ = g;
        if (!ck(cudaSetDevice(device_), "cudaSetDevice", err)) return false;
        if (!file_.open(model_path_, err, /*keep_text=*/false)) return false;
        if (!reader_.open(model_path_, err)) return false;
        if (!fi::compute_single_file_identity(model_path_, out_pack, err)) return false;

        const auto& c = file_.cfg();
        if (c.n_moe() != g.n_layers || c.n_exp != g.n_expert || c.D != g.n_embd) {
            err = "Ling32GpuAgentBackend: model geometry mismatch vs primary";
            return false;
        }
        first_k_ = c.first_k_dense;
        D_ = c.D;
        I_ = c.I_moe;

        const size_t total = size_t(g.n_layers) * size_t(g.n_expert);
        meta_.resize(total);
        std::vector<l32::ExpertDesc> h_descs(total);
        max_slab_bytes_ = 0;
        uint64_t sum_slab = 0;
        for (int32_t ml = 0; ml < g.n_layers; ++ml) {
            const int il = first_k_ + ml;
            uint64_t lmax = 0;
            for (int32_t e = 0; e < g.n_expert; ++e) {
                const auto& ent = file_.expert(il, e);
                const size_t idx = size_t(ml) * size_t(g.n_expert) + size_t(e);
                meta_[idx] = {file_.expert_file_offset(il, e), int(ent.gu_code_id),
                              int(ent.dn_code_id), int(ent.dn_offset), int(ent.body_bytes)};
                h_descs[idx] = {0, int(ent.gu_code_id), int(ent.dn_code_id),
                                int(ent.dn_offset), int(ent.body_bytes)};
                if (ent.body_bytes > lmax) lmax = ent.body_bytes;
                if (ent.body_bytes > max_slab_bytes_) max_slab_bytes_ = ent.body_bytes;
                sum_slab += ent.body_bytes;
            }
            if (lmax != blob_bytes[ml]) {
                err = "Ling32GpuAgentBackend: blob_bytes mismatch at moe layer " + std::to_string(ml);
                return false;
            }
        }
        slot_stride_ = (max_slab_bytes_ + 255ull) & ~255ull;

        if (!ck(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "create stream", err) ||
            !ck(cudaStreamCreateWithFlags(&refill_stream_, cudaStreamNonBlocking), "create refill stream", err)) {
            shutdown();
            return false;
        }

        cap_tok_ = std::min<uint32_t>(g.max_tokens, fw::kDefaultMaxTokens);
        cap_ent_ = std::min<uint32_t>(g.max_entries, fw::kDefaultMaxEntries);

        const bool alloc_ok =
            ck(cudaMalloc(reinterpret_cast<void**>(&d_descs_), total * sizeof(l32::ExpertDesc)), "d_descs", err) &&
            ck(cudaMemcpy(d_descs_, h_descs.data(), total * sizeof(l32::ExpertDesc), cudaMemcpyHostToDevice), "d_descs h2d", err) &&
            ck(cudaMalloc(reinterpret_cast<void**>(&d_round_ptrs_), size_t(g.n_expert) * sizeof(void*)), "d_round_ptrs", err) &&
            ck(cudaMalloc(reinterpret_cast<void**>(&d_idx_), size_t(cap_ent_) * sizeof(int)), "d_idx", err) &&
            ck(cudaMalloc(reinterpret_cast<void**>(&d_x_), size_t(cap_tok_) * size_t(D_) * sizeof(float)), "d_x", err) &&
            ck(cudaMalloc(reinterpret_cast<void**>(&d_gu_), size_t(cap_ent_) * size_t(2 * I_) * sizeof(float)), "d_gu", err) &&
            ck(cudaMalloc(reinterpret_cast<void**>(&d_act_), size_t(cap_ent_) * size_t(I_) * sizeof(float)), "d_act", err) &&
            ck(cudaMalloc(reinterpret_cast<void**>(&d_ye_), size_t(cap_ent_) * size_t(D_) * sizeof(float)), "d_ye", err);
        if (!alloc_ok) {
            shutdown();
            return false;
        }
        h_round_ptrs_.assign(size_t(g.n_expert), nullptr);
        h_ye_.resize(size_t(cap_ent_) * size_t(D_), 0.0f);
        refill_buf_.resize(size_t(slot_stride_));

        size_t free_b = 0, tot_b = 0;
        (void)cudaMemGetInfo(&free_b, &tot_b);
        const uint64_t reserve_b = uint64_t(std::max<uint32_t>(reserve_mib_, 256)) << 20;
        vram_budget_ = free_b > reserve_b ? uint64_t(free_b) - reserve_b : 0;

        uint32_t est_slots = uint32_t(std::min<uint64_t>(vram_budget_ / std::max<uint64_t>(1, slot_stride_), total));
        if (max_slots_ > 0) est_slots = std::min(est_slots, max_slots_);

        std::fprintf(stderr,
                     "franken-agent-ling32: device %d, free %.2f GiB, budget %.2f GiB, slot %.1f KiB -> advertising %u slots\n",
                     device_, double(free_b) / 1073741824.0, double(vram_budget_) / 1073741824.0,
                     double(slot_stride_) / 1024.0, est_slots);

        out_caps.max_tokens_per_window = cap_tok_;
        out_caps.max_entries_per_window = cap_ent_;
        out_caps.slot_count = est_slots;
        out_caps.vendor = uint32_t(vendor());
        out_caps.feature_flags = fw::kCapCompactRows;
        return true;
    }

    bool open_fill(const std::vector<std::pair<int32_t, int32_t>>& pairs,
                   std::vector<std::pair<int32_t, int32_t>>& out_loaded,
                   std::string& err) override {
        if (!ck(cudaSetDevice(device_), "cudaSetDevice(open_fill)", err)) return false;
        std::lock_guard<std::mutex> lk(res_mu_);
        if (d_arena_ != nullptr) { (void)cudaFree(d_arena_); d_arena_ = nullptr; }
        const size_t total = size_t(g_.n_layers) * size_t(g_.n_expert);
        slot_of_.assign(total, -1);
        free_slots_.clear();
        out_loaded.clear();

        const uint32_t cap = uint32_t(std::min<uint64_t>(
            pairs.size(),
            max_slots_ > 0 ? std::min<uint64_t>(max_slots_, vram_budget_ / std::max<uint64_t>(1, slot_stride_))
                           : (vram_budget_ / std::max<uint64_t>(1, slot_stride_))));
        if (cap == 0) return true;

        if (!ck(cudaMalloc(reinterpret_cast<void**>(&d_arena_), size_t(cap) * size_t(slot_stride_)), "d_arena", err)) {
            return false;
        }
        arena_slots_ = cap;

        std::vector<uint8_t> bounce(static_cast<size_t>(slot_stride_));
        int32_t next_slot = 0;
        for (const auto& [ml, e] : pairs) {
            if (uint32_t(next_slot) >= cap) break;
            if (ml < 0 || ml >= g_.n_layers || e < 0 || e >= g_.n_expert) continue;
            const size_t idx = size_t(ml) * size_t(g_.n_expert) + size_t(e);
            if (slot_of_[idx] >= 0) continue;
            const L32ExpertMeta& m = meta_[idx];
            if (!reader_.pread_exact(bounce.data(), size_t(m.body_bytes), m.file_off, err)) return false;
            if (!ck(cudaMemcpy(d_arena_ + size_t(next_slot) * size_t(slot_stride_),
                               bounce.data(), size_t(m.body_bytes), cudaMemcpyHostToDevice),
                    "open_fill h2d", err)) {
                return false;
            }
            slot_of_[idx] = next_slot++;
            out_loaded.emplace_back(ml, e);
        }
        for (uint32_t s = uint32_t(next_slot); s < cap; ++s) free_slots_.push_back(int32_t(s));
        std::fprintf(stderr, "franken-agent-ling32: loaded %zu/%u slabs (%.2f GiB VRAM)\n",
                     out_loaded.size(), cap, double(size_t(cap) * size_t(slot_stride_)) / 1073741824.0);
        return true;
    }

    bool promote(int32_t layer, int32_t expert, std::string& err) override {
        if (layer < 0 || layer >= g_.n_layers || expert < 0 || expert >= g_.n_expert) {
            err = "Ling32GpuAgentBackend::promote: out of range";
            return false;
        }
        if (!ck(cudaSetDevice(device_), "cudaSetDevice(promote)", err)) return false;
        const size_t idx = size_t(layer) * size_t(g_.n_expert) + size_t(expert);
        int32_t slot = -1;
        {
            std::lock_guard<std::mutex> lk(res_mu_);
            if (slot_of_[idx] >= 0) return true;
            if (free_slots_.empty()) {
                err = "Ling32GpuAgentBackend::promote: no free slots";
                return false;
            }
            slot = free_slots_.back();
            free_slots_.pop_back();
        }
        const L32ExpertMeta& m = meta_[idx];
        if (!reader_.pread_exact(refill_buf_.data(), size_t(m.body_bytes), m.file_off, err) ||
            !ck(cudaMemcpyAsync(d_arena_ + size_t(slot) * size_t(slot_stride_),
                                refill_buf_.data(), size_t(m.body_bytes),
                                cudaMemcpyHostToDevice, refill_stream_), "promote h2d", err) ||
            !ck(cudaStreamSynchronize(refill_stream_), "promote sync", err)) {
            std::lock_guard<std::mutex> lk(res_mu_);
            free_slots_.push_back(slot);
            return false;
        }
        std::lock_guard<std::mutex> lk(res_mu_);
        slot_of_[idx] = slot;
        return true;
    }

    bool demote(int32_t layer, int32_t expert, std::string& err) override {
        if (layer < 0 || layer >= g_.n_layers || expert < 0 || expert >= g_.n_expert) {
            err = "Ling32GpuAgentBackend::demote: out of range";
            return false;
        }
        std::lock_guard<std::mutex> lk(res_mu_);
        const size_t idx = size_t(layer) * size_t(g_.n_expert) + size_t(expert);
        if (slot_of_[idx] < 0) return true;
        free_slots_.push_back(slot_of_[idx]);
        slot_of_[idx] = -1;
        return true;
    }

    bool compute_slot(int32_t layer, int32_t n_tok, int32_t k,
                      const int32_t* ids, const int32_t* kind,
                      const float* x, float* staging_out, std::string& err) override {
        return compute_slot_ex(layer, n_tok, k, ids, kind, x, 0u, staging_out, err);
    }

    bool compute_slot_ex(int32_t layer, int32_t n_tok, int32_t k,
                         const int32_t* ids, const int32_t* kind,
                         const void* x_data, uint32_t desc_flags,
                         float* staging_out, std::string& err) override {
        if ((desc_flags & fw::kDescFlagActQ8_1) != 0) {
            err = "Ling32GpuAgentBackend: q8_1 wire activations not used for Ling-3.2";
            return false;
        }
        const int32_t P = n_tok * k;
        if (n_tok > int32_t(cap_tok_) || P > int32_t(cap_ent_)) {
            err = "Ling32GpuAgentBackend: window exceeds agent caps";
            return false;
        }
        const bool compact_out = (desc_flags & fw::kDescFlagCompactOut) != 0;

        std::fill(h_round_ptrs_.begin(), h_round_ptrs_.end(), nullptr);
        int32_t n_active = 0;
        {
            std::lock_guard<std::mutex> lk(res_mu_);
            for (int32_t p = 0; p < P; ++p) {
                if (kind[p] != 3) continue;
                const int32_t e = ids[p];
                if (e < 0 || e >= g_.n_expert) {
                    err = "Ling32GpuAgentBackend: expert id out of range";
                    return false;
                }
                const int32_t s = slot_of_[size_t(layer) * size_t(g_.n_expert) + size_t(e)];
                if (s < 0) {
                    err = "Ling32GpuAgentBackend: requested expert not resident";
                    return false;
                }
                h_round_ptrs_[size_t(e)] = d_arena_ + size_t(s) * size_t(slot_stride_);
                ++n_active;
            }
        }
        if (n_active == 0) return true;

        const float lim = file_.cfg().routed_limit(first_k_ + layer);
        const l32::ExpertDesc* layer_descs = d_descs_ + size_t(layer) * size_t(g_.n_expert);

        if (!ck(cudaMemcpyAsync(d_round_ptrs_, h_round_ptrs_.data(), size_t(g_.n_expert) * sizeof(void*),
                                cudaMemcpyHostToDevice, stream_), "ptrs h2d", err) ||
            !ck(cudaMemcpyAsync(d_idx_, ids, size_t(P) * sizeof(int), cudaMemcpyHostToDevice, stream_), "idx h2d", err) ||
            !ck(cudaMemcpyAsync(d_x_, x_data, size_t(n_tok) * size_t(D_) * sizeof(float),
                                cudaMemcpyHostToDevice, stream_), "x h2d", err)) {
            return false;
        }

        // Exact Ling-3.2 float-activation routed expert sequence (input x is already FWHT-128 rotated).
        l32::gpu::moe_gu(nullptr, layer_descs, 0, d_idx_, n_tok, k, g_.n_expert, D_, I_,
                         d_x_, false, d_gu_, stream_, d_round_ptrs_);
        l32::gpu::moe_act(nullptr, layer_descs, 0, d_idx_, d_gu_, n_tok, k, I_, lim,
                          clamp_after_silu_, d_act_, false, stream_, d_round_ptrs_);
        l32::gpu::moe_dn(nullptr, layer_descs, 0, d_idx_, n_tok, k, g_.n_expert, D_, I_,
                         d_act_, false, d_ye_, stream_, d_round_ptrs_);

        if (!ck(cudaMemcpyAsync(h_ye_.data(), d_ye_, size_t(P) * size_t(D_) * sizeof(float),
                                cudaMemcpyDeviceToHost, stream_), "ye d2h", err) ||
            !ck(cudaStreamSynchronize(stream_), "sync", err)) {
            return false;
        }

        const size_t row_bytes = size_t(D_) * sizeof(float);
        int32_t cidx = 0;
        for (int32_t p = 0; p < P; ++p) {
            if (kind[p] != 3) continue;
            const int32_t dst_row = compact_out ? cidx++ : p;
            std::memcpy(staging_out + size_t(dst_row) * size_t(D_),
                        h_ye_.data() + size_t(p) * size_t(D_),
                        row_bytes);
        }
        return true;
    }

    void shutdown() override {
        if (stream_) (void)cudaStreamSynchronize(stream_);
        if (refill_stream_) (void)cudaStreamSynchronize(refill_stream_);
        if (d_arena_) (void)cudaFree(d_arena_);
        if (d_descs_) (void)cudaFree(d_descs_);
        if (d_round_ptrs_) (void)cudaFree(d_round_ptrs_);
        if (d_idx_) (void)cudaFree(d_idx_);
        if (d_x_) (void)cudaFree(d_x_);
        if (d_gu_) (void)cudaFree(d_gu_);
        if (d_act_) (void)cudaFree(d_act_);
        if (d_ye_) (void)cudaFree(d_ye_);
        if (stream_) (void)cudaStreamDestroy(stream_);
        if (refill_stream_) (void)cudaStreamDestroy(refill_stream_);
        d_arena_ = nullptr;
        d_descs_ = nullptr;
        d_round_ptrs_ = nullptr;
        d_idx_ = nullptr;
        d_x_ = d_gu_ = d_act_ = d_ye_ = nullptr;
        stream_ = refill_stream_ = nullptr;
        reader_.close();
        file_.close();
    }

private:
    int device_ = 0;
    std::string model_path_;
    uint32_t max_slots_ = 0;
    uint32_t reserve_mib_ = 1024;
    bool clamp_after_silu_ = false;
    fw::Geometry g_{};
    int first_k_ = 2, D_ = 2560, I_ = 768;
    uint32_t cap_tok_ = 0, cap_ent_ = 0;
    uint64_t vram_budget_ = 0;
    uint64_t max_slab_bytes_ = 0;
    uint64_t slot_stride_ = 0;
    uint32_t arena_slots_ = 0;

    l32::Ling32File file_;
    fi::FileReader reader_;
    std::vector<L32ExpertMeta> meta_;
    std::mutex res_mu_;
    std::vector<int32_t> slot_of_;
    std::vector<int32_t> free_slots_;

    cudaStream_t stream_ = nullptr;
    cudaStream_t refill_stream_ = nullptr;
    uint8_t* d_arena_ = nullptr;
    l32::ExpertDesc* d_descs_ = nullptr;
    const uint8_t** d_round_ptrs_ = nullptr;
    int* d_idx_ = nullptr;
    float *d_x_ = nullptr, *d_gu_ = nullptr, *d_act_ = nullptr, *d_ye_ = nullptr;
    std::vector<const uint8_t*> h_round_ptrs_;
    std::vector<float> h_ye_;
    std::vector<uint8_t> refill_buf_;
};

#else  // CPU conformance backend (zero GPU dependencies)

class Ling32CpuAgentBackend final : public fa::AgentBackend {
public:
    Ling32CpuAgentBackend(std::string model_path, uint32_t max_slots, bool clamp_after_silu)
        : model_path_(std::move(model_path)),
          max_slots_(max_slots),
          clamp_after_silu_(clamp_after_silu) {}

    ~Ling32CpuAgentBackend() override { shutdown(); }

    fw::AgentVendor vendor() const override { return fw::AgentVendor::Cpu; }

    bool init(const fw::Geometry& g,
              const uint64_t* blob_bytes,
              fw::Caps& out_caps,
              fw::PackIdentity& out_pack,
              std::string& err) override {
        g_ = g;
        if (!file_.open(model_path_, err, /*keep_text=*/false)) return false;
        if (!reader_.open(model_path_, err)) return false;
        if (!fi::compute_single_file_identity(model_path_, out_pack, err)) return false;

        const auto& c = file_.cfg();
        if (c.n_moe() != g.n_layers || c.n_exp != g.n_expert || c.D != g.n_embd) {
            err = "Ling32CpuAgentBackend: model geometry mismatch vs primary";
            return false;
        }
        first_k_ = c.first_k_dense;
        D_ = c.D;
        I_ = c.I_moe;

        const size_t total = size_t(g.n_layers) * size_t(g.n_expert);
        meta_.resize(total);
        for (int32_t ml = 0; ml < g.n_layers; ++ml) {
            const int il = first_k_ + ml;
            uint64_t lmax = 0;
            for (int32_t e = 0; e < g.n_expert; ++e) {
                const auto& ent = file_.expert(il, e);
                const size_t idx = size_t(ml) * size_t(g.n_expert) + size_t(e);
                meta_[idx] = {file_.expert_file_offset(il, e), int(ent.gu_code_id),
                              int(ent.dn_code_id), int(ent.dn_offset), int(ent.body_bytes)};
                if (ent.body_bytes > lmax) lmax = ent.body_bytes;
            }
            if (lmax != blob_bytes[ml]) {
                err = "Ling32CpuAgentBackend: blob_bytes mismatch at moe layer " + std::to_string(ml);
                return false;
            }
        }

        xT_ah_.resize(size_t(D_));
        gu_buf_.resize(size_t(2) * size_t(I_));
        act_buf_.resize(size_t(I_));
        xT_act_.resize(size_t(I_));

        const uint32_t offer = max_slots_ > 0 ? std::min<uint32_t>(max_slots_, uint32_t(total))
                                              : uint32_t(total);
        out_caps.max_tokens_per_window = fw::kDefaultMaxTokens;
        out_caps.max_entries_per_window = fw::kDefaultMaxEntries;
        out_caps.slot_count = offer;
        out_caps.vendor = uint32_t(fw::AgentVendor::Cpu);
        out_caps.feature_flags = fw::kCapCompactRows;
        return true;
    }

    bool open_fill(const std::vector<std::pair<int32_t, int32_t>>& pairs,
                   std::vector<std::pair<int32_t, int32_t>>& out_loaded,
                   std::string& err) override {
        std::lock_guard<std::mutex> lk(res_mu_);
        const size_t total = size_t(g_.n_layers) * size_t(g_.n_expert);
        slot_of_.assign(total, -1);
        blobs_.clear();
        free_slots_.clear();
        out_loaded.clear();

        const size_t limit = max_slots_ > 0 ? std::min<size_t>(pairs.size(), size_t(max_slots_))
                                            : pairs.size();
        blobs_.reserve(limit);
        for (size_t i = 0; i < limit; ++i) {
            const auto [ml, e] = pairs[i];
            if (ml < 0 || ml >= g_.n_layers || e < 0 || e >= g_.n_expert) continue;
            const size_t idx = size_t(ml) * size_t(g_.n_expert) + size_t(e);
            if (slot_of_[idx] >= 0) continue;
            const L32ExpertMeta& m = meta_[idx];
            auto buf = std::make_unique<std::vector<uint8_t>>(size_t(m.body_bytes));
            if (!reader_.pread_exact(buf->data(), size_t(m.body_bytes), m.file_off, err)) return false;
            slot_of_[idx] = int32_t(blobs_.size());
            blobs_.push_back(std::move(buf));
            out_loaded.emplace_back(ml, e);
        }
        return true;
    }

    bool promote(int32_t layer, int32_t expert, std::string& err) override {
        if (layer < 0 || layer >= g_.n_layers || expert < 0 || expert >= g_.n_expert) {
            err = "Ling32CpuAgentBackend::promote: out of range";
            return false;
        }
        const size_t idx = size_t(layer) * size_t(g_.n_expert) + size_t(expert);
        {
            std::lock_guard<std::mutex> lk(res_mu_);
            if (slot_of_[idx] >= 0) return true;
        }
        const L32ExpertMeta& m = meta_[idx];
        auto buf = std::make_unique<std::vector<uint8_t>>(size_t(m.body_bytes));
        if (!reader_.pread_exact(buf->data(), size_t(m.body_bytes), m.file_off, err)) return false;
        std::lock_guard<std::mutex> lk(res_mu_);
        if (slot_of_[idx] >= 0) return true;
        if (!free_slots_.empty()) {
            const int32_t s = free_slots_.back();
            free_slots_.pop_back();
            blobs_[size_t(s)] = std::move(buf);
            slot_of_[idx] = s;
        } else if (max_slots_ == 0 || blobs_.size() < size_t(max_slots_)) {
            slot_of_[idx] = int32_t(blobs_.size());
            blobs_.push_back(std::move(buf));
        } else {
            err = "Ling32CpuAgentBackend::promote: no free slots";
            return false;
        }
        return true;
    }

    bool demote(int32_t layer, int32_t expert, std::string& err) override {
        if (layer < 0 || layer >= g_.n_layers || expert < 0 || expert >= g_.n_expert) {
            err = "Ling32CpuAgentBackend::demote: out of range";
            return false;
        }
        std::lock_guard<std::mutex> lk(res_mu_);
        const size_t idx = size_t(layer) * size_t(g_.n_expert) + size_t(expert);
        if (slot_of_[idx] < 0) return true;
        free_slots_.push_back(slot_of_[idx]);
        slot_of_[idx] = -1;
        return true;
    }

    bool compute_slot(int32_t layer, int32_t n_tok, int32_t k,
                      const int32_t* ids, const int32_t* kind,
                      const float* x, float* staging_out, std::string& err) override {
        return compute_slot_ex(layer, n_tok, k, ids, kind, x, 0u, staging_out, err);
    }

    bool compute_slot_ex(int32_t layer, int32_t n_tok, int32_t k,
                         const int32_t* ids, const int32_t* kind,
                         const void* x_data, uint32_t desc_flags,
                         float* staging_out, std::string& err) override {
        if ((desc_flags & fw::kDescFlagActQ8_1) != 0) {
            err = "Ling32CpuAgentBackend: q8_1 wire activations not supported";
            return false;
        }
        const bool compact_out = (desc_flags & fw::kDescFlagCompactOut) != 0;
        const float* x = static_cast<const float*>(x_data);
        const int32_t P = n_tok * k;
        const float lim = file_.cfg().routed_limit(first_k_ + layer);

        int32_t cidx = 0;
        int32_t last_tok = -1;
        std::lock_guard<std::mutex> lk(res_mu_);
        for (int32_t p = 0; p < P; ++p) {
            if (kind[p] != 3) continue;
            const int32_t e = ids[p];
            if (e < 0 || e >= g_.n_expert) {
                err = "Ling32CpuAgentBackend: expert id out of range";
                return false;
            }
            const size_t idx = size_t(layer) * size_t(g_.n_expert) + size_t(e);
            const int32_t s = slot_of_[idx];
            if (s < 0) {
                err = "Ling32CpuAgentBackend: requested expert not resident";
                return false;
            }
            const int32_t tok = p / k;
            if (tok != last_tok) {
                l32::sk_transpose_x(x + size_t(tok) * size_t(D_), D_, xT_ah_.data());
                last_tok = tok;
            }
            const uint8_t* slab = blobs_[size_t(s)]->data();
            const L32ExpertMeta& m = meta_[idx];
            const auto* sxd = reinterpret_cast<const uint16_t*>(slab);
            l32::sk_rows_exact(slab + size_t(2) * size_t(I_), m.gu_code, D_ / 256, 0, 2 * I_,
                               xT_ah_.data(), gu_buf_.data());
            for (int r = 0; r < I_; ++r) {
                act_buf_[size_t(r)] = swiglu1(gu_buf_[size_t(r)], gu_buf_[size_t(I_ + r)],
                                              lim, clamp_after_silu_) / fp16_to_f32(sxd[r]);
            }
            fwht128_cpu(act_buf_.data(), I_);
            l32::sk_transpose_x(act_buf_.data(), I_, xT_act_.data());
            const int32_t dst_row = compact_out ? cidx++ : p;
            l32::sk_rows_exact(slab + m.dn_off, m.dn_code, I_ / 256, 0, D_,
                               xT_act_.data(), staging_out + size_t(dst_row) * size_t(D_));
        }
        return true;
    }

    void shutdown() override {
        blobs_.clear();
        slot_of_.clear();
        free_slots_.clear();
        reader_.close();
        file_.close();
    }

private:
    std::string model_path_;
    uint32_t max_slots_ = 0;
    bool clamp_after_silu_ = false;
    fw::Geometry g_{};
    int first_k_ = 2, D_ = 2560, I_ = 768;
    l32::Ling32File file_;
    fi::FileReader reader_;
    std::vector<L32ExpertMeta> meta_;
    std::mutex res_mu_;
    std::vector<int32_t> slot_of_;
    std::vector<int32_t> free_slots_;
    std::vector<std::unique_ptr<std::vector<uint8_t>>> blobs_;
    std::vector<float> xT_ah_, gu_buf_, act_buf_, xT_act_;
};

#endif

}  // namespace

int main(int argc, char** argv) {
    std::string shm_name, model_path;
    int device = 0;
    uint32_t max_slots = 0;
    uint32_t reserve_mib = 1024;
    uint32_t wait_ms = 30000;
    bool clamp_after_silu = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need_val = [&]() -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "franken-agent-ling32: missing value for %s\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--shm") shm_name = need_val();
        else if (a == "--model" || a == "--pack") model_path = need_val();
        else if (a == "--device") device = std::stoi(need_val());
        else if (a == "--slots") max_slots = uint32_t(std::stoul(need_val()));
        else if (a == "--reserve-mib") reserve_mib = uint32_t(std::stoul(need_val()));
        else if (a == "--wait-ms") wait_ms = uint32_t(std::stoul(need_val()));
        else if (a == "--clamp-after-silu") clamp_after_silu = true;
        else {
            std::fprintf(stderr, "franken-agent-ling32: unknown argument: %s\n", a.c_str());
            return 2;
        }
    }
    if (shm_name.empty() || model_path.empty()) {
        std::fprintf(stderr,
                     "usage: franken-agent-ling32 --shm <name> --model <Ling-3.2-Air.strata> "
                     "[--device <N>] [--slots <N>] [--reserve-mib <M>] [--wait-ms <ms>]\n");
        return 2;
    }

    fa::install_agent_signal_handlers();
#if defined(LING32_AGENT_GPU)
    Ling32GpuAgentBackend backend(device, model_path, max_slots, reserve_mib, clamp_after_silu);
#else
    (void)device;
    (void)reserve_mib;
    Ling32CpuAgentBackend backend(model_path, max_slots, clamp_after_silu);
#endif
    fa::AgentLoopConfig cfg{};
    cfg.shm_name = shm_name;
    cfg.attach_timeout_ms = wait_ms;
    fa::AgentLoopStats stats{};
    std::string err;
    if (!fa::run_agent_loop(cfg, backend, stats, err)) {
        std::fprintf(stderr, "franken-agent-ling32: %s\n", err.c_str());
        return 1;
    }
    return 0;
}
