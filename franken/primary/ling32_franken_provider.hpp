// ling32_franken_provider.hpp — Opt-in FrankenStrata ExpertProvider for strata-ling32.
//
// Wraps Ling32Engine::ExpertProvider (optional inner ExpertStore for Mode B/C, or
// Mode A resident slabs) using franken::primary::EngineAdapter so foreign-vendor
// GPUs (HIP <-> SYCL <-> CUDA <-> CPU) serve cold routed experts of Ling-3.2-Air
// concurrently over cross-OS shared memory while Primary computes its own VRAM slabs.
// When `--franken-agent` is omitted, this provider is never constructed and
// strata-ling32 runs byte-identical to upstream.

#pragma once

#include "franken/primary/engine_adapter.hpp"

#include "ling32_cpu_expert.hpp"
#include "ling32_engine.hpp"
#include "ling32_kernels.hpp"
#include "ling32_model.hpp"
#include "strata/ling32/ling32_file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace franken {
namespace primary {

namespace detail {

inline float l32_fp16_to_f32(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t ex = (h >> 10) & 0x1Fu;
    const uint32_t man = h & 0x3FFu;
    uint32_t out = 0;
    if (ex == 0) {
        if (man == 0) {
            out = sign;
        } else {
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

inline void l32_fwht128_cpu(float* v, int K) {
    constexpr float kNorm128 = 0.08838834764831844f;  // 1 / sqrt(128)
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

inline float l32_swiglu1(float g, float u, float lim, bool post_silu) {
    if (lim > 0.0f) {
        if (post_silu) {
            const float sg = g / (1.0f + std::exp(-g));
            const float gc = std::max(-lim, std::min(lim, sg));
            const float uc = std::max(-lim, std::min(lim, u));
            return gc * uc;
        }
        g = std::max(-lim, std::min(lim, g));
        u = std::max(-lim, std::min(lim, u));
    }
    const float sg = g / (1.0f + std::exp(-g));
    return sg * u;
}

// Exact CPU forward pass of one Ling-3.2 routed expert slab (used for both CPU agent
// and Primary deadline-salvage safety floor). `x_ah` is ALREADY FWHT-128 rotated.
inline void l32_eval_expert_cpu(const uint8_t* slab,
                                const strata::ling32::ExpertDesc& d,
                                int D, int I, float lim, bool post_silu,
                                const float* xT_ah,
                                float* gu_buf, float* act_buf, float* xT_act_buf,
                                float* out_row) {
    const auto* sxd = reinterpret_cast<const uint16_t*>(slab);
    strata::ling32::sk_rows_exact(slab + size_t(2) * size_t(I), d.gu_code, D / 256, 0, 2 * I, xT_ah, gu_buf);
    for (int r = 0; r < I; ++r) {
        const float s = l32_fp16_to_f32(sxd[r]);
        act_buf[r] = l32_swiglu1(gu_buf[r], gu_buf[I + r], lim, post_silu) / s;
    }
    l32_fwht128_cpu(act_buf, I);
    strata::ling32::sk_transpose_x(act_buf, I, xT_act_buf);
    strata::ling32::sk_rows_exact(slab + d.dn_off, d.dn_code, I / 256, 0, D, xT_act_buf, out_row);
}

}  // namespace detail

class Ling32FrankenProvider final : public strata::ling32::Ling32Engine::ExpertProvider {
public:
    Ling32FrankenProvider() = default;
    ~Ling32FrankenProvider() override { close(); }
    Ling32FrankenProvider(const Ling32FrankenProvider&) = delete;
    Ling32FrankenProvider& operator=(const Ling32FrankenProvider&) = delete;

    bool init(const strata::ling32::Ling32File& file,
              const strata::ling32::GpuModel& model,
              strata::ling32::Ling32Engine::ExpertProvider* inner,
              const EngineAdapterConfig& cfg,
              bool clamp_after_silu,
              std::string& err) {
        close();
        inner_ = inner;
        file_ = &file;
        model_ = &model;
        clamp_after_silu_ = clamp_after_silu;
        const auto& c = file.cfg();
        first_k_ = c.first_k_dense;
        n_moe_ = c.n_moe();
        n_exp_ = c.n_exp;
        top_k_ = c.top_k;
        D_ = c.D;
        I_ = c.I_moe;

        // Open salvage file handle & cache per-expert descriptors.
        if (!salvage_reader_.open(file.path(), err)) return false;
        const size_t total_exp = size_t(n_moe_) * size_t(n_exp_);
        descs_.resize(total_exp);
        file_offs_.resize(total_exp);
        std::vector<uint64_t> blob_bytes(size_t(n_moe_), 0);
        for (int ml = 0; ml < n_moe_; ++ml) {
            const int il = first_k_ + ml;
            uint64_t max_b = 0;
            for (int e = 0; e < n_exp_; ++e) {
                const auto& ent = file.expert(il, e);
                const size_t idx = size_t(ml) * size_t(n_exp_) + size_t(e);
                descs_[idx] = strata::ling32::ExpertDesc{
                    ent.body_offset, int(ent.gu_code_id), int(ent.dn_code_id),
                    int(ent.dn_offset), int(ent.body_bytes)
                };
                file_offs_[idx] = file.expert_file_offset(il, e);
                if (ent.body_bytes > max_b) max_b = ent.body_bytes;
            }
            blob_bytes[size_t(ml)] = max_b;
        }

        // Compute SingleFile PackIdentity of the .strata container.
        wire::PackIdentity pack_id{};
        if (!ipc::compute_single_file_identity(file.path(), pack_id, err)) return false;

        wire::Geometry geom{};
        geom.n_layers = n_moe_;
        geom.n_expert = n_exp_;
        geom.k = top_k_;
        geom.n_embd = D_;
        geom.max_tokens = wire::kDefaultMaxTokens;
        geom.max_entries = wire::kDefaultMaxEntries;
        geom.pack = pack_id;

        // Build ranked expert order from Section 2 rank map if available (layer-early fallback).
        std::vector<std::pair<int32_t, int32_t>> ranked;
        std::vector<uint16_t> r2e, e2r;
        std::string rerr;
        if (file.load_rank_map(r2e, e2r, rerr) && r2e.size() == total_exp) {
            ranked.reserve(total_exp);
            for (int r = 0; r < n_exp_; ++r) {
                for (int ml = 0; ml < n_moe_; ++ml) {
                    ranked.emplace_back(ml, int32_t(r2e[size_t(ml) * size_t(n_exp_) + size_t(r)]));
                }
            }
        }

        // When inner ExpertStore is active, leave the hottest primary VRAM prefix claimed
        // (estimated from rank 0..k) so agents populate the next-hottest cold tier first.
        std::vector<uint8_t> claimed(total_exp, 0);
        if (!adapter_.open_agents(cfg, geom, blob_bytes, ranked, claimed, err)) return false;

        // Allocate small host/device workspace for decode/verify windows (<= max_tokens).
        const size_t max_ent = wire::kDefaultMaxEntries;
        if (cudaStreamCreateWithFlags(&aux_stream_, cudaStreamNonBlocking) != cudaSuccess) {
            err = "Ling32FrankenProvider: cudaStreamCreateWithFlags failed";
            close();
            return false;
        }
        if (cudaMalloc(reinterpret_cast<void**>(&d_tab_override_), total_exp * sizeof(void*)) != cudaSuccess) {
            err = "Ling32FrankenProvider: cudaMalloc(d_tab_override) failed";
            close();
            return false;
        }
        h_ridx_.resize(max_ent, 0);
        h_kind_.resize(max_ent, -1);
        h_ah_.resize(size_t(wire::kDefaultMaxTokens) * size_t(D_), 0.0f);
        h_ye_.resize(max_ent * size_t(D_), 0.0f);
        h_tab_layer_.resize(size_t(n_exp_), nullptr);
        salvage_xT_ah_.resize(size_t(D_));
        salvage_gu_.resize(size_t(2) * size_t(I_));
        salvage_act_.resize(size_t(I_));
        salvage_xT_act_.resize(size_t(I_));
        return true;
    }

    void close() {
        adapter_.close();
        salvage_reader_.close();
        if (d_tab_override_ != nullptr) {
            (void)cudaFree(d_tab_override_);
            d_tab_override_ = nullptr;
        }
        if (aux_stream_ != nullptr) {
            (void)cudaStreamDestroy(aux_stream_);
            aux_stream_ = nullptr;
        }
        inner_ = nullptr;
    }

    const EngineAdapter& adapter() const { return adapter_; }
    uint64_t agent_entries() const { return agent_entries_; }
    uint64_t salvaged_entries() const { return salvaged_entries_; }

    // ---- Ling32Engine::ExpertProvider ----

    const uint8_t* const* prepare(int il, int n_tokens, const int* d_ridx, int top_k, void* stream) override {
        auto* st = static_cast<cudaStream_t>(stream);
        const uint8_t* const* base_tab = inner_ ? inner_->prepare(il, n_tokens, d_ridx, top_k, stream)
                                                : model_->d_slab_ptrs;
        cur_il_ = il;
        cur_ml_ = il - first_k_;
        cur_ntok_ = n_tokens;
        cur_topk_ = top_k;
        agent_active_layer_ = false;
        cur_n_launched_ = 0;

        if (!adapter_.active() || cur_ml_ < 0 || cur_ml_ >= n_moe_ ||
            n_tokens <= 0 || uint32_t(n_tokens) > wire::kDefaultMaxTokens ||
            uint32_t(n_tokens * top_k) > wire::kDefaultMaxEntries) {
            return base_tab;
        }

        const int P = n_tokens * top_k;
        (void)cudaMemcpyAsync(h_ridx_.data(), d_ridx, size_t(P) * sizeof(int), cudaMemcpyDeviceToHost, st);
        (void)cudaStreamSynchronize(st);

        // Check if any routed expert is held by a foreign FrankenStrata agent.
        bool any_agent = false;
        for (int p = 0; p < P; ++p) {
            const int e = h_ridx_[size_t(p)];
            if (adapter_.holds_any(cur_ml_, e)) {
                h_kind_[size_t(p)] = 3;
                any_agent = true;
            } else {
                h_kind_[size_t(p)] = 0;  // let Primary / inner ExpertStore compute it
            }
        }
        if (!any_agent) return base_tab;

        // Copy this layer's slab pointer row from base_tab and null out experts routed
        // to the foreign agent so Primary's moe_gu/moe_act/moe_dn skip them cleanly.
        const size_t row_off = size_t(cur_ml_) * size_t(n_exp_);
        (void)cudaMemcpyAsync(h_tab_layer_.data(), base_tab + row_off,
                              size_t(n_exp_) * sizeof(void*), cudaMemcpyDeviceToHost, st);
        (void)cudaStreamSynchronize(st);
        for (int p = 0; p < P; ++p) {
            if (h_kind_[size_t(p)] == 3) {
                const int e = h_ridx_[size_t(p)];
                if (e >= 0 && e < n_exp_) h_tab_layer_[size_t(e)] = nullptr;
            }
        }
        (void)cudaMemcpyAsync(d_tab_override_ + row_off, h_tab_layer_.data(),
                              size_t(n_exp_) * sizeof(void*), cudaMemcpyHostToDevice, st);
        agent_active_layer_ = true;
        return d_tab_override_;
    }

    void route_begin(int il, int n_tokens, const int* d_ridx, int top_k, void* stream) override {
        if (inner_) inner_->route_begin(il, n_tokens, d_ridx, top_k, stream);
    }

    int passes() override { return inner_ ? inner_->passes() : 1; }
    bool serves_mtp() override { return inner_ ? inner_->serves_mtp() : false; }

    size_t release_bytes(size_t need) override {
        return inner_ ? inner_->release_bytes(need) : 0;
    }

    size_t grow_bytes(size_t max_bytes) override {
        return inner_ ? inner_->grow_bytes(max_bytes) : 0;
    }

    const uint8_t* const* next_pass(int j, void* stream) override {
        return inner_ ? inner_->next_pass(j, stream) : d_tab_override_;
    }

    bool cpu_pending() override {
        return agent_active_layer_ || (inner_ && inner_->cpu_pending());
    }

    void cpu_begin(int il, int n_tokens, const float* d_ah, float* d_gu, float* d_actp, float* d_ye, void* stream) override {
        cd_ye_ = d_ye;
        if (inner_ && inner_->cpu_pending()) {
            inner_->cpu_begin(il, n_tokens, d_ah, d_gu, d_actp, d_ye, stream);
        }
        if (!agent_active_layer_) return;

        // Copy FWHT-128 rotated float activations [n_tokens, D] from device and ring agent doorbells
        // so foreign GPU(s) overlap concurrently with Primary's moe_gu -> moe_act -> moe_dn!
        (void)cudaMemcpyAsync(h_ah_.data(), d_ah,
                              size_t(n_tokens) * size_t(D_) * sizeof(float),
                              cudaMemcpyDeviceToHost, aux_stream_);
        (void)cudaStreamSynchronize(aux_stream_);

        cur_n_launched_ = adapter_.dispatch_layer(
            cur_ml_, h_ah_.data(), h_ridx_.data(), n_tokens, cur_topk_,
            h_kind_.data(), /*allow_q8_1=*/false, /*serial_fallback=*/true);
        agent_entries_ += uint64_t(cur_n_launched_);
    }

    void cpu_after_gu(void* stream) override {
        if (inner_ && inner_->cpu_pending()) inner_->cpu_after_gu(stream);
    }

    void cpu_after_act(void* stream) override {
        if (inner_ && inner_->cpu_pending()) inner_->cpu_after_act(stream);
    }

    void cpu_before_combine(void* stream) override {
        auto* st = static_cast<cudaStream_t>(stream);
        if (inner_ && inner_->cpu_pending()) inner_->cpu_before_combine(stream);
        if (!agent_active_layer_) return;

        salvaged_.clear();
        if (cur_n_launched_ > 0) {
            (void)adapter_.finish_and_salvage(h_ye_.data(), salvaged_);
        }

        // Compute any deadline-salvaged or cost-gated entries on host CPU so generation never stalls.
        const int P = cur_ntok_ * cur_topk_;
        const float lim = file_->cfg().routed_limit(cur_il_);
        for (int p = 0; p < P; ++p) {
            const bool need_cpu = (h_kind_[size_t(p)] == -1) ||
                                  (std::find(salvaged_.begin(), salvaged_.end(), p) != salvaged_.end());
            if (!need_cpu) continue;
            if (std::find(salvaged_.begin(), salvaged_.end(), p) != salvaged_.end()) {
                ++salvaged_entries_;
            }
            const int tok = p / cur_topk_;
            const int e = h_ridx_[size_t(p)];
            const size_t idx = size_t(cur_ml_) * size_t(n_exp_) + size_t(e);
            const auto& d = descs_[idx];
            const auto started = ipc::now_ns();
            salvage_blob_.resize(size_t(d.body_bytes));
            std::string rerr;
            if (!salvage_reader_.pread_exact(salvage_blob_.data(), size_t(d.body_bytes), file_offs_[idx], rerr))
                throw std::runtime_error("Ling: failed to read fallback expert: " + rerr);
            {
                strata::ling32::sk_transpose_x(h_ah_.data() + size_t(tok) * size_t(D_), D_, salvage_xT_ah_.data());
                detail::l32_eval_expert_cpu(
                    salvage_blob_.data(), d, D_, I_, lim, clamp_after_silu_,
                    salvage_xT_ah_.data(), salvage_gu_.data(), salvage_act_.data(),
                    salvage_xT_act_.data(), h_ye_.data() + size_t(p) * size_t(D_));
            }
            adapter_.controller().observe_cpu(1, double(ipc::now_ns() - started) / 1e6);
            h_kind_[size_t(p)] = 3;  // upload salvaged row into cd_ye_ below
        }

        for (int p = 0; p < P; ++p) {
            if (h_kind_[size_t(p)] == 3) {
                (void)cudaMemcpyAsync(cd_ye_ + size_t(p) * size_t(D_),
                                      h_ye_.data() + size_t(p) * size_t(D_),
                                      size_t(D_) * sizeof(float),
                                      cudaMemcpyHostToDevice, st);
            }
        }
        adapter_.poll_acks();
    }

    void layer_hint(int il, int n_tokens, bool prev_done = false) override {
        if (inner_) inner_->layer_hint(il, n_tokens, prev_done);
    }
    void begin_forward(int n_tokens) override {
        if (inner_) inner_->begin_forward(n_tokens);
    }
    void end_forward() override {
        if (inner_) inner_->end_forward();
    }
    void set_route_buffers(float* d_rw, float* d_ye) override {
        if (inner_) inner_->set_route_buffers(d_rw, d_ye);
    }

private:
    strata::ling32::Ling32Engine::ExpertProvider* inner_ = nullptr;
    const strata::ling32::Ling32File* file_ = nullptr;
    const strata::ling32::GpuModel* model_ = nullptr;
    EngineAdapter adapter_;
    ipc::FileReader salvage_reader_;

    int first_k_ = 2, n_moe_ = 40, n_exp_ = 512, top_k_ = 8, D_ = 2560, I_ = 768;
    bool clamp_after_silu_ = false;
    std::vector<strata::ling32::ExpertDesc> descs_;
    std::vector<uint64_t> file_offs_;

    cudaStream_t aux_stream_ = nullptr;
    const uint8_t** d_tab_override_ = nullptr;
    std::vector<const uint8_t*> h_tab_layer_;
    std::vector<int32_t> h_ridx_;
    std::vector<int32_t> h_kind_;
    std::vector<float> h_ah_;
    std::vector<float> h_ye_;
    std::vector<int32_t> salvaged_;

    std::vector<uint8_t> salvage_blob_;
    std::vector<float> salvage_xT_ah_, salvage_gu_, salvage_act_, salvage_xT_act_;

    int cur_il_ = 0, cur_ml_ = 0, cur_ntok_ = 0, cur_topk_ = 0;
    int32_t cur_n_launched_ = 0;
    bool agent_active_layer_ = false;
    float* cd_ye_ = nullptr;
    uint64_t agent_entries_ = 0;
    uint64_t salvaged_entries_ = 0;
};

}  // namespace primary
}  // namespace franken
