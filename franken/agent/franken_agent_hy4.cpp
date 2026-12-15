// franken_agent_hy4.cpp — Multi-vendor FrankenStrata expert agent for Tencent Hy4-Flash (.strata).
//
// Compiles into franken-agent-hy4-cpu (and franken-agent-hy4-{hip,cuda,sycl}).
// Loads Section 4 routed expert slabs from Hy4-Flash-SQ-*.strata via hy4::CpuExperts,
// verifies PackFormat::SingleFile, and serves kind == 3 entries over cross-OS shared memory.

#include "franken/agent/agent_loop.hpp"
#include "hy4_cpu_experts.h"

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

class Hy4AgentBackend final : public fa::AgentBackend {
public:
    Hy4AgentBackend(std::string model_path, uint32_t max_slots, int threads)
        : model_path_(std::move(model_path)), max_slots_(max_slots), threads_(threads) {}
    ~Hy4AgentBackend() override { shutdown(); }

    fw::AgentVendor vendor() const override {
#if defined(HY4_AGENT_SYCL)
        return fw::AgentVendor::Sycl;
#elif defined(HY4_AGENT_HIP)
        return fw::AgentVendor::Hip;
#elif defined(HY4_AGENT_CUDA)
        return fw::AgentVendor::Cuda;
#else
        return fw::AgentVendor::Cpu;
#endif
    }

    bool init(const fw::Geometry& g, const uint64_t* blob_bytes,
              fw::Caps& out_caps, fw::PackIdentity& out_pack, std::string& err) override {
        g_ = g;
        if (!fi::compute_single_file_identity(model_path_, out_pack, err)) return false;

        std::vector<uint32_t> body_bytes;
        if (!hy4::CpuExperts::read_body_bytes(model_path_, body_bytes, err)) return false;
        const int nl = int(body_bytes.size() / hy4::CpuExperts::kExperts);
        if (nl != g.n_layers || g.n_expert != hy4::CpuExperts::kExperts || g.n_embd != hy4::CpuExperts::kDim) {
            err = "franken-agent-hy4: geometry mismatch vs primary";
            return false;
        }
        for (int32_t l = 0; l < g.n_layers; ++l) {
            uint64_t lmax = 0;
            for (int32_t r = 0; r < hy4::CpuExperts::kExperts; ++r) {
                const uint64_t bb = body_bytes[size_t(l) * hy4::CpuExperts::kExperts + size_t(r)];
                if (bb > lmax) lmax = bb;
            }
            if (lmax != blob_bytes[l]) {
                err = "franken-agent-hy4: blob_bytes mismatch at layer " + std::to_string(l);
                return false;
            }
        }

        const uint32_t total = uint32_t(g.n_layers * g.n_expert);
        out_caps.max_tokens_per_window = fw::kDefaultMaxTokens;
        out_caps.max_entries_per_window = fw::kDefaultMaxEntries;
        out_caps.slot_count = max_slots_ > 0 ? std::min(max_slots_, total) : total;
        out_caps.vendor = uint32_t(vendor());
        out_caps.feature_flags = fw::kCapCompactRows;
        return true;
    }

    bool open_fill(const std::vector<std::pair<int32_t, int32_t>>& pairs,
                   std::vector<std::pair<int32_t, int32_t>>& out_loaded, std::string& err) override {
        std::lock_guard<std::mutex> lk(mu_);
        out_loaded.clear();
        mask_.assign(size_t(g_.n_layers), std::vector<bool>(size_t(g_.n_expert), false));
        const size_t limit = max_slots_ > 0 ? std::min<size_t>(pairs.size(), size_t(max_slots_)) : pairs.size();
        for (size_t i = 0; i < limit; ++i) {
            const auto [l, e] = pairs[i];
            if (l < 0 || l >= g_.n_layers || e < 0 || e >= g_.n_expert) continue;
            if (mask_[size_t(l)][size_t(e)]) continue;
            mask_[size_t(l)][size_t(e)] = true;
            out_loaded.emplace_back(l, e);
        }
        cpu_ = std::make_unique<hy4::CpuExperts>();
        const int nt = threads_ > 0 ? threads_ : hy4::CpuExperts::default_threads();
        if (!cpu_->init(model_path_, nt, &mask_, err)) {
            cpu_.reset();
            return false;
        }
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
            err = "franken-agent-hy4: q8_1 activations not supported";
            return false;
        }
        const bool compact_out = (desc_flags & fw::kDescFlagCompactOut) != 0;
        const float* x = static_cast<const float*>(x_data);
        const int32_t P = n_tok * k;
        constexpr int D = hy4::CpuExperts::kDim;

        // Evaluate each kind==3 entry individually with unit weight (w=1.0) so the primary
        // receives exact per-entry rows and applies its own router weights in slot order.
        int32_t cidx = 0;
        int32_t idx1[hy4::CpuExperts::kTopK] = {};
        float w1[hy4::CpuExperts::kTopK] = {};
        uint8_t use1[hy4::CpuExperts::kTopK] = {};
        std::lock_guard<std::mutex> lk(mu_);
        if (!cpu_) { err = "franken-agent-hy4: backend not initialized"; return false; }
        for (int32_t p = 0; p < P; ++p) {
            if (kind[p] != 3) continue;
            const int32_t e = ids[p];
            if (e < 0 || e >= g_.n_expert || !cpu_->resident(layer, e)) {
                err = "franken-agent-hy4: requested expert not resident";
                return false;
            }
            const int32_t tok = p / k;
            const int32_t dst_row = compact_out ? cidx++ : p;
            idx1[0] = e;
            w1[0] = 1.0f;
            use1[0] = 1;
            cpu_->submit(layer, 1, x + size_t(tok) * D, idx1, w1, use1,
                         staging_out + size_t(dst_row) * D, /*accumulate=*/false);
            cpu_->wait();
        }
        return true;
    }

    void shutdown() override {
        std::lock_guard<std::mutex> lk(mu_);
        cpu_.reset();
        mask_.clear();
    }

private:
    std::string model_path_;
    uint32_t max_slots_ = 0;
    int threads_ = 0;
    fw::Geometry g_{};
    std::mutex mu_;
    std::vector<std::vector<bool>> mask_;
    std::unique_ptr<hy4::CpuExperts> cpu_;
};

}  // namespace

int main(int argc, char** argv) {
    std::string shm_name, model_path;
    uint32_t max_slots = 0, wait_ms = 30000;
    int threads = 0;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--shm") shm_name = argv[i + 1];
        else if (a == "--model" || a == "--pack" || a == "--native") model_path = argv[i + 1];
        else if (a == "--slots") max_slots = uint32_t(std::stoul(argv[i + 1]));
        else if (a == "--threads") threads = std::stoi(argv[i + 1]);
        else if (a == "--wait-ms") wait_ms = uint32_t(std::stoul(argv[i + 1]));
        else if (a == "--device" || a == "--reserve-mib") {}
        else { std::fprintf(stderr, "franken-agent-hy4: unknown arg %s\n", a.c_str()); return 2; }
    }
    if (shm_name.empty() || model_path.empty()) {
        std::fprintf(stderr, "usage: franken-agent-hy4 --shm <name> --model <Hy4-Flash.strata> [--slots N]\n");
        return 2;
    }
    fa::install_agent_signal_handlers();
    Hy4AgentBackend backend(model_path, max_slots, threads);
    fa::AgentLoopConfig cfg{};
    cfg.shm_name = shm_name;
    cfg.attach_timeout_ms = wait_ms;
    fa::AgentLoopStats stats{};
    std::string err;
    if (!fa::run_agent_loop(cfg, backend, stats, err)) {
        std::fprintf(stderr, "franken-agent-hy4: %s\n", err.c_str());
        return 1;
    }
    return 0;
}
