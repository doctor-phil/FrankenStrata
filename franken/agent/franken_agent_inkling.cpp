// franken_agent_inkling.cpp — Multi-vendor FrankenStrata expert agent for Inkling-2-Mini (.strata v1.1).
//
// Compiles into:
//   - franken-agent-inkling-cpu  (strata_inkling_core + franken_ipc, zero GPU deps)
//   - franken-agent-inkling-hip  (INKLING_AGENT_HIP=1)
//   - franken-agent-inkling-sycl (INKLING_AGENT_SYCL=1)
//   - franken-agent-inkling-cuda (INKLING_AGENT_CUDA=1)
//
// Loads Section 4 routed expert slabs directly from Inkling-2-Mini-*.strata,
// verifies PackFormat::SingleFile, and computes kind == 3 entries over shared memory
// supporting all Inkling-2-Mini codecs (SF4, MX8, S1.5..S8_K).

#include "franken/agent/agent_loop.hpp"

#include "ink_manifest.h"
#include "strata/inkling2/inkling2_loop.hpp"
#include "strata/quant/sk_codecs.hpp"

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

class InklingAgentBackend final : public fa::AgentBackend {
public:
    InklingAgentBackend(std::string model_path, uint32_t max_slots)
        : model_path_(std::move(model_path)), max_slots_(max_slots) {}
    ~InklingAgentBackend() override { shutdown(); }

    fw::AgentVendor vendor() const override {
#if defined(INKLING_AGENT_SYCL)
        return fw::AgentVendor::Sycl;
#elif defined(INKLING_AGENT_HIP)
        return fw::AgentVendor::Hip;
#elif defined(INKLING_AGENT_CUDA)
        return fw::AgentVendor::Cuda;
#else
        return fw::AgentVendor::Cpu;
#endif
    }

    bool init(const fw::Geometry& g, const uint64_t* blob_bytes,
              fw::Caps& out_caps, fw::PackIdentity& out_pack, std::string& err) override {
        g_ = g;
        if (!fi::compute_single_file_identity(model_path_, out_pack, err)) return false;
        if (!model_.open(model_path_, err)) return false;
        if (!reader_.open(model_path_, err)) return false;

        const auto& c = model_.m.c;
        if (c.n_phys != g.n_layers || c.n_experts != g.n_expert || c.hidden != g.n_embd) {
            err = "franken-agent-inkling: model geometry mismatch vs primary";
            return false;
        }
        sec4_off_ = model_.rd.header().sections[4].file_offset;
        const auto& dir = model_.rd.expert_directory();
        for (int32_t l = 0; l < g.n_layers; ++l) {
            uint64_t lmax = 0;
            for (int32_t e = 0; e < g.n_expert; ++e) {
                const int di = model_.dir_index_of[size_t(l) * size_t(g.n_expert) + size_t(e)];
                if (di >= 0 && uint64_t(dir[size_t(di)].body_bytes) > lmax) {
                    lmax = uint64_t(dir[size_t(di)].body_bytes);
                }
            }
            if (lmax != blob_bytes[l]) {
                err = "franken-agent-inkling: blob_bytes mismatch at layer " + std::to_string(l);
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
        std::lock_guard<std::mutex> lk(res_mu_);
        const size_t total = size_t(g_.n_layers) * size_t(g_.n_expert);
        slot_of_.assign(total, -1);
        blobs_.clear();
        free_slots_.clear();
        out_loaded.clear();

        const auto& dir = model_.rd.expert_directory();
        const size_t limit = max_slots_ > 0 ? std::min<size_t>(pairs.size(), size_t(max_slots_)) : pairs.size();
        for (size_t i = 0; i < limit; ++i) {
            const auto [l, e] = pairs[i];
            if (l < 0 || l >= g_.n_layers || e < 0 || e >= g_.n_expert) continue;
            const size_t idx = size_t(l) * size_t(g_.n_expert) + size_t(e);
            if (slot_of_[idx] >= 0) continue;
            const int di = model_.dir_index_of[idx];
            if (di < 0) continue;
            const auto& ent = dir[size_t(di)];
            auto buf = std::make_unique<std::vector<uint8_t>>(static_cast<size_t>(ent.body_bytes));
            if (!reader_.pread_exact(buf->data(), size_t(ent.body_bytes), sec4_off_ + ent.body_offset, err)) {
                return false;
            }
            slot_of_[idx] = int32_t(blobs_.size());
            blobs_.push_back(std::move(buf));
            out_loaded.emplace_back(l, e);
        }
        return true;
    }

    bool promote(int32_t layer, int32_t expert, std::string& err) override {
        if (layer < 0 || layer >= g_.n_layers || expert < 0 || expert >= g_.n_expert) return false;
        const size_t idx = size_t(layer) * size_t(g_.n_expert) + size_t(expert);
        { std::lock_guard<std::mutex> lk(res_mu_); if (slot_of_[idx] >= 0) return true; }
        const int di = model_.dir_index_of[idx];
        if (di < 0) { err = "franken-agent-inkling: invalid dir_index"; return false; }
        const auto& ent = model_.rd.expert_directory()[size_t(di)];
        auto buf = std::make_unique<std::vector<uint8_t>>(static_cast<size_t>(ent.body_bytes));
        if (!reader_.pread_exact(buf->data(), size_t(ent.body_bytes), sec4_off_ + ent.body_offset, err)) return false;

        std::lock_guard<std::mutex> lk(res_mu_);
        if (slot_of_[idx] >= 0) return true;
        if (!free_slots_.empty()) {
            const int32_t s = free_slots_.back(); free_slots_.pop_back();
            blobs_[size_t(s)] = std::move(buf);
            slot_of_[idx] = s;
        } else if (max_slots_ == 0 || blobs_.size() < size_t(max_slots_)) {
            slot_of_[idx] = int32_t(blobs_.size());
            blobs_.push_back(std::move(buf));
        } else {
            err = "franken-agent-inkling: no free slots";
            return false;
        }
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
        if ((desc_flags & fw::kDescFlagActQ8_1) != 0) {
            err = "franken-agent-inkling: q8_1 activations not used";
            return false;
        }
        const bool compact_out = (desc_flags & fw::kDescFlagCompactOut) != 0;
        const float* x = static_cast<const float*>(x_data);
        const int32_t P = n_tok * k;
        const auto& c = model_.m.c;
        const auto& dir = model_.rd.expert_directory();

        int32_t cidx = 0;
        std::lock_guard<std::mutex> lk(res_mu_);
        for (int32_t p = 0; p < P; ++p) {
            if (kind[p] != 3) continue;
            const int32_t e = ids[p];
            if (e < 0 || e >= g_.n_expert) { err = "franken-agent-inkling: expert id OOB"; return false; }
            const size_t idx = size_t(layer) * size_t(g_.n_expert) + size_t(e);
            const int32_t slot = slot_of_[idx];
            if (slot < 0) { err = "franken-agent-inkling: expert not resident"; return false; }
            const int di = model_.dir_index_of[idx];
            const auto& ent = dir[size_t(di)];
            const int32_t tok = p / k;
            const int32_t dst_row = compact_out ? cidx++ : p;
            strata::inkling2::eval_inkling2_expert(
                blobs_[size_t(slot)]->data(),
                static_cast<strata::quant::sk::SkCode>(ent.gu_code_id),
                static_cast<strata::quant::sk::SkCode>(ent.dn_code_id),
                ent.dn_offset,
                x + size_t(tok) * size_t(c.hidden),
                size_t(c.hidden),
                size_t(c.inter),
                staging_out + size_t(dst_row) * size_t(c.hidden));
        }
        return true;
    }

    void shutdown() override {
        blobs_.clear();
        slot_of_.clear();
        free_slots_.clear();
        reader_.close();
    }

private:
    std::string model_path_;
    uint32_t max_slots_ = 0;
    fw::Geometry g_{};
    ink2::InkModelFile model_;
    uint64_t sec4_off_ = 0;
    fi::FileReader reader_;
    std::mutex res_mu_;
    std::vector<int32_t> slot_of_, free_slots_;
    std::vector<std::unique_ptr<std::vector<uint8_t>>> blobs_;
};

}  // namespace

int main(int argc, char** argv) {
    std::string shm_name, model_path;
    uint32_t max_slots = 0, wait_ms = 30000;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--shm") shm_name = argv[i + 1];
        else if (a == "--model" || a == "--pack" || a == "--native") model_path = argv[i + 1];
        else if (a == "--slots") max_slots = uint32_t(std::stoul(argv[i + 1]));
        else if (a == "--wait-ms") wait_ms = uint32_t(std::stoul(argv[i + 1]));
        else if (a == "--device" || a == "--reserve-mib") {}
        else { std::fprintf(stderr, "franken-agent-inkling: unknown arg %s\n", a.c_str()); return 2; }
    }
    if (shm_name.empty() || model_path.empty()) {
        std::fprintf(stderr, "usage: franken-agent-inkling --shm <name> --model <Inkling-2-Mini.strata> [--slots N]\n");
        return 2;
    }
    fa::install_agent_signal_handlers();
    InklingAgentBackend backend(model_path, max_slots);
    fa::AgentLoopConfig cfg{};
    cfg.shm_name = shm_name;
    cfg.attach_timeout_ms = wait_ms;
    fa::AgentLoopStats stats{};
    std::string err;
    if (!fa::run_agent_loop(cfg, backend, stats, err)) {
        std::fprintf(stderr, "franken-agent-inkling: %s\n", err.c_str());
        return 1;
    }
    return 0;
}
