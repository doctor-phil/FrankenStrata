// engine_adapter.hpp — Engine-agnostic primary-side FrankenStrata lifecycle helper.
//
// Encapsulates AgentTier + TierController wiring so any Strata engine
// (Flash-Next, Qwen4 q4_lite, Ling-3.2-Air, etc.) can plug into mixed-vendor
// foreign GPU agents with minimal opt-in glue while keeping single-vendor paths
// untouched when `agent_specs` is empty.

#pragma once

#include "franken/control/tier_controller.hpp"
#include "franken/primary/agent_tier.hpp"
#include "franken/profiler/hw_profile.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace franken {
namespace primary {

struct EngineAdapterConfig {
    std::vector<std::string> agent_specs;
    std::string profile_path;
    bool cost_model = true;
    int32_t adapt_swaps = 8;
    double deadline_ms = 0.0;        // <= 0: adaptive max(2 ms, 8 * p95)
    uint32_t hello_timeout_ms = 60000;
    uint32_t open_timeout_ms = 300000;
};

class EngineAdapter {
public:
    EngineAdapter() = default;
    ~EngineAdapter() { close(); }
    EngineAdapter(const EngineAdapter&) = delete;
    EngineAdapter& operator=(const EngineAdapter&) = delete;

    bool open_agents(const EngineAdapterConfig& cfg,
                     const wire::Geometry& geom_offer,
                     const std::vector<uint64_t>& blob_bytes,
                     const std::vector<std::pair<int32_t, int32_t>>& ranked,
                     std::vector<uint8_t>& claimed,
                     std::string& err) {
        close();
        if (cfg.agent_specs.empty()) return true;

        n_layers_ = geom_offer.n_layers;
        n_expert_ = geom_offer.n_expert;
        agents_.reserve(cfg.agent_specs.size());
        raw_agents_.reserve(cfg.agent_specs.size());

        for (const std::string& spec_str : cfg.agent_specs) {
            AgentSpec spec{};
            if (!parse_agent_spec(spec_str, spec, err)) {
                close();
                return false;
            }
            auto ag = std::make_unique<AgentTier>();
            if (!ag->open(spec, geom_offer, blob_bytes, ranked, claimed,
                          cfg.deadline_ms, cfg.hello_timeout_ms, cfg.open_timeout_ms, err)) {
                close();
                return false;
            }
            raw_agents_.push_back(ag.get());
            agents_.push_back(std::move(ag));
        }

        controller_.init(n_layers_, n_expert_, raw_agents_, cfg.cost_model,
                         cfg.adapt_swaps >= 0 ? cfg.adapt_swaps : 8);

        profile_path_ = cfg.profile_path;
        loaded_profile_ = profiler::HwProfile{};
        avg_blob_bytes_ = 0;
        if (!blob_bytes.empty()) {
            uint64_t sum = 0;
            for (uint64_t b : blob_bytes) sum += b;
            avg_blob_bytes_ = sum / uint64_t(blob_bytes.size());
        }
        loaded_profile_.n_layers = n_layers_;
        loaded_profile_.n_expert = n_expert_;
        loaded_profile_.k = geom_offer.k;
        loaded_profile_.n_embd = geom_offer.n_embd;
        loaded_profile_.avg_blob_bytes = avg_blob_bytes_;

        if (!profile_path_.empty()) {
            profiler::HwProfile prof{};
            std::string perr;
            if (profiler::load_hw_profile(profile_path_, prof, perr)) {
                controller_.seed_from_profile(prof);
                loaded_profile_ = std::move(prof);
            } else {
                std::fprintf(stderr, "strata franken: profile '%s' not found yet (%s); will persist online cost-model learning on shutdown\n",
                             profile_path_.c_str(), perr.c_str());
            }
        }
        return true;
    }

    // Persists online-learned CPU and agent latency models to `profile_path_` when set.
    bool save_learned_profile(std::string* err_out = nullptr) {
        if (profile_path_.empty() || agents_.empty()) return false;
        profiler::HwProfile prof = loaded_profile_;
        if (!controller_.export_learned_profile(prof, avg_blob_bytes_)) return false;
        std::string serr;
        if (!profiler::save_hw_profile(profile_path_, prof, serr)) {
            if (err_out) *err_out = serr;
            std::fprintf(stderr, "strata franken: warning: could not save online profile '%s': %s\n",
                         profile_path_.c_str(), serr.c_str());
            return false;
        }
        loaded_profile_ = std::move(prof);
        std::fprintf(stderr,
                     "strata franken-control: saved online cost-model profile to '%s' "
                     "(cpu T(n)=%.3f+%.3f*n ms, %zu agent(s))\n",
                     profile_path_.c_str(),
                     loaded_profile_.cpu.ms_base, loaded_profile_.cpu.ms_per_expert,
                     loaded_profile_.gpus.size());
        return true;
    }

    void close() {
        if (!profile_path_.empty() && !agents_.empty()) {
            (void)save_learned_profile();
        }
        for (auto& ag : agents_) {
            if (ag) ag->close();
        }
        agents_.clear();
        raw_agents_.clear();
        launched_agents_.clear();
        profile_path_.clear();
        loaded_profile_ = profiler::HwProfile{};
        avg_blob_bytes_ = 0;
        n_layers_ = 0;
        n_expert_ = 0;
    }

    bool active() const { return !agents_.empty(); }
    size_t agent_count() const { return agents_.size(); }
    const std::vector<AgentTier*>& raw_agents() const { return raw_agents_; }
    control::TierController& controller() { return controller_; }
    const control::TierController& controller() const { return controller_; }

    // Returns owning agent index in [0, agent_count()), or -1 if no alive agent holds (layer, expert).
    int32_t owner_of(int64_t layer, int32_t expert) const {
        for (size_t a = 0; a < raw_agents_.size(); ++a) {
            if (raw_agents_[a] != nullptr && raw_agents_[a]->holds(layer, expert)) {
                return int32_t(a);
            }
        }
        return -1;
    }

    bool holds_any(int64_t layer, int32_t expert) const { return owner_of(layer, expert) >= 0; }

    // Partition & launch kind == 3 entries across alive agents for one layer window.
    // On entry: `kind[i]` should be 3 for entries owned by an agent (or caller may leave
    // non-primary entries as -1 and let `assign_and_dispatch` mark owned ones as 3).
    // If the cost model gates an agent for this layer, its entries in `kind[]` are
    // flipped back to -1 so the caller's CPU fallback absorbs them cleanly.
    // Returns the total number of entries launched to agents.
    int32_t dispatch_layer(int64_t layer,
                           const float* x,
                           const int32_t* ids,
                           int64_t n_tok,
                           int64_t k,
                           int32_t* kind,
                           bool allow_q8_1 = false) {
        launched_agents_.clear();
        const int64_t n = n_tok * k;
        if (agents_.empty() || n <= 0) return 0;

        owner_buf_.assign(size_t(n), -1);
        int32_t n_cpu_distinct = 0;
        seen_cpu_.clear();
        for (int64_t i = 0; i < n; ++i) {
            if (kind[i] == -1) {
                const int32_t ow = owner_of(layer, ids[i]);
                if (ow >= 0) {
                    owner_buf_[size_t(i)] = ow;
                    kind[i] = 3;
                } else if (std::find(seen_cpu_.begin(), seen_cpu_.end(), ids[i]) == seen_cpu_.end()) {
                    seen_cpu_.push_back(ids[i]);
                    ++n_cpu_distinct;
                }
            } else if (kind[i] == 3) {
                const int32_t ow = owner_of(layer, ids[i]);
                if (ow >= 0) {
                    owner_buf_[size_t(i)] = ow;
                } else {
                    kind[i] = -1;
                    if (std::find(seen_cpu_.begin(), seen_cpu_.end(), ids[i]) == seen_cpu_.end()) {
                        seen_cpu_.push_back(ids[i]);
                        ++n_cpu_distinct;
                    }
                }
            }
        }

        int32_t total_launched = 0;
        fkind_buf_.resize(size_t(n));
        for (size_t a = 0; a < raw_agents_.size(); ++a) {
            AgentTier* ag = raw_agents_[a];
            if (ag == nullptr || !ag->can_dispatch(n_tok, k)) {
                for (int64_t i = 0; i < n; ++i) {
                    if (owner_buf_[size_t(i)] == int32_t(a)) {
                        owner_buf_[size_t(i)] = -1;
                        kind[i] = -1;
                    }
                }
                continue;
            }
            int32_t n_ent = 0;
            seen_ag_.clear();
            for (int64_t i = 0; i < n; ++i) {
                if (owner_buf_[size_t(i)] == int32_t(a)) {
                    fkind_buf_[size_t(i)] = 3;
                    ++n_ent;
                    if (std::find(seen_ag_.begin(), seen_ag_.end(), ids[i]) == seen_ag_.end()) {
                        seen_ag_.push_back(ids[i]);
                    }
                } else {
                    fkind_buf_[size_t(i)] = -1;
                }
            }
            if (n_ent == 0) continue;

            const int32_t n_dist = int32_t(seen_ag_.size());
            if (!controller_.should_dispatch_agent(a, n_dist, n_cpu_distinct, n_ent)) {
                for (int64_t i = 0; i < n; ++i) {
                    if (owner_buf_[size_t(i)] == int32_t(a)) {
                        owner_buf_[size_t(i)] = -1;
                        kind[i] = -1;
                    }
                }
                n_cpu_distinct += n_dist;
                continue;
            }

            if (ag->launch(layer, x, ids, n_tok, k, fkind_buf_.data(), allow_q8_1)) {
                launched_agents_.push_back(a);
                total_launched += n_ent;
            } else {
                for (int64_t i = 0; i < n; ++i) {
                    if (owner_buf_[size_t(i)] == int32_t(a)) {
                        owner_buf_[size_t(i)] = -1;
                        kind[i] = -1;
                    }
                }
                n_cpu_distinct += n_dist;
            }
        }
        return total_launched;
    }

    // Waits on every launched agent, copies completed rows into `out_rows`, updates the
    // online cost model, and appends any deadline-salvaged entry indices to `salvaged_entries`.
    // Returns true iff every launched agent finished cleanly with zero salvages.
    bool finish_and_salvage(float* out_rows, std::vector<int32_t>& salvaged_entries) {
        bool all_ok = true;
        for (size_t a : launched_agents_) {
            AgentTier* ag = raw_agents_[a];
            if (ag == nullptr || !ag->launched()) continue;
            if (ag->finish(out_rows, salvaged_entries)) {
                controller_.observe_agent(a, ag->last_round_distinct(), ag->last_round_ms());
            } else {
                all_ok = false;
            }
        }
        launched_agents_.clear();
        return all_ok;
    }

    void on_adapt_round(const std::vector<float>& usage,
                        const std::vector<int32_t>& primary_res,
                        const std::vector<std::pair<int32_t, int32_t>>& primary_adopted,
                        const std::vector<std::pair<int32_t, int32_t>>& primary_evicted) {
        if (!active()) return;
        controller_.on_adapt_round(usage, primary_res, primary_adopted, primary_evicted);
    }

    void on_kv_evict(const std::vector<std::pair<int32_t, int32_t>>& evicted,
                     const std::vector<float>& usage = {},
                     const std::vector<int32_t>& primary_res = {}) {
        if (!active() || evicted.empty()) return;
        controller_.on_kv_evict(evicted, usage, primary_res);
    }

    void poll_acks() {
        if (active()) controller_.poll_acks();
    }

private:
    int32_t n_layers_ = 0;
    int32_t n_expert_ = 0;
    std::vector<std::unique_ptr<AgentTier>> agents_;
    std::vector<AgentTier*> raw_agents_;
    control::TierController controller_;
    std::string profile_path_;
    profiler::HwProfile loaded_profile_;
    uint64_t avg_blob_bytes_ = 0;
    std::vector<size_t> launched_agents_;
    std::vector<int32_t> owner_buf_;
    std::vector<int32_t> fkind_buf_;
    std::vector<int32_t> seen_cpu_;
    std::vector<int32_t> seen_ag_;
};

}  // namespace primary
}  // namespace franken
