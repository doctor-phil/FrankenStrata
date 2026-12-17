#pragma once
#include "hy4_graph.hip.h"

#ifdef STRATA_HAVE_FRANKEN
namespace hy4 {
// Opens Franken agents before Runner::init() and rebalances g.cpu_mask / g.cold_mask so
// host RAM holds unclaimed experts instead of duplicating experts already in agent VRAM.
// Agent-resident experts stay in g.cold_mask so SSD salvage remains intact if an agent dies.
inline bool open_franken_agents(GpuModel& g, const std::string& model,
                                const franken::primary::EngineAdapterConfig& cfg,
                                franken::primary::EngineAdapter& adapter, std::string& err) {
    if (cfg.agent_specs.empty()) return true;
    franken::wire::Geometry geom{};
    if (!franken::ipc::compute_single_file_identity(model, geom.pack, err)) return false;
    std::vector<uint32_t> body_bytes;
    std::vector<uint16_t> expert_of_rank, codes;
    if (!CpuExperts::read_body_bytes(model, body_bytes, err) ||
        !CpuExperts::read_rank_table(model, expert_of_rank, codes, err)) return false;
    const int nl = int(body_bytes.size() / CpuExperts::kExperts);
    geom.n_layers = nl; geom.n_expert = CpuExperts::kExperts;
    geom.k = CpuExperts::kTopK; geom.n_embd = CpuExperts::kDim;
    geom.max_tokens = franken::wire::kDefaultMaxTokens;
    geom.max_entries = franken::wire::kDefaultMaxEntries;
    std::vector<uint64_t> blobs(size_t(nl), 0);
    std::vector<uint8_t> claimed(body_bytes.size(), 0);
    std::vector<uint8_t> vcache_seed(body_bytes.size(), 0);
    std::vector<std::pair<int32_t,int32_t>> ranked;
    ranked.reserve(body_bytes.size());
    int reserved_vcache = 0;
    for (int rank = 0; rank < CpuExperts::kExperts; ++rank) {
        for (int l = 0; l < nl; ++l) {
            const size_t index = size_t(l) * CpuExperts::kExperts + rank;
            const uint32_t bb = body_bytes[index];
            blobs[size_t(l)] = std::max<uint64_t>(blobs[size_t(l)], bb);
            const int expert = expert_of_rank[index];
            ranked.emplace_back(l, expert);
            const size_t owned = size_t(l) * CpuExperts::kExperts + expert;
            if (g.experts[owned].tier < 2) {
                claimed[owned] = 1;
            } else if (reserved_vcache < g.vcache_nslots &&
                       (g.vcache_slot_bytes == 0 || size_t(bb) <= g.vcache_slot_bytes)) {
                // Reserve hottest non-static experts for primary's adaptive vcache_init().
                claimed[owned] = 1;
                vcache_seed[owned] = 1;
                ++reserved_vcache;
            }
        }
    }
    if (!adapter.open_agents(cfg, geom, blobs, ranked, claimed, err)) return false;

    // Rebalance host RAM (g.cpu_mask) so it covers unclaimed non-GPU, non-agent experts
    // rather than duplicating experts already resident in foreign GPU agent VRAM.
    if (!g.cpu_mask.empty()) {
        uint64_t ram_budget = 0;
        for (int rank = 0; rank < CpuExperts::kExperts; ++rank) {
            for (int l = 0; l < nl; ++l) {
                const size_t index = size_t(l) * CpuExperts::kExperts + rank;
                const int e = expert_of_rank[index];
                if (g.cpu_mask[size_t(l)][size_t(e)]) ram_budget += body_bytes[index];
            }
        }
        if (g.ram_experts_gb_cap > 0.0) {
            ram_budget = std::max<uint64_t>(ram_budget, uint64_t(g.ram_experts_gb_cap * 1073741824.0));
        }
        g.cpu_mask.assign(size_t(nl), std::vector<bool>(CpuExperts::kExperts, false));
        g.cold_mask.assign(size_t(nl), std::vector<bool>(CpuExperts::kExperts, false));
        uint64_t used_ram = 0, cold_bytes = 0, agent_bytes = 0;
        size_t n_ram = 0, n_cold_unclaimed = 0, n_agent_salvage = 0;
        // First keep vcache seeds in RAM so vcache_init() fills primary's adaptive slots.
        for (int rank = 0; rank < CpuExperts::kExperts; ++rank) {
            for (int l = 0; l < nl; ++l) {
                const size_t index = size_t(l) * CpuExperts::kExperts + rank;
                const int e = expert_of_rank[index];
                const size_t owned = size_t(l) * CpuExperts::kExperts + e;
                if (!vcache_seed[owned]) continue;
                g.cpu_mask[size_t(l)][size_t(e)] = true;
                g.experts[owned].tier = 2;
                used_ram += body_bytes[index];
                ++n_ram;
            }
        }
        // Next place remaining non-static experts: agent-held -> cold_mask (SSD salvage only),
        // unclaimed -> cpu_mask (RAM) up to budget, overflow -> cold_mask (SSD).
        for (int rank = 0; rank < CpuExperts::kExperts; ++rank) {
            for (int l = 0; l < nl; ++l) {
                const size_t index = size_t(l) * CpuExperts::kExperts + rank;
                const int e = expert_of_rank[index];
                const size_t owned = size_t(l) * CpuExperts::kExperts + e;
                if (g.experts[owned].tier < 2 || vcache_seed[owned]) continue;
                const uint64_t bb = body_bytes[index];
                if (adapter.holds_any(l, e)) {
                    g.cold_mask[size_t(l)][size_t(e)] = true;
                    g.experts[owned].tier = 3;
                    agent_bytes += bb;
                    ++n_agent_salvage;
                } else if (used_ram + bb <= ram_budget) {
                    g.cpu_mask[size_t(l)][size_t(e)] = true;
                    g.experts[owned].tier = 2;
                    used_ram += bb;
                    ++n_ram;
                } else {
                    g.cold_mask[size_t(l)][size_t(e)] = true;
                    g.experts[owned].tier = 3;
                    cold_bytes += bb;
                    ++n_cold_unclaimed;
                }
            }
        }
        std::fprintf(stderr,
                     "[franken] rebalanced host RAM: %zu experts (%.2f GB) in RAM (%d vcache seeds + %zu unclaimed), "
                     "%zu agent-VRAM experts (%.2f GB, SSD salvage fallback), %zu unclaimed cold on SSD (%.2f GB)\n",
                     n_ram, double(used_ram) / 1e9, reserved_vcache, n_ram - size_t(reserved_vcache),
                     n_agent_salvage, double(agent_bytes) / 1e9,
                     n_cold_unclaimed, double(cold_bytes) / 1e9);
    }
    return true;
}

inline void attach_franken_agents(Runner& r, franken::primary::EngineAdapter& adapter) {
    if (!adapter.active()) return;
    r.franken_adapter = &adapter;
    r.franken_sync_tiers();
}
} // namespace hy4
#endif
