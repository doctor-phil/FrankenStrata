#pragma once
#include "hy4_graph.hip.h"

#ifdef STRATA_HAVE_FRANKEN
namespace hy4 {
inline bool open_franken_agents(Runner& r, const std::string& model,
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
    std::vector<std::pair<int32_t,int32_t>> ranked;
    for (int rank = 0; rank < CpuExperts::kExperts; ++rank) {
        for (int l = 0; l < nl; ++l) {
            const size_t index = size_t(l) * CpuExperts::kExperts + rank;
            blobs[size_t(l)] = std::max<uint64_t>(blobs[size_t(l)], body_bytes[index]);
            const int expert = expert_of_rank[index];
            ranked.emplace_back(l, expert);
            const size_t owned = size_t(l) * CpuExperts::kExperts + expert;
            // r.init has populated static and adaptive primary/peer ownership.
            if (r.g.experts[owned].tier < 2 || (owned < r.vram_flag.size() && r.vram_flag[owned]))
                claimed[owned] = 1;
        }
    }
    if (!adapter.open_agents(cfg, geom, blobs, ranked, claimed, err)) return false;
    r.franken_adapter = &adapter;
    r.franken_sync_tiers();
    return true;
}
} // namespace hy4
#endif
