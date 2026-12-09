#ifndef FLASHINFER_IRS_SCORE_SCHEDULE_REGISTRY_HPP
#define FLASHINFER_IRS_SCORE_SCHEDULE_REGISTRY_HPP

#include <cstdint>

#include "arch35/tiling_data_def.h"

namespace IndexerRegionScorePaged {

enum class ScoreScheduleKind { GridOrWeighted, QueryResident, AdaptiveResident, ModelDecode };

template <ScoreScheduleKind Kind, bool Paged, bool Causal>
struct ScoreScheduleTraits {
    static constexpr auto kind = Kind;
    static constexpr bool paged = Paged;
    static constexpr bool causal = Causal;
};

// No default: a device entry must register its schedule when a new key is added.
template <uint64_t Key>
struct ScoreScheduleFor;

template <>
struct ScoreScheduleFor<INDEXER_REGION_SCORE_TILING_KEY_CONTINUOUS_MASK0_TOPK>
    : ScoreScheduleTraits<ScoreScheduleKind::GridOrWeighted, false, false> {};
template <>
struct ScoreScheduleFor<INDEXER_REGION_SCORE_TILING_KEY_PAGED_MASK0_TOPK>
    : ScoreScheduleTraits<ScoreScheduleKind::GridOrWeighted, true, false> {};
template <>
struct ScoreScheduleFor<INDEXER_REGION_SCORE_TILING_KEY_CONTINUOUS_MASK3_TOPK>
    : ScoreScheduleTraits<ScoreScheduleKind::GridOrWeighted, false, true> {};
template <>
struct ScoreScheduleFor<INDEXER_REGION_SCORE_TILING_KEY_PAGED_MASK3_TOPK>
    : ScoreScheduleTraits<ScoreScheduleKind::GridOrWeighted, true, true> {};
template <>
struct ScoreScheduleFor<INDEXER_REGION_SCORE_TILING_KEY_PAGED_MASK0_QUERY_RESIDENT>
    : ScoreScheduleTraits<ScoreScheduleKind::QueryResident, true, false> {};
template <>
struct ScoreScheduleFor<INDEXER_REGION_SCORE_TILING_KEY_PAGED_MASK3_QUERY_RESIDENT>
    : ScoreScheduleTraits<ScoreScheduleKind::QueryResident, true, true> {};
template <>
struct ScoreScheduleFor<INDEXER_REGION_SCORE_TILING_KEY_PAGED_MASK0_ADAPTIVE_RESIDENT>
    : ScoreScheduleTraits<ScoreScheduleKind::AdaptiveResident, true, false> {};
template <>
struct ScoreScheduleFor<INDEXER_REGION_SCORE_TILING_KEY_PAGED_MASK3_ADAPTIVE_RESIDENT>
    : ScoreScheduleTraits<ScoreScheduleKind::AdaptiveResident, true, true> {};
template <>
struct ScoreScheduleFor<INDEXER_REGION_SCORE_TILING_KEY_PAGED_MASK3_MODEL_DECODE>
    : ScoreScheduleTraits<ScoreScheduleKind::ModelDecode, true, true> {};

} // namespace IndexerRegionScorePaged

#endif
