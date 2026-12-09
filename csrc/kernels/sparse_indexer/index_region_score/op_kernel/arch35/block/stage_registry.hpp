#ifndef INDEXER_REGION_SCORE_STAGE_REGISTRY_HPP
#define INDEXER_REGION_SCORE_STAGE_REGISTRY_HPP

namespace IndexerRegionScore::Block {

enum class Stage { TopK = 3 };

template <Stage, class Policy>
struct StageImplementation;

template <Stage StageId, class Policy>
using StageType = typename StageImplementation<StageId, Policy>::Type;

template <class SelectionPolicy, auto Compact>
struct SelectionStagePolicy {};

} // namespace IndexerRegionScore::Block

#endif
