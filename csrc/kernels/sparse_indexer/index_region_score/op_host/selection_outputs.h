#pragma once

#include "host_checks.h"
#include "exe_graph/runtime/tiling_context.h"

namespace IndexerRegionScoreHost {
inline int64_t GbsaIndexWidth(int64_t topK)
{
    return (topK + 8) / 8 * 8;
}

inline bool HasSelectionOutput(const gert::Shape *shape)
{
    return shape != nullptr && (shape->GetDimNum() != 1 || shape->GetDim(0) != 0);
}

inline ge::graphStatus ValidateSelectionOutputs(gert::TilingContext *context, int64_t maskMode,
    int64_t topK, int64_t groups, int64_t tokens, bool &gbsa)
{
    const auto *ids = context->GetOutputShape(1);
    const auto *index = context->GetOutputShape(2);
    const auto *counts = context->GetOutputShape(3);
    const auto *indexShape = index == nullptr ? nullptr : &index->GetOriginShape();
    const auto *countShape = counts == nullptr ? nullptr : &counts->GetOriginShape();
    gbsa = HasSelectionOutput(indexShape);
    OP_CHECK_IF(gbsa != HasSelectionOutput(countShape) || (gbsa && maskMode != 3),
                OP_LOGE(context, "GBSA indices and counts must be supplied together in mask_mode=3"),
                return ge::GRAPH_FAILED);
    OP_CHECK_NULL_WITH_CONTEXT(context, ids);
    const auto matches = [groups, tokens](const gert::Shape &shape, int64_t width) {
        return shape.GetDimNum() == (width == 0 ? 2U : 3U) &&
            shape.GetDim(0) == groups && shape.GetDim(1) == tokens &&
            (width == 0 || shape.GetDim(2) == width);
    };
    const auto &idsShape = ids->GetOriginShape();
    const bool validIds = gbsa ? idsShape.GetDimNum() == 1 && idsShape.GetDim(0) == 1 :
        matches(idsShape, topK);
    OP_CHECK_IF(!validIds,
                OP_LOGE(context, "Invalid selected_region_ids output shape"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(gbsa && (!matches(*indexShape, GbsaIndexWidth(topK)) || !matches(*countShape, 0)),
                OP_LOGE(context, "Invalid GBSA indices or counts output shape"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}
} // namespace IndexerRegionScoreHost
