#pragma once

#include <cstdlib>
#include "host_checks.h"
#include "exe_graph/runtime/tiling_context.h"
#include "../include/arch35/tiling_data_def.h"

namespace IndexerRegionScoreHost {
inline int64_t GbsaIndexWidth(int64_t topK)
{
    return (topK + 8) / 8 * 8;
}

inline bool HasSelectionOutput(const gert::Shape *shape)
{
    return shape != nullptr && (shape->GetDimNum() != 1 || shape->GetDim(0) != 0);
}

inline ge::graphStatus ValidateSelectionConfig(gert::TilingContext *context, int64_t topK,
    int64_t sortMode, int64_t regions, int64_t groups, int64_t tokens)
{
    OP_CHECK_IF(topK <= 0 || topK > 4096 || sortMode != 0 || regions > 16777216 ||
                    static_cast<uint64_t>(groups) * static_cast<uint64_t>(tokens) > UINT32_MAX,
                OP_LOGE(context, "invalid TopK/Sort configuration or row/region extent"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

inline uint32_t SelectionConfig(uint32_t topK, bool aligned, bool gbsa)
{
    // This isolated benchmark build selects the traversal without changing the ABI.
    const char *requested = std::getenv("IRS_ABLATION_TOKEN_MAJOR");
    const uint32_t tokenOrder = requested != nullptr && requested[0] == '1' && requested[1] == '\0'
        ? IndexerRegionScore::kSelectionTokenMajor : 0U;
    return topK | IndexerRegionScore::kSelectionRegionIdOrder |
        tokenOrder |
        (static_cast<uint32_t>(aligned) << 17U) |
        (gbsa ? IndexerRegionScore::kSelectionGbsaOutput : 0U);
}

inline ge::graphStatus ConfigureSelectionWorkspace(gert::TilingContext *context, int64_t topK,
    uint64_t rows, uint32_t cubeCores, size_t libraryBytes, size_t &workspaceBytes,
    uint64_t &scratchOffset, bool gbsa, bool &aligned)
{
    uint32_t rowsPerUnit = 1U;
    while ((rowsPerUnit * topK) % 8 != 0) {
        ++rowsPerUnit;
    }
    constexpr uint64_t scratchCapBytes = 16ULL * 1024ULL * 1024ULL;
    const uint64_t rowBytes = (static_cast<uint64_t>(topK) + 7U) / 8U * 8U * sizeof(int32_t);
    aligned = !gbsa && rowsPerUnit > 1U && (rows + rowsPerUnit - 1U) / rowsPerUnit <
        static_cast<uint64_t>(cubeCores) * 2U && rows <= scratchCapBytes / rowBytes;
    if (aligned) {
        OP_CHECK_IF(rows > (SIZE_MAX - 31U) / rowBytes,
                    OP_LOGE(context, "selection scratch size overflow"), return ge::GRAPH_FAILED);
        const size_t offset = (workspaceBytes + 31U) & ~static_cast<size_t>(31U);
        OP_CHECK_IF(offset < workspaceBytes || rows * rowBytes > SIZE_MAX - offset,
                    OP_LOGE(context, "selection scratch offset overflow"), return ge::GRAPH_FAILED);
        // Kernel workspace addresses start after the platform library prefix.
        scratchOffset = offset - libraryBytes;
        workspaceBytes = offset + rows * rowBytes;
    }
    return ge::GRAPH_SUCCESS;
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
