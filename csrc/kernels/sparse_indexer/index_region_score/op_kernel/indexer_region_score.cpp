// 版权所有 (c) 2026 华为技术有限公司，遵循 CANN 开源软件许可协议 2.0。
// 按 TilingKey 分支解析对应的缓存 ABI。
#include "kernel_operator.h"
#include "arch35/indexer_region_score_pipeline.h"
#include "arch35/block/block_topk.hpp"
#include "arch35/weighted_pipeline.hpp"
#include "arch35/resident_score.hpp"
#include "arch35/resident_query_score.hpp"

using IndexerRegionScore::RegionScoreTilingData;

using namespace IndexerRegionScorePaged;

namespace IndexerRegionScorePaged {
// Check page pitch before loading the rest of the tiling fields on the compact path.
__aicore__ inline bool UseStridedPagedKeyCopyFromTiling(GM_ADDR tiling, uint32_t dimension = 0U)
{
    auto words = reinterpret_cast<__gm__ uint32_t *>(tiling);
    auto wideWords = reinterpret_cast<__gm__ uint64_t *>(tiling);
    if (dimension == 0U) {
        dimension = words[offsetof(PagedTilingData, proxyDim) / sizeof(uint32_t)];
    }
    const uint32_t pageRows = words[offsetof(PagedTilingData, summariesPerPage) / sizeof(uint32_t)];
    const uint64_t pageStride = wideWords[offsetof(PagedTilingData, cacheStridePage) / sizeof(uint64_t)];
    if (pageRows > kPagedKeyMacro / 2U || pageStride <= static_cast<uint64_t>(pageRows) * dimension) {
        return false;
    }
    const uint64_t regionStride = wideWords[offsetof(PagedTilingData, cacheStrideRegion) / sizeof(uint64_t)];
    const uint32_t physicalPages = words[offsetof(PagedTilingData, numPhysicalPages) / sizeof(uint32_t)];
    const uint32_t regions = words[offsetof(PagedTilingData, seqK) / sizeof(uint32_t)];
    return UseStridedPagedKeyCopy(pageStride, regionStride, pageRows, dimension, physicalPages, regions);
}

#include "arch35/score_paged_entry.inc"

template <typename CacheStrategy, typename MaskStrategy, typename SelectionStrategy>
__aicore__ inline void RunGridWithStrategies(GM_ADDR query, GM_ADDR weights, GM_ADDR keySummary,
    GM_ADDR actualKvLengths, GM_ADDR pagedKeySummary, GM_ADDR blockTable, GM_ADDR cuSeqLens,
    GM_ADDR output, GM_ADDR selectedRegionIds, GM_ADDR gbsaIdx, GM_ADDR workspace, GM_ADDR tiling,
    AscendC::TPipe *pipe)
{
    if ASCEND_IS_AIC {
        RunScoreEntry<CacheStrategy, MaskStrategy, SelectionStrategy, true>(query, weights, keySummary,
            actualKvLengths, pagedKeySummary, blockTable, cuSeqLens, output,
            selectedRegionIds, gbsaIdx, workspace, tiling, pipe);
    } else {
        RunScoreEntry<CacheStrategy, MaskStrategy, SelectionStrategy, false>(query, weights, keySummary,
            actualKvLengths, pagedKeySummary, blockTable, cuSeqLens, output,
            selectedRegionIds, gbsaIdx, workspace, tiling, pipe);
    }
}
} // 命名空间 IndexerRegionScorePaged

namespace IndexerRegionScoreWeighted {
#include "arch35/score_paged_entry.inc"

template <typename CacheStrategy, typename MaskStrategy, typename SelectionStrategy>
__aicore__ __attribute__((noinline)) void RunCubeWithStrategies(GM_ADDR query, GM_ADDR weights, GM_ADDR keySummary,
    GM_ADDR actualKvLengths, GM_ADDR pagedKeySummary, GM_ADDR blockTable, GM_ADDR cuSeqLens,
    GM_ADDR output, GM_ADDR selectedRegionIds, GM_ADDR gbsaIdx, GM_ADDR workspace, GM_ADDR tiling,
    AscendC::TPipe *pipe)
{
    RunScoreEntry<CacheStrategy, MaskStrategy, SelectionStrategy, true>(query, weights, keySummary,
        actualKvLengths, pagedKeySummary, blockTable, cuSeqLens, output,
        selectedRegionIds, gbsaIdx, workspace, tiling, pipe);
}
template <typename CacheStrategy, typename MaskStrategy, typename SelectionStrategy>
__aicore__ __attribute__((noinline)) void RunVectorWithStrategies(GM_ADDR query, GM_ADDR weights, GM_ADDR keySummary,
    GM_ADDR actualKvLengths, GM_ADDR pagedKeySummary, GM_ADDR blockTable, GM_ADDR cuSeqLens,
    GM_ADDR output, GM_ADDR selectedRegionIds, GM_ADDR gbsaIdx, GM_ADDR workspace, GM_ADDR tiling,
    AscendC::TPipe *pipe)
{
    RunScoreEntry<CacheStrategy, MaskStrategy, SelectionStrategy, false>(query, weights, keySummary,
        actualKvLengths, pagedKeySummary, blockTable, cuSeqLens, output,
        selectedRegionIds, gbsaIdx, workspace, tiling, pipe);
}
} // 命名空间 IndexerRegionScoreWeighted

#include "arch35/dispatch.hpp"

extern "C" __global__ __aicore__ void fi_indexer_region_score(
    GM_ADDR query, GM_ADDR weights, GM_ADDR keySummary, GM_ADDR actualKvLengths,
    GM_ADDR blockTable, GM_ADDR cuSeqLens,
    GM_ADDR output, GM_ADDR selectedRegionIds, GM_ADDR gbsaIdx, GM_ADDR gbsaCounts, GM_ADDR workspace, GM_ADDR tiling)
{
    // GE sizes its raw tiling buffer from the registered maximum POD. The
    // continuous branch still explicitly decodes RegionScoreTilingData.
    static_assert(sizeof(PagedTilingData) >= sizeof(RegionScoreTilingData),
                  "default tiling capacity must cover both cache layouts");
    REGISTER_TILING_DEFAULT(PagedTilingData);
    AscendC::TPipe pipe;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);

    if ASCEND_IS_AIC {
        gbsaIdx = nullptr;
    } else if (gbsaIdx != nullptr && gbsaCounts != nullptr) {
        constexpr uint32_t continuous = offsetof(RegionScoreTilingData, selectionConfig) / sizeof(uint32_t);
        constexpr uint32_t paged = offsetof(PagedTilingData, selectionConfig) / sizeof(uint32_t);
        const auto *words = reinterpret_cast<__gm__ const uint32_t *>(tiling);
        const uint32_t selection = TILING_KEY_IS(INDEXER_REGION_SCORE_TILING_KEY_CONTINUOUS_MASK3_TOPK)
            ? words[continuous] : words[paged];
        if ((selection & IndexerRegionScore::kSelectionGbsaOutput) != 0U) {
            selectedRegionIds = gbsaCounts;
        } else {
            gbsaIdx = nullptr;
        }
    } else {
        gbsaIdx = nullptr;
    }

    GM_ADDR pagedKeySummary = keySummary;
    // 使用数值宏让预编译器识别所有特化。
    if (TILING_KEY_IS(INDEXER_REGION_SCORE_TILING_KEY_CONTINUOUS_MASK0_TOPK)) {
        RunWithStrategies<ContinuousKeyCacheStage, NoMaskStrategy, FusedTopKStrategy>(
            query, weights, keySummary, actualKvLengths, pagedKeySummary, blockTable,
            cuSeqLens, output, selectedRegionIds, gbsaIdx, workspace, tiling, &pipe);
        return;
    }
    if (TILING_KEY_IS(INDEXER_REGION_SCORE_TILING_KEY_PAGED_MASK0_TOPK)) {
        RunWithStrategies<PagedCacheStrategy, NoMaskStrategy, FusedTopKStrategy>(
            query, weights, keySummary, actualKvLengths, pagedKeySummary, blockTable,
            cuSeqLens, output, selectedRegionIds, gbsaIdx, workspace, tiling, &pipe);
        return;
    }
    if (TILING_KEY_IS(INDEXER_REGION_SCORE_TILING_KEY_CONTINUOUS_MASK3_TOPK)) {
        RunWithStrategies<ContinuousKeyCacheStage, RightDownCausalMaskStrategy, FusedTopKStrategy>(
            query, weights, keySummary, actualKvLengths, pagedKeySummary, blockTable,
            cuSeqLens, output, selectedRegionIds, gbsaIdx, workspace, tiling, &pipe);
        return;
    }
    if (TILING_KEY_IS(INDEXER_REGION_SCORE_TILING_KEY_PAGED_MASK3_QUERY_RESIDENT)) {
        GET_TILING_DATA_WITH_STRUCT(PagedTilingData, residentTiling, tiling);
#if defined(ORIG_DTYPE_QUERY) && defined(DT_FLOAT8_E4M3FN) && (ORIG_DTYPE_QUERY == DT_FLOAT8_E4M3FN)
        ResidentScoreTrial::Run<true>(residentTiling, query, weights, pagedKeySummary,
            actualKvLengths, blockTable, cuSeqLens, output, selectedRegionIds, gbsaIdx, workspace, &pipe);
#else
        if ((residentTiling.selectionConfig & IndexerRegionScore::Block::kSelectionKeepMask) ==
            IndexerRegionScore::FusedSelect::kNativeTopK) {
            ResidentScore::Run<true, true, Native512TopKStrategy>(residentTiling, query, weights,
                pagedKeySummary, actualKvLengths, blockTable, cuSeqLens,
                output, selectedRegionIds, gbsaIdx, workspace, &pipe);
        } else {
            ResidentScore::Run<true, true>(residentTiling, query, weights, pagedKeySummary,
                actualKvLengths, blockTable, cuSeqLens, output, selectedRegionIds, gbsaIdx, workspace, &pipe);
        }
#endif
        return;
    }
#if defined(ORIG_DTYPE_QUERY) && defined(DT_FLOAT8_E4M3FN) && (ORIG_DTYPE_QUERY == DT_FLOAT8_E4M3FN)
    if (TILING_KEY_IS(INDEXER_REGION_SCORE_TILING_KEY_PAGED_MASK3_MODEL_DECODE)) {
        GET_TILING_DATA_WITH_STRUCT(PagedTilingData, decodeTiling, tiling);
        ResidentScoreTrial::Run(decodeTiling, query, weights, pagedKeySummary,
            actualKvLengths, blockTable, cuSeqLens, output, selectedRegionIds, gbsaIdx, workspace, &pipe);
        return;
    }
#endif
    if (TILING_KEY_IS(INDEXER_REGION_SCORE_TILING_KEY_PAGED_MASK3_ADAPTIVE_RESIDENT)) {
        GET_TILING_DATA_WITH_STRUCT(PagedTilingData, residentTiling, tiling);
#if defined(ORIG_DTYPE_QUERY) && defined(DT_FLOAT16) && defined(DT_BF16) && \
    ((ORIG_DTYPE_QUERY == DT_FLOAT16) || (ORIG_DTYPE_QUERY == DT_BF16))
        if ((residentTiling.selectionConfig & IndexerRegionScore::Block::kSelectionKeepMask) ==
            IndexerRegionScore::FusedSelect::kNativeTopK) {
            ResidentScore::Run<true, false, Native512TopKStrategy>(residentTiling, query, weights,
                pagedKeySummary, actualKvLengths, blockTable, cuSeqLens,
                output, selectedRegionIds, gbsaIdx, workspace, &pipe);
        } else {
            ResidentScore::Run<true>(residentTiling, query, weights, pagedKeySummary,
                actualKvLengths, blockTable, cuSeqLens, output, selectedRegionIds, gbsaIdx, workspace, &pipe);
        }
#else
        ResidentScore::Run<true>(residentTiling, query, weights, pagedKeySummary,
            actualKvLengths, blockTable, cuSeqLens, output, selectedRegionIds, gbsaIdx, workspace, &pipe);
#endif
        return;
    }
    if (TILING_KEY_IS(INDEXER_REGION_SCORE_TILING_KEY_PAGED_MASK3_TOPK)) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510) && \
    defined(ORIG_DTYPE_QUERY) && defined(DT_FLOAT16) && defined(DT_BF16) && \
    ((ORIG_DTYPE_QUERY == DT_FLOAT16) || (ORIG_DTYPE_QUERY == DT_BF16))
        if constexpr (sizeof(QkInputType) == 2U) {
            auto data = reinterpret_cast<__gm__ uint32_t *>(tiling);
            const uint32_t proxyDim = data[offsetof(PagedTilingData, proxyDim) / sizeof(uint32_t)];
            const uint32_t selection = data[offsetof(PagedTilingData, selectionConfig) / sizeof(uint32_t)];
            if (proxyDim == 256U && (selection & IndexerRegionScore::Block::kSelectionKeepMask) ==
            IndexerRegionScore::FusedSelect::kNativeTopK) {
                RunWithStrategies<PagedCacheStrategy, RightDownCausalMaskStrategy, Native512TopKStrategy>(
                    query, weights, keySummary, actualKvLengths, pagedKeySummary, blockTable,
                    cuSeqLens, output, selectedRegionIds, gbsaIdx, workspace, tiling, &pipe);
                return;
            }
        }
#endif
        RunWithStrategies<PagedCacheStrategy, RightDownCausalMaskStrategy, FusedTopKStrategy>(
            query, weights, keySummary, actualKvLengths, pagedKeySummary, blockTable,
            cuSeqLens, output, selectedRegionIds, gbsaIdx, workspace, tiling, &pipe);
        return;
    }
    if (TILING_KEY_IS(INDEXER_REGION_SCORE_TILING_KEY_PAGED_MASK0_QUERY_RESIDENT)) {
        GET_TILING_DATA_WITH_STRUCT(PagedTilingData, residentTiling, tiling);
        ResidentScore::Run<false, true>(residentTiling, query, weights, pagedKeySummary,
            actualKvLengths, blockTable, cuSeqLens, output, selectedRegionIds, gbsaIdx, workspace, &pipe);
        return;
    }
    if (TILING_KEY_IS(INDEXER_REGION_SCORE_TILING_KEY_PAGED_MASK0_ADAPTIVE_RESIDENT)) {
        GET_TILING_DATA_WITH_STRUCT(PagedTilingData, residentTiling, tiling);
        ResidentScore::Run<false>(residentTiling, query, weights, pagedKeySummary,
            actualKvLengths, blockTable, cuSeqLens, output, selectedRegionIds, gbsaIdx, workspace, &pipe);
        return;
    }
}
