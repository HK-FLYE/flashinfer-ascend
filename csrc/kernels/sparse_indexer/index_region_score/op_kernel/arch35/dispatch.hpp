#ifndef IRS_DEVICE_DISPATCH_HPP
#define IRS_DEVICE_DISPATCH_HPP
#include <type_traits>

namespace IndexerRegionScorePaged {

struct DispatchShape {
    uint32_t numRequests = 0U;
    uint32_t totalTokens = 0U;
    uint32_t qShardCount = 0U;
    uint32_t qTile = 0U;
    uint32_t batchTokens = 0U;
};

// Every participant reads the same immutable metadata and reaches the same branch.
// Only equal complete requests with matching grid boundaries are certified here.
template <bool CAUSAL>
__aicore__ inline bool IsUniformRequestGrid(const DispatchShape &t, GM_ADDR cu, GM_ADDR kv,
    IndexerRegionScoreWeighted::ScoreUniformPrefix &prefix)
{
    if (t.numRequests == 0U || cu == nullptr || t.qShardCount == 0U || t.qTile == 0U ||
        t.totalTokens % t.numRequests != 0U || t.numRequests % t.qShardCount != 0U) {
        return false;
    }
    if (t.batchTokens != 0U && t.batchTokens < t.totalTokens) {
        return false;
    }
    const uint32_t rows = t.totalTokens / t.numRequests;
    // Only shard boundaries must align with whole requests.
    if (rows == 0U || (t.totalTokens / t.qShardCount) % t.qTile != 0U) {
        return false;
    }
    // Bound the replicated scan by one metadata window. Larger request lists
    // use the shared planner's parallel metadata loading.
    if (t.numRequests > IndexerRegionScoreWeighted::SCORE_METADATA_CHUNK) {
        return false;
    }
    const auto bounds = reinterpret_cast<__gm__ const int32_t *>(cu);
    const auto lengths = reinterpret_cast<__gm__ const int32_t *>(kv);
    if (bounds[0] != 0) {
        return false;
    }
    int32_t firstKv = 0;
    if constexpr (CAUSAL) {
        if (kv == nullptr) {
            return false;
        }
        firstKv = lengths[0];
    }
    uint32_t expected = 0U;
    uint32_t request = 0U;
    for (; request < t.numRequests; ++request) {
        expected += rows;
        if (bounds[request + 1U] != static_cast<int32_t>(expected)) {
            break;
        }
        if constexpr (CAUSAL) {
            if (lengths[request] != firstKv) {
                break;
            }
        }
    }
    if (request == t.numRequests) {
        return true;
    }
    prefix = {request, rows, firstKv};
    return false;
}


// A validated local Q1 partition crosses one device helper boundary. Ordinary
// entries retain their default schedule construction and template instantiation.
template <typename Cache, typename Mask, typename Selection>
__aicore__ __attribute__((noinline)) static void RunPreparedQ1(
    GM_ADDR query, GM_ADDR weights, GM_ADDR key, GM_ADDR lengths, GM_ADDR table, GM_ADDR cu,
    GM_ADDR output, GM_ADDR ids, GM_ADDR gbsa, GM_ADDR workspace, const PagedTilingData &t,
    const IndexerRegionScoreWeighted::ScorePartition &partition, AscendC::TPipe *pipe)
{
    IndexerRegionScoreWeighted::RegionScoreRunner<Cache, Mask, Selection> runner;
    runner.Run(query, weights, key, lengths, table, cu, output, ids, gbsa, workspace,
        t, t.reservedStride0, pipe, &partition);
}

template <typename Mask, typename Selection>
__aicore__ __attribute__((always_inline)) inline void RunPreparedQ1Paged(const ScoreArguments &args, const PagedTilingData &t,
    const IndexerRegionScoreWeighted::ScorePartition &partition)
{
    if constexpr (sizeof(QkInputType) == 2U) {
        if (t.proxyDim == 128U) {
            const bool strided = UseStridedPagedKeyCopy(t.cacheStridePage, t.cacheStrideRegion,
                t.summariesPerPage, 128U, t.numPhysicalPages, t.seqK);
            if (strided) {
                RunPreparedQ1<StridedPagedD128KeyCacheStrategy, Mask, Selection>(
                    args.query, args.weights, args.keySummary, args.actualKvLengths, args.blockTable, args.cuSeqLens,
                    args.output, args.selectedRegionIds, args.gbsaIdx, args.workspace, t, partition, args.pipe);
            } else if (t.pageLoadMode == PAGE_LOAD_WITH_OFFSET) {
                RunPreparedQ1<PartialPagedD128KeyCacheStrategy, Mask, Selection>(
                    args.query, args.weights, args.keySummary, args.actualKvLengths, args.blockTable, args.cuSeqLens,
                    args.output, args.selectedRegionIds, args.gbsaIdx, args.workspace, t, partition, args.pipe);
            } else {
                RunPreparedQ1<PagedD128KeyCacheStrategy, Mask, Selection>(
                    args.query, args.weights, args.keySummary, args.actualKvLengths, args.blockTable, args.cuSeqLens,
                    args.output, args.selectedRegionIds, args.gbsaIdx, args.workspace, t, partition, args.pipe);
            }
            return;
        }
    }
    const bool strided = UseStridedPagedKeyCopy(t.cacheStridePage, t.cacheStrideRegion,
        t.summariesPerPage, t.proxyDim, t.numPhysicalPages, t.seqK);
    if (strided) {
        RunPreparedQ1<StridedPagedCacheStrategy, Mask, Selection>(
            args.query, args.weights, args.keySummary, args.actualKvLengths, args.blockTable, args.cuSeqLens,
            args.output, args.selectedRegionIds, args.gbsaIdx, args.workspace, t, partition, args.pipe);
    } else if (t.pageLoadMode == PAGE_LOAD_WITH_OFFSET) {
        RunPreparedQ1<PartialPagedCacheStrategy, Mask, Selection>(
            args.query, args.weights, args.keySummary, args.actualKvLengths, args.blockTable, args.cuSeqLens,
            args.output, args.selectedRegionIds, args.gbsaIdx, args.workspace, t, partition, args.pipe);
    } else {
        RunPreparedQ1<PagedCacheStrategy, Mask, Selection>(
            args.query, args.weights, args.keySummary, args.actualKvLengths, args.blockTable, args.cuSeqLens,
            args.output, args.selectedRegionIds, args.gbsaIdx, args.workspace, t, partition, args.pipe);
    }
}

template <typename CacheStrategy, typename MaskStrategy, typename SelectionStrategy>
__aicore__ __attribute__((always_inline)) inline void RunWithStrategies(const ScoreArguments &args)
{
    DispatchShape decoded{};
    PagedTilingData schedule;
    if constexpr (CacheStrategy::IS_PAGED) {
        const auto words = reinterpret_cast<__gm__ const uint32_t *>(args.tiling);
        decoded.numRequests = words[offsetof(PagedTilingData, numRequests) / sizeof(uint32_t)];
        decoded.totalTokens = words[offsetof(PagedTilingData, totalTokens) / sizeof(uint32_t)];
        decoded.qShardCount = words[offsetof(PagedTilingData, qShardCount) / sizeof(uint32_t)];
        decoded.qTile = words[offsetof(PagedTilingData, qTile) / sizeof(uint32_t)];
        decoded.batchTokens = words[offsetof(PagedTilingData, batchTokens) / sizeof(uint32_t)];
    } else {
        // Continuous qTile is derived by normalization, rather than its POD qTile field.
        GET_TILING_DATA_WITH_STRUCT(RegionScoreTilingData, data, args.tiling);
        schedule = NormalizeContinuousTiling(data);
        decoded = {schedule.numRequests, schedule.totalTokens, schedule.qShardCount,
            schedule.qTile, schedule.batchTokens};
    }
    IndexerRegionScoreWeighted::ScoreUniformPrefix prefix{};
    bool direct = IsUniformRequestGrid<MaskStrategy::CAUSAL>(decoded, args.cuSeqLens, args.actualKvLengths, prefix);
    if (!direct) {
        if constexpr (CacheStrategy::IS_PAGED) {
            const auto words = reinterpret_cast<__gm__ const uint32_t *>(args.tiling);
            schedule.numRequests = decoded.numRequests;
            schedule.totalTokens = decoded.totalTokens;
            schedule.qShardCount = decoded.qShardCount;
            schedule.qTile = decoded.qTile;
            schedule.batchTokens = decoded.batchTokens;
            schedule.kShardCount = words[offsetof(PagedTilingData, kShardCount) / sizeof(uint32_t)];
            schedule.usedCubeCores = words[offsetof(PagedTilingData, usedCubeCores) / sizeof(uint32_t)];
            schedule.seqK = words[offsetof(PagedTilingData, seqK) / sizeof(uint32_t)];
            schedule.regionSize = words[offsetof(PagedTilingData, regionSize) / sizeof(uint32_t)];
            schedule.groups = words[offsetof(PagedTilingData, groups) / sizeof(uint32_t)];
            schedule.headsPerGroup = words[offsetof(PagedTilingData, headsPerGroup) / sizeof(uint32_t)];
            schedule.pageCols = words[offsetof(PagedTilingData, pageCols) / sizeof(uint32_t)];
            schedule.summariesPerPage = words[offsetof(PagedTilingData, summariesPerPage) / sizeof(uint32_t)];
        }
        if constexpr (CacheStrategy::IS_PAGED && MaskStrategy::CAUSAL) {
            if (schedule.numRequests >= 2U && schedule.numRequests <= IndexerRegionScoreWeighted::LOCAL_Q1_REQUESTS &&
                schedule.totalTokens == schedule.numRequests &&
                (schedule.batchTokens == 0U || schedule.batchTokens >= schedule.totalTokens)) {
                GET_TILING_DATA_WITH_STRUCT(PagedTilingData, localTiling, args.tiling);
                IndexerRegionScoreWeighted::ScorePartition localPartition;
                bool prepare = false;
                const auto costs = IndexerRegionScoreWeighted::GetScoreWorkCosts(localTiling,
                    IndexerRegionScoreWeighted::ScoreQueryBand(localTiling));
                uint32_t pair = GetBlockIdx();
                if ASCEND_IS_AIV {
                    pair /= GetTaskRation();
                }
                if (IndexerRegionScoreWeighted::TryLocalQ1Partition(localTiling, args.cuSeqLens,
                        args.actualKvLengths, pair, costs, localPartition, &prepare)) {
                    if (!prepare) {
                        RunGridWithStrategies<CacheStrategy, MaskStrategy, SelectionStrategy>(args);
                    } else {
                        using PreparedMask = IndexerRegionScoreWeighted::RightDownCausalMaskStrategy;
                        RunPreparedQ1Paged<PreparedMask, SelectionStrategy>(args, localTiling, localPartition);
                    }
                    return;
                }
            }
        }
        GM_ADDR planCu = (args.blockTable == nullptr && schedule.numRequests == 1U) ? nullptr : args.cuSeqLens;
        direct = !IndexerRegionScoreWeighted::ShouldPrepareScorePartition<MaskStrategy::CAUSAL>(
            schedule, planCu, args.actualKvLengths, IndexerRegionScoreWeighted::ScoreQueryBand(schedule), prefix);
    }
    if (direct) {
        RunGridWithStrategies<CacheStrategy, MaskStrategy, SelectionStrategy>(args);
        return;
    }
    using WeightedMask = typename std::conditional<MaskStrategy::CAUSAL,
        IndexerRegionScoreWeighted::RightDownCausalMaskStrategy,
        IndexerRegionScoreWeighted::NoMaskStrategy>::type;
    if ASCEND_IS_AIC {
        IndexerRegionScoreWeighted::RunCoreWithStrategies<CacheStrategy, WeightedMask, SelectionStrategy, true>(
            args.query, args.weights, args.keySummary, args.actualKvLengths, args.keySummary, args.blockTable,
            args.cuSeqLens, args.output, args.selectedRegionIds, args.gbsaIdx, args.workspace, args.tiling, args.pipe);
    } else {
        IndexerRegionScoreWeighted::RunCoreWithStrategies<CacheStrategy, WeightedMask, SelectionStrategy, false>(
            args.query, args.weights, args.keySummary, args.actualKvLengths, args.keySummary, args.blockTable,
            args.cuSeqLens, args.output, args.selectedRegionIds, args.gbsaIdx, args.workspace, args.tiling, args.pipe);
    }
}
} // namespace IndexerRegionScorePaged
#endif
