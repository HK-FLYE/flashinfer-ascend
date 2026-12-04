// Included inside each scheduler namespace to preserve its entry symbols.
using ContinuousKeyCacheStage = IndexerRegionScore::Block::StageType<
    IndexerRegionScore::Block::Stage::KeyCache,
    IndexerRegionScore::Block::KeyCachePolicy<IndexerRegionScore::Block::KeyCacheKind::Continuous>>;

template <typename CacheStrategy, typename MaskStrategy, typename SelectionStrategy>
__aicore__ __attribute__((always_inline)) inline void RunPagedInline(GM_ADDR query, GM_ADDR weights,
    GM_ADDR pagedKeySummary, GM_ADDR actualKvLengths, GM_ADDR blockTable, GM_ADDR cuSeqLens,
    GM_ADDR output, GM_ADDR selectedRegionIds, GM_ADDR gbsaIdx, GM_ADDR workspace, GM_ADDR tiling,
    AscendC::TPipe *pipe)
{
    // 在被选中的实现内部解析完整 POD 一次。
    PagedTilingData sharedTiling{};
    uint32_t *local = reinterpret_cast<uint32_t *>(&sharedTiling);
    auto global = reinterpret_cast<__gm__ uint32_t *>(tiling);
    for (uint32_t i = 0U; i < sizeof(PagedTilingData) / sizeof(uint32_t); ++i) {
        local[i] = global[i];
    }
    RegionScoreRunner<CacheStrategy, MaskStrategy, SelectionStrategy, false> runner;
    runner.Run(query, weights, pagedKeySummary, actualKvLengths, blockTable, cuSeqLens,
        output, selectedRegionIds, gbsaIdx, workspace, sharedTiling, sharedTiling.reservedStride0, pipe);
}

template <typename CacheStrategy, typename MaskStrategy, typename SelectionStrategy>
__aicore__ __attribute__((noinline)) void RunPagedCubeWithStrategies(GM_ADDR query, GM_ADDR weights,
    GM_ADDR pagedKeySummary, GM_ADDR actualKvLengths, GM_ADDR blockTable, GM_ADDR cuSeqLens,
    GM_ADDR output, GM_ADDR selectedRegionIds, GM_ADDR gbsaIdx, GM_ADDR workspace, GM_ADDR tiling,
    AscendC::TPipe *pipe)
{
    RunPagedInline<CacheStrategy, MaskStrategy, SelectionStrategy>(query, weights,
        pagedKeySummary, actualKvLengths, blockTable, cuSeqLens, output, selectedRegionIds, gbsaIdx, workspace, tiling, pipe);
}

template <typename MaskStrategy, typename SelectionStrategy, bool STRIDED = false>
__aicore__ __attribute__((always_inline)) inline void RunD128PagedInline(GM_ADDR query, GM_ADDR weights,
    GM_ADDR pagedKeySummary, GM_ADDR actualKvLengths, GM_ADDR blockTable, GM_ADDR cuSeqLens,
    GM_ADDR output, GM_ADDR selectedRegionIds, GM_ADDR gbsaIdx, GM_ADDR workspace, GM_ADDR tiling,
    AscendC::TPipe *pipe)
{
    PagedTilingData sharedTiling{};
    auto local = reinterpret_cast<uint32_t *>(&sharedTiling);
    auto global = reinterpret_cast<__gm__ uint32_t *>(tiling);
    for (uint32_t i = 0U; i < sizeof(PagedTilingData) / sizeof(uint32_t); ++i) {
        local[i] = global[i];
    }
    if constexpr (STRIDED) {
        D128QueryResidentRunner<StridedPagedD128KeyCacheStrategy, MaskStrategy, SelectionStrategy> runner;
        runner.Run(query, weights, pagedKeySummary, actualKvLengths, blockTable, cuSeqLens,
            output, selectedRegionIds, gbsaIdx, workspace, sharedTiling, sharedTiling.reservedStride0, pipe);
    } else if (sharedTiling.pageLoadMode == PAGE_LOAD_WITH_OFFSET) {
        D128QueryResidentRunner<PartialPagedD128KeyCacheStrategy, MaskStrategy, SelectionStrategy> runner;
        runner.Run(query, weights, pagedKeySummary, actualKvLengths, blockTable, cuSeqLens,
            output, selectedRegionIds, gbsaIdx, workspace, sharedTiling, sharedTiling.reservedStride0, pipe);
    } else {
        D128QueryResidentRunner<PagedD128KeyCacheStrategy, MaskStrategy, SelectionStrategy> runner;
        runner.Run(query, weights, pagedKeySummary, actualKvLengths, blockTable, cuSeqLens,
            output, selectedRegionIds, gbsaIdx, workspace, sharedTiling, sharedTiling.reservedStride0, pipe);
    }
}

template <typename MaskStrategy, typename SelectionStrategy, bool STRIDED = false>
__aicore__ __attribute__((noinline)) void RunD128PagedCubeIsolated(GM_ADDR query, GM_ADDR weights,
    GM_ADDR key, GM_ADDR actualKvLengths, GM_ADDR blockTable, GM_ADDR cuSeqLens,
    GM_ADDR output, GM_ADDR selectedRegionIds, GM_ADDR gbsaIdx, GM_ADDR workspace, GM_ADDR tiling, AscendC::TPipe *pipe)
{
    RunD128PagedInline<MaskStrategy, SelectionStrategy, STRIDED>(query, weights, key,
        actualKvLengths, blockTable, cuSeqLens, output, selectedRegionIds, gbsaIdx, workspace, tiling, pipe);
}

template <typename MaskStrategy, typename SelectionStrategy>
__aicore__ __attribute__((always_inline)) inline void RunPagedCube(GM_ADDR query, GM_ADDR weights,
    GM_ADDR key, GM_ADDR actualKvLengths, GM_ADDR blockTable, GM_ADDR cuSeqLens,
    GM_ADDR output, GM_ADDR selectedRegionIds, GM_ADDR gbsaIdx, GM_ADDR workspace, GM_ADDR tiling, AscendC::TPipe *pipe)
{
    if (UseStridedPagedKeyCopyFromTiling(tiling)) {
        RunPagedCubeWithStrategies<StridedPagedCacheStrategy, MaskStrategy, SelectionStrategy>(
            query, weights, key, actualKvLengths, blockTable, cuSeqLens,
            output, selectedRegionIds, gbsaIdx, workspace, tiling, pipe);
        return;
    }
    auto global = reinterpret_cast<__gm__ uint64_t *>(tiling);
    const uint64_t pageLoadMode = global[offsetof(PagedTilingData, pageLoadMode) / sizeof(uint64_t)];
    if (pageLoadMode == PAGE_LOAD_WITH_OFFSET) {
        RunPagedCubeWithStrategies<PartialPagedCacheStrategy, MaskStrategy, SelectionStrategy>(
            query, weights, key, actualKvLengths, blockTable, cuSeqLens,
            output, selectedRegionIds, gbsaIdx, workspace, tiling, pipe);
    } else {
        RunPagedInline<PagedCacheStrategy, MaskStrategy, SelectionStrategy>(
            query, weights, key, actualKvLengths, blockTable, cuSeqLens,
            output, selectedRegionIds, gbsaIdx, workspace, tiling, pipe);
    }
}

template <typename CacheStrategy, typename MaskStrategy, typename SelectionStrategy>
__aicore__ __attribute__((always_inline)) inline void RunContinuous(GM_ADDR query, GM_ADDR weights,
    GM_ADDR key, GM_ADDR actualKvLengths, GM_ADDR blockTable, GM_ADDR cuSeqLens,
    GM_ADDR output, GM_ADDR selectedRegionIds, GM_ADDR gbsaIdx, GM_ADDR workspace, GM_ADDR tiling, AscendC::TPipe *pipe)
{
    GET_TILING_DATA_WITH_STRUCT(RegionScoreTilingData, tilingData, tiling);
    PagedTilingData sharedTiling = NormalizeContinuousTiling(tilingData);
    RegionScoreRunner<CacheStrategy, MaskStrategy, SelectionStrategy, false> runner;
    runner.Run(query, weights, key, actualKvLengths, blockTable, cuSeqLens, output,
        selectedRegionIds, gbsaIdx, workspace, sharedTiling, tilingData.lengthStrideG, pipe);
}

template <typename CacheStrategy, typename MaskStrategy, typename SelectionStrategy, bool CUBE>
__aicore__ __attribute__((always_inline)) inline void RunScoreEntry(
    GM_ADDR query, GM_ADDR weights, GM_ADDR keySummary, GM_ADDR actualKvLengths,
    GM_ADDR pagedKeySummary, GM_ADDR blockTable, GM_ADDR cuSeqLens, GM_ADDR output,
    GM_ADDR selectedRegionIds, GM_ADDR gbsaIdx, GM_ADDR workspace, GM_ADDR tiling, AscendC::TPipe *pipe)
{
    if constexpr (CacheStrategy::IS_PAGED) {
        if constexpr (sizeof(QkInputType) == 2U && MaskStrategy::CAUSAL) {
            const auto words = reinterpret_cast<__gm__ uint32_t *>(tiling);
            if (words[offsetof(PagedTilingData, proxyDim) / sizeof(uint32_t)] == 128U) {
                if constexpr (CUBE) {
                    if (UseStridedPagedKeyCopyFromTiling(tiling, 128U)) {
                        RunD128PagedCubeIsolated<MaskStrategy, SelectionStrategy, true>(query, weights,
                            pagedKeySummary, actualKvLengths, blockTable, cuSeqLens, output,
                            selectedRegionIds, gbsaIdx, workspace, tiling, pipe);
                        return;
                    }
                    RunD128PagedCubeIsolated<MaskStrategy, SelectionStrategy>(query, weights,
                        pagedKeySummary, actualKvLengths, blockTable, cuSeqLens, output,
                        selectedRegionIds, gbsaIdx, workspace, tiling, pipe);
                } else {
                    RunD128PagedInline<MaskStrategy, SelectionStrategy>(query, weights, pagedKeySummary,
                        actualKvLengths, blockTable, cuSeqLens, output, selectedRegionIds, gbsaIdx, workspace, tiling, pipe);
                }
                return;
            }
        }
        if constexpr (CUBE) {
            RunPagedCube<MaskStrategy, SelectionStrategy>(query, weights, pagedKeySummary,
                actualKvLengths, blockTable, cuSeqLens, output, selectedRegionIds, gbsaIdx, workspace, tiling, pipe);
        } else {
            RunPagedInline<PagedCacheStrategy, MaskStrategy, SelectionStrategy>(query, weights, pagedKeySummary,
                actualKvLengths, blockTable, cuSeqLens, output, selectedRegionIds, gbsaIdx, workspace, tiling, pipe);
        }
    } else {
        RunContinuous<CacheStrategy, MaskStrategy, SelectionStrategy>(query, weights, keySummary,
            actualKvLengths, blockTable, cuSeqLens, output, selectedRegionIds, gbsaIdx, workspace, tiling, pipe);
    }
}
