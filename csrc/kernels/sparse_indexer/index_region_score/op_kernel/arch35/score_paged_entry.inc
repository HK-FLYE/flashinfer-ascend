// Included inside each scheduler namespace to preserve entry symbols; parenthesized calls suppress ADL across them.
template <typename CacheStrategy, typename MaskStrategy, typename SelectionStrategy>
__aicore__ __attribute__((always_inline)) inline void RunPagedInline(const ScoreArguments &args)
{
    // 在被选中的实现内部解析完整 POD 一次。
    PagedTilingData sharedTiling{};
    ReadPagedScoreTiling(sharedTiling, args.tiling);
    RegionScoreRunner<CacheStrategy, MaskStrategy, SelectionStrategy> runner;
    runner.Run(args.query, args.weights, args.keySummary, args.actualKvLengths, args.blockTable, args.cuSeqLens,
        args.output, args.selectedRegionIds, args.gbsaIdx, args.workspace, sharedTiling, sharedTiling.reservedStride0, args.pipe);
}

template <typename CacheStrategy, typename MaskStrategy, typename SelectionStrategy>
__aicore__ __attribute__((noinline)) void RunPagedCubeWithStrategies(GM_ADDR query, GM_ADDR weights,
    GM_ADDR pagedKeySummary, GM_ADDR actualKvLengths, GM_ADDR blockTable, GM_ADDR cuSeqLens,
    GM_ADDR output, GM_ADDR selectedRegionIds, GM_ADDR gbsaIdx, GM_ADDR workspace, GM_ADDR tiling,
    AscendC::TPipe *pipe)
{
    const ScoreArguments args{query, weights, pagedKeySummary, actualKvLengths,
        blockTable, cuSeqLens, output, selectedRegionIds, gbsaIdx, workspace, tiling, pipe};
    (RunPagedInline<CacheStrategy, MaskStrategy, SelectionStrategy>)(args);
}

template <typename MaskStrategy, typename SelectionStrategy, bool STRIDED = false>
__aicore__ __attribute__((always_inline)) inline void RunD128PagedInline(const ScoreArguments &args)
{
    PagedTilingData sharedTiling{};
    ReadPagedScoreTiling(sharedTiling, args.tiling);
    if constexpr (STRIDED) {
        RegionScoreRunner<StridedPagedD128KeyCacheStrategy, MaskStrategy, SelectionStrategy> runner;
        runner.Run(args.query, args.weights, args.keySummary, args.actualKvLengths, args.blockTable, args.cuSeqLens,
            args.output, args.selectedRegionIds, args.gbsaIdx, args.workspace, sharedTiling, sharedTiling.reservedStride0, args.pipe);
    } else if (sharedTiling.pageLoadMode == PAGE_LOAD_WITH_OFFSET) {
        RegionScoreRunner<PartialPagedD128KeyCacheStrategy, MaskStrategy, SelectionStrategy> runner;
        runner.Run(args.query, args.weights, args.keySummary, args.actualKvLengths, args.blockTable, args.cuSeqLens,
            args.output, args.selectedRegionIds, args.gbsaIdx, args.workspace, sharedTiling, sharedTiling.reservedStride0, args.pipe);
    } else {
        RegionScoreRunner<PagedD128KeyCacheStrategy, MaskStrategy, SelectionStrategy> runner;
        runner.Run(args.query, args.weights, args.keySummary, args.actualKvLengths, args.blockTable, args.cuSeqLens,
            args.output, args.selectedRegionIds, args.gbsaIdx, args.workspace, sharedTiling, sharedTiling.reservedStride0, args.pipe);
    }
}

template <typename MaskStrategy, typename SelectionStrategy, bool STRIDED = false>
__aicore__ __attribute__((noinline)) void RunD128PagedCubeIsolated(GM_ADDR query, GM_ADDR weights,
    GM_ADDR key, GM_ADDR actualKvLengths, GM_ADDR blockTable, GM_ADDR cuSeqLens,
    GM_ADDR output, GM_ADDR selectedRegionIds, GM_ADDR gbsaIdx, GM_ADDR workspace, GM_ADDR tiling, AscendC::TPipe *pipe)
{
    const ScoreArguments args{query, weights, key, actualKvLengths,
        blockTable, cuSeqLens, output, selectedRegionIds, gbsaIdx, workspace, tiling, pipe};
    (RunD128PagedInline<MaskStrategy, SelectionStrategy, STRIDED>)(args);
}

template <typename MaskStrategy, typename SelectionStrategy>
__aicore__ __attribute__((always_inline)) inline void RunPagedCube(const ScoreArguments &args)
{
    if (UseStridedPagedKeyCopyFromTiling(args.tiling)) {
        RunPagedCubeWithStrategies<StridedPagedCacheStrategy, MaskStrategy, SelectionStrategy>(
            args.query, args.weights, args.keySummary, args.actualKvLengths, args.blockTable, args.cuSeqLens,
            args.output, args.selectedRegionIds, args.gbsaIdx, args.workspace, args.tiling, args.pipe);
        return;
    }
    auto global = reinterpret_cast<__gm__ uint64_t *>(args.tiling);
    const uint64_t pageLoadMode = global[offsetof(PagedTilingData, pageLoadMode) / sizeof(uint64_t)];
    if (pageLoadMode == PAGE_LOAD_WITH_OFFSET) {
        RunPagedCubeWithStrategies<PartialPagedCacheStrategy, MaskStrategy, SelectionStrategy>(
            args.query, args.weights, args.keySummary, args.actualKvLengths, args.blockTable, args.cuSeqLens,
            args.output, args.selectedRegionIds, args.gbsaIdx, args.workspace, args.tiling, args.pipe);
    } else {
        (RunPagedInline<PagedCacheStrategy, MaskStrategy, SelectionStrategy>)(args);
    }
}

template <typename CacheStrategy, typename MaskStrategy, typename SelectionStrategy>
__aicore__ __attribute__((always_inline)) inline void RunContinuous(const ScoreArguments &args)
{
    GET_TILING_DATA_WITH_STRUCT(RegionScoreTilingData, tilingData, args.tiling);
    PagedTilingData sharedTiling = NormalizeContinuousTiling(tilingData);
    RegionScoreRunner<CacheStrategy, MaskStrategy, SelectionStrategy> runner;
    runner.Run(args.query, args.weights, args.keySummary, args.actualKvLengths, args.blockTable, args.cuSeqLens, args.output,
        args.selectedRegionIds, args.gbsaIdx, args.workspace, sharedTiling, tilingData.lengthStrideG, args.pipe);
}

template <typename CacheStrategy, typename MaskStrategy, typename SelectionStrategy, bool CUBE>
__aicore__ __attribute__((always_inline)) inline void RunScoreEntry(const ScoreArguments &args)
{
    if constexpr (CacheStrategy::IS_PAGED) {
        if constexpr (sizeof(QkInputType) == 2U && MaskStrategy::CAUSAL) {
            const auto words = reinterpret_cast<__gm__ uint32_t *>(args.tiling);
            if (words[offsetof(PagedTilingData, proxyDim) / sizeof(uint32_t)] == 128U) {
                if constexpr (CUBE) {
                    if (UseStridedPagedKeyCopyFromTiling(args.tiling, 128U)) {
                        RunD128PagedCubeIsolated<MaskStrategy, SelectionStrategy, true>(args.query, args.weights,
                            args.keySummary, args.actualKvLengths, args.blockTable, args.cuSeqLens, args.output,
                            args.selectedRegionIds, args.gbsaIdx, args.workspace, args.tiling, args.pipe);
                        return;
                    }
                    RunD128PagedCubeIsolated<MaskStrategy, SelectionStrategy>(args.query, args.weights,
                        args.keySummary, args.actualKvLengths, args.blockTable, args.cuSeqLens, args.output,
                        args.selectedRegionIds, args.gbsaIdx, args.workspace, args.tiling, args.pipe);
                } else {
                    (RunD128PagedInline<MaskStrategy, SelectionStrategy>)(args);
                }
                return;
            }
        }
        if constexpr (CUBE) {
            (RunPagedCube<MaskStrategy, SelectionStrategy>)(args);
        } else {
            (RunPagedInline<PagedCacheStrategy, MaskStrategy, SelectionStrategy>)(args);
        }
    } else {
        (RunContinuous<CacheStrategy, MaskStrategy, SelectionStrategy>)(args);
    }
}
