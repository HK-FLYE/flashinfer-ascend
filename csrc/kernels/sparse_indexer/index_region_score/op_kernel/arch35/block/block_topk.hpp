#ifndef INDEXER_REGION_SCORE_BLOCK_TOPK_HPP
#define INDEXER_REGION_SCORE_BLOCK_TOPK_HPP

#include <cstdint>
#include "stage_registry.hpp"
#include "kernel_operator.h"
#include "sync/subblock_barrier.hpp"
#include "../detail/topk_selection.hpp"

namespace IndexerRegionScore::Block {

// Bit fields shared by the IRS TopK tiling and device dispatch.
inline constexpr uint32_t kSelectionKeepMask = 0xffffU;
inline constexpr uint32_t kSelectionAlignedOutput = 1U << 17U;
inline constexpr uint32_t kTopKGroupOrder = 0x544f5000U;
inline constexpr uint32_t kTopKTokenOrder = kTopKGroupOrder + 1U;
inline constexpr uint32_t kMaxRowOrderWorkers = 128U;

// The candidate count estimates scan work, with topK as the floor for output work.
__aicore__ inline uint32_t Q1SelectionRowCost(int32_t length, uint32_t regionSize,
    uint32_t regionShift, uint32_t regionLimit, uint32_t topK)
{
    const uint32_t position = length > 1 ? static_cast<uint32_t>(length - 1) : 0U;
    const uint32_t visible = regionShift < 32U ? position >> regionShift : position / regionSize;
    const uint32_t candidates = FusedSelect::Min(visible, regionLimit);
    return candidates > topK ? candidates : topK;
}

__aicore__ __attribute__((noinline)) static bool PreferQ1TokenOrder(
    GM_ADDR actualKvLengths, uint32_t tokens, uint32_t groups, uint32_t workers,
    uint32_t regionSize, uint32_t regionLimit, uint32_t topK)
{
    const uint32_t regionShift = (regionSize & (regionSize - 1U)) == 0U
        ? static_cast<uint32_t>(__builtin_ctz(regionSize)) : 32U;
    const auto lengths = reinterpret_cast<__gm__ const int32_t *>(actualKvLengths);
    uint32_t tokenLoads[kMaxRowOrderWorkers] = {};
    uint32_t groupPeak = 0U, tokenPeak = 0U;
    if (tokens == workers && workers % groups == 0U) {
        // In token order group-wide blocks of workers see identical token
        // costs. Group order assigns every group of one token to a worker.
        const uint32_t tokenSlots = workers / groups;
        uint32_t slot = 0U;
        for (uint32_t token = 0U; token < tokens; ++token) {
            const uint32_t cost = Q1SelectionRowCost(lengths[token], regionSize, regionShift, regionLimit, topK);
            if (cost * groups > groupPeak) groupPeak = cost * groups;
            tokenLoads[slot] += cost;
            if (tokenLoads[slot] > tokenPeak) tokenPeak = tokenLoads[slot];
            if (++slot == tokenSlots) slot = 0U;
        }
    } else {
        uint32_t groupLoads[kMaxRowOrderWorkers] = {};
        const uint32_t groupStep = tokens % workers;
        uint32_t tokenWorker = 0U, firstGroupWorker = 0U;
        for (uint32_t token = 0U; token < tokens; ++token) {
            const uint32_t cost = Q1SelectionRowCost(lengths[token], regionSize, regionShift, regionLimit, topK);
            uint32_t groupWorker = firstGroupWorker;
            for (uint32_t group = 0U; group < groups; ++group) {
                groupLoads[groupWorker] += cost;
                tokenLoads[tokenWorker] += cost;
                if (groupLoads[groupWorker] > groupPeak) groupPeak = groupLoads[groupWorker];
                if (tokenLoads[tokenWorker] > tokenPeak) tokenPeak = tokenLoads[tokenWorker];
                groupWorker += groupStep;
                if (groupWorker >= workers) groupWorker -= workers;
                if (++tokenWorker == workers) tokenWorker = 0U;
            }
            if (++firstGroupWorker == workers) firstGroupWorker = 0U;
        }
    }
    // Cover the planner and additional row-index arithmetic with a margin.
    const uint32_t margin = groupPeak / 8U > topK ? groupPeak / 8U : topK;
    return groupPeak > tokenPeak && groupPeak - tokenPeak >= margin;
}

template <class Tiling>
__aicore__ inline GM_ADDR PrepareQ1TopKRowOrder(
    const Tiling &tiling, GM_ADDR actualKvLengths, GM_ADDR unusedScorePlan)
{
    using namespace AscendC;
    if ASCEND_IS_AIC {
        return nullptr;
    }
    constexpr uint32_t kMaxOrderRows = 512U;
    const uint32_t config = tiling.selectionConfig;
    const uint32_t topK = config & kSelectionKeepMask;
    const uint32_t workers = tiling.usedCubeCores * GetTaskRation();
    const uint64_t rows = static_cast<uint64_t>(tiling.groups) * tiling.totalTokens;
    if (unusedScorePlan == nullptr || actualKvLengths == nullptr ||
        tiling.maskMode != 3U || tiling.groups <= 1U || tiling.totalTokens != tiling.numRequests ||
        tiling.numRequests < 2U || tiling.usedCubeCores <= 1U || workers == 0U || workers > kMaxRowOrderWorkers ||
        (tiling.batchTokens != 0U && (tiling.batchBegin != 0U || tiling.batchCount != tiling.totalTokens)) ||
        (config & (kSelectionAlignedOutput | IndexerRegionScore::kSelectionGbsaOutput |
                   IndexerRegionScore::kSelectionTokenMajor | IndexerRegionScore::kSelectionRequestPlan)) != 0U ||
        topK == 0U || FusedSelect::RowsPerDmaUnit(topK) != 1U || tiling.regionSize == 0U ||
        rows <= workers || rows > kMaxOrderRows) {
        return nullptr;
    }
    const uint32_t limit = FusedSelect::Min(tiling.seqK, static_cast<uint32_t>(tiling.outputStrideToken));
    const uint32_t maxCost = limit > topK ? limit : topK;
    if (maxCost > UINT32_MAX / ((static_cast<uint32_t>(rows) + workers - 1U) / workers)) {
        return nullptr;
    }
    // This metadata is limited to the prepared local Q1 path, which never
    // writes the reserved Score-plan lines. Publish before the existing barrier.
    if (GetBlockIdx() == 0U) {
        const bool tokenMajor = PreferQ1TokenOrder(actualKvLengths, tiling.totalTokens, tiling.groups,
            workers, tiling.regionSize, limit, topK);
        GlobalTensor<uint32_t> order;
        order.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(unusedScorePlan));
        order.SetValue(0U, tokenMajor ? kTopKTokenOrder : kTopKGroupOrder);
        DataCacheCleanAndInvalid<uint32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(order[0U]);
        DataSyncBarrier<MemDsbT::DDR>();
    }
    return unusedScorePlan;
}

template <class Tiling>
struct TopKArguments {
    GM_ADDR output;
    GM_ADDR actualKvLengths;
    GM_ADDR cuSeqLens;
    GM_ADDR scratch;
    const Tiling &tiling;
    AscendC::TPipe *pipe;
    bool alignedSelection;
    GM_ADDR gbsaIdx;
    GM_ADDR requestPlan = nullptr;
    bool tokenMajor = false;

    __aicore__ inline void InitSelector(IndexerRegionScore::FusedSelect::Selector &selector) const
    {
        selector.Init(output, actualKvLengths, cuSeqLens, scratch,
            tiling.groups, tiling.totalTokens,
            tiling.outputStrideGroup, tiling.outputStrideToken,
            static_cast<uint32_t>(tiling.outputStrideToken),
            tiling.seqK, tiling.selectionConfig & kSelectionKeepMask,
            tiling.maskMode, tiling.regionSize,
            tiling.numRequests, tiling.usedCubeCores, pipe,
            alignedSelection, tiling.batchBegin, tiling.batchCount, gbsaIdx,
            tokenMajor || (tiling.selectionConfig & IndexerRegionScore::kSelectionTokenMajor) != 0U);
    }
};

template <class SelectionPolicy, auto Compact>
struct BlockTopK {
    template <class Tiling>
    __aicore__ __attribute__((noinline)) static void RunCubeScoreBarrier(const Tiling &tiling)
    {
        using Sync = SparseIndexer::Common::SubblockPairBlockBarrierSyncPolicy;
        Sync::GlobalBarrier();
        if ((tiling.selectionConfig & kSelectionAlignedOutput) != 0U) {
            Sync::GlobalBarrier();
        }
    }

    template <class Tiling>
    __aicore__ __attribute__((noinline)) static void RunVectorSelection(
        GM_ADDR output, GM_ADDR actualKvLengths, GM_ADDR cuSeqLens, GM_ADDR ids, GM_ADDR gbsaIdx,
        GM_ADDR workspace, const Tiling &tiling, uint64_t scratchOffset, AscendC::TPipe *pipe, GM_ADDR requestPlan = nullptr)
    {
        Run(output, actualKvLengths, cuSeqLens, ids, gbsaIdx, workspace, tiling, scratchOffset, pipe, requestPlan);
    }

    template <class Tiling>
    __aicore__ static inline void Run(GM_ADDR output, GM_ADDR actualKvLengths,
        GM_ADDR cuSeqLens, GM_ADDR selectedRegionIds, GM_ADDR gbsaIdx, GM_ADDR workspace,
        const Tiling &tiling, uint64_t scratchOffset, AscendC::TPipe *pipe,
        GM_ADDR requestPlan = nullptr, GM_ADDR rowOrder = nullptr)
    {
        SparseIndexer::Common::SubblockPairBlockBarrierSyncPolicy::GlobalBarrier();
        const bool alignedSelection = (tiling.selectionConfig & IndexerRegionScore::Block::kSelectionAlignedOutput) != 0U;
        GM_ADDR scratch = alignedSelection ? workspace + scratchOffset : selectedRegionIds;
        if ASCEND_IS_AIV {
            using namespace AscendC;
            bool tokenMajor = false;
            if (rowOrder != nullptr) {
                GlobalTensor<uint32_t> order;
                order.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(rowOrder));
                DataCacheCleanAndInvalid<uint32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(order[0U]);
                tokenMajor = order.GetValue(0U) == kTopKTokenOrder;
            }
            pipe->Reset();
            SelectionPolicy::Select(TopKArguments<Tiling>{
                output, actualKvLengths, cuSeqLens, scratch, tiling, pipe, alignedSelection, gbsaIdx, requestPlan, tokenMajor});
        }
        if (alignedSelection) {
            SparseIndexer::Common::SubblockPairBlockBarrierSyncPolicy::GlobalBarrier();
            if ASCEND_IS_AIV {
                pipe->Reset();
                Compact(scratch, selectedRegionIds, tiling.groups,
                    tiling.totalTokens, tiling.selectionConfig & kSelectionKeepMask,
                    tiling.usedCubeCores, pipe, tiling.batchBegin, tiling.batchCount);
            }
        }
    }
};

template <class SelectionPolicy, auto Compact>
struct StageImplementation<Stage::TopK, SelectionStagePolicy<SelectionPolicy, Compact>> {
    using Type = BlockTopK<SelectionPolicy, Compact>;
};

} // namespace IndexerRegionScore::Block

namespace IndexerRegionScorePaged {
struct FusedTopKPolicy {
    template <class Arguments>
    __aicore__ static inline void Select(const Arguments &arguments)
    {
        IndexerRegionScore::FusedSelect::Run(arguments);
    }
};

using FusedTopKStrategy = IndexerRegionScore::Block::StageType<
    IndexerRegionScore::Block::Stage::TopK,
    IndexerRegionScore::Block::SelectionStagePolicy<FusedTopKPolicy,
        IndexerRegionScore::FusedSelect::Compact>>;

} // 命名空间结束。

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510) && \
    defined(ORIG_DTYPE_QUERY) && defined(DT_FLOAT16) && defined(DT_BF16) && \
    ((ORIG_DTYPE_QUERY == DT_FLOAT16) || (ORIG_DTYPE_QUERY == DT_BF16))
namespace IndexerRegionScorePaged {
struct IdCompactBatchTopKPolicy {
    template <class Arguments>
    __aicore__ static inline void Select(const Arguments &arguments)
    {
        IndexerRegionScore::FusedSelect::RunIdCompactBatch(arguments);
    }
};

using IdCompactBatchTopKStrategy = IndexerRegionScore::Block::StageType<
    IndexerRegionScore::Block::Stage::TopK,
    IndexerRegionScore::Block::SelectionStagePolicy<IdCompactBatchTopKPolicy, IndexerRegionScore::FusedSelect::Compact>>;
using Native512TopKStrategy = IdCompactBatchTopKStrategy;

} // 命名空间结束。

#endif

#endif
