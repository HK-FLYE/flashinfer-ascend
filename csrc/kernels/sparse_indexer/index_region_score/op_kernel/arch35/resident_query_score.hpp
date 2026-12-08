#ifndef FLASHINFER_IRS_QUERY_RESIDENT_SCORE_HPP
#define FLASHINFER_IRS_QUERY_RESIDENT_SCORE_HPP

#include "resident_score_ops.hpp"

#include "block/block_schedule.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"
#include "guarded_resident_query_score.hpp"

namespace IndexerRegionScorePaged::ResidentScoreTrial {

__aicore__ inline void PrepareTopKRequestPlan(
    const PagedTilingData &t, GM_ADDR kv, GM_ADDR cu, GM_ADDR plan)
{
    if (GetBlockIdx() != 0U) return;
    GlobalTensor<uint32_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(plan));
    gm.SetValue(0U, 0U);
    const uint32_t groups = t.usedCubeCores * GetTaskRation() / 4U;
    auto lengths = reinterpret_cast<__gm__ const int32_t *>(kv);
    auto starts = reinterpret_cast<__gm__ const int32_t *>(cu);
    uint32_t cost[32], order[32];
    bool valid = t.groups == 1U && t.numRequests <= 32U &&
        groups > 0U && groups <= 30U && t.numRequests > groups && t.numRequests <= 2U * groups &&
        starts[0] == 0 && (t.usedCubeCores * GetTaskRation()) % 4U == 0U;
    uint32_t originalMax = 0U;
    bool uniform = true;
    for (uint32_t request = 0U; valid && request < t.numRequests; ++request) {
        valid = starts[request + 1U] == static_cast<int32_t>((request + 1U) * 4U);
        const uint32_t history = lengths[request] > 0 ?
            PagedMin(t.seqK, static_cast<uint32_t>(lengths[request] - 1) / t.regionSize) : 0U;
        // Stream rows pay a seed selection in addition to their history scan.
        cost[request] = history + (history > SparseTopK::kMaxElements ?
            IndexerRegionScore::FusedSelect::kRadixTile : 0U);
        order[request] = request;
        uniform = uniform && cost[request] == cost[0U];
    }
    if (valid && !uniform) {
        for (uint32_t group = 0U; group < groups; ++group) {
            const uint32_t total = cost[group] + (group + groups < t.numRequests ? cost[group + groups] : 0U);
            originalMax = PagedMax(originalMax, total);
        }
        for (uint32_t i = 1U; i < t.numRequests; ++i) {
            const uint32_t request = order[i];
            uint32_t j = i;
            while (j != 0U && cost[order[j - 1U]] < cost[request]) {
                order[j] = order[j - 1U];
                --j;
            }
            order[j] = request;
        }
        const uint32_t singles = 2U * groups - t.numRequests;
        uint32_t plannedMax = 0U;
        uint32_t packed = 0U;
        for (uint32_t group = 0U; group < groups; ++group) {
            const uint32_t first = order[group];
            const uint32_t second = group < singles ? 0xffU : order[t.numRequests - 1U - (group - singles)];
            plannedMax = PagedMax(plannedMax, cost[first] + (second == 0xffU ? 0U : cost[second]));
            const uint32_t entry = first | (second << 8U);
            packed = group % 2U == 0U ? entry : packed | (entry << 16U);
            // Header and two groups per word fit the first 64-byte cache line.
            if (group % 2U != 0U || group + 1U == groups) {
                gm.SetValue(group / 2U + 1U, packed);
            }
        }
        gm.SetValue(0U, (plannedMax < originalMax ? groups : 0U) | (1U << 31U));
    }
    DataCacheCleanAndInvalid<uint32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(gm[0]);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}

#define IRS_QUERY_RESIDENT_GUARDED 0
#include "resident_query_direct.inc"
#undef IRS_QUERY_RESIDENT_GUARDED

template <bool BalancedRows = false>
__aicore__ __attribute__((noinline)) inline void RunResidentCube(
    const PagedTilingData &t, GM_ADDR q, GM_ADDR k, GM_ADDR table,
    GM_ADDR cu, GM_ADDR kv, TPipe *pipe)
{
    auto owner = Tasks::Own(t, cu, kv, GetBlockIdx());
    CubeStages<BalancedRows> stage(t, pipe);
    stage.Init(q, k, table, cu, !BalancedRows && UsePageDmaMessages(t, owner));
    Scheduler tasks(owner);
    Tasks::Coord work;
    while (tasks.Next(work)) {
        VisitBand(t, work, stage);
        stage.FinishBand();
    }
    stage.Finish();
}

template <bool BalancedRows = false>
__aicore__ __attribute__((noinline)) inline auto RunResidentVector(
    const PagedTilingData &t, GM_ADDR weights, GM_ADDR output, GM_ADDR cu, GM_ADDR kv, GM_ADDR table, TPipe *pipe)
{
    auto owner = Tasks::Own(t, cu, kv, GetBlockIdx() / GetTaskRation());
    if (!BalancedRows && GetSubBlockIdx() == 1U && UsePageDmaMessages(t, owner)) {
        ProducePageDmaMessages(t, table, owner, pipe);
        if constexpr (BalancedRows) {
            return;
        } else {
            return owner.uniformMacros != 0U;
        }
    }
    VectorStages<BalancedRows> stage(t, pipe);
    stage.Init(weights, output);
    Scheduler tasks(owner);
    Tasks::Coord work;
    while (tasks.Next(work)) {
        VisitBand(t, work, stage);
    }
    stage.Finish();
    if constexpr (!BalancedRows) {
        return owner.uniformMacros != 0U;
    }
}

template <bool BalancedRows = false>
__aicore__ inline void Run(
    const PagedTilingData &tiling, GM_ADDR q, GM_ADDR weights, GM_ADDR key, GM_ADDR kv,
    GM_ADDR table, GM_ADDR cu, GM_ADDR output, GM_ADDR ids, GM_ADDR gbsaIdx, GM_ADDR workspace, TPipe *pipe)
{
    PagedTilingData t = tiling;
    uint32_t begin = 0U;
    do {
        if (t.batchTokens != 0U) {
            t.batchBegin = begin;
            t.batchCount = PagedMin(t.batchTokens, t.totalTokens - begin);
            output = workspace + t.scorePoolOffset;
        }
        const bool guardedDma = GuardedResidentScoreTrial::SharedDma::UseGeneralPageDmaMessages(t);
        bool uniformRows = false;
        GM_ADDR requestPlan = nullptr;
        if ASCEND_IS_AIC {
            if (guardedDma) {
                GuardedResidentScoreTrial::RunResidentCube<BalancedRows>(t, q, key, table, cu, kv, pipe);
            } else {
                RunResidentCube<BalancedRows>(t, q, key, table, cu, kv, pipe);
            }
        } else {
            if constexpr (BalancedRows) {
                if (guardedDma) {
                    GuardedResidentScoreTrial::RunResidentVector<true>(t, weights, output, key, cu, kv, table, pipe);
                } else {
                    RunResidentVector<true>(t, weights, output, cu, kv, table, pipe);
                }
            } else {
                uniformRows = guardedDma
                    ? GuardedResidentScoreTrial::RunResidentVector<false>(t, weights, output, key, cu, kv, table, pipe)
                    : RunResidentVector<false>(t, weights, output, cu, kv, table, pipe);
                if (!uniformRows && (t.selectionConfig & IndexerRegionScore::kSelectionRequestPlan) != 0U) {
                    requestPlan = workspace + t.reservedStride0;
                    PrepareTopKRequestPlan(t, kv, cu, requestPlan);
                }
            }
        }
        if ASCEND_IS_AIC {
            FusedTopKStrategy::RunCubeScoreBarrier(t);
        } else {
            FusedTopKStrategy::RunVectorSelection(output, kv, cu, ids, gbsaIdx, workspace, t, t.reservedStride0, pipe, requestPlan);
        }
        if (t.batchTokens == 0U) {
            return;
        }
        Sync::GlobalBarrier();
        begin += t.batchCount;
        if (begin < t.totalTokens) {
            pipe->Reset();
            if ASCEND_IS_AIC {
                for (uint32_t i = 0U; i < 3U; ++i) {
                    // TPipe retains the original M_MTE1 permits across Reset.
                    (void)pipe->AllocEventID<HardEvent::M_MTE1>();
                }
            }
        }
    } while (begin < t.totalTokens);
}
} // namespace IndexerRegionScorePaged::ResidentScoreTrial

#endif
