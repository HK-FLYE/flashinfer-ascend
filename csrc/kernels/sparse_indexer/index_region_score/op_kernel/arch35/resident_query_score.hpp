#ifndef FLASHINFER_IRS_QUERY_RESIDENT_SCORE_HPP
#define FLASHINFER_IRS_QUERY_RESIDENT_SCORE_HPP

#include "resident_score_ops.hpp"

#include "block/block_schedule.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"
#include "guarded_resident_query_score.hpp"

namespace IndexerRegionScorePaged::ResidentScoreTrial {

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
__aicore__ __attribute__((noinline)) inline void RunResidentVector(
    const PagedTilingData &t, GM_ADDR weights, GM_ADDR output, GM_ADDR cu, GM_ADDR kv, GM_ADDR table, TPipe *pipe)
{
    auto owner = Tasks::Own(t, cu, kv, GetBlockIdx() / GetTaskRation());
    if (!BalancedRows && GetSubBlockIdx() == 1U && UsePageDmaMessages(t, owner)) {
        ProducePageDmaMessages(t, table, owner, pipe);
        return;
    }
    VectorStages<BalancedRows> stage(t, pipe);
    stage.Init(weights, output);
    Scheduler tasks(owner);
    Tasks::Coord work;
    while (tasks.Next(work)) {
        VisitBand(t, work, stage);
    }
    stage.Finish();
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
        if ASCEND_IS_AIC {
            if (guardedDma) {
                GuardedResidentScoreTrial::RunResidentCube<BalancedRows>(t, q, key, table, cu, kv, pipe);
            } else {
                RunResidentCube<BalancedRows>(t, q, key, table, cu, kv, pipe);
            }
        } else {
            if (guardedDma) {
                GuardedResidentScoreTrial::RunResidentVector<BalancedRows>(t, weights, output, key, cu, kv, table, pipe);
            } else {
                RunResidentVector<BalancedRows>(t, weights, output, cu, kv, table, pipe);
            }
        }
        if ASCEND_IS_AIC {
            FusedTopKStrategy::RunCubeScoreBarrier(t);
        } else {
            FusedTopKStrategy::RunVectorSelection(output, kv, cu, ids, gbsaIdx, workspace, t, t.reservedStride0, pipe);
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
