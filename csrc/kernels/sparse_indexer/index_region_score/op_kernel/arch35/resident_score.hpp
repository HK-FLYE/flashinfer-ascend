#ifndef FLASHINFER_IRS_RESIDENT_SCORE_HPP
#define FLASHINFER_IRS_RESIDENT_SCORE_HPP

#include "resident_score_ops.hpp"

#include "block/block_schedule.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"

namespace IndexerRegionScorePaged::ResidentScore {

using namespace AscendC;
using Sync = RegionScoreSyncPolicy;
using Key = PagedCacheStrategy::Adapter;
using MmadBlock = RegionScoreBlockMmad;
using ReduceBlock = RegionScoreBlockReduceHead;

constexpr uint32_t kHeadCount = PAGED_H;
constexpr uint32_t kRowsPerCube = PAGED_MQ_MAX;
static_assert(kRowsPerCube == IndexerRegionScore::FP8_RESIDENT_QUERY_TILE_ROWS);
constexpr uint32_t kRowsPerVec = PAGED_QUERIES_PER_AIV_MAX;
constexpr uint32_t kQueryBand = IndexerRegionScore::FP8_RESIDENT_QUERY_BAND_TILES * kRowsPerCube / kQkElementBytes;
constexpr uint32_t kPlanBandMax = 4U * kQueryBand;
constexpr uint32_t kWeightRows = kPlanBandMax / 2U;
constexpr uint32_t kL0Rows = PAGED_M_MAX;
constexpr uint32_t kColumns = PAGED_NR;
constexpr uint32_t kMacroColumns = kPagedKeyMacro;
constexpr uint32_t kDimension = PAGED_D;
constexpr uint32_t kSlots = PAGED_PIPE_SLOTS;
constexpr uint32_t kOperandSlots = PAGED_OPERAND_SLOTS;
constexpr uint32_t kWeightPitch = PAGED_H4_WEIGHT_ROW_STRIDE;
constexpr uint32_t kSharedRows = kRowsPerVec * kHeadCount;
static_assert((kSlots * (kQueryBand * kHeadCount + kMacroColumns)) * kDimension * kQkElementBytes <= 512U * 1024U);

#define IRS_ADAPTIVE_RESIDENT_WORK 1
#include "resident_score_work.inc"
#undef IRS_ADAPTIVE_RESIDENT_WORK

#define IRS_ADAPTIVE_RESIDENT_STAGES 1
#include "resident_score_stages.inc"
#undef IRS_ADAPTIVE_RESIDENT_STAGES

template <Residency Mode, bool Causal, class KeyAdapter = Key>
__aicore__ __attribute__((noinline)) inline void RunResidentCube(
    const PagedTilingData &t, GM_ADDR q, GM_ADDR k, GM_ADDR table,
    GM_ADDR cu, GM_ADDR kv, TPipe *pipe)
{
    CubeStages<Mode, Causal, KeyAdapter> stage(t, pipe);
    stage.Init(q, k, table, cu);
    using Policy = TaskPolicy<Mode, Causal>;
    SparseIndexer::Common::Block::BlockScheduler<Policy> tasks(Policy::Own(t, cu, kv, GetBlockIdx()));
    WorkCoord work;
    while (tasks.Next(work)) {
        VisitBand<Causal>(t, work, stage);
        stage.FinishBand();
    }
    stage.Finish();
}

template <Residency Mode, bool Causal>
__aicore__ __attribute__((noinline)) inline void RunResidentVector(
    const PagedTilingData &t, GM_ADDR weights, GM_ADDR output, GM_ADDR cu, GM_ADDR kv, TPipe *pipe)
{
    VectorStages<Causal> stage(t, pipe);
    stage.Init(weights, output);
    using Policy = TaskPolicy<Mode, Causal>;
    SparseIndexer::Common::Block::BlockScheduler<Policy> tasks(
        Policy::Own(t, cu, kv, GetBlockIdx() / GetTaskRation()));
    WorkCoord work;
    while (tasks.Next(work)) {
        VisitBand<Causal>(t, work, stage);
    }
    stage.Finish();
}

// Estimate source movement using the actual request boundaries. The short-Query
// family bypasses this scan at the device entry.
template <bool Causal>
__aicore__ inline bool PreferKeyPriority(const PagedTilingData &t, GM_ADDR cuAddress, GM_ADDR kvAddress)
{
    const auto cu = reinterpret_cast<__gm__ const int32_t *>(cuAddress);
    const auto kv = reinterpret_cast<__gm__ const int32_t *>(kvAddress);
    uint64_t baselineBytes = 0U;
    uint64_t candidateBytes = 0U;
    uint64_t candidateMacros = 0U;
    const uint32_t endBatch = t.batchTokens == 0U ? t.totalTokens :
        t.batchBegin + PagedMin(t.batchTokens, t.totalTokens - t.batchBegin);
    for (uint32_t request = 0U; request < t.numRequests; ++request) {
        const int32_t start = cu[request];
        const int32_t stop = cu[request + 1U];
        if (start < 0 || stop <= start || static_cast<uint32_t>(stop) > t.totalTokens) {
            continue;
        }
        const uint32_t begin = PagedMax(static_cast<uint32_t>(start), t.batchBegin);
        const uint32_t end = PagedMin(static_cast<uint32_t>(stop), endBatch);
        if (begin >= end) {
            continue;
        }
        const uint32_t rows = end - begin;
        int64_t lastPosition = 0;
        if constexpr (Causal) {
            lastPosition = static_cast<int64_t>(kv[request]) - (stop - start) + end - start - 1U;
        }
        const uint32_t visible = TaskPolicy<Residency::Query, Causal>::Visible(t, lastPosition);
        const uint32_t macros = (visible + kMacroColumns - 1U) / kMacroColumns;
        uint32_t baselineRows = kQueryBand;
        if (t.numRequests == 1U && end - static_cast<uint32_t>(start) > kQueryBand && t.qShardCount != 0U) {
            const uint32_t rowsPerGroup = (endBatch - t.batchBegin - 1U) / t.qShardCount + 1U;
            baselineRows = PagedMin(kPlanBandMax, PagedAlignUp(rowsPerGroup, kRowsPerCube));
        }
        const uint32_t baselineBands = (rows + baselineRows - 1U) / baselineRows;
        const uint32_t candidateBands = (rows + 2U * kQueryBand - 1U) / (2U * kQueryBand);
        const uint64_t keyBytes = static_cast<uint64_t>(macros) * kMacroColumns * kDimension;
        const uint64_t queryBytes = static_cast<uint64_t>(rows) * kHeadCount * kDimension;
        baselineBytes += baselineBands * keyBytes + queryBytes * (baselineRows > kQueryBand ? macros : 1U);
        candidateBytes += candidateBands * keyBytes + queryBytes;
        candidateMacros += static_cast<uint64_t>(candidateBands) * macros;
    }
    return candidateMacros >= t.usedCubeCores && candidateBytes < baselineBytes;
}

template <bool Causal, bool ForceQuery, class SelectionStrategy, class KeyAdapter = Key>
__aicore__ __attribute__((always_inline)) inline void RunResidentBatches(
    const PagedTilingData &tiling, GM_ADDR q, GM_ADDR weights, GM_ADDR key, GM_ADDR kv,
    GM_ADDR table, GM_ADDR cu, GM_ADDR output, GM_ADDR ids, GM_ADDR gbsaIdx, GM_ADDR workspace, TPipe *pipe)
{
    Residency mode = Residency::Query;
    if constexpr (!ForceQuery) {
        mode = tiling.scoreSchedule == ScoreSchedule::Rotate ? Residency::Rotate :
            (PreferKeyPriority<Causal>(tiling, cu, kv) ? Residency::Key : Residency::Query);
    }
    PagedTilingData t = tiling;
    uint32_t begin = 0U;
    do {
        if (t.batchTokens != 0U) {
            t.batchBegin = begin;
            t.batchCount = PagedMin(t.batchTokens, t.totalTokens - begin);
            output = workspace + t.scorePoolOffset;
        }
        if ASCEND_IS_AIC {
            if (mode == Residency::Rotate) {
                RunResidentCube<Residency::Rotate, Causal, KeyAdapter>(t, q, key, table, cu, kv, pipe);
            } else if (mode == Residency::Key) {
                RunResidentCube<Residency::Key, Causal, KeyAdapter>(t, q, key, table, cu, kv, pipe);
            } else {
                RunResidentCube<Residency::Query, Causal, KeyAdapter>(t, q, key, table, cu, kv, pipe);
            }
        } else {
            if (mode == Residency::Rotate) {
                RunResidentVector<Residency::Rotate, Causal>(t, weights, output, cu, kv, pipe);
            } else if (mode == Residency::Key) {
                RunResidentVector<Residency::Key, Causal>(t, weights, output, cu, kv, pipe);
            } else {
                RunResidentVector<Residency::Query, Causal>(t, weights, output, cu, kv, pipe);
            }
        }
        SelectionStrategy::Run(output, kv, cu, ids, gbsaIdx, workspace, t, t.reservedStride0, pipe);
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

// Compile the strided Cube batch instantiation separately from the compact and AIV paths.
template <bool Causal, bool ForceQuery, class SelectionStrategy>
__aicore__ __attribute__((noinline)) void RunStridedCubeBatches(
    const PagedTilingData &tiling, GM_ADDR q, GM_ADDR weights, GM_ADDR key, GM_ADDR kv,
    GM_ADDR table, GM_ADDR cu, GM_ADDR output, GM_ADDR ids, GM_ADDR gbsaIdx, GM_ADDR workspace, TPipe *pipe)
{
    RunResidentBatches<Causal, ForceQuery, SelectionStrategy, StridedPagedCacheStrategy::Adapter>(
        tiling, q, weights, key, kv, table, cu, output, ids, gbsaIdx, workspace, pipe);
}

template <bool Causal, bool ForceQuery = false, class SelectionStrategy = FusedTopKStrategy>
__aicore__ inline void Run(
    const PagedTilingData &tiling, GM_ADDR q, GM_ADDR weights, GM_ADDR key, GM_ADDR kv,
    GM_ADDR table, GM_ADDR cu, GM_ADDR output, GM_ADDR ids, GM_ADDR gbsaIdx, GM_ADDR workspace, TPipe *pipe)
{
    if ASCEND_IS_AIC {
        if (UseStridedPagedKeyCopy(tiling.cacheStridePage, tiling.cacheStrideRegion,
            tiling.summariesPerPage, QkInputDim(tiling), tiling.numPhysicalPages, tiling.seqK)) {
            RunStridedCubeBatches<Causal, ForceQuery, SelectionStrategy>(tiling, q, weights, key,
                kv, table, cu, output, ids, gbsaIdx, workspace, pipe);
            return;
        }
    }
    RunResidentBatches<Causal, ForceQuery, SelectionStrategy>(tiling, q, weights, key,
        kv, table, cu, output, ids, gbsaIdx, workspace, pipe);
}
} // namespace IndexerRegionScorePaged::ResidentScore

#endif
