#ifndef FLASHINFER_IRS_RESIDENT_SCORE_HPP
#define FLASHINFER_IRS_RESIDENT_SCORE_HPP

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

struct Band {
    uint32_t firstQuery;
    uint32_t endQuery;
    int64_t firstPosition;
};

enum class Residency { Query, Key, Rotate };

struct WorkCoord {
    uint32_t request;
    Band band;
    uint32_t firstMacro;
    uint32_t endMacro;
};

template <Residency Mode, bool Causal>
struct TaskPolicy {
    using Coord = WorkCoord;

    struct State {
        const PagedTilingData *tiling;
        __gm__ const int32_t *cu;
        __gm__ const int32_t *kv;
        uint32_t request;
        uint32_t nextQuery;
        uint64_t prefix;
        uint64_t first;
        uint64_t end;
    };

    __aicore__ static inline uint32_t Visible(const PagedTilingData &t, int64_t position)
    {
        if constexpr (!Causal) {
            return t.seqK;
        }
        if (position <= 0) {
            return 0U;
        }
        const uint64_t completed = static_cast<uint64_t>(position) / t.regionSize;
        return completed < t.seqK ? static_cast<uint32_t>(completed) : t.seqK;
    }

    __aicore__ static inline uint32_t BatchEnd(const PagedTilingData &t)
    {
        return t.batchTokens == 0U ? t.totalTokens : t.batchBegin + t.batchCount;
    }

    __aicore__ static inline bool NextBand(State &s, Band &band)
    {
        const auto &t = *s.tiling;
        while (s.request < t.numRequests) {
            const int32_t start = s.cu[s.request];
            const int32_t stop = s.cu[s.request + 1U];
            if (start < 0 || stop <= start || static_cast<uint32_t>(stop) > t.totalTokens) {
                ++s.request;
                continue;
            }
            const uint32_t lower = static_cast<uint32_t>(start);
            const uint32_t begin = PagedMax(PagedMax(s.nextQuery, lower), t.batchBegin);
            const uint32_t end = PagedMin(static_cast<uint32_t>(stop), BatchEnd(t));
            if (begin >= end) {
                ++s.request;
                continue;
            }
            uint32_t bandRows = kQueryBand;
            if constexpr (Mode == Residency::Key) {
                bandRows = 2U * kQueryBand;
            } else if (t.numRequests == 1U && end - lower > kQueryBand && t.qShardCount != 0U) {
                const uint32_t rowsPerPairGroup = (BatchEnd(t) - t.batchBegin - 1U) / t.qShardCount + 1U;
                bandRows = PagedMin(kPlanBandMax, PagedAlignUp(rowsPerPairGroup, kRowsPerCube));
            }
            int64_t firstPosition = 0;
            if constexpr (Causal) {
                firstPosition = static_cast<int64_t>(s.kv[s.request]) - (stop - start) + (begin - lower);
            }
            band = {begin, begin + PagedMin(bandRows, end - begin), firstPosition};
            s.nextQuery = band.endQuery;
            return true;
        }
        return false;
    }

    __aicore__ static inline uint32_t MacroCount(const PagedTilingData &t, const Band &b)
    {
        const uint32_t visible = Visible(t, b.firstPosition + b.endQuery - b.firstQuery - 1U);
        return (visible + kMacroColumns - 1U) / kMacroColumns;
    }

    __aicore__ static inline uint32_t MacroCost(const Band &band)
    {
        if constexpr (Mode == Residency::Key) {
            constexpr uint32_t keyLoadCost = kDimension / kPagedInputC0;
            const uint32_t panels = (band.endQuery - band.firstQuery + kRowsPerCube - 1U) / kRowsPerCube;
            return keyLoadCost + panels * (kMacroColumns / kColumns);
        }
        return 1U;
    }

    __aicore__ static inline State Own(const PagedTilingData &t, GM_ADDR cu, GM_ADDR kv, uint32_t pair)
    {
        State state{&t, reinterpret_cast<__gm__ const int32_t *>(cu),
            reinterpret_cast<__gm__ const int32_t *>(kv), 0U, 0U, 0U, 0U, 0U};
        State scan = state;
        Band band;
        uint64_t total = 0U;
        while (NextBand(scan, band)) {
            total += static_cast<uint64_t>(MacroCount(t, band)) * MacroCost(band);
        }
        const uint32_t pairs = t.usedCubeCores;
        state.first = total * pair / pairs;
        state.end = total * (pair + 1U) / pairs;
        return state;
    }

    __aicore__ static inline bool Next(State &s, Coord &work)
    {
        Band band;
        while (s.prefix < s.end && NextBand(s, band)) {
            const uint32_t cost = MacroCost(band);
            const uint64_t end = s.prefix + static_cast<uint64_t>(MacroCount(*s.tiling, band)) * cost;
            const uint64_t firstOwned = s.prefix < s.first ? s.first : s.prefix;
            const uint64_t endOwned = end < s.end ? end : s.end;
            const uint64_t prefix = s.prefix;
            s.prefix = end;
            if (firstOwned < endOwned) {
                const uint32_t first = static_cast<uint32_t>((firstOwned - prefix + cost - 1U) / cost);
                const uint32_t stop = static_cast<uint32_t>((endOwned - prefix + cost - 1U) / cost);
                if (first < stop) {
                    work = {s.request, band, first, stop};
                    return true;
                }
            }
        }
        return false;
    }
};



struct Tile {
    uint32_t query;
    uint32_t rows;
    uint32_t key;
    uint32_t columns;
};

template <bool Causal>
__aicore__ inline uint32_t Extent(const PagedTilingData &t, const Band &b, uint32_t macro)
{
    const uint32_t firstKey = macro * kMacroColumns;
    const uint32_t visible = TaskPolicy<Residency::Query, Causal>::Visible(t, b.firstPosition + b.endQuery - b.firstQuery - 1U);
    return PagedMin(kMacroColumns, visible - firstKey);
}

template <bool Causal, class Stage>
__aicore__ inline void VisitBand(const PagedTilingData &t, const WorkCoord &work, Stage &stage)
{
    stage.PrepareBand(work);
    for (uint32_t macro = work.firstMacro; macro < work.endMacro; ++macro) {
        const uint32_t macroBase = macro * kMacroColumns;
        const uint32_t extent = Extent<Causal>(t, work.band, macro);
        stage.BeginMacro(work, macro, extent);
        for (uint32_t query = work.band.firstQuery; query < work.band.endQuery; query += kRowsPerCube) {
            const uint32_t rows = PagedMin(kRowsPerCube, work.band.endQuery - query);
            const uint32_t visible = TaskPolicy<Residency::Query, Causal>::Visible(t,
                work.band.firstPosition + query - work.band.firstQuery + rows - 1U);
            if (visible <= macroBase) {
                continue;
            }
            const uint32_t end = PagedMin(macroBase + extent, visible);
            stage.BeginRows(work.band, query, rows);
            for (uint32_t key = macroBase; key < end; key += kColumns) {
                stage.Step(work.band, Tile{query, rows, key, PagedMin(kColumns, end - key)});
            }
        }
        stage.EndMacro();
    }
}

__aicore__ inline bool UseDualFix(const Tile &tile)
{
    return kQkElementBytes == 1U && tile.rows == kRowsPerCube && tile.columns == kColumns;
}

__simd_vf__ inline void ReduceDualRows(__ubuf__ float *dst, __ubuf__ float *src,
                                      __ubuf__ float *weights)
{
    MicroAPI::MaskReg mask = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
    MicroAPI::RegTensor<float> zero;
    MicroAPI::Duplicate(zero, 0.0F, mask);
    for (uint16_t row = 0; row < kRowsPerVec; ++row) {
        auto source = src + row * kHeadCount * kColumns;
        auto rowWeights = weights + row * kWeightPitch;
        MicroAPI::RegTensor<float> inputLo, inputHi, weight, lo, hi;
        MicroAPI::LoadAlign(inputLo, source);
        MicroAPI::LoadAlign(inputHi, source + 64U);
        MicroAPI::Max(inputLo, inputLo, zero, mask);
        MicroAPI::Max(inputHi, inputHi, zero, mask);
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_BRC_B32>(weight, rowWeights);
        MicroAPI::Mul(lo, inputLo, weight, mask);
        MicroAPI::Mul(hi, inputHi, weight, mask);
        for (uint16_t head = 1; head < kHeadCount; ++head) {
            MicroAPI::LoadAlign(inputLo, source + head * kColumns);
            MicroAPI::LoadAlign(inputHi, source + head * kColumns + 64U);
            MicroAPI::Max(inputLo, inputLo, zero, mask);
            MicroAPI::Max(inputHi, inputHi, zero, mask);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_BRC_B32>(weight, rowWeights + head);
            MicroAPI::MulAddDst(lo, inputLo, weight, mask);
            MicroAPI::MulAddDst(hi, inputHi, weight, mask);
        }
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM>(dst + row * kColumns, lo, mask);
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM>(dst + row * kColumns + 64U, hi, mask);
    }
}

template <Residency Mode, bool Causal, class KeyAdapter = Key>
class CubeStages {
    static constexpr uint32_t kQueryRows = Mode == Residency::Key ? 2U * kQueryBand :
        (Mode == Residency::Rotate ? kRowsPerCube : kQueryBand);
    static constexpr uint32_t kQuerySlots = Mode == Residency::Key ? 1U : kSlots;
    static_assert((kQuerySlots * kQueryRows * kHeadCount + kSlots * kMacroColumns) *
        kDimension * kQkElementBytes <= 512U * 1024U);

public:
    __aicore__ inline CubeStages(const PagedTilingData &t, TPipe *pipe) : t_(t), pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR q, GM_ADDR k, GM_ADDR table, GM_ADDR cu)
    {
        SetMMRowMajor();
        query_.SetGlobalBuffer(reinterpret_cast<__gm__ QkInputType *>(q));
        pipe_->InitBuffer(qL1_, kQuerySlots * kQueryRows * kHeadCount * kDimension * kQkElementBytes);
        pipe_->InitBuffer(qL0_, kOperandSlots * kL0Rows * kDimension * kQkElementBytes);
        pipe_->InitBuffer(kL0_, kOperandSlots * kColumns * kDimension * kQkElementBytes);
        pipe_->InitBuffer(cL0_, kSlots * kL0Rows * kColumns * sizeof(float));
        for (uint32_t i = 0U; i < kSlots; ++i) {
            pipe_->InitBuffer(result_[i], kL0Rows * kColumns * sizeof(float));
            operandFree_[i] = pipe_->AllocEventID<HardEvent::M_MTE1>();
            resultFree_[i] = pipe_->AllocEventID<HardEvent::FIX_M>();
            SetFlag<HardEvent::M_MTE1>(operandFree_[i]);
            SetFlag<HardEvent::FIX_M>(resultFree_[i]);
            queryReady_[i] = pipe_->AllocEventID<HardEvent::MTE2_MTE1>();
            queryFree_[i] = pipe_->AllocEventID<HardEvent::MTE1_MTE2>();
            SetFlag<HardEvent::MTE1_MTE2>(queryFree_[i]);
        }
        operandsReady_ = pipe_->AllocEventID<HardEvent::MTE1_M>();
        cubeReady_ = pipe_->AllocEventID<HardEvent::M_FIX>();
        key_.Init(k, table, cu, &t_, pipe_);
    }

    __aicore__ inline void PrepareBand(const WorkCoord &work)
    {
        IssueQueryPanel(work.band, work.band.firstQuery, 0U);
        PrepareKey(work, work.firstMacro, 0U);
    }

    __aicore__ inline void BeginMacro(const WorkCoord &work, uint32_t macro, uint32_t extent)
    {
        keySlot_ = (macro - work.firstMacro) % kSlots;
        lastMacro_ = macro + 1U == work.endMacro;
        if (!lastMacro_) {
            PrepareKey(work, macro + 1U, (keySlot_ + 1U) % kSlots);
        }
        if constexpr (Mode == Residency::Rotate) {
            if (pendingPanel_ == kSlots) {
                IssueQueryPanel(work.band, work.band.firstQuery, keySlot_);
            }
        }
        key_.WaitKeyMacroReady(keySlot_);
        keyRows_ = PagedAlignUp(extent, 16U);
        keyBase_ = macro * kMacroColumns;
    }

    __aicore__ inline void BeginRows(const Band &band, uint32_t query, uint32_t)
    {
        const uint32_t base = band.firstQuery + (query - band.firstQuery) / kQueryRows * kQueryRows;
        if (activePanel_ < kSlots && panels_[activePanel_].base == base) {
            return;
        }
        if (activePanel_ < kSlots) {
            SetFlag<HardEvent::MTE1_MTE2>(queryFree_[activePanel_]);
            activePanel_ = kSlots;
        }
        if (pendingPanel_ < kSlots && panels_[pendingPanel_].base != base) {
            DrainSpeculativePanel();
        }
        if (pendingPanel_ == kSlots) {
            IssueQueryPanel(band, base, 0U);
        }
        activePanel_ = pendingPanel_;
        pendingPanel_ = kSlots;
        WaitFlag<HardEvent::MTE2_MTE1>(queryReady_[activePanel_]);
        if constexpr (Mode != Residency::Key) {
            const uint32_t next = base + kQueryRows;
            if (next < band.endQuery) {
                IssueQueryPanel(band, next, 1U - activePanel_);
            } else if constexpr (Mode == Residency::Query) {
                if (base != band.firstQuery && !lastMacro_) {
                    IssueQueryPanel(band, band.firstQuery, 1U - activePanel_);
                }
            }
        }
    }

    __aicore__ inline void Step(const Band &, const Tile &tile)
    {
        const uint32_t slot = sequence_++ % kSlots;
        const uint32_t operandSlot = slot % kOperandSlots;
        const uint32_t m = PagedAlignUp(tile.rows * kHeadCount, 16U);
        const uint32_t n = PagedAlignUp(tile.columns, 16U);
        auto a = qL0_.Get<QkInputType>();
        auto bOperand = kL0_.Get<QkInputType>();
        auto c = cL0_.Get<float>();
        WaitFlag<HardEvent::M_MTE1>(operandFree_[operandSlot]);
        const auto &panel = panels_[activePanel_];
        LoadNz(a[operandSlot * kL0Rows * kDimension],
            qL1_.Get<QkInputType>()[activePanel_ * kQueryRows * kHeadCount * kDimension],
            (tile.query - panel.base) * kHeadCount, panel.paddedRows, m);
        LoadNz(bOperand[operandSlot * kColumns * kDimension], key_.GetKeyL1(keySlot_),
            tile.key - keyBase_, keyRows_, n);
        SetFlag<HardEvent::MTE1_M>(operandsReady_);
        WaitFlag<HardEvent::MTE1_M>(operandsReady_);
        WaitFlag<HardEvent::FIX_M>(resultFree_[slot]);
        using Operand = Catlass::Gemm::GemmType<QkInputType, Catlass::layout::RowMajor>;
        using TileMmad = Catlass::Gemm::Tile::TileMmad<Catlass::Arch::Ascend950, Operand, Operand, void>;
        TileMmad{}(c[slot * kL0Rows * kColumns], a[operandSlot * kL0Rows * kDimension],
            bOperand[operandSlot * kColumns * kDimension], m, n, kDimension);
        SetFlag<HardEvent::M_MTE1>(operandFree_[operandSlot]);
        SetFlag<HardEvent::M_FIX>(cubeReady_);
        WaitFlag<HardEvent::M_FIX>(cubeReady_);
        if (UseDualFix(tile)) {
            Sync::AicWaitCubeReady(slot);
            FixpipeParamsC310<CO2Layout::ROW_MAJOR> params;
            params.mSize = m;
            params.nSize = n;
            params.srcStride = m;
            params.dstStride = kColumns;
            params.dualDstCtl = 1U;
            params.reluEn = false;
            params.params.ndNum = 1U;
            params.params.srcNdStride = 0U;
            params.params.dstNdStride = 0U;
            Fixpipe<float, float, PAGED_FIX_TO_UB_ROW_MAJOR>(
                result_[slot].Get<float>(), c[slot * kL0Rows * kColumns], params);
            Sync::AicArriveCubeDone(slot);
            SetFlag<HardEvent::FIX_M>(resultFree_[slot]);
        } else
        {
        MmadBlock::PublishPartitionedCubeResult(kHeadCount, c, result_[slot].Get<float>(),
            resultFree_[slot], m, n, tile.rows, 1U, slot, tile.query & 1U);
        }
    }

    __aicore__ inline void EndMacro()
    {
        key_.ReleaseKeyMacroSlot(keySlot_);
        if constexpr (Mode == Residency::Rotate) {
            if (activePanel_ < kSlots) {
                SetFlag<HardEvent::MTE1_MTE2>(queryFree_[activePanel_]);
                activePanel_ = kSlots;
            }
        }
    }

    __aicore__ inline void FinishBand()
    {
        if (activePanel_ < kSlots) {
            SetFlag<HardEvent::MTE1_MTE2>(queryFree_[activePanel_]);
            activePanel_ = kSlots;
        }
        if (pendingPanel_ < kSlots) {
            DrainSpeculativePanel();
        }
    }

    __aicore__ inline void Finish()
    {
        key_.Release();
        for (uint32_t i = 0U; i < kSlots; ++i) {
            Sync::AicFinalWait(i);
            WaitFlag<HardEvent::M_MTE1>(operandFree_[i]);
            WaitFlag<HardEvent::FIX_M>(resultFree_[i]);
            pipe_->ReleaseEventID<HardEvent::M_MTE1>(operandFree_[i]);
            pipe_->ReleaseEventID<HardEvent::FIX_M>(resultFree_[i]);
            WaitFlag<HardEvent::MTE1_MTE2>(queryFree_[i]);
            pipe_->ReleaseEventID<HardEvent::MTE2_MTE1>(queryReady_[i]);
            pipe_->ReleaseEventID<HardEvent::MTE1_MTE2>(queryFree_[i]);
        }
        pipe_->ReleaseEventID<HardEvent::MTE1_M>(operandsReady_);
        pipe_->ReleaseEventID<HardEvent::M_FIX>(cubeReady_);
        SetMMColumnMajor();
    }

private:
    struct QueryPanel {
        uint32_t base;
        uint32_t paddedRows;
    };

    __aicore__ inline void IssueQueryPanel(const Band &band, uint32_t base, uint32_t slot)
    {
        WaitFlag<HardEvent::MTE1_MTE2>(queryFree_[slot]);
        const uint32_t rows = PagedMin(kQueryRows, band.endQuery - base) * kHeadCount;
        panels_[slot] = {base, PagedAlignUp(rows, 16U)};
        BlockKeyLoader<QkInputType>::CopyRun(
            qL1_.Get<QkInputType>()[slot * kQueryRows * kHeadCount * kDimension],
            query_[static_cast<uint64_t>(base) * t_.qStrideToken], rows, kDimension,
            panels_[slot].paddedRows);
        SetFlag<HardEvent::MTE2_MTE1>(queryReady_[slot]);
        pendingPanel_ = slot;
    }

    __aicore__ inline void DrainSpeculativePanel()
    {
        WaitFlag<HardEvent::MTE2_MTE1>(queryReady_[pendingPanel_]);
        SetFlag<HardEvent::MTE1_MTE2>(queryFree_[pendingPanel_]);
        pendingPanel_ = kSlots;
    }

    __aicore__ inline void PrepareKey(const WorkCoord &work, uint32_t macro, uint32_t slot)
    {
        const uint32_t count = Extent<Causal>(t_, work.band, macro);
        key_.PrepareKeyMacroToL1(work.request, macro * kMacroColumns, count, slot,
            PagedAlignUp(count, 16U));
    }

    __aicore__ inline static void LoadNz(LocalTensor<QkInputType> dst, LocalTensor<QkInputType> src,
                                        uint32_t rowStart, uint32_t pitch, uint32_t rows)
    {
        LoadData2DParamsV2 params;
        params.mStartPosition = rowStart / 16U;
        params.kStartPosition = 0U;
        params.mStep = rows / 16U;
        params.kStep = kDimension / kPagedInputC0;
        params.srcStride = pitch / 16U;
        params.dstStride = rows / 16U;
        params.ifTranspose = false;
        LoadData(dst, src, params);
    }

    const PagedTilingData &t_;
    TPipe *pipe_;
    KeyAdapter key_;
    GlobalTensor<QkInputType> query_;
    TBuf<TPosition::A1> qL1_;
    TBuf<TPosition::A2> qL0_;
    TBuf<TPosition::B2> kL0_;
    TBuf<TPosition::CO1> cL0_;
    TBuf<TPosition::VECCALC> result_[kSlots];
    TEventID operandFree_[kSlots];
    TEventID resultFree_[kSlots];
    TEventID queryReady_[kSlots], queryFree_[kSlots], operandsReady_, cubeReady_;
    uint32_t sequence_ = 0U;
    QueryPanel panels_[kSlots];
    uint32_t activePanel_ = kSlots;
    uint32_t pendingPanel_ = kSlots;
    bool lastMacro_ = false;
    uint32_t keySlot_ = 0U;
    uint32_t keyRows_ = 0U;
    uint32_t keyBase_ = 0U;
};

template <bool Causal>
class VectorStages {
public:
    __aicore__ inline VectorStages(const PagedTilingData &t, TPipe *pipe) : t_(t), pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR weights, GM_ADDR output)
    {
        weights_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(weights));
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(output));
        for (uint32_t i = 0U; i < kSlots; ++i) {
            // Match the Cube's UB offsets exactly even when only one sub-block consumes.
            pipe_->InitBuffer(result_[i], kL0Rows * kColumns * sizeof(float));
            Sync::AivArriveVecReady(i);
        }
        for (uint32_t i = 0U; i < kSlots; ++i) {
            pipe_->InitBuffer(scores_[i], kRowsPerVec * kColumns * sizeof(float));
            storeFree_[i] = pipe_->AllocEventID<HardEvent::MTE3_V>();
            SetFlag<HardEvent::MTE3_V>(storeFree_[i]);
        }
        pipe_->InitBuffer(weightBuf_, kWeightRows * kWeightPitch * sizeof(float));
        pipe_->InitBuffer(visibleBuf_, kRowsPerVec * sizeof(int32_t));
        weightsReady_ = pipe_->AllocEventID<HardEvent::MTE2_V>();
        storeReady_ = pipe_->AllocEventID<HardEvent::V_MTE3>();
        subRow_ = GetSubBlockIdx() * kRowsPerVec;
    }

    __aicore__ inline void PrepareBand(const WorkCoord &work)
    {
        const auto &band = work.band;
        if (weightsLoaded_) {
            const auto weightFree = pipe_->FetchEventID(HardEvent::V_MTE2);
            SetFlag<HardEvent::V_MTE2>(weightFree);
            WaitFlag<HardEvent::V_MTE2>(weightFree);
        }
        auto w = weightBuf_.Get<float>();
        uint32_t weightRow = 0U;
        for (uint32_t query = band.firstQuery; query < band.endQuery; query += kRowsPerCube) {
            const uint32_t rows = PagedMin(kRowsPerCube, band.endQuery - query);
            const auto part = PartitionScoreRows(rows, 1U, kHeadCount, GetSubBlockIdx(), query & 1U);
            if (part.scoreCount != 0U) {
                const uint64_t offset = static_cast<uint64_t>(query + part.scoreStart) * t_.weightStrideToken;
                ReduceBlock::LoadWeightRows(w[weightRow * kWeightPitch], weights_[offset],
                    kHeadCount, part.scoreCount, t_.weightStrideToken);
            }
            weightRow += kRowsPerVec;
        }
        SetFlag<HardEvent::MTE2_V>(weightsReady_);
        WaitFlag<HardEvent::MTE2_V>(weightsReady_);
        if (t_.headScale != 1.0F) {
            Muls(w, w, t_.headScale, weightRow * kWeightPitch);
            PipeBarrier<PIPE_V>();
        }
        weightsLoaded_ = true;
    }

    __aicore__ inline void BeginMacro(const WorkCoord &, uint32_t, uint32_t) {}
    __aicore__ inline void EndMacro() {}

    __aicore__ inline void BeginRows(const Band &band, uint32_t query, uint32_t rows)
    {
        const auto part = PartitionScoreRows(rows, 1U, kHeadCount, GetSubBlockIdx(), query & 1U);
        subRow_ = part.scoreStart;
        localRows_ = part.scoreCount;
        resultOffset_ = part.ubRowOffset * kColumns;
        weightOffset_ = (query - band.firstQuery) / kRowsPerCube * kRowsPerVec * kWeightPitch;
    }

    __aicore__ inline void Step(const Band &band, const Tile &tile)
    {
        const uint32_t slot = sequence_++ % kSlots;
        Sync::AivWaitCubeDone(slot);
        if (localRows_ != 0U) {
            WaitFlag<HardEvent::MTE3_V>(storeFree_[slot]);
            auto score = scores_[slot].Get<float>();
            auto result = result_[slot].Get<float>()[resultOffset_];
            auto weights = weightBuf_.Get<float>()[weightOffset_];
            const uint32_t query = tile.query + subRow_;
            const int64_t position = band.firstPosition + query - band.firstQuery;
            const uint32_t minVisible = TaskPolicy<Residency::Query, Causal>::Visible(t_, position);
            if (UseDualFix(tile)) {
                asc_vf_call<ReduceDualRows>(
                    reinterpret_cast<__ubuf__ float *>(score.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ float *>(result.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ float *>(weights.GetPhyAddr()));
            } else
            if (minVisible >= tile.key + tile.columns && tile.columns == kColumns &&
                localRows_ == kRowsPerVec) {
                IndexerRegionScoreVector::WeightedReduceH4RowsVF<2U, kWeightPitch>(
                    score, result, weights, 0U, kColumns, kColumns);
            } else if (minVisible >= tile.key + tile.columns && tile.columns == kColumns &&
                       localRows_ == kHeadCount) {
                IndexerRegionScoreVector::WeightedReduceH4RowsVF<2U, kWeightPitch, kHeadCount>(
                    score, result, weights, 0U, kColumns, kColumns);
            } else {
                IndexerRegionScoreVector::WeightedReduceTileVF<false>(
                    score, result, weights, visibleBuf_.Get<int32_t>(), localRows_, kHeadCount,
                    kWeightPitch, tile.columns, 0);
            }
            Sync::AivArriveVecReady(slot);
            if (minVisible >= tile.key + tile.columns) {
                ReduceBlock::StoreRows(t_, storeReady_, output_, 0U, query, tile.key,
                    tile.columns, localRows_, kColumns, score);
            } else {
                StorePrefixRows(score, position, query, tile);
            }
            SetFlag<HardEvent::MTE3_V>(storeFree_[slot]);
            return;
        }
        Sync::AivArriveVecReady(slot);
    }

    __aicore__ inline void FinishBand() {}

    __aicore__ inline void Finish()
    {
        for (uint32_t i = 0U; i < kSlots; ++i) {
            WaitFlag<HardEvent::MTE3_V>(storeFree_[i]);
            pipe_->ReleaseEventID<HardEvent::MTE3_V>(storeFree_[i]);
        }
        pipe_->ReleaseEventID<HardEvent::MTE2_V>(weightsReady_);
        pipe_->ReleaseEventID<HardEvent::V_MTE3>(storeReady_);
    }

private:
    __aicore__ inline void StorePrefixRows(LocalTensor<float> score, int64_t position,
                                          uint32_t query, const Tile &tile)
    {
        SetFlag<HardEvent::V_MTE3>(storeReady_);
        WaitFlag<HardEvent::V_MTE3>(storeReady_);
        for (uint32_t row = 0U; row < localRows_; ++row) {
            const uint32_t visible = TaskPolicy<Residency::Query, Causal>::Visible(t_, position + row);
            if (visible > tile.key) {
                const uint32_t columns = PagedMin(visible - tile.key, tile.columns);
                const DataCopyExtParams params{1U, static_cast<uint32_t>(columns * sizeof(float)),
                    0U, 0U, 0U};
                const uint64_t offset = static_cast<uint64_t>(query + row - t_.batchBegin) *
                    t_.outputStrideToken + tile.key;
                DataCopyPad(output_[offset], score[row * kColumns], params);
            }
        }
    }

    const PagedTilingData &t_;
    TPipe *pipe_;
    GlobalTensor<float> weights_, output_;
    TBuf<TPosition::VECCALC> result_[kSlots];
    TBuf<TPosition::VECCALC> scores_[kSlots];
    TBuf<TPosition::VECCALC> weightBuf_, visibleBuf_;
    TEventID weightsReady_, storeReady_, storeFree_[kSlots];
    uint32_t sequence_ = 0U;
    uint32_t subRow_ = 0U;
    uint32_t resultOffset_ = 0U;
    uint32_t localRows_ = 0U;
    uint32_t weightOffset_ = 0U;
    bool weightsLoaded_ = false;
};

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
    GM_ADDR table, GM_ADDR cu, GM_ADDR output, GM_ADDR ids, GM_ADDR workspace, TPipe *pipe)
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
        SelectionStrategy::Run(output, kv, cu, ids, workspace, t, t.reservedStride0, pipe);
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
    GM_ADDR table, GM_ADDR cu, GM_ADDR output, GM_ADDR ids, GM_ADDR workspace, TPipe *pipe)
{
    RunResidentBatches<Causal, ForceQuery, SelectionStrategy, StridedPagedCacheStrategy::Adapter>(
        tiling, q, weights, key, kv, table, cu, output, ids, workspace, pipe);
}

template <bool Causal, bool ForceQuery = false, class SelectionStrategy = FusedTopKStrategy>
__aicore__ inline void Run(
    const PagedTilingData &tiling, GM_ADDR q, GM_ADDR weights, GM_ADDR key, GM_ADDR kv,
    GM_ADDR table, GM_ADDR cu, GM_ADDR output, GM_ADDR ids, GM_ADDR workspace, TPipe *pipe)
{
    if ASCEND_IS_AIC {
        if (UseStridedPagedKeyCopy(tiling.cacheStridePage, tiling.cacheStrideRegion,
            tiling.summariesPerPage, QkInputDim(tiling), tiling.numPhysicalPages, tiling.seqK)) {
            RunStridedCubeBatches<Causal, ForceQuery, SelectionStrategy>(tiling, q, weights, key,
                kv, table, cu, output, ids, workspace, pipe);
            return;
        }
    }
    RunResidentBatches<Causal, ForceQuery, SelectionStrategy>(tiling, q, weights, key,
        kv, table, cu, output, ids, workspace, pipe);
}
} // namespace IndexerRegionScorePaged::ResidentScore

#endif
