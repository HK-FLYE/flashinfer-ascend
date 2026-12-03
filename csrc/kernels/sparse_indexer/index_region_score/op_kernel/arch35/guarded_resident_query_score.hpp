#ifndef FLASHINFER_IRS_GUARDED_QUERY_RESIDENT_SCORE_HPP
#define FLASHINFER_IRS_GUARDED_QUERY_RESIDENT_SCORE_HPP

#include "block/block_schedule.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"

namespace IndexerRegionScorePaged::GuardedResidentScoreTrial {

using namespace AscendC;
using Sync = RegionScoreSyncPolicy;
using Key = ScalarPagedKeyResidentBringup<false, true>;
using MmadBlock = RegionScoreBlockMmad;
using ReduceBlock = RegionScoreBlockReduceHead;

constexpr uint32_t kHeadCount = PAGED_H;
constexpr uint32_t kRowsPerCube = PAGED_MQ_MAX;
constexpr uint32_t kRowsPerVec = PAGED_QUERIES_PER_AIV_MAX;
constexpr uint32_t kQueryBand = 4U * kRowsPerCube;
constexpr uint32_t kPlanBandMax = 4U * kQueryBand;
constexpr uint32_t kWeightRows = kPlanBandMax / 2U;
constexpr uint32_t kL0Rows = PAGED_M_MAX;
constexpr uint32_t kColumns = PAGED_NR;
constexpr uint32_t kMacroColumns = 512U;
constexpr uint32_t kMinFullMacrosPerPair = 9U;
constexpr uint32_t kDecodeRows = 4U;
constexpr int64_t kDecodeHistory = 131072;
constexpr uint32_t kDecodeRegionSize = 8U;
constexpr uint32_t kDecodeColumns = static_cast<uint32_t>(kDecodeHistory) / kDecodeRegionSize;
constexpr uint32_t kDimension = PAGED_D;
constexpr uint32_t kSlots = PAGED_PIPE_SLOTS;
constexpr uint32_t kWeightPitch = PAGED_H4_WEIGHT_ROW_STRIDE;
constexpr uint32_t kSharedRows = kRowsPerVec * kHeadCount;
static_assert((kSlots * (kQueryBand * kHeadCount + kMacroColumns)) * kDimension <= 512U * 1024U);

struct Band {
    uint32_t firstQuery;
    uint32_t endQuery;
    int64_t firstPosition;
};

struct Tasks {
    struct Coord {
        uint32_t request;
        Band band;
        uint32_t firstMacro;
        uint32_t endMacro;
    };

    struct State {
        const PagedTilingData *tiling;
        __gm__ const int32_t *cu;
        __gm__ const int32_t *kv;
        uint32_t request;
        uint32_t nextQuery;
        uint64_t prefix;
        uint64_t first;
        uint64_t end;
        uint32_t uniformMacros = 0U;
        int64_t uniformPosition = 0;
        uint32_t maxBandRows = 0U;
        uint64_t fullMacroCount = 0U;
    };

    __aicore__ static inline uint32_t Visible(const PagedTilingData &t, int64_t position)
    {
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
            if (t.numRequests == 1U && end - lower > kQueryBand && t.qShardCount != 0U) {
                const uint32_t rowsPerPairGroup = (BatchEnd(t) - t.batchBegin - 1U) / t.qShardCount + 1U;
                bandRows = PagedMin(kPlanBandMax, PagedAlignUp(rowsPerPairGroup, kRowsPerCube));
            }
            band = {begin, begin + PagedMin(bandRows, end - begin),
                static_cast<int64_t>(s.kv[s.request]) - (stop - start) + (begin - lower)};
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

    __aicore__ static inline bool TryOwnShortQ4(const PagedTilingData &t, GM_ADDR cu, GM_ADDR kv,
        uint32_t pair, State &owner)
    {
        constexpr uint32_t maxRequests = kQueryBand / kDecodeRows;
        // Apply prefix indexing to bounded short streams within two Packed-density windows.
        constexpr uint64_t maxRegions = static_cast<uint64_t>(kSlots) *
            kMinFullMacrosPerPair * kMacroColumns;
        if (t.numRequests == 0U || t.numRequests > maxRequests ||
            t.totalTokens != kDecodeRows * t.numRequests || t.batchBegin != 0U ||
            BatchEnd(t) != t.totalTokens || t.usedCubeCores == 0U || t.seqK > maxRegions ||
            t.cacheStridePage <= static_cast<uint64_t>(t.summariesPerPage) * kDimension ||
            t.cacheStrideRegion != kDimension) {
            return false;
        }
        const auto *bounds = reinterpret_cast<__gm__ const int32_t *>(cu);
        const auto *lengths = reinterpret_cast<__gm__ const int32_t *>(kv);
        if (bounds[0] != 0) {
            return false;
        }
        owner = State{&t, bounds, lengths, 0U, 0U, 0U, 0U, 0U};
        const int32_t firstLength = lengths[0];
        const uint32_t firstVisible = Visible(t, static_cast<int64_t>(firstLength) - 1);
        const uint32_t firstMacros = (firstVisible + kMacroColumns - 1U) / kMacroColumns;
        const uint32_t firstFull = firstVisible / kMacroColumns;
        uint64_t total = 0U;
        uint32_t uniformRequests = t.numRequests;
        uint32_t prefixes[maxRequests + 1U];
        for (uint32_t request = 0U; request < t.numRequests; ++request) {
            if (bounds[request + 1U] != static_cast<int32_t>(kDecodeRows * (request + 1U))) {
                return false;
            }
            if (request == 0U) {
                continue;
            }
            const int32_t length = lengths[request];
            if (uniformRequests == t.numRequests && length == firstLength) {
                continue;
            }
            if (uniformRequests == t.numRequests) {
                uniformRequests = request;
                total = static_cast<uint64_t>(firstMacros) * request;
                owner.fullMacroCount = static_cast<uint64_t>(firstFull) * request;
                prefixes[request] = static_cast<uint32_t>(total);
            }
            const uint32_t visible = Visible(t, static_cast<int64_t>(length) - 1);
            total += (visible + kMacroColumns - 1U) / kMacroColumns;
            owner.fullMacroCount += visible / kMacroColumns;
            prefixes[request + 1U] = static_cast<uint32_t>(total);
        }
        if (uniformRequests == t.numRequests) {
            total = static_cast<uint64_t>(firstMacros) * t.numRequests;
            owner.fullMacroCount = static_cast<uint64_t>(firstFull) * t.numRequests;
        }
        owner.first = total * pair / t.usedCubeCores;
        owner.end = total * (pair + 1U) / t.usedCubeCores;
        owner.maxBandRows = kDecodeRows;
        if (uniformRequests == t.numRequests || total == 0U) {
            if (firstMacros != 0U && uniformRequests == t.numRequests) {
                owner.uniformMacros = firstMacros;
                owner.uniformPosition = static_cast<int64_t>(firstLength) - kDecodeRows;
            }
            return true;
        }
        const uint32_t uniformTotal = firstMacros * uniformRequests;
        if (owner.first < uniformTotal) {
            owner.request = static_cast<uint32_t>(owner.first / firstMacros);
            owner.prefix = static_cast<uint64_t>(owner.request) * firstMacros;
        } else {
            owner.request = uniformRequests;
            while (owner.request < t.numRequests && prefixes[owner.request + 1U] <= owner.first) {
                ++owner.request;
            }
            owner.prefix = prefixes[owner.request];
        }
        owner.nextQuery = kDecodeRows * owner.request;
        return true;
    }

    template <bool DirectFast = false>
    __aicore__ static inline State Own(const PagedTilingData &t, GM_ADDR cu, GM_ADDR kv, uint32_t pair)
    {
        if constexpr (DirectFast) {
            State shortOwner;
            if (TryOwnShortQ4(t, cu, kv, pair, shortOwner)) {
                return shortOwner;
            }
        }
        State state{&t, reinterpret_cast<__gm__ const int32_t *>(cu),
            reinterpret_cast<__gm__ const int32_t *>(kv), 0U, 0U, 0U, 0U, 0U};
        const uint32_t batchEnd = BatchEnd(t);
        if (t.numRequests != 0U && t.totalTokens / kDecodeRows == t.numRequests &&
            t.totalTokens % kDecodeRows == 0U && t.batchBegin % kDecodeRows == 0U &&
            batchEnd % kDecodeRows == 0U && batchEnd > t.batchBegin) {
            const uint32_t req0 = t.batchBegin / kDecodeRows;
            const uint32_t req1 = batchEnd / kDecodeRows;
            const int32_t length = state.kv[req0];
            bool uniform = state.cu[req0] == static_cast<int32_t>(t.batchBegin);
            for (uint32_t request = req0; uniform && request < req1; ++request) {
                uniform = state.cu[request + 1U] == static_cast<int32_t>((request + 1U) * kDecodeRows) &&
                          state.kv[request] == length;
            }
            const int64_t position = static_cast<int64_t>(length) - kDecodeRows;
            const uint32_t visible = DirectFast ? Visible(t, position + kDecodeRows - 1U) : 0U;
            const uint32_t macros = DirectFast ? (visible + kMacroColumns - 1U) / kMacroColumns :
                MacroCount(t, {0U, kDecodeRows, position});
            if (uniform && macros != 0U) {
                const uint64_t total = static_cast<uint64_t>(req1 - req0) * macros;
                state.uniformMacros = macros;
                state.uniformPosition = position;
                state.maxBandRows = kDecodeRows;
                state.fullMacroCount = static_cast<uint64_t>(req1 - req0) *
                    ((DirectFast ? visible : Visible(t, position + kDecodeRows - 1U)) / kMacroColumns);
                state.first = total * pair / t.usedCubeCores;
                state.end = total * (pair + 1U) / t.usedCubeCores;
                return state;
            }
        }
        State scan = state;
        Band band;
        uint64_t total = 0U;
        // Each nonempty request fits one band under this bound, so these
        // optional density statistics cannot qualify the Packed path.
        const bool skipDensity = DirectFast && t.totalTokens <= kQueryBand &&
            static_cast<uint64_t>(t.numRequests) * (t.seqK / kMacroColumns) <
                static_cast<uint64_t>(kMinFullMacrosPerPair) * t.usedCubeCores;
        if (t.cacheStridePage > static_cast<uint64_t>(t.summariesPerPage) * kDimension &&
            t.cacheStrideRegion == kDimension) {
            while (NextBand(scan, band)) {
                if constexpr (DirectFast) {
                    const uint32_t visible = Visible(t, band.firstPosition + band.endQuery - band.firstQuery - 1U);
                    total += (visible + kMacroColumns - 1U) / kMacroColumns;
                    if (!skipDensity) {
                        state.maxBandRows = PagedMax(state.maxBandRows, band.endQuery - band.firstQuery);
                        state.fullMacroCount += visible / kMacroColumns;
                    }
                } else {
                    total += MacroCount(t, band);
                    state.maxBandRows = PagedMax(state.maxBandRows, band.endQuery - band.firstQuery);
                    const uint32_t visible = Visible(t, band.firstPosition + band.endQuery - band.firstQuery - 1U);
                    state.fullMacroCount += visible / kMacroColumns;
                }
            }
        } else {
            while (NextBand(scan, band)) {
                total += MacroCount(t, band);
            }
        }
        const uint32_t pairs = t.usedCubeCores;
        state.first = total * pair / pairs;
        state.end = total * (pair + 1U) / pairs;
        return state;
    }

    __aicore__ static inline bool Next(State &s, Coord &work)
    {
        if (s.uniformMacros != 0U) {
            if (s.first >= s.end) {
                return false;
            }
            const uint32_t req = s.tiling->batchBegin / kDecodeRows +
                static_cast<uint32_t>(s.first / s.uniformMacros);
            const uint32_t firstMacro = static_cast<uint32_t>(s.first % s.uniformMacros);
            const uint32_t count = static_cast<uint32_t>(s.end - s.first);
            const uint32_t owned = PagedMin(count, s.uniformMacros - firstMacro);
            work = {req, {kDecodeRows * req, kDecodeRows * (req + 1U), s.uniformPosition},
                firstMacro, firstMacro + owned};
            s.first += owned;
            return true;
        }
        Band band;
        while (s.prefix < s.end && NextBand(s, band)) {
            const uint64_t end = s.prefix + MacroCount(*s.tiling, band);
            const uint64_t firstOwned = s.prefix < s.first ? s.first : s.prefix;
            const uint64_t endOwned = end < s.end ? end : s.end;
            const uint64_t prefix = s.prefix;
            s.prefix = end;
            if (firstOwned < endOwned) {
                work = {s.request, band, static_cast<uint32_t>(firstOwned - prefix),
                    static_cast<uint32_t>(endOwned - prefix)};
                return true;
            }
        }
        return false;
    }
};

__aicore__ inline bool HasCompleteDecodeMacros(const PagedTilingData &t, int64_t position)
{
    return position == kDecodeHistory && t.regionSize == kDecodeRegionSize && t.seqK >= kDecodeColumns;
}

__aicore__ inline bool UsePageDmaMessages(const PagedTilingData &t, const Tasks::State &owner)
{
    return sizeof(QkInputType) == 1U && HasCompleteDecodeMacros(t, owner.uniformPosition) &&
        owner.uniformMacros == kDecodeColumns / kMacroColumns &&
        t.summariesPerPage == 16U && t.pageCols >= 1024U && t.blockTableStrideRequest % 8U == 0U &&
        UseStridedPagedKeyCopy(t.cacheStridePage, t.cacheStrideRegion, t.summariesPerPage,
            QkInputDim(t), t.numPhysicalPages, t.seqK);
}

__aicore__ __attribute__((noinline)) inline void ProducePageDmaMessages(
    const PagedTilingData &t, GM_ADDR table, Tasks::State &owner, TPipe *pipe)
{
    for (uint32_t slot = 0U; slot < kSlots; ++slot) {
        Sync::AivArriveVecReady(slot);
    }
    TBuf<TPosition::VECCALC> tableBuffer;
    pipe->InitBuffer(tableBuffer, 128U);
    auto local = tableBuffer.Get<int32_t>();
    const auto *page = reinterpret_cast<__ubuf__ const int32_t *>(local.GetPhyAddr());
    GlobalTensor<int32_t> meta;
    meta.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(table));
    const auto event = pipe->AllocEventID<HardEvent::MTE2_S>();
    uint32_t sequence = 0U;
    Tasks::Coord work;
    while (Tasks::Next(owner, work)) {
        for (uint32_t macro = work.firstMacro; macro < work.endMacro; ++macro) {
            if (sequence >= kPageDmaDepth) {
                AscendC::CrossCoreWaitFlag<4, PIPE_S>(kPageDmaConsumed);
            }
            auto *msg = PageDmaRing() + (sequence++ % kPageDmaDepth);
            const uint64_t index = static_cast<uint64_t>(work.request) * t.blockTableStrideRequest + macro * 32U;
            DataCopy(local, meta[index], 32U);
            SetFlag<HardEvent::MTE2_S>(event);
            WaitFlag<HardEvent::MTE2_S>(event);
            const int64_t firstDelta = static_cast<int64_t>(page[1]) - page[0];
            if (firstDelta > 0 && static_cast<int64_t>(page[2]) - page[1] == firstDelta) {
                // Let the Cube loader recognize and coalesce a positive affine run.
                msg->count = 0U;
                AscendC::CrossCoreSetFlag<4, PIPE_S>(kPageDmaReady);
                continue;
            }
            uint32_t count = 0U;
            uint32_t i = 0U;
            for (; i < 32U;) {
                const uint32_t current = static_cast<uint32_t>(page[i]);
                if (current >= t.numPhysicalPages) {
                    break;
                }
                const uint32_t next = i + 1U < 32U ? static_cast<uint32_t>(page[i + 1U]) : t.numPhysicalPages;
                const bool paired = next > current && next < t.numPhysicalPages;
                const uint64_t header = static_cast<uint64_t>(current) * t.cacheStridePage |
                    (static_cast<uint64_t>(i) << 40U) | (static_cast<uint64_t>(paired) << 45U);
                msg->packed[count][0] = header;
                msg->packed[count][1] = paired ? static_cast<uint64_t>(next - current) * t.cacheStridePage : 0U;
                ++count;
                i += paired ? 2U : 1U;
            }
            msg->count = i == 32U ? count : 0U;
            AscendC::CrossCoreSetFlag<4, PIPE_S>(kPageDmaReady);
        }
    }
    for (uint32_t i = 0U; i < PagedMin(kPageDmaDepth, sequence); ++i) {
        AscendC::CrossCoreWaitFlag<4, PIPE_S>(kPageDmaConsumed);
    }
    pipe->ReleaseEventID<HardEvent::MTE2_S>(event);
}

using Scheduler = SparseIndexer::Common::Block::BlockScheduler<Tasks>;

struct Tile {
    uint32_t query;
    uint32_t rows;
    uint32_t key;
    uint32_t columns;
};

__aicore__ inline uint32_t Extent(const PagedTilingData &t, const Band &b, uint32_t macro)
{
    const uint32_t firstKey = macro * kMacroColumns;
    const uint32_t visible = Tasks::Visible(t, b.firstPosition + b.endQuery - b.firstQuery - 1U);
    return PagedMin(kMacroColumns, visible - firstKey);
}

template <bool DirectFast = false, class Stage>
__aicore__ inline void VisitBand(const PagedTilingData &t, const Tasks::Coord &work, Stage &stage)
{
    stage.PrepareBand(work);
    if (work.band.endQuery - work.band.firstQuery == kDecodeRows &&
        HasCompleteDecodeMacros(t, work.band.firstPosition) && work.endMacro <= kDecodeColumns / kMacroColumns) {
        const uint32_t q = work.band.firstQuery;
        for (uint32_t macro = work.firstMacro; macro < work.endMacro; ++macro) {
            const uint32_t begin = macro * kMacroColumns;
            stage.BeginMacro(work, macro, kMacroColumns);
            stage.BeginRows(work.band, q, kDecodeRows);
            stage.Step(work.band, Tile{q, kDecodeRows, begin, kColumns});
            stage.Step(work.band, Tile{q, kDecodeRows, begin + kColumns, kColumns});
            stage.Step(work.band, Tile{q, kDecodeRows, begin + 2U * kColumns, kColumns});
            stage.Step(work.band, Tile{q, kDecodeRows, begin + 3U * kColumns, kColumns});
            stage.EndMacro();
        }
        return;
    }
    const uint32_t bandVisible = DirectFast ?
        Tasks::Visible(t, work.band.firstPosition + work.band.endQuery - work.band.firstQuery - 1U) : 0U;
    for (uint32_t macro = work.firstMacro; macro < work.endMacro; ++macro) {
        const uint32_t macroBase = macro * kMacroColumns;
        const uint32_t extent = DirectFast ? PagedMin(kMacroColumns, bandVisible - macroBase) :
            Extent(t, work.band, macro);
        stage.BeginMacro(work, macro, extent);
        for (uint32_t query = work.band.firstQuery; query < work.band.endQuery; query += kRowsPerCube) {
            const uint32_t rows = PagedMin(kRowsPerCube, work.band.endQuery - query);
            const uint32_t visible = DirectFast && work.band.endQuery - work.band.firstQuery <= kRowsPerCube ?
                bandVisible : Tasks::Visible(t,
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
    return tile.rows == kRowsPerCube && tile.columns == kColumns;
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

template <bool BalancedRows = false, bool DirectFast = false>
class CubeStages {
public:
    __aicore__ inline CubeStages(const PagedTilingData &t, TPipe *pipe) : t_(t), pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR q, GM_ADDR k, GM_ADDR table, GM_ADDR cu, bool descriptors)
    {
        SetMMRowMajor();
        query_.SetGlobalBuffer(reinterpret_cast<__gm__ QkInputType *>(q));
        pipe_->InitBuffer(qL1_, kSlots * kQueryBand * kHeadCount * kDimension);
        pipe_->InitBuffer(qL0_, kSlots * kL0Rows * kDimension);
        pipe_->InitBuffer(kL0_, kSlots * kColumns * kDimension);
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
        pageDmaEnabled_ = descriptors;
    }

    __aicore__ inline void PrepareBand(const Tasks::Coord &work)
    {
        if constexpr (DirectFast) {
            bandVisible_ = Tasks::Visible(t_, work.band.firstPosition +
                work.band.endQuery - work.band.firstQuery - 1U);
        }
        IssueQueryPanel(work.band, work.band.firstQuery, 0U);
        PrepareKey(work, work.firstMacro, 0U);
    }

    __aicore__ inline void BeginMacro(const Tasks::Coord &work, uint32_t macro, uint32_t extent)
    {
        keySlot_ = (macro - work.firstMacro) % kSlots;
        lastMacro_ = macro + 1U == work.endMacro;
        if (!lastMacro_) {
            PrepareKey(work, macro + 1U, (keySlot_ + 1U) % kSlots);
        }
        key_.WaitKeyMacroReady(keySlot_);
        keyRows_ = PagedAlignUp(extent, 16U);
        keyBase_ = macro * kMacroColumns;
    }

    __aicore__ inline void BeginRows(const Band &band, uint32_t query, uint32_t)
    {
        const uint32_t base = band.firstQuery + (query - band.firstQuery) / kQueryBand * kQueryBand;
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
        const uint32_t next = base + kQueryBand;
        if (next < band.endQuery) {
            IssueQueryPanel(band, next, 1U - activePanel_);
        } else if (base != band.firstQuery && !lastMacro_) {
            IssueQueryPanel(band, band.firstQuery, 1U - activePanel_);
        }
    }

    __aicore__ inline void Step(const Band &, const Tile &tile)
    {
        const uint32_t slot = sequence_++ % kSlots;
        const uint32_t m = PagedAlignUp(tile.rows * kHeadCount, 16U);
        const uint32_t n = PagedAlignUp(tile.columns, 16U);
        auto a = qL0_.Get<QkInputType>();
        auto bOperand = kL0_.Get<QkInputType>();
        auto c = cL0_.Get<float>();
        WaitFlag<HardEvent::M_MTE1>(operandFree_[slot]);
        const auto &panel = panels_[activePanel_];
        LoadNz(a[slot * kL0Rows * kDimension],
            qL1_.Get<QkInputType>()[activePanel_ * kQueryBand * kHeadCount * kDimension],
            (tile.query - panel.base) * kHeadCount, panel.paddedRows, m);
        LoadNz(bOperand[slot * kColumns * kDimension], key_.GetKeyL1(keySlot_),
            tile.key - keyBase_, keyRows_, n);
        SetFlag<HardEvent::MTE1_M>(operandsReady_);
        WaitFlag<HardEvent::MTE1_M>(operandsReady_);
        WaitFlag<HardEvent::FIX_M>(resultFree_[slot]);
        using Operand = Catlass::Gemm::GemmType<QkInputType, Catlass::layout::RowMajor>;
        using TileMmad = Catlass::Gemm::Tile::TileMmad<Catlass::Arch::Ascend950, Operand, Operand, void>;
        TileMmad{}(c[slot * kL0Rows * kColumns], a[slot * kL0Rows * kDimension],
            bOperand[slot * kColumns * kDimension], m, n, kDimension);
        SetFlag<HardEvent::M_MTE1>(operandFree_[slot]);
        SetFlag<HardEvent::M_FIX>(cubeReady_);
        WaitFlag<HardEvent::M_FIX>(cubeReady_);
        if (BalancedRows && !UseDualFix(tile)) {
            MmadBlock::PublishPartitionedCubeResult<true>(kHeadCount, c, result_[slot].Get<float>(),
                resultFree_[slot], m, n, tile.rows, 1U, slot, tile.query & 1U);
        } else if (tile.rows <= kRowsPerVec) {
            CrossCoreWaitFlag<Sync::kSyncMode, PIPE_FIX>(Sync::kVecToCube + slot);
            FixpipeParamsC310<CO2Layout::ROW_MAJOR> params;
            params.mSize = m;
            params.nSize = n;
            params.srcStride = m;
            params.dstStride = kColumns;
            params.dualDstCtl = 0U;
            params.reluEn = true;
            params.subBlockId = 0U;
            params.params.ndNum = 1U;
            params.params.srcNdStride = 0U;
            params.params.dstNdStride = 0U;
            Fixpipe<float, float, PAGED_FIX_TO_UB_ROW_MAJOR>(
                result_[slot].Get<float>(), c[slot * kL0Rows * kColumns], params);
            CrossCoreSetFlag<Sync::kSyncMode, PIPE_FIX>(Sync::kCubeToVec + slot);
            SetFlag<HardEvent::FIX_M>(resultFree_[slot]);
        } else if (UseDualFix(tile)) {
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
        } else {
            MmadBlock::PublishCubeResult(kHeadCount, c, result_[slot].Get<float>(),
                resultFree_[slot], m, n, tile.rows, tile.columns, slot);
        }
    }

    __aicore__ inline void EndMacro()
    {
        key_.ReleaseKeyMacroSlot(keySlot_);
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
        const uint32_t rows = PagedMin(kQueryBand, band.endQuery - base) * kHeadCount;
        panels_[slot] = {base, PagedAlignUp(rows, 16U)};
        BlockKeyLoader<QkInputType>::CopyRun(
            qL1_.Get<QkInputType>()[slot * kQueryBand * kHeadCount * kDimension],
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

    __aicore__ inline void PrepareKey(const Tasks::Coord &work, uint32_t macro, uint32_t slot)
    {
        const uint32_t count = DirectFast ?
            PagedMin(kMacroColumns, bandVisible_ - macro * kMacroColumns) :
            Extent(t_, work.band, macro);
        key_.PrepareKeyMacroToL1(work.request, macro * kMacroColumns, count, slot,
            PagedAlignUp(count, 16U), pageDmaEnabled_ ? &pageDmaSequence_ : nullptr);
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
    Key key_;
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
    uint32_t pageDmaSequence_ = 0U;
    uint32_t bandVisible_ = 0U;
    bool pageDmaEnabled_ = false;
};

// The empty specialization uses no storage in the legacy Vector stage.
template <bool Enabled>
struct DirectVisibilityCache {};

template <>
struct DirectVisibilityCache<true> {
    uint32_t cachedVisible_ = 0U;
};

template <bool BalancedRows = false>
class VectorStages : private DirectVisibilityCache<BalancedRows> {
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

    __aicore__ inline void PrepareBand(const Tasks::Coord &work)
    {
        const auto &band = work.band;
        if (!BalancedRows && band.endQuery - band.firstQuery <= subRow_) {
            return;
        }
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
            const uint32_t start = BalancedRows ? part.scoreStart : subRow_;
            const uint32_t count = BalancedRows ? part.scoreCount :
                (rows > subRow_ ? PagedMin(kRowsPerVec, rows - subRow_) : 0U);
            if (count != 0U) {
                const uint64_t offset = static_cast<uint64_t>(query + start) * t_.weightStrideToken;
                ReduceBlock::LoadWeightRows(w[weightRow * kWeightPitch], weights_[offset],
                    kHeadCount, count, t_.weightStrideToken);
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

    __aicore__ inline void BeginMacro(const Tasks::Coord &, uint32_t, uint32_t) {}
    __aicore__ inline void EndMacro() {}

    __aicore__ inline void BeginRows(const Band &band, uint32_t query, uint32_t rows)
    {
        if constexpr (BalancedRows) {
            const auto part = PartitionScoreRows(rows, 1U, kHeadCount, GetSubBlockIdx(), query & 1U);
            subRow_ = part.scoreStart;
            localRows_ = part.scoreCount;
            resultOffset_ = 0U;
        } else {
            localRows_ = rows > subRow_ ? PagedMin(kRowsPerVec, rows - subRow_) : 0U;
        }
        weightOffset_ = (query - band.firstQuery) / kRowsPerCube * kRowsPerVec * kWeightPitch;
        if constexpr (BalancedRows) {
            if (localRows_ != 0U) {
                const int64_t position = band.firstPosition + query + subRow_ - band.firstQuery;
                this->cachedVisible_ = Tasks::Visible(t_, position);
            }
        }
    }

    __aicore__ inline void Step(const Band &band, const Tile &tile)
    {
        const uint32_t slot = sequence_++ % kSlots;
        if (!BalancedRows && tile.rows <= kRowsPerVec && subRow_ != 0U) {
            return;
        }
        Sync::AivWaitCubeDone(slot);
        if (localRows_ != 0U) {
            WaitFlag<HardEvent::MTE3_V>(storeFree_[slot]);
            auto score = scores_[slot].Get<float>();
            auto result = result_[slot].Get<float>()[resultOffset_];
            auto weights = weightBuf_.Get<float>()[weightOffset_];
            const uint32_t query = tile.query + subRow_;
            const int64_t position = band.firstPosition + query - band.firstQuery;
            uint32_t minVisible;
            if constexpr (BalancedRows) {
                minVisible = this->cachedVisible_;
            } else {
                minVisible = Tasks::Visible(t_, position);
            }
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
            const uint32_t visible = Tasks::Visible(t_, position + row);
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

namespace SharedDma {

using Key = ScalarPagedKeyResidentBringup<false, true, false, true>;
constexpr bool kDualDecodeReduction = true;

__aicore__ inline uint32_t FullMacroEnd(const PagedTilingData &t, const Tasks::Coord &work)
{
    uint32_t end = work.endMacro;
    if (end > work.firstMacro && Extent(t, work.band, end - 1U) < kMacroColumns) {
        --end;
    }
    return end;
}

__aicore__ inline bool UseGeneralPageDmaMessages(const PagedTilingData &t)
{
    return sizeof(QkInputType) == 1U && QkInputDim(t) == kDimension &&
        t.summariesPerPage == 16U && t.pageCols >= 32U && t.blockTableStrideRequest % 8U == 0U &&
        UseStridedPagedKeyCopy(t.cacheStridePage, t.cacheStrideRegion, t.summariesPerPage,
            QkInputDim(t), t.numPhysicalPages, t.seqK);
}

class PageDmaProducer {
public:
    __aicore__ inline PageDmaProducer(const PagedTilingData &t, TPipe *pipe) : t_(t), pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR table)
    {
        pipe_->InitBuffer(tableBuffer_, 128U);
        meta_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(table));
        pageReady_ = pipe_->AllocEventID<HardEvent::MTE2_S>();
    }

    __aicore__ inline void IssuePageTable(uint32_t request, uint32_t macro, uint32_t ordinal)
    {
        if ((ordinal & 1U) != GetSubBlockIdx()) {
            return;
        }
        pendingOrdinal_ = ordinal;
        pagePending_ = true;
        const uint64_t firstPage = static_cast<uint64_t>(macro) * 32U;
        pendingFallback_ = request >= t_.numRequests || firstPage > t_.pageCols ||
            32U > t_.pageCols - firstPage;
        if (pendingFallback_) {
            return;
        }
        const uint64_t index = static_cast<uint64_t>(request) * t_.blockTableStrideRequest + firstPage;
        DataCopy(tableBuffer_.Get<int32_t>(), meta_[index], 32U);
        SetFlag<HardEvent::MTE2_S>(pageReady_);
    }

    __aicore__ inline void ResolvePageTable()
    {
        if (!pagePending_) {
            return;
        }
        if (!pendingFallback_) {
            WaitFlag<HardEvent::MTE2_S>(pageReady_);
        }
        pagePending_ = false;
        if (produced_ >= kPageDmaDepth / 2U) {
            AscendC::CrossCoreWaitFlag<4, PIPE_S>(kPageDmaConsumed);
        }
        ++produced_;
        auto local = tableBuffer_.Get<int32_t>();
        const auto *page = reinterpret_cast<__ubuf__ const int32_t *>(local.GetPhyAddr());
        auto *msg = PageDmaRing() + pendingOrdinal_ % kPageDmaDepth;
        if (pendingFallback_) {
            msg->count = 0U;
            AscendC::CrossCoreSetFlag<4, PIPE_S>(kPageDmaReady);
            return;
        }
        uint32_t count = 0U;
        uint32_t i = 0U;
        for (; i < 32U;) {
            const uint32_t current = static_cast<uint32_t>(page[i]);
            if (current >= t_.numPhysicalPages) {
                break;
            }
            uint32_t matrices = 1U;
            uint64_t sourceStride = 0U;
            if (i + 1U < 32U) {
                const uint32_t next = static_cast<uint32_t>(page[i + 1U]);
                if (next > current && next < t_.numPhysicalPages) {
                    const uint32_t delta = next - current;
                    sourceStride = static_cast<uint64_t>(delta) * t_.cacheStridePage;
                    matrices = 2U;
                    while (i + matrices < 32U) {
                        const uint32_t following = static_cast<uint32_t>(page[i + matrices]);
                        const uint32_t previous = static_cast<uint32_t>(page[i + matrices - 1U]);
                        if (following >= t_.numPhysicalPages || following <= previous ||
                            following - previous != delta) {
                            break;
                        }
                        ++matrices;
                    }
                }
            }
            const uint64_t header = static_cast<uint64_t>(current) * t_.cacheStridePage |
                (static_cast<uint64_t>(i) << 40U) | (static_cast<uint64_t>(matrices - 1U) << 45U);
            msg->packed[count][0] = header;
            msg->packed[count][1] = sourceStride;
            ++count;
            i += matrices;
        }
        msg->count = i == 32U ? count : 0U;
        AscendC::CrossCoreSetFlag<4, PIPE_S>(kPageDmaReady);
    }

    __aicore__ inline void Produce(uint32_t request, uint32_t macro, uint32_t ordinal)
    {
        IssuePageTable(request, macro, ordinal);
        ResolvePageTable();
    }

    __aicore__ inline void Finish()
    {
        for (uint32_t i = 0U; i < PagedMin(kPageDmaDepth / 2U, produced_); ++i) {
            AscendC::CrossCoreWaitFlag<4, PIPE_S>(kPageDmaConsumed);
        }
        pipe_->ReleaseEventID<HardEvent::MTE2_S>(pageReady_);
    }

private:
    const PagedTilingData &t_;
    TPipe *pipe_;
    TBuf<TPosition::VECCALC> tableBuffer_;
    GlobalTensor<int32_t> meta_;
    TEventID pageReady_;
    uint32_t produced_ = 0U;
    uint32_t pendingOrdinal_ = 0U;
    bool pagePending_ = false;
    bool pendingFallback_ = false;
};

template <uint16_t ROWS = kRowsPerVec>
__simd_vf__ inline void ReduceDualRows(__ubuf__ float *dst, __ubuf__ float *src,
                                      __ubuf__ float *weights)
{
    MicroAPI::MaskReg mask = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
    MicroAPI::RegTensor<float> zero;
    MicroAPI::Duplicate(zero, 0.0F, mask);
    for (uint16_t row = 0; row < ROWS; ++row) {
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

template <bool BalancedRows = false>
class CubeStages {
public:
    __aicore__ inline CubeStages(const PagedTilingData &t, TPipe *pipe) : t_(t), pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR q, GM_ADDR k, GM_ADDR table, GM_ADDR cu, bool pageDmaEnabled)
    {
        SetMMRowMajor();
        query_.SetGlobalBuffer(reinterpret_cast<__gm__ QkInputType *>(q));
        pipe_->InitBuffer(qL1_, kSlots * kQueryBand * kHeadCount * kDimension);
        pipe_->InitBuffer(qL0_, kSlots * kL0Rows * kDimension);
        pipe_->InitBuffer(kL0_, kSlots * kColumns * kDimension);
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
            lookaheadReady_[i] = pipe_->AllocEventID<HardEvent::MTE1_M>();
        }
        operandsReady_ = pipe_->AllocEventID<HardEvent::MTE1_M>();
        cubeReady_ = pipe_->AllocEventID<HardEvent::M_FIX>();
        key_.Init(k, table, cu, &t_, pipe_);
        pageDmaEnabled_ = pageDmaEnabled;
    }

    __aicore__ inline void PrepareBand(const Tasks::Coord &work)
    {
        decodeWork_ = work;
        const uint32_t fullEnd = FullMacroEnd(t_, work);
        descriptorBegin_ = work.firstMacro + 1U;
        descriptorEnd_ = pageDmaEnabled_ && fullEnd - work.firstMacro > 1U ? fullEnd : descriptorBegin_;
        dualDecode_ = kDualDecodeReduction && descriptorEnd_ > descriptorBegin_ &&
            work.band.endQuery - work.band.firstQuery == kDecodeRows;
        decodeLookahead_ = false;
        operandPrefetched_ = false;
        IssueQueryPanel(work.band, work.band.firstQuery, 0U);
        PrepareKey(work, work.firstMacro, 0U);
        preparedMacro_ = work.firstMacro;
    }

    __aicore__ inline void BeginMacro(const Tasks::Coord &work, uint32_t macro, uint32_t extent)
    {
        keySlot_ = (macro - work.firstMacro) % kSlots;
        lastMacro_ = macro + 1U == work.endMacro;
        keyReleased_ = false;
        pendingKeyPrefetch_ = !lastMacro_ && preparedMacro_ < macro + 1U;
        if (pendingKeyPrefetch_ && work.band.endQuery - work.band.firstQuery != kDecodeRows) {
            PrepareKey(work, macro + 1U, (keySlot_ + 1U) % kSlots);
            preparedMacro_ = macro + 1U;
            pendingKeyPrefetch_ = false;
        }
        key_.WaitKeyMacroReady(keySlot_);
        keyRows_ = PagedAlignUp(extent, 16U);
        keyBase_ = macro * kMacroColumns;
    }

    __aicore__ inline void BeginRows(const Band &band, uint32_t query, uint32_t)
    {
        const uint32_t base = band.firstQuery + (query - band.firstQuery) / kQueryBand * kQueryBand;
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
        const uint32_t next = base + kQueryBand;
        if (next < band.endQuery) {
            IssueQueryPanel(band, next, 1U - activePanel_);
        } else if (base != band.firstQuery && !lastMacro_) {
            IssueQueryPanel(band, band.firstQuery, 1U - activePanel_);
        }
    }

    __aicore__ inline void Step(const Band &, const Tile &tile)
    {
        const uint32_t slot = sequence_++ % kSlots;
        const uint32_t m = PagedAlignUp(tile.rows * kHeadCount, 16U);
        const uint32_t n = PagedAlignUp(tile.columns, 16U);
        auto a = qL0_.Get<QkInputType>();
        auto bOperand = kL0_.Get<QkInputType>();
        auto c = cL0_.Get<float>();
        if (decodeLookahead_) {
            if (!operandPrefetched_) {
                PrefetchOperands(tile, slot, keySlot_, keyBase_, keyRows_);
            }
            WaitFlag<HardEvent::MTE1_M>(lookaheadReady_[slot]);
            operandPrefetched_ = false;
        } else {
            WaitFlag<HardEvent::M_MTE1>(operandFree_[slot]);
            const auto &panel = panels_[activePanel_];
            LoadNz(a[slot * kL0Rows * kDimension],
                qL1_.Get<QkInputType>()[activePanel_ * kQueryBand * kHeadCount * kDimension],
                (tile.query - panel.base) * kHeadCount, panel.paddedRows, m);
            LoadNz(bOperand[slot * kColumns * kDimension], key_.GetKeyL1(keySlot_),
                tile.key - keyBase_, keyRows_, n);
            SetFlag<HardEvent::MTE1_M>(operandsReady_);
            WaitFlag<HardEvent::MTE1_M>(operandsReady_);
        }
        WaitFlag<HardEvent::FIX_M>(resultFree_[slot]);
        using Operand = Catlass::Gemm::GemmType<QkInputType, Catlass::layout::RowMajor>;
        using TileMmad = Catlass::Gemm::Tile::TileMmad<Catlass::Arch::Ascend950, Operand, Operand, void>;
        TileMmad{}(c[slot * kL0Rows * kColumns], a[slot * kL0Rows * kDimension],
            bOperand[slot * kColumns * kDimension], m, n, kDimension);
        SetFlag<HardEvent::M_MTE1>(operandFree_[slot]);
        SetFlag<HardEvent::M_FIX>(cubeReady_);
        WaitFlag<HardEvent::M_FIX>(cubeReady_);
        if (BalancedRows && !dualDecode_ && !UseDualFix(tile)) {
            MmadBlock::PublishPartitionedCubeResult<true>(kHeadCount, c, result_[slot].Get<float>(),
                resultFree_[slot], m, n, tile.rows, 1U, slot, tile.query & 1U);
        } else if (tile.rows <= kRowsPerVec && !dualDecode_) {
            CrossCoreWaitFlag<Sync::kSyncMode, PIPE_FIX>(Sync::kVecToCube + slot);
            FixpipeParamsC310<CO2Layout::ROW_MAJOR> params;
            params.mSize = m;
            params.nSize = n;
            params.srcStride = m;
            params.dstStride = kColumns;
            params.dualDstCtl = 0U;
            params.reluEn = true;
            params.subBlockId = 0U;
            params.params.ndNum = 1U;
            params.params.srcNdStride = 0U;
            params.params.dstNdStride = 0U;
            Fixpipe<float, float, PAGED_FIX_TO_UB_ROW_MAJOR>(
                result_[slot].Get<float>(), c[slot * kL0Rows * kColumns], params);
            CrossCoreSetFlag<Sync::kSyncMode, PIPE_FIX>(Sync::kCubeToVec + slot);
            SetFlag<HardEvent::FIX_M>(resultFree_[slot]);
        } else if (dualDecode_ || UseDualFix(tile)) {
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
        } else {
            MmadBlock::PublishCubeResult(kHeadCount, c, result_[slot].Get<float>(),
                resultFree_[slot], m, n, tile.rows, tile.columns, slot);
        }
        if (pendingKeyPrefetch_) {
            const uint32_t nextMacro = keyBase_ / kMacroColumns + 1U;
            PrepareKey(decodeWork_, nextMacro, (keySlot_ + 1U) % kSlots);
            preparedMacro_ = nextMacro;
            pendingKeyPrefetch_ = false;
        }
        if (decodeLookahead_) {
            PrefetchNextTile(tile);
        }
    }

    __aicore__ inline void EndMacro()
    {
        if (!keyReleased_) {
            key_.ReleaseKeyMacroSlot(keySlot_);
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
            pipe_->ReleaseEventID<HardEvent::MTE1_M>(lookaheadReady_[i]);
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

    __aicore__ inline void PrefetchOperands(const Tile &tile, uint32_t slot,
                                            uint32_t keySlot, uint32_t keyBase, uint32_t keyRows)
    {
        WaitFlag<HardEvent::M_MTE1>(operandFree_[slot]);
        const auto &panel = panels_[activePanel_];
        LoadNz(qL0_.Get<QkInputType>()[slot * kL0Rows * kDimension],
            qL1_.Get<QkInputType>()[activePanel_ * kQueryBand * kHeadCount * kDimension],
            (tile.query - panel.base) * kHeadCount, panel.paddedRows,
            PagedAlignUp(tile.rows * kHeadCount, 16U));
        LoadNz(kL0_.Get<QkInputType>()[slot * kColumns * kDimension], key_.GetKeyL1(keySlot),
            tile.key - keyBase, keyRows, kColumns);
        SetFlag<HardEvent::MTE1_M>(lookaheadReady_[slot]);
        operandPrefetched_ = true;
    }

    __aicore__ inline void PrefetchNextTile(const Tile &tile)
    {
        const uint32_t nextKey = tile.key + kColumns;
        const uint32_t slot = sequence_ % kSlots;
        if (nextKey < keyBase_ + kMacroColumns) {
            PrefetchOperands(Tile{tile.query, tile.rows, nextKey, kColumns},
                slot, keySlot_, keyBase_, keyRows_);
            return;
        }

        // All MTE1 reads of the current L1 Key slot have been issued.
        key_.ReleaseKeyMacroSlot(keySlot_);
        keyReleased_ = true;
        if (lastMacro_) {
            return;
        }
        const uint32_t nextKeySlot = (keySlot_ + 1U) % kSlots;
        key_.WaitKeyMacroReady(nextKeySlot);
        PrefetchOperands(Tile{tile.query, tile.rows, nextKey, kColumns},
            slot, nextKeySlot, nextKey, kMacroColumns);

        // Refill the old slot while the next macro's first tile is in flight.
        const uint32_t followingMacro = keyBase_ / kMacroColumns + 2U;
        if (followingMacro < decodeWork_.endMacro) {
            PrepareKey(decodeWork_, followingMacro, keySlot_);
            preparedMacro_ = followingMacro;
        }
    }

    __aicore__ inline void IssueQueryPanel(const Band &band, uint32_t base, uint32_t slot)
    {
        WaitFlag<HardEvent::MTE1_MTE2>(queryFree_[slot]);
        const uint32_t rows = PagedMin(kQueryBand, band.endQuery - base) * kHeadCount;
        panels_[slot] = {base, PagedAlignUp(rows, 16U)};
        BlockKeyLoader<QkInputType>::CopyRun(
            qL1_.Get<QkInputType>()[slot * kQueryBand * kHeadCount * kDimension],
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

    __aicore__ inline void PrepareKey(const Tasks::Coord &work, uint32_t macro, uint32_t slot)
    {
        const uint32_t count = Extent(t_, work.band, macro);
        key_.PrepareKeyMacroToL1(work.request, macro * kMacroColumns, count, slot,
            PagedAlignUp(count, 16U), macro >= descriptorBegin_ && macro < descriptorEnd_ && count == kMacroColumns ?
                &pageDmaSequence_ : nullptr);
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
    Key key_;
    GlobalTensor<QkInputType> query_;
    TBuf<TPosition::A1> qL1_;
    TBuf<TPosition::A2> qL0_;
    TBuf<TPosition::B2> kL0_;
    TBuf<TPosition::CO1> cL0_;
    TBuf<TPosition::VECCALC> result_[kSlots];
    TEventID operandFree_[kSlots];
    TEventID lookaheadReady_[kSlots];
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
    uint32_t pageDmaSequence_ = 0U;
    bool pageDmaEnabled_ = false;
    Tasks::Coord decodeWork_;
    uint32_t preparedMacro_ = 0U;
    bool decodeLookahead_ = false;
    bool operandPrefetched_ = false;
    bool keyReleased_ = false;
    bool dualDecode_ = false;
    bool pendingKeyPrefetch_ = false;
    uint32_t descriptorBegin_ = 0U;
    uint32_t descriptorEnd_ = 0U;
};

template <bool BalancedRows = false>
class VectorStages {
public:
    __aicore__ inline VectorStages(const PagedTilingData &t, TPipe *pipe) : t_(t), pipe_(pipe), pageDma_(t, pipe) {}

    __aicore__ inline void Init(GM_ADDR weights, GM_ADDR output, GM_ADDR table, bool pageDmaEnabled)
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
        pageDmaEnabled_ = pageDmaEnabled;
        if (pageDmaEnabled_) {
            pageDma_.Init(table);
        }
    }

    __aicore__ inline void PrepareBand(const Tasks::Coord &work)
    {
        const uint32_t fullEnd = FullMacroEnd(t_, work);
        pageDmaBegin_ = work.firstMacro + 1U;
        pageDmaEnd_ = pageDmaEnabled_ && fullEnd - work.firstMacro > 1U ? fullEnd : pageDmaBegin_;
        dualDecode_ = kDualDecodeReduction && pageDmaEnd_ > pageDmaBegin_ &&
            work.band.endQuery - work.band.firstQuery == kDecodeRows;
        rowsPerVec_ = dualDecode_ ? kDecodeRows / 2U : kRowsPerVec;
        subRow_ = GetSubBlockIdx() * rowsPerVec_;
        if (pageDmaEnd_ > pageDmaBegin_) {
            bandOrdinal_ = nextBandOrdinal_;
            nextBandOrdinal_ += pageDmaEnd_ - pageDmaBegin_;
            const uint32_t primeEnd = PagedMin(pageDmaEnd_, pageDmaBegin_ + 2U);
            for (uint32_t macro = pageDmaBegin_; macro < primeEnd; ++macro) {
                pageDma_.Produce(work.request, macro, bandOrdinal_ + macro - pageDmaBegin_);
            }
        }
        const auto &band = work.band;
        if (!BalancedRows && band.endQuery - band.firstQuery <= subRow_) {
            return;
        }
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
            const uint32_t start = BalancedRows ? part.scoreStart : subRow_;
            const uint32_t count = BalancedRows ? part.scoreCount :
                (rows > subRow_ ? PagedMin(rowsPerVec_, rows - subRow_) : 0U);
            if (count != 0U) {
                const uint64_t offset = static_cast<uint64_t>(query + start) * t_.weightStrideToken;
                ReduceBlock::LoadWeightRows(w[weightRow * kWeightPitch], weights_[offset],
                    kHeadCount, count, t_.weightStrideToken);
            }
            weightRow += rowsPerVec_;
        }
        SetFlag<HardEvent::MTE2_V>(weightsReady_);
        WaitFlag<HardEvent::MTE2_V>(weightsReady_);
        if (t_.headScale != 1.0F) {
            Muls(w, w, t_.headScale, weightRow * kWeightPitch);
            PipeBarrier<PIPE_V>();
        }
        weightsLoaded_ = true;
    }

    __aicore__ inline void BeginMacro(const Tasks::Coord &work, uint32_t macro, uint32_t)
    {
        pageDmaPending_ = pageDmaEnd_ > pageDmaBegin_ && macro + 3U < pageDmaEnd_;
        if (pageDmaPending_) {
            pageDma_.IssuePageTable(work.request, macro + 3U, bandOrdinal_ + macro + 3U - pageDmaBegin_);
        }
    }
    __aicore__ inline void EndMacro() {
        if (BalancedRows && pageDmaPending_) {
            pageDma_.ResolvePageTable();
            pageDmaPending_ = false;
        }
    }

    __aicore__ inline void BeginRows(const Band &band, uint32_t query, uint32_t rows)
    {
        if constexpr (BalancedRows) {
            const auto part = PartitionScoreRows(rows, 1U, kHeadCount, GetSubBlockIdx(), query & 1U);
            subRow_ = part.scoreStart;
            localRows_ = part.scoreCount;
            resultOffset_ = 0U;
        } else {
            localRows_ = rows > subRow_ ? PagedMin(rowsPerVec_, rows - subRow_) : 0U;
        }
        weightOffset_ = (query - band.firstQuery) / kRowsPerCube * rowsPerVec_ * kWeightPitch;
    }

    __aicore__ inline void Step(const Band &band, const Tile &tile)
    {
        const uint32_t slot = sequence_++ % kSlots;
        if (!BalancedRows && !dualDecode_ && tile.rows <= kRowsPerVec && subRow_ != 0U) {
            if (pageDmaPending_) {
                pageDma_.ResolvePageTable();
                pageDmaPending_ = false;
            }
            return;
        }
        Sync::AivWaitCubeDone(slot);
        if (localRows_ != 0U) {
            WaitFlag<HardEvent::MTE3_V>(storeFree_[slot]);
            auto score = scores_[slot].Get<float>();
            auto result = result_[slot].Get<float>()[resultOffset_];
            auto weights = weightBuf_.Get<float>()[weightOffset_];
            const uint32_t query = tile.query + subRow_;
            const int64_t position = band.firstPosition + query - band.firstQuery;
            const uint32_t minVisible = Tasks::Visible(t_, position);
            if (dualDecode_) {
                asc_vf_call<ReduceDualRows<kDecodeRows / 2U>>(
                    reinterpret_cast<__ubuf__ float *>(score.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ float *>(result.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ float *>(weights.GetPhyAddr()));
            } else if (UseDualFix(tile)) {
                asc_vf_call<ReduceDualRows<>>(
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
            if (pageDmaPending_) {
                pageDma_.ResolvePageTable();
                pageDmaPending_ = false;
            }
            return;
        }
        Sync::AivArriveVecReady(slot);
        if (BalancedRows && pageDmaPending_) {
            pageDma_.ResolvePageTable();
            pageDmaPending_ = false;
        }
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
        if (pageDmaEnabled_) {
            pageDma_.Finish();
        }
    }

private:
    __aicore__ inline void StorePrefixRows(LocalTensor<float> score, int64_t position,
                                          uint32_t query, const Tile &tile)
    {
        SetFlag<HardEvent::V_MTE3>(storeReady_);
        WaitFlag<HardEvent::V_MTE3>(storeReady_);
        for (uint32_t row = 0U; row < localRows_; ++row) {
            const uint32_t visible = Tasks::Visible(t_, position + row);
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
    PageDmaProducer pageDma_;
    bool pageDmaEnabled_ = false;
    uint32_t bandOrdinal_ = 0U;
    uint32_t nextBandOrdinal_ = 0U;
    uint32_t pageDmaBegin_ = 0U;
    uint32_t pageDmaEnd_ = 0U;
    bool pageDmaPending_ = false;
    TBuf<TPosition::VECCALC> result_[kSlots];
    TBuf<TPosition::VECCALC> scores_[kSlots];
    TBuf<TPosition::VECCALC> weightBuf_, visibleBuf_;
    TEventID weightsReady_, storeReady_, storeFree_[kSlots];
    uint32_t sequence_ = 0U;
    uint32_t subRow_ = 0U;
    uint32_t resultOffset_ = 0U;
    uint32_t localRows_ = 0U;
    uint32_t rowsPerVec_ = kRowsPerVec;
    bool dualDecode_ = false;
    uint32_t weightOffset_ = 0U;
    bool weightsLoaded_ = false;
};

template <bool BalancedRows = false>
__aicore__ __attribute__((noinline)) inline void RunSharedCube(
    const PagedTilingData &t, GM_ADDR q, GM_ADDR k, GM_ADDR table,
    GM_ADDR cu, Tasks::State owner, TPipe *pipe)
{
    CubeStages<BalancedRows> stage(t, pipe);
    stage.Init(q, k, table, cu, true);
    Scheduler tasks(owner);
    Tasks::Coord work;
    while (tasks.Next(work)) {
        VisitBand(t, work, stage);
        stage.FinishBand();
    }
    stage.Finish();
}

template <bool BalancedRows = false>
__aicore__ __attribute__((noinline)) inline void RunSharedVector(
    const PagedTilingData &t, GM_ADDR weights, GM_ADDR output, GM_ADDR table,
    Tasks::State owner, TPipe *pipe)
{
    VectorStages<BalancedRows> stage(t, pipe);
    stage.Init(weights, output, table, true);
    Scheduler tasks(owner);
    Tasks::Coord work;
    while (tasks.Next(work)) {
        VisitBand(t, work, stage);
    }
    stage.Finish();
}

} // namespace SharedDma

} // namespace IndexerRegionScorePaged::GuardedResidentScoreTrial

#include "packed_key_score.hpp"

namespace IndexerRegionScorePaged::GuardedResidentScoreTrial {

__aicore__ inline bool UsePackedKeyDma(const PagedTilingData &t, const Tasks::State &owner)
{
    // The measured crossover needs a sustained stream of complete K512
    // macros. Short streams cannot amortize the extra UB-to-L1 stage.
    return owner.maxBandRows == kDecodeRows &&
        static_cast<uint64_t>(t.numRequests) * kDecodeRows == t.totalTokens &&
        t.usedCubeCores != 0U &&
        owner.fullMacroCount >= static_cast<uint64_t>(kMinFullMacrosPerPair) * t.usedCubeCores &&
        t.cacheStridePage >= 16U * kDimension &&
        t.cacheStridePage - 16U * kDimension <= UINT32_MAX;
}

template <bool BalancedRows = false>
__aicore__ inline bool UseSharedDma(const PagedTilingData &t, const Tasks::State &owner)
{
    if constexpr (!BalancedRows) {
        // Model Decode shares page preparation only when the complete-macro
        // workload can amortize its Vector-side descriptor and staging costs.
        if (!UsePackedKeyDma(t, owner)) {
            return false;
        }
    }
    if (!SharedDma::UseGeneralPageDmaMessages(t) || (!BalancedRows && UsePageDmaMessages(t, owner)) ||
        owner.maxBandRows == 0U || owner.maxBandRows > kRowsPerVec || owner.end - owner.first <= 1U) {
        return false;
    }
    if constexpr (BalancedRows) {
        // Use direct metadata handling below one ring plus half a ring per pair.
        // Keep the Q4 decode path and sustained macro streams on their existing route.
        constexpr uint32_t minFullMacrosPerPair = kPageDmaDepth + kPageDmaDepth / 2U;
        if (t.numRequests > 1U && owner.maxBandRows > kDecodeRows &&
            owner.fullMacroCount < static_cast<uint64_t>(minFullMacrosPerPair) * t.usedCubeCores) {
            return false;
        }
    }
    auto scan = owner;
    Tasks::Coord work;
    while (Tasks::Next(scan, work)) {
        if (SharedDma::FullMacroEnd(t, work) - work.firstMacro > 1U) {
            return true;
        }
    }
    return false;
}

template <bool BalancedRows = false>
__aicore__ __attribute__((noinline)) inline void RunResidentCube(
    const PagedTilingData &t, GM_ADDR q, GM_ADDR k, GM_ADDR table,
    GM_ADDR cu, GM_ADDR kv, TPipe *pipe)
{
    auto owner = Tasks::Own<!BalancedRows>(t, cu, kv, GetBlockIdx());
    if (UseSharedDma<BalancedRows>(t, owner)) {
        if (!BalancedRows && UsePackedKeyDma(t, owner)) {
            PackedKeyDma::RunSharedCube<3U, kDecodeRows>(t, q, k, table, cu, owner, pipe);
            return;
        }
        SharedDma::RunSharedCube<BalancedRows>(t, q, k, table, cu, owner, pipe);
        return;
    }
    CubeStages<BalancedRows, true> stage(t, pipe);
    stage.Init(q, k, table, cu, !BalancedRows && UsePageDmaMessages(t, owner));
    Scheduler tasks(owner);
    Tasks::Coord work;
    while (tasks.Next(work)) {
        VisitBand<true>(t, work, stage);
        stage.FinishBand();
    }
    stage.Finish();
}

template <bool BalancedRows = false>
__aicore__ __attribute__((noinline)) inline void RunResidentVector(
    const PagedTilingData &t, GM_ADDR weights, GM_ADDR output, GM_ADDR key, GM_ADDR cu, GM_ADDR kv, GM_ADDR table, TPipe *pipe)
{
    auto owner = Tasks::Own<!BalancedRows>(t, cu, kv, GetBlockIdx() / GetTaskRation());
    if (UseSharedDma<BalancedRows>(t, owner)) {
        if (!BalancedRows && UsePackedKeyDma(t, owner)) {
            PackedKeyDma::RunSharedVector(t, weights, output, table, key, owner, pipe);
            return;
        }
        SharedDma::RunSharedVector<BalancedRows>(t, weights, output, table, owner, pipe);
        return;
    }
    if (!BalancedRows && GetSubBlockIdx() == 1U && UsePageDmaMessages(t, owner)) {
        ProducePageDmaMessages(t, table, owner, pipe);
        return;
    }
    VectorStages<BalancedRows> stage(t, pipe);
    stage.Init(weights, output);
    Scheduler tasks(owner);
    Tasks::Coord work;
    while (tasks.Next(work)) {
        VisitBand<true>(t, work, stage);
    }
    stage.Finish();
}

} // namespace IndexerRegionScorePaged::GuardedResidentScoreTrial

#endif
