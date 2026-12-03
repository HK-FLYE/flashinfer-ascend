// Shared resident work geometry and tile traversal. Each policy keeps its own request cursor.
struct Band {
    uint32_t firstQuery;
    uint32_t endQuery;
    int64_t firstPosition;
};

#if IRS_ADAPTIVE_RESIDENT_WORK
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
#else
struct Tasks {
    struct Coord {
        uint32_t request;
        Band band;
        uint32_t firstMacro;
        uint32_t endMacro;
    };
#endif

    struct State {
        const PagedTilingData *tiling;
        __gm__ const int32_t *cu;
        __gm__ const int32_t *kv;
        uint32_t request;
        uint32_t nextQuery;
        uint64_t prefix;
        uint64_t first;
        uint64_t end;
#if IRS_ADAPTIVE_RESIDENT_WORK
    };

    __aicore__ static inline uint32_t Visible(const PagedTilingData &t, int64_t position)
    {
        if constexpr (!Causal) {
            return t.seqK;
        }
#else
        uint32_t uniformMacros = 0U;
        int64_t uniformPosition = 0;
#if IRS_QUERY_RESIDENT_GUARDED
        uint32_t maxBandRows = 0U;
        uint64_t fullMacroCount = 0U;
#endif
    };

    __aicore__ static inline uint32_t Visible(const PagedTilingData &t, int64_t position)
    {
#endif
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
#if IRS_ADAPTIVE_RESIDENT_WORK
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
#else
            if (t.numRequests == 1U && end - lower > kQueryBand && t.qShardCount != 0U) {
                const uint32_t rowsPerPairGroup = (BatchEnd(t) - t.batchBegin - 1U) / t.qShardCount + 1U;
                bandRows = PagedMin(kPlanBandMax, PagedAlignUp(rowsPerPairGroup, kRowsPerCube));
            }
            band = {begin, begin + PagedMin(bandRows, end - begin),
                static_cast<int64_t>(s.kv[s.request]) - (stop - start) + (begin - lower)};
#endif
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

#if IRS_ADAPTIVE_RESIDENT_WORK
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
#else
#if IRS_QUERY_RESIDENT_GUARDED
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
#else
    __aicore__ static inline State Own(const PagedTilingData &t, GM_ADDR cu, GM_ADDR kv, uint32_t pair)
    {
#endif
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
#if IRS_QUERY_RESIDENT_GUARDED
            const uint32_t visible = DirectFast ? Visible(t, position + kDecodeRows - 1U) : 0U;
            const uint32_t macros = DirectFast ? (visible + kMacroColumns - 1U) / kMacroColumns :
                MacroCount(t, {0U, kDecodeRows, position});
#else
            const uint32_t macros = MacroCount(t, {0U, kDecodeRows, position});
#endif
            if (uniform && macros != 0U) {
                const uint64_t total = static_cast<uint64_t>(req1 - req0) * macros;
                state.uniformMacros = macros;
                state.uniformPosition = position;
#if IRS_QUERY_RESIDENT_GUARDED
                state.maxBandRows = kDecodeRows;
                state.fullMacroCount = static_cast<uint64_t>(req1 - req0) *
                    ((DirectFast ? visible : Visible(t, position + kDecodeRows - 1U)) / kMacroColumns);
#endif
                state.first = total * pair / t.usedCubeCores;
                state.end = total * (pair + 1U) / t.usedCubeCores;
                return state;
            }
        }
        State scan = state;
        Band band;
        uint64_t total = 0U;
#if IRS_QUERY_RESIDENT_GUARDED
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
#else
        while (NextBand(scan, band)) {
            total += MacroCount(t, band);
#endif
#endif
        }
        const uint32_t pairs = t.usedCubeCores;
        state.first = total * pair / pairs;
        state.end = total * (pair + 1U) / pairs;
        return state;
    }

    __aicore__ static inline bool Next(State &s, Coord &work)
    {
#if IRS_ADAPTIVE_RESIDENT_WORK
        Band band;
        while (s.prefix < s.end && NextBand(s, band)) {
            const uint32_t cost = MacroCost(band);
            const uint64_t end = s.prefix + static_cast<uint64_t>(MacroCount(*s.tiling, band)) * cost;
#else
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
#endif
            const uint64_t firstOwned = s.prefix < s.first ? s.first : s.prefix;
            const uint64_t endOwned = end < s.end ? end : s.end;
            const uint64_t prefix = s.prefix;
            s.prefix = end;
            if (firstOwned < endOwned) {
#if IRS_ADAPTIVE_RESIDENT_WORK
                const uint32_t first = static_cast<uint32_t>((firstOwned - prefix + cost - 1U) / cost);
                const uint32_t stop = static_cast<uint32_t>((endOwned - prefix + cost - 1U) / cost);
                if (first < stop) {
                    work = {s.request, band, first, stop};
                    return true;
                }
#else
                work = {s.request, band, static_cast<uint32_t>(firstOwned - prefix),
                    static_cast<uint32_t>(endOwned - prefix)};
                return true;
#endif
            }
        }
        return false;
    }
};

#if IRS_ADAPTIVE_RESIDENT_WORK

#else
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
#endif

struct Tile {
    uint32_t query;
    uint32_t rows;
    uint32_t key;
    uint32_t columns;
};

#if IRS_ADAPTIVE_RESIDENT_WORK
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
#else
__aicore__ inline uint32_t Extent(const PagedTilingData &t, const Band &b, uint32_t macro)
{
    const uint32_t firstKey = macro * kMacroColumns;
    const uint32_t visible = Tasks::Visible(t, b.firstPosition + b.endQuery - b.firstQuery - 1U);
    return PagedMin(kMacroColumns, visible - firstKey);
}

#if IRS_QUERY_RESIDENT_GUARDED
template <bool DirectFast = false, class Stage>
#else
template <class Stage>
#endif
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
#if IRS_QUERY_RESIDENT_GUARDED
    const uint32_t bandVisible = DirectFast ?
        Tasks::Visible(t, work.band.firstPosition + work.band.endQuery - work.band.firstQuery - 1U) : 0U;
    for (uint32_t macro = work.firstMacro; macro < work.endMacro; ++macro) {
        const uint32_t macroBase = macro * kMacroColumns;
        const uint32_t extent = DirectFast ? PagedMin(kMacroColumns, bandVisible - macroBase) :
            Extent(t, work.band, macro);
#else
    for (uint32_t macro = work.firstMacro; macro < work.endMacro; ++macro) {
        const uint32_t macroBase = macro * kMacroColumns;
        const uint32_t extent = Extent(t, work.band, macro);
#endif
        stage.BeginMacro(work, macro, extent);
        for (uint32_t query = work.band.firstQuery; query < work.band.endQuery; query += kRowsPerCube) {
            const uint32_t rows = PagedMin(kRowsPerCube, work.band.endQuery - query);
#if IRS_QUERY_RESIDENT_GUARDED
            const uint32_t visible = DirectFast && work.band.endQuery - work.band.firstQuery <= kRowsPerCube ?
                bandVisible : Tasks::Visible(t,
#else
            const uint32_t visible = Tasks::Visible(t,
#endif
#endif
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
#if IRS_ADAPTIVE_RESIDENT_WORK
    return kQkElementBytes == 1U && tile.rows == kRowsPerCube && tile.columns == kColumns;
}

#else
    return tile.rows == kRowsPerCube && tile.columns == kColumns;
}

#endif
