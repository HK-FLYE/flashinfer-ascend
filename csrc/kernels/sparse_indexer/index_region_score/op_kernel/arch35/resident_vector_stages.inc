// Shared resident Vector stage with compile-time page-DMA and Packed extensions.
#if IRS_PAGE_DMA_STAGES
#if !IRS_PACKED_KEY_STAGES
template <bool BalancedRows = false>
#endif
class VectorStages {
#elif IRS_ADAPTIVE_RESIDENT_STAGES
template <bool Causal>
class VectorStages {
#else
#if IRS_QUERY_RESIDENT_GUARDED
// The empty specialization uses no storage in the legacy Vector stage.
template <bool Enabled>
struct DirectVisibilityCache {};

template <>
struct DirectVisibilityCache<true> {
    uint32_t cachedVisible_ = 0U;
};

template <bool BalancedRows = false>
class VectorStages : private DirectVisibilityCache<BalancedRows> {
#else
template <bool BalancedRows = false>
class VectorStages {
#endif
#endif
public:
#if IRS_PAGE_DMA_STAGES
    __aicore__ inline VectorStages(const PagedTilingData &t, TPipe *pipe) : t_(t), pipe_(pipe), pageDma_(t, pipe) {}
#if IRS_PACKED_KEY_STAGES
    __aicore__ inline void Init(GM_ADDR weights, GM_ADDR output, GM_ADDR table, GM_ADDR key)
#else
    __aicore__ inline void Init(GM_ADDR weights, GM_ADDR output, GM_ADDR table)
#endif
#else
    __aicore__ inline VectorStages(const PagedTilingData &t, TPipe *pipe) : t_(t), pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR weights, GM_ADDR output)
#endif
    {
        weights_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(weights));
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(output));
        for (uint32_t i = 0U; i < kSlots; ++i) {
            // Match the Cube's UB offsets exactly even when only one sub-block consumes.
#if IRS_PACKED_KEY_STAGES
            constexpr uint32_t rawHeadRows = kDecodeRows * kHeadCount;
            pipe_->InitBuffer(result_[i], rawHeadRows * kColumns * sizeof(float));
#else
            pipe_->InitBuffer(result_[i], kL0Rows * kColumns * sizeof(float));
#endif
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
#if IRS_PAGE_DMA_STAGES
#if IRS_PACKED_KEY_STAGES
        pageDma_.Init(table, key);
#else
        pageDma_.Init(table);
#endif
#else
        subRow_ = GetSubBlockIdx() * kRowsPerVec;
#endif
    }

#if IRS_PAGE_DMA_STAGES
    __aicore__ inline void PrepareBand(const Tasks::Coord &work)
    {
#if IRS_PACKED_KEY_STAGES
        pageDma_.BeginBand(work.firstMacro);
#endif
        const uint32_t fullEnd = FullMacroEnd(t_, work);
        pageDmaBegin_ = work.firstMacro + 1U;
        pageDmaEnd_ = fullEnd - work.firstMacro > 1U ? fullEnd : pageDmaBegin_;
        dualDecode_ = pageDmaEnd_ > pageDmaBegin_ &&
            work.band.endQuery - work.band.firstQuery == kDecodeRows;
        rowsPerVec_ = dualDecode_ ? kDecodeRows / 2U : kRowsPerVec;
        subRow_ = GetSubBlockIdx() * rowsPerVec_;
#if IRS_PACKED_KEY_STAGES
        macroFirstQuery_ = work.band.firstQuery + subRow_;
        batchStoreEnd_ = dualDecode_ ? PagedMin(work.endMacro,
            Tasks::Visible(t_, work.band.firstPosition) / kMacroColumns) : work.firstMacro;
#endif
        if (pageDmaEnd_ > pageDmaBegin_) {
            bandOrdinal_ = nextBandOrdinal_;
            nextBandOrdinal_ += pageDmaEnd_ - pageDmaBegin_;
            const uint32_t primeEnd = PagedMin(pageDmaEnd_, pageDmaBegin_ + 2U);
            for (uint32_t macro = pageDmaBegin_; macro < primeEnd; ++macro) {
                pageDma_.Produce(work.request, macro, bandOrdinal_ + macro - pageDmaBegin_);
            }
        }
#if IRS_PACKED_KEY_STAGES
        pageDma_.FlushKeyHalf();
        const auto &band = work.band;
        if (band.endQuery - band.firstQuery <= subRow_) {
#else
        const auto &band = work.band;
        if (!BalancedRows && band.endQuery - band.firstQuery <= subRow_) {
#endif
            return;
        }
#else
#if IRS_ADAPTIVE_RESIDENT_STAGES
    __aicore__ inline void PrepareBand(const WorkCoord &work)
    {
        const auto &band = work.band;
#else
    __aicore__ inline void PrepareBand(const Tasks::Coord &work)
    {
        const auto &band = work.band;
        if (!BalancedRows && band.endQuery - band.firstQuery <= subRow_) {
            return;
        }
#endif
#endif
        if (weightsLoaded_) {
            const auto weightFree = pipe_->FetchEventID(HardEvent::V_MTE2);
            SetFlag<HardEvent::V_MTE2>(weightFree);
            WaitFlag<HardEvent::V_MTE2>(weightFree);
        }
        auto w = weightBuf_.Get<float>();
        uint32_t weightRow = 0U;
        for (uint32_t query = band.firstQuery; query < band.endQuery; query += kRowsPerCube) {
            const uint32_t rows = PagedMin(kRowsPerCube, band.endQuery - query);
#if !IRS_PACKED_KEY_STAGES
            const auto part = PartitionScoreRows(rows, 1U, kHeadCount, GetSubBlockIdx(), query & 1U);
#endif
#if IRS_PACKED_KEY_STAGES
            if (rows > subRow_) {
                const uint64_t offset = static_cast<uint64_t>(query + subRow_) * t_.weightStrideToken;
                ReduceBlock::LoadWeightRows(w[weightRow * kWeightPitch], weights_[offset],
                    kHeadCount, PagedMin(rowsPerVec_, rows - subRow_), t_.weightStrideToken);
#elif IRS_ADAPTIVE_RESIDENT_STAGES
            if (part.scoreCount != 0U) {
                const uint64_t offset = static_cast<uint64_t>(query + part.scoreStart) * t_.weightStrideToken;
                ReduceBlock::LoadWeightRows(w[weightRow * kWeightPitch], weights_[offset],
                    kHeadCount, part.scoreCount, t_.weightStrideToken);
#else
            const uint32_t start = BalancedRows ? part.scoreStart : subRow_;
            const uint32_t count = BalancedRows ? part.scoreCount :
#if IRS_PAGE_DMA_STAGES
                (rows > subRow_ ? PagedMin(rowsPerVec_, rows - subRow_) : 0U);
#else
                (rows > subRow_ ? PagedMin(kRowsPerVec, rows - subRow_) : 0U);
#endif
            if (count != 0U) {
                const uint64_t offset = static_cast<uint64_t>(query + start) * t_.weightStrideToken;
                ReduceBlock::LoadWeightRows(w[weightRow * kWeightPitch], weights_[offset],
                    kHeadCount, count, t_.weightStrideToken);
#endif
            }
#if IRS_PAGE_DMA_STAGES
            weightRow += rowsPerVec_;
#else
            weightRow += kRowsPerVec;
#endif
        }
        SetFlag<HardEvent::MTE2_V>(weightsReady_);
        WaitFlag<HardEvent::MTE2_V>(weightsReady_);
        if (t_.headScale != 1.0F) {
            Muls(w, w, t_.headScale, weightRow * kWeightPitch);
            PipeBarrier<PIPE_V>();
        }
        weightsLoaded_ = true;
    }

#if IRS_PAGE_DMA_STAGES
    __aicore__ inline void BeginMacro(const Tasks::Coord &work, uint32_t macro, uint32_t)
    {
        pageDmaPending_ = pageDmaEnd_ > pageDmaBegin_ && macro + 3U < pageDmaEnd_;
        if (pageDmaPending_) {
            pageDma_.IssuePageTable(work.request, macro + 3U, bandOrdinal_ + macro + 3U - pageDmaBegin_);
        }
#if IRS_PACKED_KEY_STAGES
        batchStore_ = macro < batchStoreEnd_;
        if (batchStore_) {
            macroKey_ = macro * kMacroColumns;
            macroScoreSlot_ = (macro - work.firstMacro) % kSlots;
            WaitFlag<HardEvent::MTE3_V>(storeFree_[macroScoreSlot_]);
        }
    }

    __aicore__ inline void EndMacro()
    {
        if (batchStore_) {
            ReduceBlock::StoreRows(t_, storeReady_, output_, 0U, macroFirstQuery_, macroKey_,
                kMacroColumns, kDecodeRows / 2U, kMacroColumns, scores_[macroScoreSlot_].Get<float>());
            SetFlag<HardEvent::MTE3_V>(storeFree_[macroScoreSlot_]);
        }
        pageDma_.FlushKeyHalf();
#else
    }
    __aicore__ inline void EndMacro() {
        if (BalancedRows && pageDmaPending_) {
            pageDma_.ResolvePageTable();
            pageDmaPending_ = false;
        }
#endif
    }

    __aicore__ inline void BeginRows(const Band &band, uint32_t query, uint32_t rows)
    {
#if IRS_PACKED_KEY_STAGES
        localRows_ = rows > subRow_ ? PagedMin(rowsPerVec_, rows - subRow_) : 0U;
#else
        if constexpr (BalancedRows) {
            const auto part = PartitionScoreRows(rows, 1U, kHeadCount, GetSubBlockIdx(), query & 1U);
            subRow_ = part.scoreStart;
            localRows_ = part.scoreCount;
            resultOffset_ = 0U;
        } else {
            localRows_ = rows > subRow_ ? PagedMin(rowsPerVec_, rows - subRow_) : 0U;
        }
#endif
        weightOffset_ = (query - band.firstQuery) / kRowsPerCube * rowsPerVec_ * kWeightPitch;
    }

    __aicore__ inline void Step(const Band &band, const Tile &tile)
    {
        const uint32_t slot = sequence_++ % kSlots;
#if IRS_PACKED_KEY_STAGES
        if (!dualDecode_ && tile.rows <= kRowsPerVec && subRow_ != 0U) {
#else
        if (!BalancedRows && !dualDecode_ && tile.rows <= kRowsPerVec && subRow_ != 0U) {
#endif
            if (pageDmaPending_) {
                pageDma_.ResolvePageTable();
                pageDmaPending_ = false;
            }
            return;
        }
#else
#if IRS_ADAPTIVE_RESIDENT_STAGES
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
#else
    __aicore__ inline void BeginMacro(const Tasks::Coord &, uint32_t, uint32_t) {}
    __aicore__ inline void EndMacro() {}

    __aicore__ inline void BeginRows(const Band &band, uint32_t query, uint32_t rows)
    {
        if constexpr (BalancedRows) {
            const auto part = PartitionScoreRows(rows, 1U, kHeadCount, GetSubBlockIdx(), query & 1U);
            subRow_ = part.scoreStart;
            localRows_ = part.scoreCount;
#if IRS_QUERY_RESIDENT_GUARDED
            resultOffset_ = 0U;
#else
            resultOffset_ = part.ubRowOffset * kColumns;
#endif
        } else {
            localRows_ = rows > subRow_ ? PagedMin(kRowsPerVec, rows - subRow_) : 0U;
        }
        weightOffset_ = (query - band.firstQuery) / kRowsPerCube * kRowsPerVec * kWeightPitch;
#if IRS_QUERY_RESIDENT_GUARDED
        if constexpr (BalancedRows) {
            if (localRows_ != 0U) {
                const int64_t position = band.firstPosition + query + subRow_ - band.firstQuery;
                this->cachedVisible_ = Tasks::Visible(t_, position);
            }
        }
#endif
    }

    __aicore__ inline void Step(const Band &band, const Tile &tile)
    {
        const uint32_t slot = sequence_++ % kSlots;
        if (!BalancedRows && tile.rows <= kRowsPerVec && subRow_ != 0U) {
            return;
        }
#endif
#endif
        Sync::AivWaitCubeDone(slot);
        if (localRows_ != 0U) {
#if IRS_PACKED_KEY_STAGES
            if (!batchStore_) {
                WaitFlag<HardEvent::MTE3_V>(storeFree_[slot]);
            }
            auto score = scores_[batchStore_ ? macroScoreSlot_ : slot].Get<float>();
            if (batchStore_) {
                score = score[tile.key - macroKey_];
            }
            auto result = result_[slot].Get<float>();
#else
            WaitFlag<HardEvent::MTE3_V>(storeFree_[slot]);
            auto score = scores_[slot].Get<float>();
            auto result = result_[slot].Get<float>()[resultOffset_];
#endif
            auto weights = weightBuf_.Get<float>()[weightOffset_];
            const uint32_t query = tile.query + subRow_;
            const int64_t position = band.firstPosition + query - band.firstQuery;
#if IRS_ADAPTIVE_RESIDENT_STAGES
            const uint32_t minVisible = TaskPolicy<Residency::Query, Causal>::Visible(t_, position);
#else
#if !IRS_PAGE_DMA_STAGES && IRS_QUERY_RESIDENT_GUARDED
            uint32_t minVisible;
            if constexpr (BalancedRows) {
                minVisible = this->cachedVisible_;
            } else {
                minVisible = Tasks::Visible(t_, position);
            }
#else
            const uint32_t minVisible = Tasks::Visible(t_, position);
#endif
#endif
#if IRS_PACKED_KEY_STAGES
            if (batchStore_) {
                asc_vf_call<ResidentScoreOps::ReduceDualRows<kDecodeRows / 2U, kMacroColumns>>(
                    reinterpret_cast<__ubuf__ float *>(score.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ float *>(result.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ float *>(weights.GetPhyAddr()));
            } else
#endif
#if IRS_PAGE_DMA_STAGES
            if (dualDecode_) {
                asc_vf_call<ResidentScoreOps::ReduceDualRows<kDecodeRows / 2U>>(
                    reinterpret_cast<__ubuf__ float *>(score.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ float *>(result.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ float *>(weights.GetPhyAddr()));
            } else
#endif
            if (UseDualFix(tile)) {
                asc_vf_call<ResidentScoreOps::ReduceDualRows<kRowsPerVec>>(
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
#if IRS_PACKED_KEY_STAGES
            if (!batchStore_) {
#endif
            if (minVisible >= tile.key + tile.columns) {
                ReduceBlock::StoreRows(t_, storeReady_, output_, 0U, query, tile.key,
                    tile.columns, localRows_, kColumns, score);
            } else {
#if IRS_ADAPTIVE_RESIDENT_STAGES
                ResidentScoreOps::StorePrefixRows<TaskPolicy<Residency::Query, Causal>>(
#else
                ResidentScoreOps::StorePrefixRows<Tasks>(
#endif
                    t_, storeReady_, output_, score, position, query, localRows_, tile);
            }
            SetFlag<HardEvent::MTE3_V>(storeFree_[slot]);
#if IRS_PACKED_KEY_STAGES
            }
#endif
#if IRS_PAGE_DMA_STAGES
            if (pageDmaPending_) {
                pageDma_.ResolvePageTable();
                pageDmaPending_ = false;
            }
#endif
            return;
        }
        Sync::AivArriveVecReady(slot);
#if IRS_PAGE_DMA_STAGES && !IRS_PACKED_KEY_STAGES
        if (BalancedRows && pageDmaPending_) {
            pageDma_.ResolvePageTable();
            pageDmaPending_ = false;
        }
#endif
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
#if IRS_PAGE_DMA_STAGES
        pageDma_.Finish();
#endif
    }

private:
    const PagedTilingData &t_;
    TPipe *pipe_;
    GlobalTensor<float> weights_, output_;
#if IRS_PAGE_DMA_STAGES
    PageDmaProducer pageDma_;
    uint32_t bandOrdinal_ = 0U;
    uint32_t nextBandOrdinal_ = 0U;
    uint32_t pageDmaBegin_ = 0U;
    uint32_t pageDmaEnd_ = 0U;
    bool pageDmaPending_ = false;
#endif
    TBuf<TPosition::VECCALC> result_[kSlots];
    TBuf<TPosition::VECCALC> scores_[kSlots];
    TBuf<TPosition::VECCALC> weightBuf_, visibleBuf_;
    TEventID weightsReady_, storeReady_, storeFree_[kSlots];
    uint32_t sequence_ = 0U;
    uint32_t subRow_ = 0U;
#if !IRS_PACKED_KEY_STAGES
    uint32_t resultOffset_ = 0U;
#endif
    uint32_t localRows_ = 0U;
#if IRS_PAGE_DMA_STAGES
    uint32_t rowsPerVec_ = kRowsPerVec;
    bool dualDecode_ = false;
#endif
#if IRS_PACKED_KEY_STAGES
    bool batchStore_ = false;
    uint32_t batchStoreEnd_ = 0U;
    uint32_t macroScoreSlot_ = 0U;
    uint32_t macroFirstQuery_ = 0U;
    uint32_t macroKey_ = 0U;
#endif
    uint32_t weightOffset_ = 0U;
    bool weightsLoaded_ = false;
};
#if IRS_ADAPTIVE_RESIDENT_STAGES

#endif
