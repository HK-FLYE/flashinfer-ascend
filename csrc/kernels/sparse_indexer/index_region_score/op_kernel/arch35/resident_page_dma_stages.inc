// Common Cube and Vector stages for page DMA. Packed Key keeps its own staging and macro stores.
#if IRS_PACKED_KEY_STAGES
template <uint32_t KeySlots, uint32_t QueryPanelTokens>
class CubeStages {
    static_assert(QueryPanelTokens * kHeadCount % 16U == 0U);
    static_assert(kSlots * QueryPanelTokens * kHeadCount * kDimension +
        KeySlots * kPagedKeyL1Bytes <= Catlass::Arch::Ascend950::L1_SIZE);
public:
    __aicore__ inline CubeStages(const PagedTilingData &t, TPipe *pipe) : t_(t), pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR q, GM_ADDR k, GM_ADDR table, GM_ADDR cu)
    {
        SetMMRowMajor();
        query_.SetGlobalBuffer(reinterpret_cast<__gm__ QkInputType *>(q));
        pipe_->InitBuffer(qL1_, kSlots * QueryPanelTokens * kHeadCount * kDimension);
        pipe_->InitBuffer(qL0_, kSlots * kL0Rows * kDimension);
        pipe_->InitBuffer(kL0_, kSlots * kColumns * kDimension);
        pipe_->InitBuffer(cL0_, kSlots * kL0Rows * kColumns * sizeof(float));
        for (uint32_t i = 0U; i < kSlots; ++i) {
            constexpr uint32_t rawHeadRows = KeySlots > kSlots ? kDecodeRows * kHeadCount : kL0Rows;
            pipe_->InitBuffer(result_[i], rawHeadRows * kColumns * sizeof(float));
            operandFree_[i] = pipe_->AllocEventID<HardEvent::M_MTE1>();
            resultFree_[i] = pipe_->AllocEventID<HardEvent::FIX_M>();
            SetFlag<HardEvent::M_MTE1>(operandFree_[i]);
            SetFlag<HardEvent::FIX_M>(resultFree_[i]);
            queryReady_[i] = pipe_->AllocEventID<HardEvent::MTE2_MTE1>();
            queryFree_[i] = pipe_->AllocEventID<HardEvent::MTE1_MTE2>();
            SetFlag<HardEvent::MTE1_MTE2>(queryFree_[i]);
            lookaheadReady_[i] = pipe_->AllocEventID<HardEvent::MTE1_M>();
#else
template <bool BalancedRows = false>
class CubeStages {
public:
    __aicore__ inline CubeStages(const PagedTilingData &t, TPipe *pipe) : t_(t), pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR q, GM_ADDR k, GM_ADDR table, GM_ADDR cu)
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
            // Retain the event allocation order for operandsReady_.
            reservedMte1Ready_[i] = pipe_->AllocEventID<HardEvent::MTE1_M>();
#endif
        }
        operandsReady_ = pipe_->AllocEventID<HardEvent::MTE1_M>();
        cubeReady_ = pipe_->AllocEventID<HardEvent::M_FIX>();
        key_.Init(k, table, cu, &t_, pipe_);
    }

    __aicore__ inline void PrepareBand(const Tasks::Coord &work)
    {
        decodeWork_ = work;
        const uint32_t fullEnd = FullMacroEnd(t_, work);
        descriptorBegin_ = work.firstMacro + 1U;
        descriptorEnd_ = fullEnd - work.firstMacro > 1U ? fullEnd : descriptorBegin_;
        dualDecode_ = kDualDecodeReduction && descriptorEnd_ > descriptorBegin_ &&
            work.band.endQuery - work.band.firstQuery == kDecodeRows;
        IssueQueryPanel(work.band, work.band.firstQuery, 0U);
        PrepareKey(work, work.firstMacro, 0U);
        preparedMacro_ = work.firstMacro;
    }

    __aicore__ inline void BeginMacro(const Tasks::Coord &work, uint32_t macro, uint32_t extent)
    {
#if IRS_PACKED_KEY_STAGES
        keySlot_ = (macro - work.firstMacro) % KeySlots;
        lastMacro_ = macro + 1U == work.endMacro;
        pendingKeyPrefetch_ = !lastMacro_ &&
            preparedMacro_ < PagedMin(work.endMacro - 1U, macro + KeySlots - 1U);
        if constexpr (KeySlots == kSlots) {
            if (pendingKeyPrefetch_ && work.band.endQuery - work.band.firstQuery != kDecodeRows) {
                PrepareKey(work, macro + 1U, (keySlot_ + 1U) % KeySlots);
                preparedMacro_ = macro + 1U;
                pendingKeyPrefetch_ = false;
            }
#else
        keySlot_ = (macro - work.firstMacro) % kSlots;
        lastMacro_ = macro + 1U == work.endMacro;
        pendingKeyPrefetch_ = !lastMacro_ && preparedMacro_ < macro + 1U;
        if (pendingKeyPrefetch_ && work.band.endQuery - work.band.firstQuery != kDecodeRows) {
            PrepareKey(work, macro + 1U, (keySlot_ + 1U) % kSlots);
            preparedMacro_ = macro + 1U;
            pendingKeyPrefetch_ = false;
#endif
        }
        key_.WaitKeyMacroReady(keySlot_);
        keyRows_ = PagedAlignUp(extent, 16U);
        keyBase_ = macro * kMacroColumns;
    }

    __aicore__ inline void BeginRows(const Band &band, uint32_t query, uint32_t)
    {
#if IRS_PACKED_KEY_STAGES
        const uint32_t base = band.firstQuery + (query - band.firstQuery) / QueryPanelTokens * QueryPanelTokens;
#else
        const uint32_t base = band.firstQuery + (query - band.firstQuery) / kQueryBand * kQueryBand;
#endif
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
#if IRS_PACKED_KEY_STAGES
        const uint32_t next = base + QueryPanelTokens;
#else
        const uint32_t next = base + kQueryBand;
#endif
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
        ResidentScoreOps::LoadNz(a[slot * kL0Rows * kDimension],
#if IRS_PACKED_KEY_STAGES
            qL1_.Get<QkInputType>()[activePanel_ * QueryPanelTokens * kHeadCount * kDimension],
#else
            qL1_.Get<QkInputType>()[activePanel_ * kQueryBand * kHeadCount * kDimension],
#endif
            (tile.query - panel.base) * kHeadCount, panel.paddedRows, m);
        ResidentScoreOps::LoadNz(bOperand[slot * kColumns * kDimension], key_.GetKeyL1(keySlot_),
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
#if IRS_PACKED_KEY_STAGES
        if (tile.rows <= kRowsPerVec && !dualDecode_) {
#else
        if (BalancedRows && !dualDecode_ && !UseDualFix(tile)) {
            MmadBlock::PublishPartitionedCubeResult<true>(kHeadCount, c, result_[slot].Get<float>(),
                resultFree_[slot], m, n, tile.rows, 1U, slot, tile.query & 1U);
        } else if (tile.rows <= kRowsPerVec && !dualDecode_) {
#endif
            ResidentScoreOps::PublishScore<Sync, false>(result_[slot].Get<float>(),
                c[slot * kL0Rows * kColumns], resultFree_[slot], m, n, slot);
        } else if (dualDecode_ || UseDualFix(tile)) {
            ResidentScoreOps::PublishScore<Sync, true>(result_[slot].Get<float>(),
                c[slot * kL0Rows * kColumns], resultFree_[slot], m, n, slot);
        } else {
            MmadBlock::PublishCubeResult(kHeadCount, c, result_[slot].Get<float>(),
                resultFree_[slot], m, n, tile.rows, tile.columns, slot);
        }
        if (pendingKeyPrefetch_) {
#if IRS_PACKED_KEY_STAGES
            const uint32_t macro = keyBase_ / kMacroColumns;
            if constexpr (KeySlots == kSlots) {
                PrepareKey(decodeWork_, macro + 1U, (keySlot_ + 1U) % KeySlots);
                preparedMacro_ = macro + 1U;
            } else {
                const uint32_t lastPrefetch = PagedMin(decodeWork_.endMacro - 1U, macro + KeySlots - 1U);
                for (uint32_t next = preparedMacro_ + 1U; next <= lastPrefetch; ++next) {
                    PrepareKey(decodeWork_, next, (next - decodeWork_.firstMacro) % KeySlots);
                }
                preparedMacro_ = lastPrefetch;
            }
#else
            const uint32_t nextMacro = keyBase_ / kMacroColumns + 1U;
            PrepareKey(decodeWork_, nextMacro, (keySlot_ + 1U) % kSlots);
            preparedMacro_ = nextMacro;
#endif
            pendingKeyPrefetch_ = false;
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
#if IRS_PACKED_KEY_STAGES
            pipe_->ReleaseEventID<HardEvent::MTE1_M>(lookaheadReady_[i]);
#else
            pipe_->ReleaseEventID<HardEvent::MTE1_M>(reservedMte1Ready_[i]);
#endif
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
#if IRS_PACKED_KEY_STAGES
        const uint32_t rows = PagedMin(QueryPanelTokens, band.endQuery - base) * kHeadCount;
        panels_[slot] = {base, PagedAlignUp(rows, 16U)};
        BlockKeyLoader<QkInputType>::CopyRun(
            qL1_.Get<QkInputType>()[slot * QueryPanelTokens * kHeadCount * kDimension],
#else
        const uint32_t rows = PagedMin(kQueryBand, band.endQuery - base) * kHeadCount;
        panels_[slot] = {base, PagedAlignUp(rows, 16U)};
        BlockKeyLoader<QkInputType>::CopyRun(
            qL1_.Get<QkInputType>()[slot * kQueryBand * kHeadCount * kDimension],
#endif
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

    const PagedTilingData &t_;
    TPipe *pipe_;
#if IRS_PACKED_KEY_STAGES
    ScalarPagedKeyResidentBringup<false, true, false, true, KeySlots, (KeySlots == 3U)> key_;
    GlobalTensor<QkInputType> query_;
    TBuf<TPosition::A1> qL1_;
    TBuf<TPosition::A2> qL0_;
    TBuf<TPosition::B2> kL0_;
    TBuf<TPosition::CO1> cL0_;
    TBuf<TPosition::VECCALC> result_[kSlots];
    TEventID operandFree_[kSlots];
    TEventID lookaheadReady_[kSlots];
#else
    Key key_;
    GlobalTensor<QkInputType> query_;
    TBuf<TPosition::A1> qL1_;
    TBuf<TPosition::A2> qL0_;
    TBuf<TPosition::B2> kL0_;
    TBuf<TPosition::CO1> cL0_;
    TBuf<TPosition::VECCALC> result_[kSlots];
    TEventID operandFree_[kSlots];
    TEventID reservedMte1Ready_[kSlots];
#endif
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
    Tasks::Coord decodeWork_;
    uint32_t preparedMacro_ = 0U;
    bool dualDecode_ = false;
    bool pendingKeyPrefetch_ = false;
    uint32_t descriptorBegin_ = 0U;
    uint32_t descriptorEnd_ = 0U;
};

#if IRS_PACKED_KEY_STAGES
class VectorStages {
public:
    __aicore__ inline VectorStages(const PagedTilingData &t, TPipe *pipe) : t_(t), pipe_(pipe), pageDma_(t, pipe) {}

    __aicore__ inline void Init(GM_ADDR weights, GM_ADDR output, GM_ADDR table, GM_ADDR key)
    {
        weights_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(weights));
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(output));
        for (uint32_t i = 0U; i < kSlots; ++i) {
            // Match the Cube's UB offsets exactly even when only one sub-block consumes.
            constexpr uint32_t rawHeadRows = kDecodeRows * kHeadCount;
            pipe_->InitBuffer(result_[i], rawHeadRows * kColumns * sizeof(float));
#else
template <bool BalancedRows = false>
class VectorStages {
public:
    __aicore__ inline VectorStages(const PagedTilingData &t, TPipe *pipe) : t_(t), pipe_(pipe), pageDma_(t, pipe) {}

    __aicore__ inline void Init(GM_ADDR weights, GM_ADDR output, GM_ADDR table)
    {
        weights_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(weights));
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(output));
        for (uint32_t i = 0U; i < kSlots; ++i) {
            // Match the Cube's UB offsets exactly even when only one sub-block consumes.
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
#if IRS_PACKED_KEY_STAGES
        pageDma_.Init(table, key);
    }

    __aicore__ inline void PrepareBand(const Tasks::Coord &work)
    {
        pageDma_.BeginBand(work.firstMacro);
        const uint32_t fullEnd = FullMacroEnd(t_, work);
        pageDmaBegin_ = work.firstMacro + 1U;
        pageDmaEnd_ = fullEnd - work.firstMacro > 1U ? fullEnd : pageDmaBegin_;
        dualDecode_ = kDualDecodeReduction && pageDmaEnd_ > pageDmaBegin_ &&
            work.band.endQuery - work.band.firstQuery == kDecodeRows;
        rowsPerVec_ = dualDecode_ ? kDecodeRows / 2U : kRowsPerVec;
        subRow_ = GetSubBlockIdx() * rowsPerVec_;
        macroFirstQuery_ = work.band.firstQuery + subRow_;
        batchStoreEnd_ = dualDecode_ ? PagedMin(work.endMacro,
            Tasks::Visible(t_, work.band.firstPosition) / kMacroColumns) : work.firstMacro;
#else
        pageDma_.Init(table);
    }

    __aicore__ inline void PrepareBand(const Tasks::Coord &work)
    {
        const uint32_t fullEnd = FullMacroEnd(t_, work);
        pageDmaBegin_ = work.firstMacro + 1U;
        pageDmaEnd_ = fullEnd - work.firstMacro > 1U ? fullEnd : pageDmaBegin_;
        dualDecode_ = kDualDecodeReduction && pageDmaEnd_ > pageDmaBegin_ &&
            work.band.endQuery - work.band.firstQuery == kDecodeRows;
        rowsPerVec_ = dualDecode_ ? kDecodeRows / 2U : kRowsPerVec;
        subRow_ = GetSubBlockIdx() * rowsPerVec_;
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
        if (weightsLoaded_) {
            const auto weightFree = pipe_->FetchEventID(HardEvent::V_MTE2);
            SetFlag<HardEvent::V_MTE2>(weightFree);
            WaitFlag<HardEvent::V_MTE2>(weightFree);
        }
        auto w = weightBuf_.Get<float>();
        uint32_t weightRow = 0U;
        for (uint32_t query = band.firstQuery; query < band.endQuery; query += kRowsPerCube) {
            const uint32_t rows = PagedMin(kRowsPerCube, band.endQuery - query);
#if IRS_PACKED_KEY_STAGES
            if (rows > subRow_) {
                const uint64_t offset = static_cast<uint64_t>(query + subRow_) * t_.weightStrideToken;
                ReduceBlock::LoadWeightRows(w[weightRow * kWeightPitch], weights_[offset],
                    kHeadCount, PagedMin(rowsPerVec_, rows - subRow_), t_.weightStrideToken);
#else
            const auto part = PartitionScoreRows(rows, 1U, kHeadCount, GetSubBlockIdx(), query & 1U);
            const uint32_t start = BalancedRows ? part.scoreStart : subRow_;
            const uint32_t count = BalancedRows ? part.scoreCount :
                (rows > subRow_ ? PagedMin(rowsPerVec_, rows - subRow_) : 0U);
            if (count != 0U) {
                const uint64_t offset = static_cast<uint64_t>(query + start) * t_.weightStrideToken;
                ReduceBlock::LoadWeightRows(w[weightRow * kWeightPitch], weights_[offset],
                    kHeadCount, count, t_.weightStrideToken);
#endif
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
    }

    __aicore__ inline void BeginRows(const Band &band, uint32_t query, uint32_t rows)
    {
        localRows_ = rows > subRow_ ? PagedMin(rowsPerVec_, rows - subRow_) : 0U;
        weightOffset_ = (query - band.firstQuery) / kRowsPerCube * rowsPerVec_ * kWeightPitch;
    }

    __aicore__ inline void Step(const Band &band, const Tile &tile)
    {
        const uint32_t slot = sequence_++ % kSlots;
        if (!dualDecode_ && tile.rows <= kRowsPerVec && subRow_ != 0U) {
#else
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
#endif
            if (pageDmaPending_) {
                pageDma_.ResolvePageTable();
                pageDmaPending_ = false;
            }
            return;
        }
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
            auto weights = weightBuf_.Get<float>()[weightOffset_];
            const uint32_t query = tile.query + subRow_;
            const int64_t position = band.firstPosition + query - band.firstQuery;
            const uint32_t minVisible = Tasks::Visible(t_, position);
            if (batchStore_) {
                asc_vf_call<ResidentScoreOps::ReduceDualRows<kDecodeRows / 2U, kMacroColumns>>(
                    reinterpret_cast<__ubuf__ float *>(score.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ float *>(result.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ float *>(weights.GetPhyAddr()));
            } else if (dualDecode_) {
#else
            WaitFlag<HardEvent::MTE3_V>(storeFree_[slot]);
            auto score = scores_[slot].Get<float>();
            auto result = result_[slot].Get<float>()[resultOffset_];
            auto weights = weightBuf_.Get<float>()[weightOffset_];
            const uint32_t query = tile.query + subRow_;
            const int64_t position = band.firstPosition + query - band.firstQuery;
            const uint32_t minVisible = Tasks::Visible(t_, position);
            if (dualDecode_) {
#endif
                asc_vf_call<ResidentScoreOps::ReduceDualRows<kDecodeRows / 2U>>(
                    reinterpret_cast<__ubuf__ float *>(score.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ float *>(result.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ float *>(weights.GetPhyAddr()));
            } else if (UseDualFix(tile)) {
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
                if (minVisible >= tile.key + tile.columns) {
                    ReduceBlock::StoreRows(t_, storeReady_, output_, 0U, query, tile.key,
                        tile.columns, localRows_, kColumns, score);
                } else {
                    ResidentScoreOps::StorePrefixRows<Tasks>(
                    t_, storeReady_, output_, score, position, query, localRows_, tile);
                }
                SetFlag<HardEvent::MTE3_V>(storeFree_[slot]);
            }
            if (pageDmaPending_) {
                pageDma_.ResolvePageTable();
                pageDmaPending_ = false;
            }
            return;
        }
        Sync::AivArriveVecReady(slot);
#else
            if (minVisible >= tile.key + tile.columns) {
                ReduceBlock::StoreRows(t_, storeReady_, output_, 0U, query, tile.key,
                    tile.columns, localRows_, kColumns, score);
            } else {
                ResidentScoreOps::StorePrefixRows<Tasks>(
                    t_, storeReady_, output_, score, position, query, localRows_, tile);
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
        pageDma_.Finish();
    }

private:
    const PagedTilingData &t_;
    TPipe *pipe_;
    GlobalTensor<float> weights_, output_;
    PageDmaProducer pageDma_;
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
#if IRS_PACKED_KEY_STAGES
    uint32_t localRows_ = 0U;
    uint32_t rowsPerVec_ = kRowsPerVec;
    bool dualDecode_ = false;
    bool batchStore_ = false;
    uint32_t batchStoreEnd_ = 0U;
    uint32_t macroScoreSlot_ = 0U;
    uint32_t macroFirstQuery_ = 0U;
    uint32_t macroKey_ = 0U;
    uint32_t weightOffset_ = 0U;
    bool weightsLoaded_ = false;
};

template <uint32_t KeySlots, uint32_t QueryPanelTokens>
__aicore__ __attribute__((noinline)) inline void RunSharedCube(
    const PagedTilingData &t, GM_ADDR q, GM_ADDR k, GM_ADDR table,
    GM_ADDR cu, Tasks::State owner, TPipe *pipe)
{
    CubeStages<KeySlots, QueryPanelTokens> stage(t, pipe);
#else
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
#endif
    stage.Init(q, k, table, cu);
    Scheduler tasks(owner);
    Tasks::Coord work;
    while (tasks.Next(work)) {
        VisitBand(t, work, stage);
        stage.FinishBand();
    }
    stage.Finish();
}

#if IRS_PACKED_KEY_STAGES
__aicore__ __attribute__((noinline)) inline void RunSharedVector(
    const PagedTilingData &t, GM_ADDR weights, GM_ADDR output, GM_ADDR table, GM_ADDR key,
    Tasks::State owner, TPipe *pipe)
{
    VectorStages stage(t, pipe);
    stage.Init(weights, output, table, key);
#else
template <bool BalancedRows = false>
__aicore__ __attribute__((noinline)) inline void RunSharedVector(
    const PagedTilingData &t, GM_ADDR weights, GM_ADDR output, GM_ADDR table,
    Tasks::State owner, TPipe *pipe)
{
    VectorStages<BalancedRows> stage(t, pipe);
    stage.Init(weights, output, table);
#endif
    Scheduler tasks(owner);
    Tasks::Coord work;
    while (tasks.Next(work)) {
        VisitBand(t, work, stage);
    }
    stage.Finish();
}
