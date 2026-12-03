// Shared resident Score stages. Direct and adaptive modes retain their operand slots and waits.
#if IRS_ADAPTIVE_RESIDENT_STAGES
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
#else
#if IRS_QUERY_RESIDENT_GUARDED
template <bool BalancedRows = false, bool DirectFast = false>
#else
template <bool BalancedRows = false>
#endif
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
#endif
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
#if IRS_ADAPTIVE_RESIDENT_STAGES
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
#else
        pageDmaEnabled_ = descriptors;
    }

    __aicore__ inline void PrepareBand(const Tasks::Coord &work)
    {
#if IRS_QUERY_RESIDENT_GUARDED
        if constexpr (DirectFast) {
            bandVisible_ = Tasks::Visible(t_, work.band.firstPosition +
                work.band.endQuery - work.band.firstQuery - 1U);
        }
#endif
        IssueQueryPanel(work.band, work.band.firstQuery, 0U);
        PrepareKey(work, work.firstMacro, 0U);
    }

    __aicore__ inline void BeginMacro(const Tasks::Coord &work, uint32_t macro, uint32_t extent)
    {
        keySlot_ = (macro - work.firstMacro) % kSlots;
        lastMacro_ = macro + 1U == work.endMacro;
        if (!lastMacro_) {
            PrepareKey(work, macro + 1U, (keySlot_ + 1U) % kSlots);
#endif
        }
        key_.WaitKeyMacroReady(keySlot_);
        keyRows_ = PagedAlignUp(extent, 16U);
        keyBase_ = macro * kMacroColumns;
    }

    __aicore__ inline void BeginRows(const Band &band, uint32_t query, uint32_t)
    {
#if IRS_ADAPTIVE_RESIDENT_STAGES
        const uint32_t base = band.firstQuery + (query - band.firstQuery) / kQueryRows * kQueryRows;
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
#if IRS_ADAPTIVE_RESIDENT_STAGES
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
        ResidentScoreOps::LoadNz(a[operandSlot * kL0Rows * kDimension],
            qL1_.Get<QkInputType>()[activePanel_ * kQueryRows * kHeadCount * kDimension],
            (tile.query - panel.base) * kHeadCount, panel.paddedRows, m);
        ResidentScoreOps::LoadNz(bOperand[operandSlot * kColumns * kDimension], key_.GetKeyL1(keySlot_),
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
#else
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
        ResidentScoreOps::LoadNz(a[slot * kL0Rows * kDimension],
            qL1_.Get<QkInputType>()[activePanel_ * kQueryBand * kHeadCount * kDimension],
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
#if IRS_QUERY_RESIDENT_GUARDED
        if (BalancedRows && !UseDualFix(tile)) {
            MmadBlock::PublishPartitionedCubeResult<true>(kHeadCount, c, result_[slot].Get<float>(),
                resultFree_[slot], m, n, tile.rows, 1U, slot, tile.query & 1U);
        } else if (tile.rows <= kRowsPerVec) {
#else
        if constexpr (BalancedRows) {
            if (!UseDualFix(tile)) {
                MmadBlock::PublishPartitionedCubeResult(kHeadCount, c, result_[slot].Get<float>(),
                    resultFree_[slot], m, n, tile.rows, 1U, slot, tile.query & 1U);
                return;
            }
        }
        if (tile.rows <= kRowsPerVec) {
#endif
            ResidentScoreOps::PublishScore<Sync, false>(result_[slot].Get<float>(),
                c[slot * kL0Rows * kColumns], resultFree_[slot], m, n, slot);
        } else if (UseDualFix(tile)) {
#endif
            ResidentScoreOps::PublishScore<Sync, true>(result_[slot].Get<float>(),
                c[slot * kL0Rows * kColumns], resultFree_[slot], m, n, slot);
#if IRS_ADAPTIVE_RESIDENT_STAGES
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
#else
        } else {
            MmadBlock::PublishCubeResult(kHeadCount, c, result_[slot].Get<float>(),
                resultFree_[slot], m, n, tile.rows, tile.columns, slot);
        }
    }

    __aicore__ inline void EndMacro()
    {
        key_.ReleaseKeyMacroSlot(keySlot_);
#endif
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
#if IRS_ADAPTIVE_RESIDENT_STAGES
        const uint32_t rows = PagedMin(kQueryRows, band.endQuery - base) * kHeadCount;
        panels_[slot] = {base, PagedAlignUp(rows, 16U)};
        BlockKeyLoader<QkInputType>::CopyRun(
            qL1_.Get<QkInputType>()[slot * kQueryRows * kHeadCount * kDimension],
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

#if IRS_ADAPTIVE_RESIDENT_STAGES
    __aicore__ inline void PrepareKey(const WorkCoord &work, uint32_t macro, uint32_t slot)
    {
        const uint32_t count = Extent<Causal>(t_, work.band, macro);
        key_.PrepareKeyMacroToL1(work.request, macro * kMacroColumns, count, slot,
            PagedAlignUp(count, 16U));
    }

    const PagedTilingData &t_;
    TPipe *pipe_;
    KeyAdapter key_;
#else
    __aicore__ inline void PrepareKey(const Tasks::Coord &work, uint32_t macro, uint32_t slot)
    {
#if IRS_QUERY_RESIDENT_GUARDED
        const uint32_t count = DirectFast ?
            PagedMin(kMacroColumns, bandVisible_ - macro * kMacroColumns) :
            Extent(t_, work.band, macro);
#else
        const uint32_t count = Extent(t_, work.band, macro);
#endif
        key_.PrepareKeyMacroToL1(work.request, macro * kMacroColumns, count, slot,
            PagedAlignUp(count, 16U), pageDmaEnabled_ ? &pageDmaSequence_ : nullptr);
    }

    const PagedTilingData &t_;
    TPipe *pipe_;
    Key key_;
#endif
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
#if IRS_ADAPTIVE_RESIDENT_STAGES
};

template <bool Causal>
class VectorStages {
#else
    uint32_t pageDmaSequence_ = 0U;
#if IRS_QUERY_RESIDENT_GUARDED
    uint32_t bandVisible_ = 0U;
#endif
    bool pageDmaEnabled_ = false;
};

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
#if IRS_ADAPTIVE_RESIDENT_STAGES
            if (part.scoreCount != 0U) {
                const uint64_t offset = static_cast<uint64_t>(query + part.scoreStart) * t_.weightStrideToken;
                ReduceBlock::LoadWeightRows(w[weightRow * kWeightPitch], weights_[offset],
                    kHeadCount, part.scoreCount, t_.weightStrideToken);
#else
            const uint32_t start = BalancedRows ? part.scoreStart : subRow_;
            const uint32_t count = BalancedRows ? part.scoreCount :
                (rows > subRow_ ? PagedMin(kRowsPerVec, rows - subRow_) : 0U);
            if (count != 0U) {
                const uint64_t offset = static_cast<uint64_t>(query + start) * t_.weightStrideToken;
                ReduceBlock::LoadWeightRows(w[weightRow * kWeightPitch], weights_[offset],
                    kHeadCount, count, t_.weightStrideToken);
#endif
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
        Sync::AivWaitCubeDone(slot);
        if (localRows_ != 0U) {
            WaitFlag<HardEvent::MTE3_V>(storeFree_[slot]);
            auto score = scores_[slot].Get<float>();
            auto result = result_[slot].Get<float>()[resultOffset_];
            auto weights = weightBuf_.Get<float>()[weightOffset_];
            const uint32_t query = tile.query + subRow_;
            const int64_t position = band.firstPosition + query - band.firstQuery;
#if IRS_ADAPTIVE_RESIDENT_STAGES
            const uint32_t minVisible = TaskPolicy<Residency::Query, Causal>::Visible(t_, position);
#else
#if IRS_QUERY_RESIDENT_GUARDED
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
#if IRS_ADAPTIVE_RESIDENT_STAGES

#endif
