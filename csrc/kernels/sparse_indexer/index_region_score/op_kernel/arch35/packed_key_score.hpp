#ifndef FLASHINFER_IRS_PACKED_KEY_SCORE_HPP
#define FLASHINFER_IRS_PACKED_KEY_SCORE_HPP

// Included after the resident scheduler and tile definitions in
// guarded_resident_query_score.hpp. The two AIVs alternate Key preparation
// while retaining independent Score reduction and store queues.

namespace IndexerRegionScorePaged::GuardedResidentScoreTrial::PackedKeyDma {

constexpr bool kDualDecodeReduction = true;

using SharedDma::FullMacroEnd;

constexpr uint32_t kKeyNzRows = 128U;
constexpr uint32_t kKeyNzC0Bytes = 32U;
constexpr uint32_t kKeyNzFragments = kDimension / kKeyNzC0Bytes;
constexpr uint32_t kKeyNzPitch = kKeyNzRows + kKeyNzFragments;
constexpr uint32_t kKeyNzPanelBytes = kKeyNzPitch * kDimension;

__simd_vf__ inline void PackKeyNz128(__ubuf__ uint16_t *dst, __ubuf__ uint16_t *src)
{
    constexpr uint32_t elementsPerBlock = kKeyNzC0Bytes / sizeof(uint16_t);
    constexpr uint32_t elementsPerRow = kDimension / sizeof(uint16_t);
    auto mask = MicroAPI::CreateMask<uint16_t, MicroAPI::MaskPattern::ALL>();
    for (uint32_t row = 0U; row < kKeyNzRows; ++row) {
        MicroAPI::RegTensor<uint16_t> value;
        MicroAPI::LoadAlign<uint16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
            value, src + row * elementsPerRow, 1U, mask);
        MicroAPI::StoreAlign<uint16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
            dst + row * elementsPerBlock, value, kKeyNzPitch, mask);
    }
}

class PageDmaProducer {
public:
    __aicore__ inline PageDmaProducer(const PagedTilingData &t, TPipe *pipe) : t_(t), pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR table, GM_ADDR key, bool splitKey)
    {
        splitKey_ = splitKey;
        if (splitKey_) {
            aivKeyPages_ = t_.numRequests < t_.usedCubeCores ? 8U : 16U;
            const uint32_t aivRows = aivKeyPages_ * 16U;
            pipe_->InitBuffer(keyHalf_, aivRows * kDimension);
            pipe_->InitBuffer(keyNz_, (aivRows / kKeyNzRows) * kKeyNzPanelBytes);
            key_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(key));
            keyHalfReady_ = pipe_->AllocEventID<HardEvent::MTE2_V>();
            keyNzReady_ = pipe_->AllocEventID<HardEvent::V_MTE3>();
            keyHalfFree_ = pipe_->AllocEventID<HardEvent::MTE3_MTE2>();
            SetFlag<HardEvent::MTE3_MTE2>(keyHalfFree_);
            AscendC::CrossCoreWaitFlag<4, PIPE_S>(kSplitKeyAddressesReady);
        }
        pipe_->InitBuffer(tableBuffer_, 128U);
        meta_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(table));
        pageReady_ = pipe_->AllocEventID<HardEvent::MTE2_S>();
    }

    __aicore__ inline void BeginBand(uint32_t firstMacro)
    {
        bandFirstMacro_ = firstMacro;
    }

    __aicore__ inline void IssuePageTable(uint32_t request, uint32_t macro, uint32_t ordinal)
    {
        if ((ordinal & 1U) != GetSubBlockIdx()) {
            return;
        }
        pendingOrdinal_ = ordinal;
        pendingKeySlot_ = (macro - bandFirstMacro_) % 3U;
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
            halfPending_ = splitKey_;
            halfValid_ = false;
            return;
        }
        bool valid = true;
        if (splitKey_) {
            for (uint32_t index = 0U; index < 32U; ++index) {
                valid = valid && static_cast<uint32_t>(page[index]) < t_.numPhysicalPages;
            }
        }
        if (!valid) {
            msg->count = 0U;
            AscendC::CrossCoreSetFlag<4, PIPE_S>(kPageDmaReady);
            halfPending_ = true;
            halfValid_ = false;
            return;
        }
        const uint32_t aicPages = 32U - aivKeyPages_;
        uint32_t count = 0U;
        uint32_t i = 0U;
        for (; i < aicPages;) {
            const uint32_t current = static_cast<uint32_t>(page[i]);
            if (current >= t_.numPhysicalPages) {
                break;
            }
            uint32_t matrices = 1U;
            uint64_t sourceStride = 0U;
            if (i + 1U < aicPages) {
                const uint32_t next = static_cast<uint32_t>(page[i + 1U]);
                if (next > current && next < t_.numPhysicalPages) {
                    const uint32_t delta = next - current;
                    sourceStride = static_cast<uint64_t>(delta) * t_.cacheStridePage;
                    matrices = 2U;
                    while (i + matrices < aicPages) {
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
        msg->count = i == aicPages ? count : 0U;
        AscendC::CrossCoreSetFlag<4, PIPE_S>(kPageDmaReady);
        if (splitKey_) {
            WaitFlag<HardEvent::MTE3_MTE2>(keyHalfFree_);
            auto bytes = keyHalf_.Get<uint8_t>();
            uint32_t index = aicPages;
            while (index < 32U) {
                const uint32_t pageId = static_cast<uint32_t>(page[index]);
                uint32_t run = 1U;
                while (index + run < 32U &&
                       static_cast<uint32_t>(page[index + run]) == pageId + run) {
                    ++run;
                }
                const uint64_t offset = static_cast<uint64_t>(pageId) * t_.cacheStridePage;
                const DataCopyExtParams params{static_cast<uint16_t>(run), 16U * 256U,
                    static_cast<uint32_t>(t_.cacheStridePage - 16U * 256U), 0U, 0U};
                DataCopyPad(bytes[(index - aicPages) * 16U * kDimension], key_[offset], params,
                    DataCopyPadExtParams<uint8_t>{false, 0U, 0U, 0U});
                index += run;
            }
            SetFlag<HardEvent::MTE2_V>(keyHalfReady_);
            halfPending_ = true;
            halfValid_ = true;
        }
    }

    __aicore__ inline void Produce(uint32_t request, uint32_t macro, uint32_t ordinal)
    {
        IssuePageTable(request, macro, ordinal);
        ResolvePageTable();
    }

    __aicore__ inline void FlushKeyHalf()
    {
        if (!halfPending_) {
            return;
        }
        if (halfValid_) {
            constexpr uint32_t ndPanelBytes = kKeyNzRows * kDimension;
            const uint32_t aivRows = aivKeyPages_ * 16U;
            const uint32_t panelCount = aivRows / kKeyNzRows;
            WaitFlag<HardEvent::MTE2_V>(keyHalfReady_);
            auto *nd = reinterpret_cast<__ubuf__ uint16_t *>(keyHalf_.Get<uint16_t>().GetPhyAddr());
            auto *nz = reinterpret_cast<__ubuf__ uint16_t *>(keyNz_.Get<uint16_t>().GetPhyAddr());
            for (uint32_t panel = 0U; panel < panelCount; ++panel) {
                asc_vf_call<PackKeyNz128>(nz + panel * kKeyNzPanelBytes / sizeof(uint16_t),
                    nd + panel * ndPanelBytes / sizeof(uint16_t));
            }
            SetFlag<HardEvent::V_MTE3>(keyNzReady_);
            AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(kSplitKeySlotFree);
            WaitFlag<HardEvent::V_MTE3>(keyNzReady_);
            const uint64_t destination = SplitKeyAddresses()[pendingKeySlot_].value;
            auto *dst = reinterpret_cast<__cbuf__ uint8_t *>(destination + (kMacroColumns - aivRows) * kKeyNzC0Bytes);
            auto *src = reinterpret_cast<__ubuf__ uint8_t *>(nz);
            for (uint32_t panel = 0U; panel < panelCount; ++panel) {
                AscendC::CopyUbufToCbuf(dst + panel * kKeyNzRows * kKeyNzC0Bytes,
                    src + panel * kKeyNzPanelBytes, kKeyNzFragments, kKeyNzRows,
                    kKeyNzPitch - kKeyNzRows, kMacroColumns - kKeyNzRows);
            }
            SetFlag<HardEvent::MTE3_MTE2>(keyHalfFree_);
        } else {
            AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(kSplitKeySlotFree);
        }
        AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(kSplitKeyReady);
        halfPending_ = false;
    }

    __aicore__ inline void Finish()
    {
        FlushKeyHalf();
        if (splitKey_) {
            WaitFlag<HardEvent::MTE3_MTE2>(keyHalfFree_);
            pipe_->ReleaseEventID<HardEvent::MTE2_V>(keyHalfReady_);
            pipe_->ReleaseEventID<HardEvent::V_MTE3>(keyNzReady_);
            pipe_->ReleaseEventID<HardEvent::MTE3_MTE2>(keyHalfFree_);
        }
        for (uint32_t i = 0U; i < PagedMin(kPageDmaDepth / 2U, produced_); ++i) {
            AscendC::CrossCoreWaitFlag<4, PIPE_S>(kPageDmaConsumed);
        }
        pipe_->ReleaseEventID<HardEvent::MTE2_S>(pageReady_);
    }

private:
    const PagedTilingData &t_;
    TPipe *pipe_;
    TBuf<TPosition::VECCALC> tableBuffer_;
    TBuf<TPosition::VECCALC> keyHalf_, keyNz_;
    GlobalTensor<uint8_t> key_;
    TEventID keyHalfReady_, keyNzReady_, keyHalfFree_;
    bool splitKey_ = false;
    uint32_t aivKeyPages_ = 0U;
    uint32_t bandFirstMacro_ = 0U;
    uint32_t pendingKeySlot_ = 0U;
    bool halfPending_ = false;
    bool halfValid_ = false;
    GlobalTensor<int32_t> meta_;
    TEventID pageReady_;
    uint32_t produced_ = 0U;
    uint32_t pendingOrdinal_ = 0U;
    bool pagePending_ = false;
    bool pendingFallback_ = false;
};

template <uint16_t ROWS = kRowsPerVec, uint32_t DST_PITCH = kColumns>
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
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM>(dst + row * DST_PITCH, lo, mask);
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM>(dst + row * DST_PITCH + 64U, hi, mask);
    }
}

template <uint32_t KeySlots, uint32_t QueryPanelTokens>
class CubeStages {
    static_assert(QueryPanelTokens * kHeadCount % 16U == 0U);
    static_assert(kSlots * QueryPanelTokens * kHeadCount * kDimension +
        KeySlots * kPagedKeyL1Bytes <= Catlass::Arch::Ascend950::L1_SIZE);
public:
    __aicore__ inline CubeStages(const PagedTilingData &t, TPipe *pipe) : t_(t), pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR q, GM_ADDR k, GM_ADDR table, GM_ADDR cu, bool pageDmaEnabled)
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
        IssueQueryPanel(work.band, work.band.firstQuery, 0U);
        PrepareKey(work, work.firstMacro, 0U);
        preparedMacro_ = work.firstMacro;
    }

    __aicore__ inline void BeginMacro(const Tasks::Coord &work, uint32_t macro, uint32_t extent)
    {
        keySlot_ = (macro - work.firstMacro) % KeySlots;
        lastMacro_ = macro + 1U == work.endMacro;
        keyReleased_ = false;
        pendingKeyPrefetch_ = !lastMacro_ &&
            preparedMacro_ < PagedMin(work.endMacro - 1U, macro + KeySlots - 1U);
        if constexpr (KeySlots == kSlots) {
            if (pendingKeyPrefetch_ && work.band.endQuery - work.band.firstQuery != kDecodeRows) {
                PrepareKey(work, macro + 1U, (keySlot_ + 1U) % KeySlots);
                preparedMacro_ = macro + 1U;
                pendingKeyPrefetch_ = false;
            }
        }
        key_.WaitKeyMacroReady(keySlot_);
        keyRows_ = PagedAlignUp(extent, 16U);
        keyBase_ = macro * kMacroColumns;
    }

    __aicore__ inline void BeginRows(const Band &band, uint32_t query, uint32_t)
    {
        const uint32_t base = band.firstQuery + (query - band.firstQuery) / QueryPanelTokens * QueryPanelTokens;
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
        const uint32_t next = base + QueryPanelTokens;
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
            qL1_.Get<QkInputType>()[activePanel_ * QueryPanelTokens * kHeadCount * kDimension],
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
        if (tile.rows <= kRowsPerVec && !dualDecode_) {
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
            pendingKeyPrefetch_ = false;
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

    __aicore__ inline void IssueQueryPanel(const Band &band, uint32_t base, uint32_t slot)
    {
        WaitFlag<HardEvent::MTE1_MTE2>(queryFree_[slot]);
        const uint32_t rows = PagedMin(QueryPanelTokens, band.endQuery - base) * kHeadCount;
        panels_[slot] = {base, PagedAlignUp(rows, 16U)};
        BlockKeyLoader<QkInputType>::CopyRun(
            qL1_.Get<QkInputType>()[slot * QueryPanelTokens * kHeadCount * kDimension],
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
    ScalarPagedKeyResidentBringup<false, true, false, true, KeySlots, (KeySlots == 3U)> key_;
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
    bool keyReleased_ = false;
    bool dualDecode_ = false;
    bool pendingKeyPrefetch_ = false;
    uint32_t descriptorBegin_ = 0U;
    uint32_t descriptorEnd_ = 0U;
};

class VectorStages {
public:
    __aicore__ inline VectorStages(const PagedTilingData &t, TPipe *pipe) : t_(t), pipe_(pipe), pageDma_(t, pipe) {}

    __aicore__ inline void Init(GM_ADDR weights, GM_ADDR output, GM_ADDR table, GM_ADDR key,
                                bool pageDmaEnabled, bool splitKey)
    {
        weights_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(weights));
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(output));
        for (uint32_t i = 0U; i < kSlots; ++i) {
            // Match the Cube's UB offsets exactly even when only one sub-block consumes.
            const uint32_t rawHeadRows = splitKey ? kDecodeRows * kHeadCount : kL0Rows;
            pipe_->InitBuffer(result_[i], rawHeadRows * kColumns * sizeof(float));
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
            pageDma_.Init(table, key, splitKey);
        }
    }

    __aicore__ inline void PrepareBand(const Tasks::Coord &work)
    {
        pageDma_.BeginBand(work.firstMacro);
        const uint32_t fullEnd = FullMacroEnd(t_, work);
        pageDmaBegin_ = work.firstMacro + 1U;
        pageDmaEnd_ = pageDmaEnabled_ && fullEnd - work.firstMacro > 1U ? fullEnd : pageDmaBegin_;
        dualDecode_ = kDualDecodeReduction && pageDmaEnd_ > pageDmaBegin_ &&
            work.band.endQuery - work.band.firstQuery == kDecodeRows;
        rowsPerVec_ = dualDecode_ ? kDecodeRows / 2U : kRowsPerVec;
        subRow_ = GetSubBlockIdx() * rowsPerVec_;
        macroFirstQuery_ = work.band.firstQuery + subRow_;
        batchStoreEnd_ = dualDecode_ ? PagedMin(work.endMacro,
            Tasks::Visible(t_, work.band.firstPosition) / kMacroColumns) : work.firstMacro;
        if (pageDmaEnd_ > pageDmaBegin_) {
            bandOrdinal_ = nextBandOrdinal_;
            nextBandOrdinal_ += pageDmaEnd_ - pageDmaBegin_;
            const uint32_t primeEnd = PagedMin(pageDmaEnd_, pageDmaBegin_ + 2U);
            for (uint32_t macro = pageDmaBegin_; macro < primeEnd; ++macro) {
                pageDma_.Produce(work.request, macro, bandOrdinal_ + macro - pageDmaBegin_);
            }
        }
        pageDma_.FlushKeyHalf();
        const auto &band = work.band;
        if (band.endQuery - band.firstQuery <= subRow_) {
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
            if (rows > subRow_) {
                const uint64_t offset = static_cast<uint64_t>(query + subRow_) * t_.weightStrideToken;
                ReduceBlock::LoadWeightRows(w[weightRow * kWeightPitch], weights_[offset],
                    kHeadCount, PagedMin(rowsPerVec_, rows - subRow_), t_.weightStrideToken);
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
            if (pageDmaPending_) {
                pageDma_.ResolvePageTable();
                pageDmaPending_ = false;
            }
            return;
        }
        Sync::AivWaitCubeDone(slot);
        if (localRows_ != 0U) {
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
                asc_vf_call<ReduceDualRows<kDecodeRows / 2U, kMacroColumns>>(
                    reinterpret_cast<__ubuf__ float *>(score.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ float *>(result.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ float *>(weights.GetPhyAddr()));
            } else if (dualDecode_) {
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
            if (!batchStore_) {
                if (minVisible >= tile.key + tile.columns) {
                    ReduceBlock::StoreRows(t_, storeReady_, output_, 0U, query, tile.key,
                        tile.columns, localRows_, kColumns, score);
                } else {
                    StorePrefixRows(score, position, query, tile);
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
    stage.Init(q, k, table, cu, true);
    Scheduler tasks(owner);
    Tasks::Coord work;
    while (tasks.Next(work)) {
        VisitBand(t, work, stage);
        stage.FinishBand();
    }
    stage.Finish();
}

__aicore__ __attribute__((noinline)) inline void RunSharedVector(
    const PagedTilingData &t, GM_ADDR weights, GM_ADDR output, GM_ADDR table, GM_ADDR key,
    Tasks::State owner, TPipe *pipe)
{
    VectorStages stage(t, pipe);
    stage.Init(weights, output, table, key, true, true);
    Scheduler tasks(owner);
    Tasks::Coord work;
    while (tasks.Next(work)) {
        VisitBand(t, work, stage);
    }
    stage.Finish();
}

} // namespace IndexerRegionScorePaged::GuardedResidentScoreTrial::PackedKeyDma

#endif
