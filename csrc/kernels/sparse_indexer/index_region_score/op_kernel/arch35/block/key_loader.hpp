#ifndef INDEXER_REGION_SCORE_BLOCK_KEY_LOADER_HPP
#define INDEXER_REGION_SCORE_BLOCK_KEY_LOADER_HPP

#include <cstdint>
#include "stage_registry.hpp"
#include "kernel_operator.h"
#include "../../../include/arch35/tiling_data_def.h"
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/gemm/tile/ascend950/copy_gm_to_l1.hpp"

namespace IndexerRegionScorePaged {

using namespace AscendC;

// SDK emits one native kernel variant per query dtype. Q and K share this type.
#ifdef DTYPE_QUERY
using QkInputType = DTYPE_QUERY;
#else
using QkInputType = fp8_e4m3fn_t;
#endif
constexpr uint32_t kQkElementBytes = sizeof(QkInputType);
__aicore__ inline uint32_t QkInputDim(const PagedTilingData &data)
{
    if constexpr (kQkElementBytes == 1U) {
        return 256U;
    }
    return data.proxyDim;
}

constexpr uint32_t kPagedKeyMacro = kQkElementBytes == 1U ? 512U : 256U;
constexpr uint32_t kPagedMaxPagesPerMacro = kPagedKeyMacro; // 页大小 S 至少为 1
constexpr uint32_t kPagedProxyDim = 256U;
constexpr uint32_t kPagedInputC0 = 32U / kQkElementBytes;
// FP8 NZ uses 32 elements per C0; typed paths derive C0 from the element size.
constexpr uint32_t kPagedFp8C0 = 32U;
constexpr uint32_t kPagedNAlignment = 16U;
constexpr uint32_t kPagedKeyL1Bytes = kPagedKeyMacro * kPagedProxyDim * kQkElementBytes;
constexpr uint32_t kPagedKeyL1Slots = 2U;

// 两种适配器共享 L1 双槽与事件生命周期，仅地址准备和请求范围不同。
template <uint32_t KeySlots = kPagedKeyL1Slots>
class KeyResidentAdapterStorage {
protected:
    enum KeySlotState : uint8_t {
        kKeySlotFree = 0U,
        kKeySlotReady = 1U,
        kKeySlotConsumed = 2U,
        // Release 已耗尽最后的空闲许可，该状态不可复用。
        kKeySlotDrained = 3U,
    };

public:
    __aicore__ inline void Release()
    {
        if ASCEND_IS_AIC {
            DrainKeyMacroSlots();
            for (uint32_t slot = 0U; slot < KeySlots; ++slot) {
                pipe_->ReleaseEventID<HardEvent::MTE2_MTE1>(keyReady_[slot]);
                pipe_->ReleaseEventID<HardEvent::MTE1_MTE2>(keyFree_[slot]);
            }
        }
    }

    __aicore__ inline void WaitKeyMacroReady(uint32_t slot)
    {
        if (slot >= KeySlots || keySlotState_[slot] != kKeySlotReady) {
            return;
        }
        WaitFlag<HardEvent::MTE2_MTE1>(keyReady_[slot]);
        keySlotState_[slot] = kKeySlotConsumed;
    }

    __aicore__ inline void ReleaseKeyMacroSlot(uint32_t slot)
    {
        if (slot >= KeySlots || keySlotState_[slot] != kKeySlotConsumed) {
            return;
        }
        SetFlag<HardEvent::MTE1_MTE2>(keyFree_[slot]);
        keySlotState_[slot] = kKeySlotFree;
    }

    __aicore__ inline LocalTensor<QkInputType> GetKeyL1(uint32_t slot) const
    {
        return kL1_[slot];
    }

protected:
    __aicore__ inline void InitKeyMacroSlots()
    {
        if ASCEND_IS_AIC {
            pipe_->InitBuffer(kL1PoolBuf_, KeySlots * kPagedKeyL1Bytes);
            LocalTensor<QkInputType> kL1Pool = kL1PoolBuf_.Get<QkInputType>();
            for (uint32_t slot = 0U; slot < KeySlots; ++slot) {
                kL1_[slot] = kL1Pool[slot * (kPagedKeyL1Bytes / kQkElementBytes)];
                keyReady_[slot] = pipe_->AllocEventID<HardEvent::MTE2_MTE1>();
                keyFree_[slot] = pipe_->AllocEventID<HardEvent::MTE1_MTE2>();
                keySlotState_[slot] = kKeySlotFree;
                // 允许先准备任一双缓冲槽。
                SetFlag<HardEvent::MTE1_MTE2>(keyFree_[slot]);
            }
        }
    }

    __aicore__ inline void DrainKeyMacroSlots()
    {
        for (uint32_t slot = 0U; slot < KeySlots; ++slot) {
            if (keySlotState_[slot] == kKeySlotReady) {
                WaitKeyMacroReady(slot);
            }
            if (keySlotState_[slot] == kKeySlotConsumed) {
                ReleaseKeyMacroSlot(slot);
            }
            if (keySlotState_[slot] == kKeySlotFree) {
                // 每槽初始化一个空闲许可，释放事件前须耗尽最后许可（含未使用槽）。
                WaitFlag<HardEvent::MTE1_MTE2>(keyFree_[slot]);
                keySlotState_[slot] = kKeySlotDrained;
            }
        }
    }

    PagedTilingData tiling_{};
    TPipe *pipe_ = nullptr;
    TBuf<TPosition::A1> kL1PoolBuf_;
    LocalTensor<QkInputType> kL1_[KeySlots];
    TEventID keyReady_[KeySlots];
    TEventID keyFree_[KeySlots];
    KeySlotState keySlotState_[KeySlots];
};

using KeyResidentAdapterBase = KeyResidentAdapterStorage<>;

template <class Element>
struct BlockKeyLoader {
    using Source = Catlass::Gemm::GemmType<Element, Catlass::layout::RowMajor>;
    using Copy = Catlass::Gemm::Tile::CopyGmToL1GMMPTD<Catlass::Arch::Ascend950, Source>;

    CATLASS_DEVICE static void CopyNdMatrices(
        AscendC::LocalTensor<Element> const& destination,
        AscendC::GlobalTensor<Element> const& source,
        uint32_t rows, uint32_t dimension, uint32_t alignedRows,
        uint32_t matrixCount, uint64_t sourceMatrixStride, uint32_t destinationMatrixStride)
    {
        if (sourceMatrixStride <= UINT32_MAX) {
            const auto sourceLayout = Catlass::layout::RowMajor::template MakeLayout<Element>(rows, dimension);
            const auto destinationLayout = Catlass::layout::zN::template MakeLayout<Element>(alignedRows, dimension);
            Copy{}(destination, source, destinationLayout, sourceLayout, matrixCount,
                   static_cast<uint32_t>(sourceMatrixStride), 1U, destinationMatrixStride, alignedRows);
            return;
        }
        AscendC::Nd2NzParams params;
        params.ndNum = matrixCount;
        params.nValue = rows;
        params.dValue = dimension;
        params.srcNdMatrixStride = sourceMatrixStride;
        params.srcDValue = dimension;
        params.dstNzC0Stride = alignedRows;
        params.dstNzNStride = 1U;
        params.dstNzMatrixStride = destinationMatrixStride;
        AscendC::DataCopy(destination, source, params);
    }

    CATLASS_DEVICE static void CopyRun(
        AscendC::LocalTensor<Element> const& destination,
        AscendC::GlobalTensor<Element> const& source,
        uint32_t rows, uint32_t dimension, uint32_t alignedRows)
    {
        CopyNdMatrices(destination, source, rows, dimension, alignedRows, 1U, 0U, 0U);
    }
};

} // namespace IndexerRegionScorePaged

// 版权所有 (c) 2026 华为技术有限公司，遵循 CANN 开源软件许可协议 2.0。
namespace IndexerRegionScorePaged {
using namespace AscendC;

// 连续缓存适配 KeyResidentCompute 所需的 Key 准备接口，计算流程共用。
class ScalarContinuousKeyResidentAdapter final : public KeyResidentAdapterBase {
public:
    __aicore__ inline void Init(GM_ADDR keySummary, GM_ADDR cuSeqLens,
                                const PagedTilingData *tiling, TPipe *pipe)
    {
        tiling_ = *tiling;
        pipe_ = pipe;
        keyGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ QkInputType *>(keySummary));
        if (tiling_.numRequests > 1U) {
            cuSeqLensGm_.SetGlobalBuffer(
                reinterpret_cast<__gm__ int32_t *>(cuSeqLens));
        }
        InitKeyMacroSlots();
    }

    __aicore__ inline uint32_t PrepareKeyMacroToL1(
        uint32_t request, uint32_t kStart, uint32_t kCount,
        uint32_t slot, uint32_t kRowsAlign)
    {
        if (request >= tiling_.numRequests || kCount == 0U || kCount > kPagedKeyMacro ||
            kStart >= tiling_.seqK || kCount > tiling_.seqK - kStart ||
            slot >= kPagedKeyL1Slots || kRowsAlign < kCount ||
            kRowsAlign > kPagedKeyMacro ||
            (kRowsAlign % kPagedNAlignment) != 0U ||
            keySlotState_[slot] != kKeySlotFree) {
            return 0U;
        }
        WaitFlag<HardEvent::MTE1_MTE2>(keyFree_[slot]);
        BlockKeyLoader<QkInputType>::CopyRun(kL1_[slot],
            keyGm_[static_cast<uint64_t>(kStart) * QkInputDim(tiling_)],
            kCount, QkInputDim(tiling_), kRowsAlign);
        SetFlag<HardEvent::MTE2_MTE1>(keyReady_[slot]);
        keySlotState_[slot] = kKeySlotReady;
        return 1U;
    }

    __aicore__ inline bool GetRequestTokenSpan(
        uint32_t request, uint32_t &begin, uint32_t &end) const
    {
        if (request >= tiling_.numRequests) {
            return false;
        }
        if (tiling_.numRequests == 1U) {
            begin = 0U;
            end = tiling_.totalTokens;
            return true;
        }
        const int32_t first = cuSeqLensGm_.GetValue(request);
        const int32_t last = cuSeqLensGm_.GetValue(request + 1U);
        if (first < 0 || last < first ||
            static_cast<uint32_t>(last) > tiling_.totalTokens) {
            return false;
        }
        begin = static_cast<uint32_t>(first);
        end = static_cast<uint32_t>(last);
        return true;
    }

private:

    GlobalTensor<QkInputType> keyGm_;
    GlobalTensor<int32_t> cuSeqLensGm_;
};

} // 命名空间 IndexerRegionScorePaged

namespace IndexerRegionScorePaged {
struct ContinuousCacheStrategy {
    static constexpr bool IS_PAGED = false;
    using Adapter = ScalarContinuousKeyResidentAdapter;

    __aicore__ static inline void InitAdapter(Adapter &adapter, GM_ADDR keySummary,
        GM_ADDR blockTable, GM_ADDR cuSeqLens, const PagedTilingData *tiling, AscendC::TPipe *pipe)
    {
        (void)blockTable;
        adapter.Init(keySummary, cuSeqLens, tiling, pipe);
    }
};

} // 命名空间 IndexerRegionScorePaged

namespace IndexerRegionScore::Block {
template <>
struct StageImplementation<Stage::KeyCache, KeyCachePolicy<KeyCacheKind::Continuous>> {
    using Type = IndexerRegionScorePaged::ContinuousCacheStrategy;
};
} // namespace IndexerRegionScore::Block


// 版权所有 (c) 2026 华为技术有限公司，遵循 CANN 开源软件许可协议 2.0。


// 本文件实现分页缓存的 Key 常驻 Scalar 元数据路径及 GM 到 L1 的 NZ 适配。
namespace IndexerRegionScorePaged {
using namespace AscendC;

__aicore__ inline bool UseStridedPagedKeyCopy(uint64_t pageStride, uint64_t regionStride,
    uint32_t pageRows, uint32_t dimension, uint32_t physicalPages, uint32_t regions)
{
    const uint64_t sourceLimit = (uint64_t{1} << 40U) / sizeof(QkInputType);
    return pageRows > 0U && pageRows <= kPagedKeyMacro / 2U && regions >= 2U * pageRows &&
        regionStride == dimension && pageStride > static_cast<uint64_t>(pageRows) * dimension &&
        physicalPages < sourceLimit / pageStride;
}

// Page-storage gaps are independent of page-table ordering. The compact adapters
// keep their existing scanners; this shared entry handles storage with gaps.
__aicore__ __attribute__((noinline)) inline uint32_t CopyStridedPagedKeyMacro(
    const PagedTilingData &tiling, LocalTensor<QkInputType> destination,
    GlobalTensor<QkInputType> source, GlobalTensor<int32_t> table,
    uint32_t request, uint32_t kStart, uint32_t kCount, uint32_t alignedRows,
    uint32_t slotBytes, bool sourceBounds)
{
    const uint32_t rowsPerPage = tiling.summariesPerPage;
    const uint32_t firstPage = kStart / rowsPerPage;
    const uint32_t firstOffset = kStart % rowsPerPage;
    const uint32_t pageCount = (firstOffset + kCount + rowsPerPage - 1U) / rowsPerPage;
    if (pageCount == 0U || pageCount > kPagedMaxPagesPerMacro ||
        firstPage > tiling.pageCols || pageCount > tiling.pageCols - firstPage) {
        return 0U;
    }
    const uint32_t dimension = QkInputDim(tiling);
    const uint64_t tableBase = static_cast<uint64_t>(request) * tiling.blockTableStrideRequest + firstPage;
    const uint32_t destinationPageStride = rowsPerPage * kPagedInputC0;
    constexpr uint32_t kCachedPages = 256U / sizeof(int32_t);
    int32_t pageIds[kCachedPages];
    const bool fullSlot = firstOffset == 0U && kCount == kPagedKeyMacro &&
        alignedRows == kPagedKeyMacro && kCount % rowsPerPage == 0U &&
        static_cast<uint64_t>(kCount) * dimension * sizeof(QkInputType) == slotBytes;
    const bool cachePages = fullSlot && pageCount <= kCachedPages;
    bool allValid = cachePages;
    bool affine = cachePages && pageCount > 1U;
    int64_t pageDelta = 0;
    if (cachePages) {
        for (uint32_t i = 0U; i < pageCount; ++i) {
            const int32_t page = table.GetValue(tableBase + i);
            pageIds[i] = page;
            allValid = allValid && page >= 0 && static_cast<uint32_t>(page) < tiling.numPhysicalPages;
            if (i > 0U) {
                const int64_t delta = static_cast<int64_t>(page) - pageIds[i - 1U];
                if (i == 1U) {
                    pageDelta = delta;
                }
                affine = affine && delta == pageDelta;
            }
        }
    }
    if (!allValid) {
        InitConstValueParams<uint16_t> clear(1U, static_cast<uint16_t>(slotBytes / 32U), 0U, 0U);
        InitConstValue(destination.template ReinterpretCast<uint16_t>(), clear);
        PipeBarrier<PIPE_MTE2>();
    }
    Nd2NzParams copy;
    copy.ndNum = 1U;
    copy.nValue = rowsPerPage;
    copy.dValue = dimension;
    copy.srcNdMatrixStride = 0U;
    copy.srcDValue = dimension;
    copy.dstNzC0Stride = alignedRows;
    copy.dstNzNStride = 1U;
    copy.dstNzMatrixStride = destinationPageStride;
    if (allValid && affine && pageDelta > 0 && sourceBounds) {
        copy.ndNum = pageCount;
        copy.srcNdMatrixStride = static_cast<uint64_t>(pageDelta) * tiling.cacheStridePage;
        const uint64_t sourceOffset = static_cast<uint64_t>(static_cast<uint32_t>(pageIds[0])) *
            tiling.cacheStridePage;
        DataCopy(destination, source[sourceOffset], copy);
        return 1U;
    }
    if (allValid) {
        uint32_t copies = 0U;
        for (uint32_t i = 0U; i < pageCount;) {
            const uint32_t page = static_cast<uint32_t>(pageIds[i]);
            uint32_t count = 1U;
            copy.srcNdMatrixStride = 0U;
            if (sourceBounds && !affine && i + 1U < pageCount && pageIds[i + 1U] > pageIds[i]) {
                count = 2U;
                const uint32_t delta = static_cast<uint32_t>(pageIds[i + 1U]) - page;
                copy.srcNdMatrixStride = static_cast<uint64_t>(delta) * tiling.cacheStridePage;
            }
            copy.ndNum = count;
            const uint64_t sourceOffset = static_cast<uint64_t>(page) * tiling.cacheStridePage;
            DataCopy(destination[i * destinationPageStride], source[sourceOffset], copy);
            i += count;
            ++copies;
        }
        return copies;
    }
    uint32_t copies = 0U;
    uint32_t pendingIndex = pageCount;
    int32_t pendingPage = 0;
    for (uint32_t i = 0U; i < pageCount;) {
        const int32_t page = pendingIndex == i ? pendingPage :
            (cachePages ? pageIds[i] : table.GetValue(tableBase + i));
        const uint32_t pageRow = i * rowsPerPage;
        const uint32_t logicalRow = pageRow > firstOffset ? pageRow - firstOffset : 0U;
        const uint32_t inPage = i == 0U ? firstOffset : 0U;
        const uint32_t remaining = kCount - logicalRow;
        if (page >= 0 && static_cast<uint32_t>(page) < tiling.numPhysicalPages) {
            const uint64_t sourceOffset = static_cast<uint64_t>(static_cast<uint32_t>(page)) *
                tiling.cacheStridePage + static_cast<uint64_t>(inPage) * tiling.cacheStrideRegion;
            if (sourceBounds && inPage == 0U && i + 1U < pageCount && remaining >= 2U * rowsPerPage) {
                const int32_t next = cachePages ? pageIds[i + 1U] : table.GetValue(tableBase + i + 1U);
                pendingIndex = i + 1U;
                pendingPage = next;
                if (next > page && static_cast<uint32_t>(next) < tiling.numPhysicalPages) {
                    copy.ndNum = 2U;
                    copy.nValue = rowsPerPage;
                    copy.srcNdMatrixStride = static_cast<uint64_t>(static_cast<uint32_t>(next) -
                        static_cast<uint32_t>(page)) * tiling.cacheStridePage;
                    DataCopy(destination[logicalRow * kPagedInputC0], source[sourceOffset], copy);
                    i += 2U;
                    ++copies;
                    continue;
                }
            }
            copy.ndNum = 1U;
            const uint32_t available = rowsPerPage - inPage;
            copy.nValue = available < remaining ? available : remaining;
            copy.srcNdMatrixStride = 0U;
            DataCopy(destination[logicalRow * kPagedInputC0], source[sourceOffset], copy);
        }
        ++i;
        ++copies;
    }
    return copies;
}

struct alignas(32) PageDmaMessage {
    uint64_t packed[32][2];
    uint32_t count;
    uint32_t padding[7];
};
static_assert(sizeof(PageDmaMessage) == 544U);
constexpr uint32_t kPageDmaDepth = 4U;
static_assert(kPageDmaDepth * sizeof(PageDmaMessage) <= 3U * 1024U);
constexpr uint16_t kPageDmaReady = 6U;
constexpr uint16_t kPageDmaConsumed = 7U;
constexpr uint32_t kPageDmaPeerOffset = 16U;
constexpr uint64_t kPageDmaOffsetMask = (uint64_t{1} << 40U) - 1U;
constexpr uint16_t kSplitKeySlotFree = 8U;
constexpr uint16_t kSplitKeyReady = 9U;
constexpr uint16_t kSplitKeyAddressesReady = 12U;
struct alignas(32) SplitKeyAddress {
    uint64_t value;
    uint64_t padding[3];
};
static_assert(kPageDmaDepth * (sizeof(PageDmaMessage) + sizeof(SplitKeyAddress)) <= 3U * 1024U);
__aicore__ inline __ssbuf__ SplitKeyAddress *SplitKeyAddresses()
{
    return reinterpret_cast<__ssbuf__ SplitKeyAddress *>(
        reinterpret_cast<__ssbuf__ uint8_t *>(AscendC::GetSsbufBaseAddr()) +
        kPageDmaDepth * sizeof(PageDmaMessage));
}

__aicore__ inline __ssbuf__ PageDmaMessage *PageDmaRing()
{
    return reinterpret_cast<__ssbuf__ PageDmaMessage *>(AscendC::GetSsbufBaseAddr());
}

template <bool PARTIAL_PAGES, bool PAIR_PAGES = false, bool STRIDED = false, bool SHARED_DMA = false,
          uint32_t KeySlots = kPagedKeyL1Slots, bool SplitKey = false>
class ScalarPagedKeyResidentBringup final : public KeyResidentAdapterStorage<KeySlots> {
    using Base = KeyResidentAdapterStorage<KeySlots>;
    using Base::InitKeyMacroSlots;
    using Base::kKeySlotFree;
    using Base::kKeySlotReady;
    using Base::keyFree_;
    using Base::keyReady_;
    using Base::keySlotState_;
    using Base::kL1_;
    using Base::pipe_;
    using Base::tiling_;

public:
    __aicore__ inline void Init(GM_ADDR pagedKeySummary, GM_ADDR blockTable,
                                GM_ADDR cuSeqLens, const PagedTilingData *tiling,
                                TPipe *pipe)
    {
        tiling_ = *tiling;
        InitPageLayout();
        pipe_ = pipe;
        pagedKeySummaryGm_.SetGlobalBuffer(reinterpret_cast<__gm__ QkInputType *>(pagedKeySummary));
        blockTableGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(blockTable));
        cuSeqLensGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(cuSeqLens));
        if constexpr (sizeof(QkInputType) == 2U || sizeof(QkInputType) == 1U) {
            if (QkInputDim(tiling_) == 256U || !pagesContiguous_) {
                // Launch-invariant source bounds are checked once, not with a divide per macro.
                const uint64_t sourceElementLimit = (uint64_t{1} << 40U) / sizeof(QkInputType);
                affineMaxPageDelta_ = tiling_.cacheStridePage > 0U ?
                    sourceElementLimit / tiling_.cacheStridePage : 0U;
                affineSourceBounds_ = tiling_.cacheStrideRegion == QkInputDim(tiling_) &&
                    tiling_.cacheStridePage >= static_cast<uint64_t>(tiling_.summariesPerPage) *
                        QkInputDim(tiling_) &&
                    tiling_.numPhysicalPages < affineMaxPageDelta_;
            }
        }
        InitKeyMacroSlots();
        if constexpr (SplitKey) {
            for (uint32_t slot = 0U; slot < KeySlots; ++slot) {
                splitPending_[slot] = false;
                SplitKeyAddresses()[slot].value = reinterpret_cast<uint64_t>(kL1_[slot].GetPhyAddr());
            }
            AscendC::CrossCoreSetFlag<4, PIPE_S>(kSplitKeyAddressesReady);
            AscendC::CrossCoreSetFlag<4, PIPE_S>(kSplitKeyAddressesReady + kPageDmaPeerOffset);
        }
    }

    // 此接口将分页 K 宏转换为 Key 常驻 L1 操作数，Cube 路径需等待就绪并在消费后释放槽位。
    __aicore__ inline uint32_t PrepareKeyMacroToL1(uint32_t request, uint32_t kStart,
                                                   uint32_t kCount, uint32_t slot,
                                                   uint32_t kRowsAlign, uint32_t *pageDmaSequence = nullptr)
    {
        if (request >= tiling_.numRequests || kCount == 0U || kCount > kPagedKeyMacro ||
            kStart >= tiling_.seqK || kCount > tiling_.seqK - kStart ||
            slot >= KeySlots || kRowsAlign < kCount ||
            kRowsAlign > kPagedKeyMacro || (kRowsAlign % kPagedNAlignment) != 0U) {
            return 0U;
        }
        if (keySlotState_[slot] != kKeySlotFree) {
            return 0U;
        }
        WaitFlag<HardEvent::MTE1_MTE2>(keyFree_[slot]);
        uint32_t runCount = 0U;
        if constexpr (PAIR_PAGES && sizeof(QkInputType) == 1U) {
            if (pageDmaSequence != nullptr) {
                runCount = CopyPageDmaMessage(slot, *pageDmaSequence, kRowsAlign);
            }
        }
        if (runCount == 0U) {
            runCount = ScanOneMacroPageRuns(request, kStart, kCount, slot, kRowsAlign);
        }
        if (runCount == 0U) {
            // Host Tiling 保证此错误不可达；仍填零 K 宏以免 AIC/AIV 遍历失步并在 C_READY 死锁。
            ZeroKeyL1Slot(slot);
            SetFlag<HardEvent::MTE2_MTE1>(keyReady_[slot]);
            keySlotState_[slot] = kKeySlotReady;
            return 1U;
        }
        SetFlag<HardEvent::MTE2_MTE1>(keyReady_[slot]);
        keySlotState_[slot] = kKeySlotReady;
        return runCount;
    }

    __aicore__ inline void WaitKeyMacroReady(uint32_t slot)
    {
        Base::WaitKeyMacroReady(slot);
        if constexpr (SplitKey) {
            if (splitPending_[slot]) {
                AscendC::CrossCoreWaitFlag<4, PIPE_MTE1>(
                    kSplitKeyReady + splitPeer_[slot] * kPageDmaPeerOffset);
                splitPending_[slot] = false;
            }
        }
    }

    __aicore__ inline bool GetRequestTokenSpan(uint32_t request, uint32_t &begin, uint32_t &end)
    {
        return request < tiling_.numRequests && LoadRequestTokenSpan(request, begin, end);
    }

private:
    bool splitPending_[SplitKey ? KeySlots : 1U];
    uint32_t splitPeer_[SplitKey ? KeySlots : 1U];

    __aicore__ inline uint32_t CopyPageDmaMessage(uint32_t slot, uint32_t &sequence, uint32_t kRowsAlign)
    {
        uint16_t peerOffset = kPageDmaPeerOffset;
        if constexpr (SHARED_DMA) {
            peerOffset = (sequence & 1U) * kPageDmaPeerOffset;
        }
        if constexpr (SplitKey) {
            splitPeer_[slot] = sequence & 1U;
            splitPending_[slot] = true;
            AscendC::CrossCoreSetFlag<4, PIPE_MTE1>(kSplitKeySlotFree + peerOffset);
        }
        AscendC::CrossCoreWaitFlag<4, PIPE_S>(kPageDmaReady + peerOffset);
        const auto *msg = PageDmaRing() + sequence++ % kPageDmaDepth;
        const uint32_t count = msg->count;
        Nd2NzParams copy;
        copy.nValue = 16U;
        copy.dValue = 256U;
        copy.srcDValue = 256U;
        copy.dstNzC0Stride = kRowsAlign;
        copy.dstNzNStride = 1U;
        copy.dstNzMatrixStride = 16U * kPagedInputC0;
        for (uint32_t i = 0U; i < count; ++i) {
            const uint64_t header = msg->packed[i][0];
            if constexpr (SHARED_DMA) {
                copy.ndNum = 1U + static_cast<uint32_t>((header >> 45U) & 31U);
            } else {
                copy.ndNum = 1U + static_cast<uint32_t>((header >> 45U) & 1U);
            }
            copy.srcNdMatrixStride = msg->packed[i][1];
            const uint32_t row = static_cast<uint32_t>((header >> 40U) & 31U) * 16U;
            DataCopy(kL1_[slot][row * kPagedInputC0], pagedKeySummaryGm_[header & kPageDmaOffsetMask], copy);
        }
        AscendC::CrossCoreSetFlag<4, PIPE_S>(kPageDmaConsumed + peerOffset);
        return count;
    }

    __aicore__ inline void InitPageLayout()
    {
        pagesContiguous_ = tiling_.cacheStridePage ==
            static_cast<uint64_t>(tiling_.summariesPerPage) * QkInputDim(tiling_);
    }

    __aicore__ inline uint32_t MinValue(uint32_t left, uint32_t right) const
    {
        return left < right ? left : right;
    }

    __aicore__ inline bool LoadRequestTokenSpan(uint32_t request, uint32_t &begin, uint32_t &end)
    {
        // 此路径运行于 AIC Scalar，直接读取 cu_seqlens 和 block-table，避免搬运标量元数据导致 AIC/AIV 工作列表不一致。
        const int32_t tokenBegin = cuSeqLensGm_.GetValue(request);
        const int32_t tokenEnd = cuSeqLensGm_.GetValue(request + 1U);
        // Host 仅能校验 cu_seq_lens.shape == N+1；此处继续校验数值以避免生成无效 Q GM 地址。
        if (tokenBegin < 0 || tokenEnd < tokenBegin ||
            static_cast<uint32_t>(tokenEnd) > tiling_.totalTokens) {
            return false;
        }
        begin = static_cast<uint32_t>(tokenBegin);
        end = static_cast<uint32_t>(tokenEnd);
        return true;
    }

    // 分页 L1 适配器共用页段扫描；FP8 NZ 目标行按 row*32 元素定位，而非 row*D。
    __aicore__ inline void CopyContiguousRunToL1(uint32_t slot, uint32_t logicalRow,
                                                 uint32_t runRows, int32_t physicalPage,
                                                 uint32_t kRowsAlign, uint32_t sourceInPageRow = 0U)
    {
        const uint64_t sourceOffset = static_cast<uint64_t>(static_cast<uint32_t>(physicalPage)) *
            tiling_.cacheStridePage +
            static_cast<uint64_t>(sourceInPageRow) * tiling_.cacheStrideRegion;
        BlockKeyLoader<QkInputType>::CopyRun(kL1_[slot][logicalRow * kPagedInputC0],
            pagedKeySummaryGm_[sourceOffset], runRows, QkInputDim(tiling_), kRowsAlign);
    }

    __aicore__ inline void ZeroKeyL1Slot(uint32_t slot)
    {
        // E4M3 零值为全零位模式；先在 MTE2 清零再覆盖有效页，使无效页等价于 Triton 的 other=0.0。
        InitConstValueParams<uint16_t> zeroParams(
            1U, static_cast<uint16_t>(kPagedKeyL1Bytes / 32U), 0U, 0U);
        InitConstValue(kL1_[slot].template ReinterpretCast<uint16_t>(), zeroParams);
        PipeBarrier<PIPE_MTE2>();
    }

    __aicore__ inline uint32_t ScanOneMacroPageRuns(uint32_t request, uint32_t kStart,
                                                     uint32_t kCount, uint32_t slot,
                                                     uint32_t kRowsAlign)
    {
        if constexpr (STRIDED) {
            return CopyStridedPagedKeyMacro(tiling_, kL1_[slot], pagedKeySummaryGm_,
                blockTableGm_, request, kStart, kCount, kRowsAlign, kPagedKeyL1Bytes,
                affineSourceBounds_);
        }
        // Use the whole-page scanner when macro boundaries are page-aligned.
        if constexpr (!PARTIAL_PAGES) {
            return ScanAlignedMacroPageRuns(request, kStart, kCount, slot, kRowsAlign);
        } else {
            return ScanPartialMacroPageRuns(request, kStart, kCount, slot, kRowsAlign);
        }
    }

    __aicore__ inline uint32_t ScanAlignedMacroPageRuns(uint32_t request, uint32_t kStart,
                                                     uint32_t kCount, uint32_t slot,
                                                     uint32_t kRowsAlign)
    {
        const uint32_t firstPage = kStart / tiling_.summariesPerPage;
        const uint32_t pageCount = (kCount + tiling_.summariesPerPage - 1U) /
            tiling_.summariesPerPage;
        if (pageCount == 0U || pageCount > kPagedMaxPagesPerMacro ||
            firstPage > tiling_.pageCols || pageCount > tiling_.pageCols - firstPage) {
            return 0U;
        }
        // Bound scalar metadata to 256 bytes; smaller pages retain the streaming scanner.
        constexpr uint32_t kCachedPageIds = 256U / sizeof(int32_t);
        int32_t pageIds[kCachedPageIds];
        // Only a full-slot overwrite can benefit from the metadata pre-scan.
        // Tail, partial-page and smaller-D slots retain the streaming scanner.
        const bool fullSlotCoverage = kCount == kPagedKeyMacro &&
            kRowsAlign == kPagedKeyMacro && kStart % tiling_.summariesPerPage == 0U &&
            kCount % tiling_.summariesPerPage == 0U &&
            static_cast<uint64_t>(kCount) * QkInputDim(tiling_) * sizeof(QkInputType) == kPagedKeyL1Bytes;
        const bool cachePages = fullSlotCoverage && pageCount <= kCachedPageIds;
        bool allPagesValid = cachePages;
        bool hasAdjacentRun = false;
        bool affineRun = cachePages && pageCount > 1U;
        int64_t pageDelta = 0;
        const uint64_t tableBase = static_cast<uint64_t>(request) *
            tiling_.blockTableStrideRequest + firstPage;
        if (cachePages) {
            for (uint32_t i = 0U; i < pageCount; ++i) {
                const int32_t page = blockTableGm_.GetValue(tableBase + i);
                pageIds[i] = page;
                if constexpr (sizeof(QkInputType) == 2U || sizeof(QkInputType) == 1U) {
                    if (QkInputDim(tiling_) == 256U) {
                        if (i > 0U) {
                            const int64_t delta = static_cast<int64_t>(page) -
                                static_cast<int64_t>(pageIds[i - 1U]);
                            if (i == 1U) {
                                pageDelta = delta;
                            }
                            if constexpr (PAIR_PAGES && sizeof(QkInputType) == 1U) {
                                affineRun = affineRun && delta == pageDelta;
                            } else {
                                affineRun = affineRun && delta > 0 && delta == pageDelta;
                            }
                        }
                    }
                }
                allPagesValid = allPagesValid && page >= 0 &&
                    static_cast<uint64_t>(page) < tiling_.numPhysicalPages;
                if (i > 0U && static_cast<int64_t>(page) ==
                    static_cast<int64_t>(pageIds[i - 1U]) + 1) {
                    hasAdjacentRun = true;
                }
            }
        }
        hasAdjacentRun = hasAdjacentRun && pagesContiguous_;
        // Skip clear only when legal full pages overwrite every allocated slot byte.
        // D128 in a D256-sized slot deliberately keeps the conservative clear.
        const bool fullOverwrite = allPagesValid && fullSlotCoverage;
        if (!fullOverwrite) {
            ZeroKeyL1Slot(slot);
        }
        if constexpr (sizeof(QkInputType) == 2U || sizeof(QkInputType) == 1U) {
            if (QkInputDim(tiling_) == 256U) {
                // Preserve every original per-page NZ address in one positive-affine multi-ND copy.
                // Contiguous delta-one pages keep merged loading; strided delta-one pages use multi-ND.
                // Tail, partial, invalid and non-affine macros retain the original loader.
                if (fullOverwrite && affineRun &&
                    (pageDelta > 1 || (pageDelta == 1 && !pagesContiguous_)) &&
                    affineSourceBounds_ && static_cast<uint64_t>(pageDelta) < affineMaxPageDelta_) {
                    const uint64_t sourceOffset =
                        static_cast<uint64_t>(static_cast<uint32_t>(pageIds[0])) * tiling_.cacheStridePage;
                    BlockKeyLoader<QkInputType>::CopyNdMatrices(kL1_[slot],
                        pagedKeySummaryGm_[sourceOffset], tiling_.summariesPerPage,
                        QkInputDim(tiling_), kRowsAlign, pageCount,
                        static_cast<uint64_t>(pageDelta) * tiling_.cacheStridePage,
                        tiling_.summariesPerPage * kPagedInputC0);
                    return 1U;
                }
            }
        }
        if constexpr (PAIR_PAGES && sizeof(QkInputType) == 1U) {
            // Constant non-positive strides cannot form a forward pair.
            if (fullOverwrite && !hasAdjacentRun && affineSourceBounds_ && !affineRun) {
                const uint32_t destinationPageStride = tiling_.summariesPerPage * kPagedInputC0;
                uint32_t copies = 0U;
                for (uint32_t i = 0U; i < pageCount;) {
                    const uint64_t sourceOffset =
                        static_cast<uint64_t>(static_cast<uint32_t>(pageIds[i])) * tiling_.cacheStridePage;
                    uint32_t pagesPerCopy = 1U;
                    uint64_t sourcePageStride = 0U;
                    if (i + 1U < pageCount) {
                        const int64_t delta = static_cast<int64_t>(pageIds[i + 1U]) - pageIds[i];
                        if (delta > 0 && static_cast<uint64_t>(delta) < affineMaxPageDelta_) {
                            pagesPerCopy = 2U;
                            sourcePageStride = static_cast<uint64_t>(delta) * tiling_.cacheStridePage;
                        }
                    }
                    // Adjacent logical pages keep their original NZ positions even across a large GM stride.
                    BlockKeyLoader<QkInputType>::CopyNdMatrices(
                        kL1_[slot][i * destinationPageStride], pagedKeySummaryGm_[sourceOffset],
                        tiling_.summariesPerPage, QkInputDim(tiling_), kRowsAlign,
                        pagesPerCopy, sourcePageStride, destinationPageStride);
                    i += pagesPerCopy;
                    ++copies;
                }
                return copies;
            }
        }
        if (fullOverwrite && !hasAdjacentRun) {
            Nd2NzParams nd2nz;
            nd2nz.ndNum = 1U;
            nd2nz.nValue = tiling_.summariesPerPage;
            nd2nz.dValue = QkInputDim(tiling_);
            nd2nz.srcNdMatrixStride = 0U;
            nd2nz.srcDValue = QkInputDim(tiling_);
            nd2nz.dstNzC0Stride = kRowsAlign;
            nd2nz.dstNzNStride = 1U;
            nd2nz.dstNzMatrixStride = 0U;
            const uint32_t destinationPageStride = tiling_.summariesPerPage * kPagedInputC0;
            const uint64_t cacheStridePage = tiling_.cacheStridePage;
            uint32_t i = 0U;
            for (; i + 4U <= pageCount; i += 4U) {
                const uint64_t sourceOffset0 =
                    static_cast<uint64_t>(static_cast<uint32_t>(pageIds[i])) * cacheStridePage;
                const uint64_t sourceOffset1 =
                    static_cast<uint64_t>(static_cast<uint32_t>(pageIds[i + 1U])) * cacheStridePage;
                const uint64_t sourceOffset2 =
                    static_cast<uint64_t>(static_cast<uint32_t>(pageIds[i + 2U])) * cacheStridePage;
                const uint64_t sourceOffset3 =
                    static_cast<uint64_t>(static_cast<uint32_t>(pageIds[i + 3U])) * cacheStridePage;
                DataCopy(kL1_[slot][i * destinationPageStride],
                    pagedKeySummaryGm_[sourceOffset0], nd2nz);
                DataCopy(kL1_[slot][(i + 1U) * destinationPageStride],
                    pagedKeySummaryGm_[sourceOffset1], nd2nz);
                DataCopy(kL1_[slot][(i + 2U) * destinationPageStride],
                    pagedKeySummaryGm_[sourceOffset2], nd2nz);
                DataCopy(kL1_[slot][(i + 3U) * destinationPageStride],
                    pagedKeySummaryGm_[sourceOffset3], nd2nz);
            }
            for (; i < pageCount; ++i) {
                const uint64_t sourceOffset =
                    static_cast<uint64_t>(static_cast<uint32_t>(pageIds[i])) * cacheStridePage;
                DataCopy(kL1_[slot][i * destinationPageStride],
                    pagedKeySummaryGm_[sourceOffset], nd2nz);
            }
            return pageCount;
        }

        uint32_t runCount = 0U;
        for (uint32_t localPage = 0U; localPage < pageCount;) {
            const int32_t page = cachePages ? pageIds[localPage] :
                blockTableGm_.GetValue(tableBase + localPage);
            const bool zeroFill = page < 0 || static_cast<uint64_t>(page) >= tiling_.numPhysicalPages;
            uint32_t length = 1U;
            if (pagesContiguous_ || zeroFill) {
                while (localPage + length < pageCount) {
                    const int32_t nextPage = cachePages ? pageIds[localPage + length] :
                        blockTableGm_.GetValue(tableBase + localPage + length);
                    const bool nextZeroFill = nextPage < 0 ||
                        static_cast<uint64_t>(nextPage) >= tiling_.numPhysicalPages;
                    if (nextZeroFill != zeroFill ||
                        (!zeroFill && static_cast<int64_t>(nextPage) !=
                            static_cast<int64_t>(page) + static_cast<int64_t>(length))) {
                        break;
                    }
                    ++length;
                }
            }
            if (!zeroFill) {
                const uint32_t logicalRow = localPage * tiling_.summariesPerPage;
                const uint32_t rowsRemaining = kCount - logicalRow;
                const uint32_t runRows = MinValue(length * tiling_.summariesPerPage,
                                                   rowsRemaining);
                CopyContiguousRunToL1(slot, logicalRow, runRows, page, kRowsAlign);
            }
            ++runCount;
            localPage += length;
        }
        return runCount;
    }

    __aicore__ inline uint32_t ScanPartialMacroPageRuns(uint32_t request, uint32_t kStart,
                                                     uint32_t kCount, uint32_t slot,
                                                     uint32_t kRowsAlign)
    {
        const uint32_t firstPage = kStart / tiling_.summariesPerPage;
        const uint32_t firstOffset = kStart % tiling_.summariesPerPage;
        const uint32_t pageCount = (firstOffset + kCount + tiling_.summariesPerPage - 1U) /
            tiling_.summariesPerPage;
        if (pageCount == 0U || pageCount > kPagedMaxPagesPerMacro ||
            firstPage > tiling_.pageCols || pageCount > tiling_.pageCols - firstPage) {
            return 0U;
        }
        // 初始化后无效页和未用 K 尾部保持为零，有效物理页段再按需覆盖。
        ZeroKeyL1Slot(slot);

        uint32_t runCount = 0U;
        const uint64_t tableBase = static_cast<uint64_t>(request) *
            tiling_.blockTableStrideRequest + firstPage;
        for (uint32_t localPage = 0U; localPage < pageCount;) {
            const int32_t page = blockTableGm_.GetValue(tableBase + localPage);
            const bool zeroFill = page < 0 || static_cast<uint64_t>(page) >= tiling_.numPhysicalPages;
            uint32_t length = 1U;
            if (pagesContiguous_ || zeroFill) {
                while (localPage + length < pageCount) {
                    const int32_t nextPage = blockTableGm_.GetValue(tableBase + localPage + length);
                    const bool nextZeroFill = nextPage < 0 ||
                        static_cast<uint64_t>(nextPage) >= tiling_.numPhysicalPages;
                    if (nextZeroFill != zeroFill ||
                        (!zeroFill && static_cast<int64_t>(nextPage) !=
                            static_cast<int64_t>(page) + static_cast<int64_t>(length))) {
                        break;
                    }
                    ++length;
                }
            }
            if (!zeroFill) {
                const uint32_t pageRow = localPage * tiling_.summariesPerPage;
                const uint32_t logicalRow = pageRow > firstOffset ? pageRow - firstOffset : 0U;
                const uint32_t sourceInPageRow = localPage == 0U ? firstOffset : 0U;
                const uint32_t rowsRemaining = kCount - logicalRow;
                const uint32_t runRows = MinValue(length * tiling_.summariesPerPage - sourceInPageRow,
                                                   rowsRemaining);
                CopyContiguousRunToL1(slot, logicalRow, runRows, page, kRowsAlign, sourceInPageRow);
            }
            ++runCount;
            localPage += length;
        }
        return runCount;
    }

    uint64_t affineMaxPageDelta_ = 0U;
    bool affineSourceBounds_ = false;
    bool pagesContiguous_ = false;
    GlobalTensor<QkInputType> pagedKeySummaryGm_;
    GlobalTensor<int32_t> blockTableGm_;
    GlobalTensor<int32_t> cuSeqLensGm_;
};
} // 命名空间 IndexerRegionScorePaged

namespace IndexerRegionScorePaged {
template <bool PARTIAL_PAGES, bool STRIDED = false>
struct PagedCacheStrategyImpl {
    static constexpr bool IS_PAGED = true;
    using Adapter = ScalarPagedKeyResidentBringup<PARTIAL_PAGES, false, STRIDED>;

    __aicore__ static inline void InitAdapter(Adapter &adapter, GM_ADDR keySummary,
        GM_ADDR blockTable, GM_ADDR cuSeqLens, const PagedTilingData *tiling, AscendC::TPipe *pipe)
    {
        adapter.Init(keySummary, blockTable, cuSeqLens, tiling, pipe);
    }
};

} // 命名空间 IndexerRegionScorePaged

namespace IndexerRegionScore::Block {
template <bool PartialPages>
struct StageImplementation<Stage::KeyCache, KeyCachePolicy<KeyCacheKind::Paged, PartialPages>> {
    using Type = IndexerRegionScorePaged::PagedCacheStrategyImpl<PartialPages>;
};
} // namespace IndexerRegionScore::Block

namespace IndexerRegionScorePaged {
using StridedPagedCacheStrategy = PagedCacheStrategyImpl<true, true>;

using PagedCacheStrategy = IndexerRegionScore::Block::StageType<
    IndexerRegionScore::Block::Stage::KeyCache,
    IndexerRegionScore::Block::KeyCachePolicy<IndexerRegionScore::Block::KeyCacheKind::Paged>>;
using PartialPagedCacheStrategy = IndexerRegionScore::Block::StageType<
    IndexerRegionScore::Block::Stage::KeyCache,
    IndexerRegionScore::Block::KeyCachePolicy<IndexerRegionScore::Block::KeyCacheKind::Paged, true>>;

} // 命名空间 IndexerRegionScorePaged

// 版权所有 (c) 2026 华为技术有限公司，遵循 CANN 开源软件许可协议 2.0。


// 本文件实现分页缓存的 Key 常驻 Scalar 元数据路径及 GM 到 L1 的 NZ 适配。
namespace IndexerRegionScorePaged {
using namespace AscendC;

template <bool PARTIAL_PAGES, bool STRIDED = false>
class ScalarPagedD128KeyResidentBringup final : public KeyResidentAdapterBase {
public:
    __aicore__ inline void Init(GM_ADDR pagedKeySummary, GM_ADDR blockTable,
                                GM_ADDR cuSeqLens, const PagedTilingData *tiling,
                                TPipe *pipe)
    {
        tiling_ = *tiling;
        InitPageLayout();
        pipe_ = pipe;
        pagedKeySummaryGm_.SetGlobalBuffer(reinterpret_cast<__gm__ QkInputType *>(pagedKeySummary));
        blockTableGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(blockTable));
        cuSeqLensGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(cuSeqLens));
        InitD128KeyMacroSlots();
    }

    // 此接口将分页 K 宏转换为 Key 常驻 L1 操作数，Cube 路径需等待就绪并在消费后释放槽位。
    __aicore__ inline uint32_t PrepareKeyMacroToL1(uint32_t request, uint32_t kStart,
                                                   uint32_t kCount, uint32_t slot,
                                                   uint32_t kRowsAlign)
    {
        if (request >= tiling_.numRequests || kCount == 0U || kCount > kPagedKeyMacro ||
            kStart >= tiling_.seqK || kCount > tiling_.seqK - kStart ||
            slot >= kPagedKeyL1Slots || kRowsAlign < kCount ||
            kRowsAlign > kPagedKeyMacro || (kRowsAlign % kPagedNAlignment) != 0U) {
            return 0U;
        }
        if (keySlotState_[slot] != kKeySlotFree) {
            return 0U;
        }
        WaitFlag<HardEvent::MTE1_MTE2>(keyFree_[slot]);
        const uint32_t runCount = ScanOneMacroPageRuns(request, kStart, kCount, slot,
                                                        kRowsAlign);
        if (runCount == 0U) {
            // Host Tiling 保证此错误不可达；仍填零 K 宏以免 AIC/AIV 遍历失步并在 C_READY 死锁。
            ZeroKeyL1Slot(slot);
            SetFlag<HardEvent::MTE2_MTE1>(keyReady_[slot]);
            keySlotState_[slot] = kKeySlotReady;
            return 1U;
        }
        SetFlag<HardEvent::MTE2_MTE1>(keyReady_[slot]);
        keySlotState_[slot] = kKeySlotReady;
        return runCount;
    }

    __aicore__ inline bool GetRequestTokenSpan(uint32_t request, uint32_t &begin, uint32_t &end)
    {
        return request < tiling_.numRequests && LoadRequestTokenSpan(request, begin, end);
    }

private:
    __aicore__ inline void InitPageLayout()
    {
        pagesContiguous_ = tiling_.cacheStridePage ==
            static_cast<uint64_t>(tiling_.summariesPerPage) * QkInputDim(tiling_);
        // Use the same conservative 40-bit source bounds as the D256 multi-ND loader.
        const uint64_t sourceElementLimit = (uint64_t{1} << 40U) / sizeof(QkInputType);
        affineMaxPageDelta_ = tiling_.cacheStridePage > 0U ?
            sourceElementLimit / tiling_.cacheStridePage : 0U;
        affineSourceBounds_ = sizeof(QkInputType) == 2U && QkInputDim(tiling_) == 128U &&
            tiling_.cacheStrideRegion == QkInputDim(tiling_) &&
            tiling_.cacheStridePage >= static_cast<uint64_t>(tiling_.summariesPerPage) *
                QkInputDim(tiling_) &&
            tiling_.numPhysicalPages < affineMaxPageDelta_;
    }

    static constexpr uint32_t kD128KeyL1Bytes = 256U * 128U * 2U;

    __aicore__ inline void InitD128KeyMacroSlots()
    {
        if ASCEND_IS_AIC {
            pipe_->InitBuffer(kL1PoolBuf_, kPagedKeyL1Slots * kD128KeyL1Bytes);
            LocalTensor<QkInputType> kL1Pool = kL1PoolBuf_.Get<QkInputType>();
            kL1_[0] = kL1Pool;
            kL1_[1] = kL1Pool[kD128KeyL1Bytes / kQkElementBytes];
            for (uint32_t slot = 0U; slot < kPagedKeyL1Slots; ++slot) {
                keyReady_[slot] = pipe_->AllocEventID<HardEvent::MTE2_MTE1>();
                keyFree_[slot] = pipe_->AllocEventID<HardEvent::MTE1_MTE2>();
                keySlotState_[slot] = kKeySlotFree;
                // 允许先准备任一双缓冲槽。
                SetFlag<HardEvent::MTE1_MTE2>(keyFree_[slot]);
            }
        }
    }

    __aicore__ inline uint32_t MinValue(uint32_t left, uint32_t right) const
    {
        return left < right ? left : right;
    }

    __aicore__ inline bool LoadRequestTokenSpan(uint32_t request, uint32_t &begin, uint32_t &end)
    {
        // 此路径运行于 AIC Scalar，直接读取 cu_seqlens 和 block-table，避免搬运标量元数据导致 AIC/AIV 工作列表不一致。
        const int32_t tokenBegin = cuSeqLensGm_.GetValue(request);
        const int32_t tokenEnd = cuSeqLensGm_.GetValue(request + 1U);
        // Host 仅能校验 cu_seq_lens.shape == N+1；此处继续校验数值以避免生成无效 Q GM 地址。
        if (tokenBegin < 0 || tokenEnd < tokenBegin ||
            static_cast<uint32_t>(tokenEnd) > tiling_.totalTokens) {
            return false;
        }
        begin = static_cast<uint32_t>(tokenBegin);
        end = static_cast<uint32_t>(tokenEnd);
        return true;
    }

    // 分页 L1 适配器共用页段扫描；FP8 NZ 目标行按 row*32 元素定位，而非 row*D。
    __aicore__ inline void CopyContiguousRunToL1(uint32_t slot, uint32_t logicalRow,
                                                 uint32_t runRows, int32_t physicalPage,
                                                 uint32_t kRowsAlign, uint32_t sourceInPageRow = 0U)
    {
        const uint64_t sourceOffset = static_cast<uint64_t>(static_cast<uint32_t>(physicalPage)) *
            tiling_.cacheStridePage +
            static_cast<uint64_t>(sourceInPageRow) * tiling_.cacheStrideRegion;
        BlockKeyLoader<QkInputType>::CopyRun(kL1_[slot][logicalRow * kPagedInputC0],
            pagedKeySummaryGm_[sourceOffset], runRows, QkInputDim(tiling_), kRowsAlign);
    }

    __aicore__ inline void ZeroKeyL1Slot(uint32_t slot)
    {
        // E4M3 零值为全零位模式；先在 MTE2 清零再覆盖有效页，使无效页等价于 Triton 的 other=0.0。
        InitConstValueParams<uint16_t> zeroParams(
            1U, static_cast<uint16_t>(kD128KeyL1Bytes / 32U), 0U, 0U);
        InitConstValue(kL1_[slot].template ReinterpretCast<uint16_t>(), zeroParams);
        PipeBarrier<PIPE_MTE2>();
    }

    __aicore__ inline uint32_t ScanOneMacroPageRuns(uint32_t request, uint32_t kStart,
                                                     uint32_t kCount, uint32_t slot,
                                                     uint32_t kRowsAlign)
    {
        if constexpr (STRIDED) {
            return CopyStridedPagedKeyMacro(tiling_, kL1_[slot], pagedKeySummaryGm_,
                blockTableGm_, request, kStart, kCount, kRowsAlign, kD128KeyL1Bytes,
                affineSourceBounds_);
        }
        // Use the whole-page scanner when macro boundaries are page-aligned.
        if constexpr (!PARTIAL_PAGES) {
            return ScanAlignedMacroPageRuns(request, kStart, kCount, slot, kRowsAlign);
        } else {
            return ScanPartialMacroPageRuns(request, kStart, kCount, slot, kRowsAlign);
        }
    }

    __aicore__ inline uint32_t ScanAlignedMacroPageRuns(uint32_t request, uint32_t kStart,
                                                     uint32_t kCount, uint32_t slot,
                                                     uint32_t kRowsAlign)
    {
        const uint32_t firstPage = kStart / tiling_.summariesPerPage;
        const uint32_t pageCount = (kCount + tiling_.summariesPerPage - 1U) /
            tiling_.summariesPerPage;
        if (pageCount == 0U || pageCount > kPagedMaxPagesPerMacro ||
            firstPage > tiling_.pageCols || pageCount > tiling_.pageCols - firstPage) {
            return 0U;
        }
        // Bound scalar metadata to 256 bytes; smaller pages retain the streaming scanner.
        constexpr uint32_t kCachedPageIds = 256U / sizeof(int32_t);
        int32_t pageIds[kCachedPageIds];
        // Only a full-slot overwrite can benefit from the metadata pre-scan.
        // Tail, partial-page and smaller-D slots retain the streaming scanner.
        const bool fullSlotCoverage = kCount == kPagedKeyMacro &&
            kRowsAlign == kPagedKeyMacro && kStart % tiling_.summariesPerPage == 0U &&
            kCount % tiling_.summariesPerPage == 0U &&
            static_cast<uint64_t>(kCount) * QkInputDim(tiling_) * sizeof(QkInputType) == kD128KeyL1Bytes;
        const bool cachePages = fullSlotCoverage && pageCount <= kCachedPageIds;
        bool allPagesValid = cachePages;
        bool hasAdjacentRun = false;
        bool positiveAffine = cachePages && pageCount > 1U;
        int64_t pageDelta = 0;
        const uint64_t tableBase = static_cast<uint64_t>(request) *
            tiling_.blockTableStrideRequest + firstPage;
        if (cachePages) {
            for (uint32_t i = 0U; i < pageCount; ++i) {
                const int32_t page = blockTableGm_.GetValue(tableBase + i);
                pageIds[i] = page;
                if (i > 0U) {
                    const int64_t delta = static_cast<int64_t>(page) -
                        static_cast<int64_t>(pageIds[i - 1U]);
                    if (i == 1U) {
                        pageDelta = delta;
                    }
                    positiveAffine = positiveAffine && delta > 0 && delta == pageDelta;
                }
                allPagesValid = allPagesValid && page >= 0 &&
                    static_cast<uint64_t>(page) < tiling_.numPhysicalPages;
                if (i > 0U && static_cast<int64_t>(page) ==
                    static_cast<int64_t>(pageIds[i - 1U]) + 1) {
                    hasAdjacentRun = true;
                }
            }
        }
        hasAdjacentRun = hasAdjacentRun && pagesContiguous_;
        // Skip clear only when legal full pages overwrite every allocated slot byte.
        // D128 full pages cover the complete dimension-specific 64 KiB slot.
        const bool fullOverwrite = allPagesValid && fullSlotCoverage;
        if (!fullOverwrite) {
            ZeroKeyL1Slot(slot);
        }
        // Contiguous delta-one pages retain the original merged loader.
        if (fullOverwrite && positiveAffine &&
            (pageDelta > 1 || (pageDelta == 1 && !pagesContiguous_)) &&
            affineSourceBounds_ && static_cast<uint64_t>(pageDelta) < affineMaxPageDelta_) {
            const uint64_t sourceOffset =
                static_cast<uint64_t>(static_cast<uint32_t>(pageIds[0])) * tiling_.cacheStridePage;
            BlockKeyLoader<QkInputType>::CopyNdMatrices(kL1_[slot],
                pagedKeySummaryGm_[sourceOffset], tiling_.summariesPerPage,
                QkInputDim(tiling_), kRowsAlign, pageCount,
                static_cast<uint64_t>(pageDelta) * tiling_.cacheStridePage,
                tiling_.summariesPerPage * kPagedInputC0);
            return 1U;
        }
        if (fullOverwrite && !hasAdjacentRun) {
            Nd2NzParams nd2nz;
            nd2nz.ndNum = 1U;
            nd2nz.nValue = tiling_.summariesPerPage;
            nd2nz.dValue = QkInputDim(tiling_);
            nd2nz.srcNdMatrixStride = 0U;
            nd2nz.srcDValue = QkInputDim(tiling_);
            nd2nz.dstNzC0Stride = kRowsAlign;
            nd2nz.dstNzNStride = 1U;
            nd2nz.dstNzMatrixStride = 0U;
            const uint32_t destinationPageStride = tiling_.summariesPerPage * kPagedInputC0;
            const uint64_t cacheStridePage = tiling_.cacheStridePage;
            uint32_t i = 0U;
            for (; i + 4U <= pageCount; i += 4U) {
                const uint64_t sourceOffset0 =
                    static_cast<uint64_t>(static_cast<uint32_t>(pageIds[i])) * cacheStridePage;
                const uint64_t sourceOffset1 =
                    static_cast<uint64_t>(static_cast<uint32_t>(pageIds[i + 1U])) * cacheStridePage;
                const uint64_t sourceOffset2 =
                    static_cast<uint64_t>(static_cast<uint32_t>(pageIds[i + 2U])) * cacheStridePage;
                const uint64_t sourceOffset3 =
                    static_cast<uint64_t>(static_cast<uint32_t>(pageIds[i + 3U])) * cacheStridePage;
                DataCopy(kL1_[slot][i * destinationPageStride],
                    pagedKeySummaryGm_[sourceOffset0], nd2nz);
                DataCopy(kL1_[slot][(i + 1U) * destinationPageStride],
                    pagedKeySummaryGm_[sourceOffset1], nd2nz);
                DataCopy(kL1_[slot][(i + 2U) * destinationPageStride],
                    pagedKeySummaryGm_[sourceOffset2], nd2nz);
                DataCopy(kL1_[slot][(i + 3U) * destinationPageStride],
                    pagedKeySummaryGm_[sourceOffset3], nd2nz);
            }
            for (; i < pageCount; ++i) {
                const uint64_t sourceOffset =
                    static_cast<uint64_t>(static_cast<uint32_t>(pageIds[i])) * cacheStridePage;
                DataCopy(kL1_[slot][i * destinationPageStride],
                    pagedKeySummaryGm_[sourceOffset], nd2nz);
            }
            return pageCount;
        }

        uint32_t runCount = 0U;
        for (uint32_t localPage = 0U; localPage < pageCount;) {
            const int32_t page = cachePages ? pageIds[localPage] :
                blockTableGm_.GetValue(tableBase + localPage);
            const bool zeroFill = page < 0 || static_cast<uint64_t>(page) >= tiling_.numPhysicalPages;
            uint32_t length = 1U;
            if (pagesContiguous_ || zeroFill) {
                while (localPage + length < pageCount) {
                    const int32_t nextPage = cachePages ? pageIds[localPage + length] :
                        blockTableGm_.GetValue(tableBase + localPage + length);
                    const bool nextZeroFill = nextPage < 0 ||
                        static_cast<uint64_t>(nextPage) >= tiling_.numPhysicalPages;
                    if (nextZeroFill != zeroFill ||
                        (!zeroFill && static_cast<int64_t>(nextPage) !=
                            static_cast<int64_t>(page) + static_cast<int64_t>(length))) {
                        break;
                    }
                    ++length;
                }
            }
            if (!zeroFill) {
                const uint32_t logicalRow = localPage * tiling_.summariesPerPage;
                const uint32_t rowsRemaining = kCount - logicalRow;
                const uint32_t runRows = MinValue(length * tiling_.summariesPerPage,
                                                   rowsRemaining);
                CopyContiguousRunToL1(slot, logicalRow, runRows, page, kRowsAlign);
            }
            ++runCount;
            localPage += length;
        }
        return runCount;
    }

    __aicore__ inline uint32_t ScanPartialMacroPageRuns(uint32_t request, uint32_t kStart,
                                                     uint32_t kCount, uint32_t slot,
                                                     uint32_t kRowsAlign)
    {
        const uint32_t firstPage = kStart / tiling_.summariesPerPage;
        const uint32_t firstOffset = kStart % tiling_.summariesPerPage;
        const uint32_t pageCount = (firstOffset + kCount + tiling_.summariesPerPage - 1U) /
            tiling_.summariesPerPage;
        if (pageCount == 0U || pageCount > kPagedMaxPagesPerMacro ||
            firstPage > tiling_.pageCols || pageCount > tiling_.pageCols - firstPage) {
            return 0U;
        }
        // 初始化后无效页和未用 K 尾部保持为零，有效物理页段再按需覆盖。
        ZeroKeyL1Slot(slot);

        uint32_t runCount = 0U;
        const uint64_t tableBase = static_cast<uint64_t>(request) *
            tiling_.blockTableStrideRequest + firstPage;
        for (uint32_t localPage = 0U; localPage < pageCount;) {
            const int32_t page = blockTableGm_.GetValue(tableBase + localPage);
            const bool zeroFill = page < 0 || static_cast<uint64_t>(page) >= tiling_.numPhysicalPages;
            uint32_t length = 1U;
            if (pagesContiguous_ || zeroFill) {
                while (localPage + length < pageCount) {
                    const int32_t nextPage = blockTableGm_.GetValue(tableBase + localPage + length);
                    const bool nextZeroFill = nextPage < 0 ||
                        static_cast<uint64_t>(nextPage) >= tiling_.numPhysicalPages;
                    if (nextZeroFill != zeroFill ||
                        (!zeroFill && static_cast<int64_t>(nextPage) !=
                            static_cast<int64_t>(page) + static_cast<int64_t>(length))) {
                        break;
                    }
                    ++length;
                }
            }
            if (!zeroFill) {
                const uint32_t pageRow = localPage * tiling_.summariesPerPage;
                const uint32_t logicalRow = pageRow > firstOffset ? pageRow - firstOffset : 0U;
                const uint32_t sourceInPageRow = localPage == 0U ? firstOffset : 0U;
                const uint32_t rowsRemaining = kCount - logicalRow;
                const uint32_t runRows = MinValue(length * tiling_.summariesPerPage - sourceInPageRow,
                                                   rowsRemaining);
                CopyContiguousRunToL1(slot, logicalRow, runRows, page, kRowsAlign, sourceInPageRow);
            }
            ++runCount;
            localPage += length;
        }
        return runCount;
    }

    uint64_t affineMaxPageDelta_ = 0U;
    bool affineSourceBounds_ = false;
    bool pagesContiguous_ = false;
    GlobalTensor<QkInputType> pagedKeySummaryGm_;
    GlobalTensor<int32_t> blockTableGm_;
    GlobalTensor<int32_t> cuSeqLensGm_;
};
} // 命名空间 IndexerRegionScorePaged

namespace IndexerRegionScorePaged {
template <bool PARTIAL_PAGES, bool STRIDED = false>
struct PagedD128KeyCacheStrategyImpl {
    static constexpr bool IS_PAGED = true;
    using Adapter = ScalarPagedD128KeyResidentBringup<PARTIAL_PAGES, STRIDED>;

    __aicore__ static inline void InitAdapter(Adapter &adapter, GM_ADDR keySummary,
        GM_ADDR blockTable, GM_ADDR cuSeqLens, const PagedTilingData *tiling, AscendC::TPipe *pipe)
    {
        adapter.Init(keySummary, blockTable, cuSeqLens, tiling, pipe);
    }
};

} // 命名空间 IndexerRegionScorePaged

namespace IndexerRegionScore::Block {
template <bool PartialPages>
struct StageImplementation<Stage::KeyCache, KeyCachePolicy<KeyCacheKind::PagedD128, PartialPages>> {
    using Type = IndexerRegionScorePaged::PagedD128KeyCacheStrategyImpl<PartialPages>;
};
} // namespace IndexerRegionScore::Block

namespace IndexerRegionScorePaged {
using StridedPagedD128KeyCacheStrategy = PagedD128KeyCacheStrategyImpl<true, true>;

using PagedD128KeyCacheStrategy = IndexerRegionScore::Block::StageType<
    IndexerRegionScore::Block::Stage::KeyCache,
    IndexerRegionScore::Block::KeyCachePolicy<IndexerRegionScore::Block::KeyCacheKind::PagedD128>>;
using PartialPagedD128KeyCacheStrategy = IndexerRegionScore::Block::StageType<
    IndexerRegionScore::Block::Stage::KeyCache,
    IndexerRegionScore::Block::KeyCachePolicy<IndexerRegionScore::Block::KeyCacheKind::PagedD128, true>>;

} // 命名空间 IndexerRegionScorePaged

#endif // INDEXER_REGION_SCORE_BLOCK_KEY_LOADER_HPP
