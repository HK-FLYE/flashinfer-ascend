// 版权所有华为技术有限公司 2026，遵循 CANN 开源软件许可协议 2.0。
#ifndef INDEXER_REGION_SCORE_DETAIL_TOPK_SELECTION_HPP
#define INDEXER_REGION_SCORE_DETAIL_TOPK_SELECTION_HPP

#include <cstdint>
#include "kernel_operator.h"
#include <c_api/asc_simd.h>
#include "request.hpp"
#include "primitive/topk_fp32.hpp"

namespace SparseTopK = SparseIndexer::Common::Primitive::TopK;
namespace topkb32gather = SparseTopK::RadixDetail;

namespace IndexerRegionScore {
namespace FusedSelect {
using namespace AscendC;

// Tile and ISA capacities shared by the IRS caller policies.
constexpr uint32_t kScoreTile = 1024U;
constexpr uint32_t kRadixTile = 8192U;
constexpr uint32_t kMaxTopK = SparseTopK::kMaxKeepCount;
constexpr uint32_t kNativeTopK = 512U;
constexpr uint32_t kSmallHeapMaxTopK = 7U;
constexpr uint32_t kDmaBlockBytes = 32U;
constexpr uint32_t kWorkspaceAlignment = 4U * 1024U;
constexpr uint32_t kPairElements = 2U;
constexpr uint32_t kRadixBlockElements = SparseTopK::kHistogramInputElements;
constexpr uint32_t kSmallRadixMinElements = SparseTopK::kKeyLanes;

__aicore__ constexpr uint32_t AlignUp(uint32_t value, uint32_t alignment)
{
    return (value + alignment - 1U) / alignment * alignment;
}

// Compact positions are bounded independently of the maximum row length.
struct WidePrefixWorkspace {
    static constexpr uint32_t kMaxElements = 6U * kRadixTile;
    static constexpr uint32_t kMaxPositions = kRadixTile;
    static constexpr uint32_t kPositions = kMaxElements * sizeof(uint32_t);
    static constexpr uint32_t kHistogram = kPositions + kMaxPositions * sizeof(uint32_t);
    static constexpr uint32_t kBytes = kHistogram +
        SparseTopK::DefaultHighPrefixWorkspace::kCountOffset * sizeof(uint32_t) + kDmaBlockBytes;
};
static_assert(WidePrefixWorkspace::kMaxElements < UINT16_MAX);

struct StreamTopKWorkspace {
    static constexpr uint32_t kSeed = kRadixTile;
    static constexpr uint32_t kScan = (3U * kRadixTile) / 2U;
    static constexpr uint32_t kRefreshSlack = 3U * kScoreTile;
    static constexpr uint32_t kCapacity = 2U * kRadixTile;
    static constexpr uint32_t kIds = kCapacity * sizeof(uint32_t);
    static constexpr uint32_t kTile = 2U * kIds;
    static constexpr uint32_t kHistogram = kTile + 2U * kScan * sizeof(float);
    static constexpr uint32_t kBytes = kHistogram +
        SparseTopK::DefaultHighPrefixWorkspace::kCountOffset * sizeof(uint32_t) + kDmaBlockBytes;
};

struct SelectionWorkspace {
    static constexpr uint32_t kScore = 0U;
    static constexpr uint32_t kIndex = kScore + kScoreTile * sizeof(float);
    static constexpr uint32_t kSort = kIndex + kScoreTile * sizeof(uint32_t);
    static constexpr uint32_t kChunk = kSort + kRadixTile * sizeof(uint32_t);
    static constexpr uint32_t kRetained = kChunk + kScoreTile * kPairElements * sizeof(float);
    static constexpr uint32_t kMerge = kRetained + kRadixTile * sizeof(uint32_t) + kDmaBlockBytes;
    static constexpr uint32_t kJointExtra = kMaxTopK / kPairElements;
    static constexpr uint32_t kOrderValues = kMerge + (kRadixTile + kJointExtra) * sizeof(uint32_t);
    static constexpr uint32_t kOrdinaryIds = kOrderValues + kMaxTopK * sizeof(float);
    static constexpr uint32_t kOrderIds = AlignUp(
        kOrdinaryIds > WidePrefixWorkspace::kBytes ? kOrdinaryIds : WidePrefixWorkspace::kBytes,
        kDmaBlockBytes);
    static constexpr uint32_t kBytes = AlignUp(kOrderIds + (kMaxTopK + 8U) * sizeof(uint32_t), kWorkspaceAlignment);
};
static_assert(SelectionWorkspace::kOrderIds >=
    SelectionWorkspace::kOrdinaryIds + kMaxTopK * sizeof(uint32_t));
static_assert(SelectionWorkspace::kOrdinaryIds % kDmaBlockBytes == 0U);
static_assert(SelectionWorkspace::kOrderIds % kDmaBlockBytes == 0U);
static_assert(SelectionWorkspace::kOrderIds >= SparseTopK::kWorkspaceBytes);
static_assert(SelectionWorkspace::kOrderIds >= StreamTopKWorkspace::kBytes);
constexpr float kInvalidScore = -1.0e29F;
// 相同分数保留逻辑编号升序，稳定基数排序维持平局次序。
constexpr Reg::CastTrait kIdIntToFloat = {Reg::RegLayout::UNKNOWN, Reg::SatMode::NO_SAT,
                                          Reg::MaskMergeMode::ZEROING, RoundMode::CAST_ROUND};

__aicore__ inline uint32_t Min(uint32_t left, uint32_t right)
{
    return left < right ? left : right;
}

__aicore__ inline uint32_t Align32(uint32_t value)
{
    return (value + 31U) / 32U * 32U;
}

__simd_vf__ void ExtractAscendingIds(__ubuf__ uint32_t *indices,
                                     __ubuf__ uint32_t *sortedPairs,
                                     uint32_t topK)
{
    Reg::MaskReg all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    for (uint32_t offset = 0U; offset < topK; offset += 64U) {
        Reg::RegTensor<uint32_t> gatherIndex;
        Reg::RegTensor<uint32_t> ids;
        Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t> &>(gatherIndex),
                    static_cast<int32_t>(offset));
        Reg::Muls(gatherIndex, gatherIndex, 2U, all);
        Reg::Adds(gatherIndex, gatherIndex, 1U, all);
        Reg::Gather(ids, sortedPairs, gatherIndex, all);
        Reg::StoreAlign<uint32_t>(indices + offset, ids, all);
    }
}

enum class IdSortLayout { HeapLiveIds, IndexedKeys };

// 各布局共用负编号排序输入及无效尾部，键或哨兵决定候选有效性。
template <IdSortLayout layout>
__simd_vf__ void PrepareIdsSort(__ubuf__ float *values, __ubuf__ uint32_t *indices,
    __ubuf__ uint32_t *source, uint32_t retained, uint32_t alignedCount,
    __ubuf__ uint32_t *selected = nullptr, uint32_t inputCount = 0U)
{
    Reg::MaskReg all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<uint32_t> retainedLimit, zero, invalidId;
    Reg::RegTensor<float> negativeInfinity;
    Reg::Duplicate(retainedLimit, retained);
    Reg::Duplicate(zero, 0U);
    Reg::Duplicate(invalidId, 0xffffffffU);
    Reg::Duplicate(negativeInfinity, -__builtin_inff());
    Reg::RegTensor<uint32_t> inputLimit;
    if constexpr (layout == IdSortLayout::IndexedKeys) {
        Reg::Duplicate(inputLimit, inputCount);
    }
    for (uint32_t offset = 0U; offset < alignedCount; offset += 64U) {
        Reg::RegTensor<uint32_t> lanes, ids;
        Reg::RegTensor<float> idFloat, negativeId;
        Reg::MaskReg valid;
        Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t> &>(lanes),
                    static_cast<int32_t>(offset));
        Reg::Compare<uint32_t, CMPMODE::LT>(valid, lanes, retainedLimit, all);
        if constexpr (layout == IdSortLayout::IndexedKeys) {
            Reg::RegTensor<uint32_t> safeIds, key;
            Reg::MaskReg inRange, hasKey;
            Reg::LoadAlign<uint32_t>(ids, selected + offset);
            Reg::Compare<uint32_t, CMPMODE::LT>(inRange, ids, inputLimit, all);
            Reg::And(inRange, inRange, valid, all);
            Reg::Select(safeIds, ids, zero, inRange);
            Reg::Gather(key, source, safeIds, all);
            Reg::Compare<uint32_t, CMPMODE::GT>(hasKey, key, zero, all);
            Reg::And(valid, inRange, hasKey, all);
            Reg::Cast<float, int32_t, kIdIntToFloat>(idFloat,
                reinterpret_cast<Reg::RegTensor<int32_t> &>(safeIds), all);
        } else {
            // Load live heap IDs before overwriting this block in place.
            // Padded lanes use initialized slot zero; an empty heap is never read.
            Reg::RegTensor<uint32_t> safePositions;
            Reg::Select(safePositions, lanes, zero, valid);
            if (retained != 0U) {
                Reg::Gather(ids, source, safePositions, all);
            } else {
                Reg::Duplicate(ids, 0U);
            }
        }
        if constexpr (layout != IdSortLayout::IndexedKeys) {
            Reg::Cast<float, int32_t, kIdIntToFloat>(idFloat,
                reinterpret_cast<Reg::RegTensor<int32_t> &>(ids), all);
        }
        Reg::Muls(negativeId, idFloat, -1.0F, all);
        Reg::Select(negativeId, negativeId, negativeInfinity, valid);
        Reg::Select(ids, ids, invalidId, valid);
        Reg::StoreAlign<float>(values + offset, negativeId, all);
        Reg::StoreAlign<uint32_t>(indices + offset, ids, all);
    }
}

// 合并编号写入临时区，所有旧映射读取完成后再回写。
enum class GatherResult { Keys, SortKeys };

template <GatherResult Result = GatherResult::Keys>
__simd_vf__ void GatherMergedCandidates(__ubuf__ uint32_t *outKeys,
    __ubuf__ uint32_t *mergedIds, __ubuf__ uint32_t *selectedPositions,
    __ubuf__ uint32_t *candidateKeys, __ubuf__ uint32_t *previousIds,
    uint32_t previousCount, uint32_t physicalPrefix, uint32_t topK, uint32_t count, uint32_t start)
{
    Reg::MaskReg all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<uint32_t> zero, previousLimit, prefixLimit, topKLimit, countLimit, invalidId;
    Reg::Duplicate(zero, 0U);
    Reg::Duplicate(previousLimit, previousCount);
    Reg::Duplicate(prefixLimit, physicalPrefix);
    Reg::Duplicate(topKLimit, topK);
    Reg::Duplicate(countLimit, count);
    Reg::Duplicate(invalidId, UINT32_MAX);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    for (uint32_t offset = 0U; offset < (topK + 63U) / 64U * 64U; offset += 64U) {
        Reg::RegTensor<uint32_t> positions, lanes, safePositions, safeOld, newPositions;
        Reg::RegTensor<uint32_t> key, id, newId;
        Reg::MaskReg inTopK, inCount, isOld, valid, hasKey;
        Reg::LoadAlign<uint32_t>(positions, selectedPositions + offset);
        Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t> &>(lanes),
                    static_cast<int32_t>(offset));
        Reg::Compare<uint32_t, CMPMODE::LT>(inTopK, lanes, topKLimit, all);
        Reg::Compare<uint32_t, CMPMODE::LT>(inCount, positions, countLimit, all);
        Reg::And(valid, inTopK, inCount, all);
        Reg::Select(safePositions, positions, zero, valid);
        Reg::Compare<uint32_t, CMPMODE::LT>(isOld, safePositions, previousLimit, all);
        Reg::Select(safeOld, safePositions, zero, isOld);
        Reg::Gather(key, candidateKeys, safePositions, all);
        Reg::Gather(id, previousIds, safeOld, all);
        // Prefix holes contain zero keys, so their wrapped new IDs are masked below.
        Reg::Sub(newPositions, safePositions, prefixLimit, all);
        Reg::Adds(newId, newPositions, start, all);
        Reg::Select(id, id, newId, isOld);
        Reg::Compare<uint32_t, CMPMODE::GT>(hasKey, key, zero, all);
        Reg::And(valid, valid, hasKey, all);
        if constexpr (Result == GatherResult::SortKeys) {
            Reg::RegTensor<float> idFloat, negativeId, negativeInfinity;
            Reg::Cast<float, int32_t, kIdIntToFloat>(idFloat,
                reinterpret_cast<Reg::RegTensor<int32_t> &>(id), all);
            Reg::Muls(negativeId, idFloat, -1.0F, all);
            Reg::Duplicate(negativeInfinity, -__builtin_inff());
            Reg::Select(negativeId, negativeId, negativeInfinity, valid);
            Reg::StoreAlign<float>(reinterpret_cast<__ubuf__ float *>(outKeys) + offset,
                negativeId, all);
        } else {
            Reg::Select(key, key, zero, valid);
            Reg::StoreAlign<uint32_t>(outKeys + offset, key, all);
        }
        Reg::Select(id, id, invalidId, valid);
        Reg::StoreAlign<uint32_t>(mergedIds + offset, id, all);
    }
}

__simd_vf__ void CopyPaddedWords(__ubuf__ uint32_t *dest,
                                  __ubuf__ uint32_t *source, uint32_t count)
{
    Reg::MaskReg all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    for (uint32_t offset = 0U; offset < (count + 63U) / 64U * 64U; offset += 64U) {
        Reg::RegTensor<uint32_t> id;
        Reg::LoadAlign<uint32_t>(id, source + offset);
        Reg::StoreAlign<uint32_t>(dest + offset, id, all);
    }
}

// 小分数或同分的大编号更差，平局优先保留小编号。
__aicore__ inline bool ScoreWorse(float a, uint32_t ai, float b, uint32_t bi)
{
    return a < b || (a == b && ai > bi);
}

__simd_vf__ void CompactWideHighPrefix(__ubuf__ uint32_t *positions, __ubuf__ uint32_t *keys,
    __ubuf__ uint32_t *histogram, uint32_t aligned)
{
    using Offsets = SparseTopK::DefaultHighPrefixWorkspace;
    SparseTopK::Detail::CompactHighPrefixPositions(positions, keys,
        histogram + Offsets::kBucket0Offset, histogram + Offsets::kBucket1Offset,
        histogram + Offsets::kCountOffset, aligned);
}

template <typename ScoreT>
__simd_vf__ void CompactValidIds(__ubuf__ uint32_t *output, __ubuf__ ScoreT *scores,
    uint32_t count, ScoreT threshold)
{
    using SparseTopK::kKeyLanes;
    Reg::RegTensor<ScoreT> limit;
    Reg::Duplicate(limit, threshold);
    Reg::ClearSpr<SpecialPurposeReg::AR>();
    Reg::UnalignRegForStore unalign;
    for (uint32_t offset = 0U; offset < count; offset += kKeyLanes) {
        uint32_t remaining = count - offset;
        auto active = Reg::UpdateMask<uint32_t>(remaining);
        Reg::RegTensor<ScoreT> values;
        Reg::RegTensor<uint32_t> id, packed;
        Reg::MaskReg valid;
        Reg::LoadAlign(values, scores + offset);
        Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t> &>(id), static_cast<int32_t>(offset));
        Reg::Compare<ScoreT, CMPMODE::GT>(valid, values, limit, active);
        Reg::Squeeze<uint32_t, Reg::GatherMaskMode::STORE_REG>(packed, id, valid);
        Reg::StoreUnAlign<uint32_t, Reg::PostLiteral::POST_MODE_UPDATE>(output, packed, unalign);
    }
    Reg::StoreUnAlignPost(output, unalign);
}

template <bool Full>
__simd_callee__ inline void SqueezeStreamPositions(__ubuf__ uint32_t *positions, __ubuf__ float *raw,
    __ubuf__ uint32_t *countOut, uint32_t count, float threshold, float futureFloor)
{
    using SparseTopK::kKeyLanes;
    auto all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<float> cut, floor;
    Reg::RegTensor<uint32_t> ids, step;
    Reg::Duplicate(cut, threshold);
    Reg::Duplicate(floor, futureFloor);
    Reg::Duplicate(step, kKeyLanes);
    Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t> &>(ids), 0);
    Reg::ClearSpr<SpecialPurposeReg::AR>();
    Reg::UnalignRegForStore unalign;
    for (uint32_t offset = 0; offset < count; offset += kKeyLanes) {
        uint32_t remaining = count - offset;
        auto active = all;
        if constexpr (!Full) active = Reg::UpdateMask<float>(remaining);
        Reg::RegTensor<float> values;
        Reg::RegTensor<uint32_t> packed;
        Reg::MaskReg selected, aboveFloor;
        Reg::LoadAlign(values, raw + offset);
        Reg::Compare<float, CMPMODE::GT>(selected, values, cut, active);
        Reg::Compare<float, CMPMODE::GE>(aboveFloor, values, floor, active);
        Reg::And(selected, selected, aboveFloor, all);
        Reg::Squeeze<uint32_t, Reg::GatherMaskMode::STORE_REG>(packed, ids, selected);
        Reg::StoreUnAlign<uint32_t, Reg::PostLiteral::POST_MODE_UPDATE>(positions, packed, unalign);
        Reg::Add(ids, ids, step, all);
    }
    Reg::StoreUnAlignPost(positions, unalign);
    asc_mem_bar(VST_VLD);
    asc_storealign_squeeze_status(countOut);
    asc_mem_bar(VST_LD);
}

template <bool FromRaw, bool Refresh, bool Positive = false>
__simd_callee__ inline void GatherStreamCandidatesInline(__ubuf__ uint32_t *destKeys, __ubuf__ uint32_t *destIds,
    __ubuf__ uint32_t *inputKeys, __ubuf__ uint32_t *inputIds, __ubuf__ uint32_t *selected,
    uint32_t count, uint32_t start)
{
    using SparseTopK::kKeyLanes;
    auto all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<uint32_t> zero, signBit, ones, base;
    Reg::Duplicate(zero, 0U);
    Reg::Duplicate(signBit, 0x80000000U);
    Reg::Duplicate(ones, UINT32_MAX);
    Reg::Duplicate(base, start);
    for (uint32_t offset = 0U; offset < count; offset += kKeyLanes) {
        uint32_t remaining = count - offset;
        auto active = Reg::UpdateMask<uint32_t>(remaining);
        Reg::RegTensor<uint32_t> position, key, id;
        Reg::LoadAlign(position, selected + offset);
        Reg::Select(position, position, zero, active);
        Reg::Gather(key, inputKeys, position, all);
        if constexpr (FromRaw && Positive) {
            Reg::Xor(key, key, signBit, all);
        } else if constexpr (FromRaw) {
            Reg::RegTensor<uint32_t> sign, xorMask;
            Reg::RegTensor<float> zeroFloat;
            Reg::MaskReg numericZero, negative;
            Reg::Duplicate(zeroFloat, 0.0f);
            Reg::Compare<float, CMPMODE::EQ>(numericZero,
                reinterpret_cast<Reg::RegTensor<float> &>(key), zeroFloat, all);
            Reg::Select(key, zero, key, numericZero);
            Reg::And(sign, key, signBit, all);
            Reg::Compare<uint32_t, CMPMODE::GT>(negative, sign, zero, all);
            Reg::Select(xorMask, ones, signBit, negative);
            Reg::Xor(key, key, xorMask, all);
        }
        if constexpr (Refresh) {
            Reg::Gather(id, inputIds, position, all);
        } else {
            Reg::Add(id, position, base, all);
        }
        Reg::Select(key, key, zero, active);
        Reg::StoreAlign(destKeys + offset, key, all);
        Reg::StoreAlign(destIds + offset, id, all);
    }
}

template <bool FromRaw, bool Refresh>
__simd_vf__ void GatherStreamCandidates(__ubuf__ uint32_t *destKeys, __ubuf__ uint32_t *destIds,
    __ubuf__ uint32_t *inputKeys, __ubuf__ uint32_t *inputIds, __ubuf__ uint32_t *selected,
    uint32_t count, uint32_t start)
{
    GatherStreamCandidatesInline<FromRaw, Refresh>(
        destKeys, destIds, inputKeys, inputIds, selected, count, start);
}

template <bool FindGreater>
__simd_callee__ inline void ProbeStreamData(__ubuf__ uint32_t *input,
    __ubuf__ uint32_t *flag, uint32_t count, uint32_t reference)
{
    using SparseTopK::kKeyLanes;
    auto all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    auto none = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALLF>();
    Reg::RegTensor<uint32_t> one, zero, limit;
    Reg::Duplicate(one, 1U);
    Reg::Duplicate(zero, 0U);
    Reg::Duplicate(limit, reference);
    Reg::MaskReg seen = none;
    for (uint32_t offset = 0U; offset < count; offset += kKeyLanes) {
        Reg::RegTensor<uint32_t> key;
        Reg::MaskReg selected;
        uint32_t remaining = count - offset;
        auto active = Reg::UpdateMask<uint32_t>(remaining);
        Reg::LoadAlign(key, input + offset);
        if constexpr (FindGreater) {
            Reg::Compare<float, CMPMODE::GT>(selected,
                reinterpret_cast<Reg::RegTensor<float>&>(key),
                reinterpret_cast<Reg::RegTensor<float>&>(limit), active);
        } else {
            Reg::Compare<uint32_t, CMPMODE::NE>(selected, key, limit, active);
        }
        Reg::Or(seen, seen, selected, all);
    }
    Reg::RegTensor<uint32_t> lanes, sum;
    Reg::Select(lanes, one, zero, seen);
    Reg::Reduce<Reg::ReduceType::SUM>(sum, lanes, all);
    uint32_t lane = 1U;
    auto single = Reg::UpdateMask<uint32_t>(lane);
    Reg::StoreAlign(flag, sum, single);
}

__simd_vf__ void DetectStreamUniformSeed(__ubuf__ uint32_t *input, __ubuf__ uint32_t *flag,
    uint32_t count, uint32_t key)
{
    ProbeStreamData<false>(input, flag, count, key);
}

__simd_vf__ void InitUniformStream(__ubuf__ uint32_t *keys, __ubuf__ uint32_t *ids,
    uint32_t keep, uint32_t key)
{
    using SparseTopK::kKeyLanes;
    auto all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<uint32_t> reference, zero;
    Reg::Duplicate(reference, key);
    Reg::Duplicate(zero, 0U);
    for (uint32_t offset=0U; offset<keep; offset+=kKeyLanes) {
        uint32_t remaining = keep - offset;
        auto active = Reg::UpdateMask<uint32_t>(remaining);
        Reg::RegTensor<uint32_t> id, values;
        Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t>&>(id), static_cast<int32_t>(offset));
        Reg::Select(values, reference, zero, active);
        Reg::StoreAlign(keys+offset, values, all);
        Reg::StoreAlign(ids+offset, id, all);
    }
}

template <uint32_t Scan, bool Positive, bool Uniform = false>
__simd_vf__ void AppendStreamCandidates(__ubuf__ uint32_t *destKeys, __ubuf__ uint32_t *destIds,
    __ubuf__ uint32_t *raw, __ubuf__ uint32_t *positions,
    __ubuf__ uint32_t *countOut, uint32_t count, uint32_t start, float threshold, float futureFloor)
{
    if constexpr (Uniform) {
        ProbeStreamData<true>(raw, countOut, count, __builtin_bit_cast(uint32_t, threshold));
        asc_mem_bar(VST_LD);
    }
    if (!Uniform || countOut[0] != 0U) {
        if (count == Scan) {
            SqueezeStreamPositions<true>(positions, reinterpret_cast<__ubuf__ float *>(raw), countOut, count, threshold, futureFloor);
        } else {
            SqueezeStreamPositions<false>(positions, reinterpret_cast<__ubuf__ float *>(raw), countOut, count, threshold, futureFloor);
        }
        const uint32_t accepted = countOut[0] / sizeof(uint32_t);
        GatherStreamCandidatesInline<true, false, Positive>(
            destKeys, destIds, raw, nullptr, positions, accepted, start);
    }
}

__simd_vf__ void FindStreamFutureFloor(__ubuf__ uint32_t *input, __ubuf__ uint32_t *output,
    uint32_t count)
{
    SparseTopK::Detail::PrefixStageFence();
    auto all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<uint32_t> floor;
    Reg::Duplicate(floor, UINT32_MAX);
    for (uint32_t offset = 0U; offset < count; offset += SparseTopK::kKeyLanes) {
        Reg::RegTensor<uint32_t> value;
        Reg::MaskReg less;
        Reg::LoadAlign(value, input + offset);
        Reg::Compare<uint32_t, CMPMODE::LT>(less, value, floor, all);
        Reg::Select(floor, value, floor, less);
    }
    Reg::RegTensor<uint32_t> minimum;
    Reg::Reduce<Reg::ReduceType::MIN>(minimum, floor, all);
    uint32_t one = 1U;
    auto first = Reg::UpdateMask<uint32_t>(one);
    Reg::StoreAlign(output, minimum, first);
}

enum class StreamRankMode { Seed, Refresh, RefreshAfterPrefix, Final };

template <StreamRankMode Mode>
__simd_vf__ void RankStreamCandidates(__ubuf__ uint32_t *keys, __ubuf__ uint32_t *mapping,
    __ubuf__ uint32_t *output, __ubuf__ uint32_t *histogram, uint32_t count,
    uint32_t aligned, uint32_t keep)
{
    using Offsets = SparseTopK::DefaultHighPrefixWorkspace;
    using SparseTopK::Detail::PrefixStageFence;
    auto b0 = histogram + Offsets::kBucket0Offset;
    auto b1 = histogram + Offsets::kBucket1Offset;
    auto b2 = histogram + Offsets::kBucket2Offset;
    auto b3 = histogram + Offsets::kBucket3Offset;
    auto rank = histogram + Offsets::kRankOffset;
    const uint16_t loops = aligned / kRadixBlockElements;
    if constexpr (Mode != StreamRankMode::Seed && Mode != StreamRankMode::RefreshAfterPrefix) {
        SparseTopK::Detail::FindHighPrefixRank(keys, histogram, b0, b1, b2, rank,
            loops, aligned - keep + 1U);
    }
    SparseTopK::Detail::RefineLowSuffixRank(keys, histogram, b0, b1, b2, b3, rank, loops);
    PrefixStageFence();
    if constexpr (Mode == StreamRankMode::Final) {
        SparseTopK::Detail::GatherPrefixFinalIds(output, keys, mapping, rank, count, keep);
    } else {
        SparseTopK::Detail::GatherPrefixFinalIds<true>(output, keys, nullptr, rank, count, keep);
        PrefixStageFence();
        GatherStreamCandidatesInline<false,true>(keys, mapping, keys, mapping, output, keep, 0U);
    }
}

__aicore__ inline uint32_t RowsPerDmaUnit(uint32_t stride)
{
    uint32_t rows = 1U;
    while ((rows * stride) % 8U != 0U) {
        ++rows;
    }
    return rows;
}

class Selector final {
    enum class WholeRowPrefixMode { Compact, Wide };

    enum class SelectionOutput {
        SelectedIds,
        AscendingIds,
        ConsecutiveIds,
    };

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510) && \
    defined(ORIG_DTYPE_QUERY) && defined(DT_FLOAT16) && defined(DT_BF16) && \
    ((ORIG_DTYPE_QUERY == DT_FLOAT16) || (ORIG_DTYPE_QUERY == DT_BF16))
    friend struct IdCompactBatchPolicy;
#endif
public:
    __aicore__ inline void Init(GM_ADDR scores, GM_ADDR actualKvLengths,
                                GM_ADDR cuSeqLens, GM_ADDR selectedIds,
                                uint32_t groups, uint32_t tokens,
                                uint64_t scoreStrideGroup,
                                uint64_t scoreStrideToken, uint32_t rout,
                                uint32_t maxRegionLen, uint32_t topK,
                                uint32_t maskMode, uint32_t regionSize,
                                uint32_t numRequests,
                                uint32_t usedCubeCores, TPipe *pipe,
                                bool alignedSelection = false,
                                uint32_t batchBegin = 0U, uint32_t batchCount = 0U,
                                GM_ADDR gbsaIdx = nullptr, bool tokenMajor = false)
    {
        groups_ = groups;
        totalTokens_ = tokens;
        tokens_ = batchCount != 0U ? batchCount : tokens;
        batchBegin_ = batchBegin;
        gbsaOutput_ = gbsaIdx != nullptr;
        batchScratch_ = !gbsaOutput_ && alignedSelection && batchCount != 0U;
        scoreStrideGroup_ = scoreStrideGroup;
        scoreStrideToken_ = scoreStrideToken;
        maxRegionLen_ = Min(maxRegionLen, rout);
        topK_ = topK;
        selectedStride_ = gbsaOutput_ ? AlignUp(topK + 1U, 8U) :
            (alignedSelection ? AlignUp(topK, 8U) : topK);
        maskMode_ = maskMode;
        tokenMajor_ = tokenMajor && groups > 1U && maskMode == 3U;
        regionSize_ = regionSize;
        numRequests_ = numRequests;
        cachedRequest_ = numRequests;
        usedCubeCores_ = usedCubeCores;
        pipe_ = pipe;
        scores_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scores));
        selectedIds_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(gbsaOutput_ ? gbsaIdx : selectedIds));
        if (gbsaOutput_) {
            counts_ = reinterpret_cast<__gm__ int32_t *>(selectedIds);
        }
        if (maskMode_ == 3U) {
            actualKvLengths_ = reinterpret_cast<__gm__ int32_t *>(actualKvLengths);
            cuSeqLens_ = reinterpret_cast<__gm__ int32_t *>(cuSeqLens);
        }
        // 评分释放并重置流水后，为每个 AIV 独立申请工作区。
        pipe_->InitBuffer(ub_, SelectionWorkspace::kBytes);
        LocalTensor<uint8_t> base = ub_.Get<uint8_t>();
        score_ = base[SelectionWorkspace::kScore].ReinterpretCast<float>();
        index_ = base[SelectionWorkspace::kIndex].ReinterpretCast<uint32_t>();
        sortTmp_ = base[SelectionWorkspace::kSort].ReinterpretCast<float>();
        chunkSorted_ = base[SelectionWorkspace::kChunk].ReinterpretCast<float>();
        retained_ = base[SelectionWorkspace::kRetained].ReinterpretCast<float>();
        merge_ = base[SelectionWorkspace::kMerge].ReinterpretCast<float>();
        orderValues_ = base[SelectionWorkspace::kOrderValues].ReinterpretCast<float>();
        orderIndices_ = base[SelectionWorkspace::kOrderIds].ReinterpretCast<uint32_t>();
    }

    __aicore__ inline void Process()
    {
        RowPartition partition;
        if (!PrepareRows(partition)) {
            return;
        }
        ProcessRows(partition);
    }

    __aicore__ inline void ProcessRequests(GM_ADDR plan)
    {
        if (plan == nullptr) {
            Process();
            return;
        }
        GlobalTensor<uint32_t> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(plan));
        DataCacheCleanAndInvalid<uint32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(gm[0]);
        const uint32_t encoded = gm.GetValue(0U);
        preferFinalPrefix_ = (encoded & (1U << 31U)) != 0U;
        const uint32_t count = encoded & 0xffU;
        if (count == 0U) {
            Process();
            return;
        }
        const uint32_t worker = GetBlockIdx();
        const uint32_t group = worker / 4U;
        if (group < count) {
            const uint32_t requests = gm.GetValue(group / 2U + 1U) >> ((group % 2U) * 16U);
            ProcessRow((requests & 0xffU) * 4U + worker % 4U);
            const uint32_t second = (requests >> 8U) & 0xffU;
            if (second != 0xffU) {
                ProcessRow(second * 4U + worker % 4U);
            }
        }
        FinishGbsaWrites();
    }

private:
    struct RowPartition {
        uint64_t rows;
        uint64_t rowUnits;
        uint32_t rowsPerUnit;
        uint32_t workerCount;
        uint32_t worker;
    };

    __aicore__ inline void ProcessRows(const RowPartition &partition)
    {
        const bool tokenMajor = tokenMajor_ && partition.rowsPerUnit == 1U;
        const auto firstIds = orderIndices_;
        auto nextIds = firstIds;
        // Amortize the extra UB slice over two steady-state writes between fill and drain.
        constexpr uint32_t kMinimumPipelinedRows = 4U;
        const uint64_t lastRequiredUnit = partition.worker +
            static_cast<uint64_t>(kMinimumPipelinedRows - 1U) * partition.workerCount;
        overlapGbsaStores_ = gbsaOutput_ && topK_ % 64U == 0U &&
            2U * selectedStride_ <= kMaxTopK + 8U &&
            lastRequiredUnit < partition.rowUnits;
        if (overlapGbsaStores_) {
            nextIds = firstIds[selectedStride_];
        }
        for (uint64_t unit = partition.worker; unit < partition.rowUnits; unit += partition.workerCount) {
            const uint64_t begin = unit * partition.rowsPerUnit;
            const uint64_t end = Min(static_cast<uint32_t>(partition.rows - begin), partition.rowsPerUnit) + begin;
            for (uint64_t row = begin; row < end; ++row) {
                const uint64_t logicalRow = tokenMajor
                    ? (row % groups_) * tokens_ + row / groups_ : row;
                ProcessRow(static_cast<uint32_t>(logicalRow));
                if (overlapGbsaStores_) {
                    const auto written = orderIndices_;
                    orderIndices_ = nextIds;
                    nextIds = written;
                }
            }
        }
        FinishGbsaWrites();
        orderIndices_ = firstIds;
    }

    __aicore__ inline void FinishGbsaWrites() const
    {
        if (gbsaOutput_) {
            if (gbsaStorePending_) {
                WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
            }
            DataSyncBarrier<MemDsbT::DDR>();
        }
    }

    // Adjacent unaligned rows retain the same AIV DMA owner in both paths.
    __aicore__ inline bool PrepareRows(RowPartition &partition) const
    {
        if (topK_ == 0U || topK_ > kMaxTopK || groups_ == 0U ||
            tokens_ == 0U || usedCubeCores_ == 0U) {
            return false;
        }
        partition.rows = static_cast<uint64_t>(groups_) * tokens_;
        partition.rowsPerUnit = RowsPerDmaUnit(selectedStride_);
        partition.rowUnits = (partition.rows + partition.rowsPerUnit - 1U) / partition.rowsPerUnit;
        partition.workerCount = SelectionWorkerCount(partition.rowUnits);
        partition.worker = GetBlockIdx();
        return partition.worker < partition.workerCount && partition.worker < partition.rowUnits;
    }

    __aicore__ inline uint32_t SelectionWorkerCount(uint64_t rowUnits) const
    {
        const uint32_t available = usedCubeCores_ * GetTaskRation();
        // Fill the last round without increasing the maximum rows per AIV.
        // This spreads the DMA load across rounds for uniform long histories.
        if (maskMode_ == 0U && topK_ <= kNativeTopK &&
            maxRegionLen_ >= 2U * WidePrefixWorkspace::kMaxElements &&
            rowUnits > available) {
            const uint64_t rounds = (rowUnits + available - 1U) / available;
            return static_cast<uint32_t>((rowUnits + rounds - 1U) / rounds);
        }
        return available;
    }

    __aicore__ inline uint32_t FindRequest(uint32_t token) const
    {
        // 请求前缀和单调，异常输入由 Host 校验。
        if (numRequests_ <= 1U) {
            return 0U;
        }
        uint32_t lo = 0U;
        uint32_t hi = numRequests_;
        while (lo + 1U < hi) {
            const uint32_t mid = (lo + hi) / 2U;
            if (cuSeqLens_[mid] <= static_cast<int32_t>(token)) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        return lo;
    }

    __aicore__ inline uint32_t HistoryLength(uint32_t token) const
    {
        if (maskMode_ != 3U) {
            return maxRegionLen_;
        }
        if (numRequests_ == 0U) {
            return 0U;
        }
        const uint32_t request = FindRequest(token);
        const int64_t requestStart = cuSeqLens_ == nullptr ? 0 : cuSeqLens_[request];
        const int64_t localToken = static_cast<int64_t>(token) - requestStart;
        // Share scoring's zero-based position derived from the effective KV length.
        if (cachedRequest_ != request) {
            const uint32_t requestEnd = cuSeqLens_ == nullptr
                ? totalTokens_ : static_cast<uint32_t>(cuSeqLens_[request + 1U]);
            cachedFirstPosition_ = IndexerRegionScorePaged::RequestFirstTokenPosition(
                actualKvLengths_[request], static_cast<uint32_t>(requestStart), requestEnd);
            cachedRequest_ = request;
        }
        const int64_t position = cachedFirstPosition_ + (localToken < 0 ? 0 : localToken);
        if (position <= 0 || regionSize_ == 0U) {
            cachedCurrentRegion_ = regionSize_ == 0U ? 0 : static_cast<int32_t>(
                position / regionSize_ - (position < 0 && position % regionSize_ != 0));
            return 0U;
        }
        const uint64_t visible = static_cast<uint64_t>(position) / regionSize_;
        cachedCurrentRegion_ = static_cast<int32_t>(visible);
        return visible >= maxRegionLen_ ? maxRegionLen_ : static_cast<uint32_t>(visible);
    }

    __aicore__ inline void HeapSwap(uint32_t left, uint32_t right)
    {
        const float score = orderValues_.GetValue(left);
        const uint32_t id = orderIndices_.GetValue(left);
        orderValues_.SetValue(left, orderValues_.GetValue(right));
        orderIndices_.SetValue(left, orderIndices_.GetValue(right));
        orderValues_.SetValue(right, score);
        orderIndices_.SetValue(right, id);
    }

    // 最小堆根保存当前最差候选。
    __aicore__ inline void SiftScoreHeap(uint32_t root, uint32_t count)
    {
        while (2U * root + 1U < count) {
            uint32_t child = 2U * root + 1U;
            if (child + 1U < count &&
                ScoreWorse(orderValues_.GetValue(child + 1U), orderIndices_.GetValue(child + 1U),
                           orderValues_.GetValue(child), orderIndices_.GetValue(child))) {
                ++child;
            }
            if (!ScoreWorse(orderValues_.GetValue(child), orderIndices_.GetValue(child),
                            orderValues_.GetValue(root), orderIndices_.GetValue(root))) {
                return;
            }
            HeapSwap(child, root);
            root = child;
        }
    }

    __aicore__ inline void Consider(float value, uint32_t id, uint32_t &retained)
    {
        // 有序比较同时排除 NaN 和无效分数哨兵。
        if (!(value > kInvalidScore)) {
            return;
        }
        if (retained < topK_) {
            uint32_t pos = retained++;
            while (pos > 0U) {
                const uint32_t parent = (pos - 1U) / 2U;
                if (!ScoreWorse(value, id, orderValues_.GetValue(parent),
                                orderIndices_.GetValue(parent))) {
                    break;
                }
                orderValues_.SetValue(pos, orderValues_.GetValue(parent));
                orderIndices_.SetValue(pos, orderIndices_.GetValue(parent));
                pos = parent;
            }
            orderValues_.SetValue(pos, value);
            orderIndices_.SetValue(pos, id);
        } else if (ScoreWorse(orderValues_.GetValue(0U), orderIndices_.GetValue(0U),
                              value, id)) {
            orderValues_.SetValue(0U, value);
            orderIndices_.SetValue(0U, id);
            SiftScoreHeap(0U, retained);
        }
    }

    __aicore__ inline void SelectHistoryTopK(uint32_t group, uint32_t token,
                                              uint32_t history, uint32_t &retained)
    {
        if (topK_ <= kSmallHeapMaxTopK) {
            if (history > kRadixTile) {
                SelectHistoryTopKRadixHeapSmall(group, token, history, retained);
            } else if (history >= kSmallRadixMinElements) {
                SelectHistoryTopKRadix(group, token, history);
            } else {
                SelectHistoryTopKShortHeap(group, token, history, retained);
            }
            return;
        }
        if (history <= topK_) {
            SelectHistoryTopKShortRow(group, token, history);
            return;
        }
        bool nativeWindow = false;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510) && \
    defined(ORIG_DTYPE_QUERY) && defined(DT_FLOAT16) && defined(DT_BF16) && \
    ((ORIG_DTYPE_QUERY == DT_FLOAT16) || (ORIG_DTYPE_QUERY == DT_BF16))
        nativeWindow = topK_ <= SelectionWorkspace::kJointExtra && history > kRadixTile;
#endif
        // IRS owns the row-length choice between independent TopK entries.
        if (history <= SparseTopK::kMaxElements && (!nativeWindow || topK_ <= kNativeTopK)) {
            SelectWholeRowPrefixTopK<WholeRowPrefixMode::Compact>(group, token, history);
            return;
        }
        if (!nativeWindow && preferFinalPrefix_ && maskMode_ == 3U && groups_ == 1U &&
            !gbsaOutput_ && topK_ == kNativeTopK &&
            history <= StreamTopKWorkspace::kSeed + StreamTopKWorkspace::kScan) {
            SelectSingleSuffixPrefixTopK(group, token, history);
            return;
        }
        if (history > SparseTopK::kMaxElements &&
            (topK_ <= kNativeTopK || (!nativeWindow && history > WidePrefixWorkspace::kMaxElements)) &&
            (topK_ <= kNativeTopK
                ? TryStreamTopK<StreamTopKWorkspace::kScan>(group, token, history)
                : TryStreamTopK<kRadixTile>(group, token, history))) {
            return;
        }
        if (!nativeWindow && history <= WidePrefixWorkspace::kMaxElements) {
            SelectWholeRowPrefixTopK<WholeRowPrefixMode::Wide>(group, token, history);
        } else {
            SelectHistoryTopKWindows(group, token, history);
        }
    }

    __aicore__ inline void SelectHistoryTopKShortHeap(uint32_t group, uint32_t token,
                                                      uint32_t history, uint32_t &retained)
    {
        retained = 0U;
        const uint64_t rowOffset = ScoreOffset(group, token);
        DataCopyExtParams params{1U, static_cast<uint32_t>(history * sizeof(float)), 0U, 0U, 0U};
        DataCopyPadExtParams<float> pad{false, 0U, 0U, 0.0F};
        DataCopyPad(score_, scores_[rowOffset], params, pad);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        for (uint32_t i = 0U; i < history; ++i) {
            Consider(score_.GetValue(i), i, retained);
        }
    }

    __aicore__ inline void FilterRadixCandidates(LocalTensor<uint32_t> ids,
        LocalTensor<uint32_t> keys, uint32_t aligned)
    {
        LocalTensor<uint32_t> hist = chunkSorted_.ReinterpretCast<uint32_t>();
        LocalTensor<uint32_t> bucket0 = hist[1U * SparseTopK::kHistogramBins];
        LocalTensor<uint32_t> bucket1 = hist[2U * SparseTopK::kHistogramBins];
        LocalTensor<uint32_t> bucket2 = hist[3U * SparseTopK::kHistogramBins];
        LocalTensor<uint32_t> bucket3 = hist[4U * SparseTopK::kHistogramBins];
        LocalTensor<uint32_t> kth = hist[5U * SparseTopK::kHistogramBins];
        SparseTopK::SelectRadixWindow<false>(
            ids, index_, keys, hist, bucket0, bucket1, bucket2, bucket3, kth, topK_, aligned);
    }

    __aicore__ inline void CollectRadixHeapCandidates(LocalTensor<uint32_t> ids, LocalTensor<uint32_t> keys,
        uint32_t count, uint32_t start, uint32_t &retained)
    {
        const uint32_t candidateCount = count > topK_ ? topK_ : count;
        for (uint32_t i = 0U; i < candidateCount; ++i) {
            const uint32_t localId = count > topK_ ? ids.GetValue(i) : i;
            if (localId < count) {
                const uint32_t key = keys.GetValue(localId);
                if (key != 0U) {
                    Consider(DecodeRadixKey(key), start + localId, retained);
                }
            }
        }
    }

    __aicore__ inline void CheckUniformRadixTile(uint32_t count)
    {
        // 最大最小值及求和联合检查同分有效行，拒绝 NaN。
        constexpr uint32_t kReductionStride = kDmaBlockBytes / sizeof(float);
        ReduceMax(score_, sortTmp_, merge_, static_cast<int32_t>(count), false);
        PipeBarrier<PIPE_V>();
        ReduceMin(score_[kReductionStride], sortTmp_, merge_, static_cast<int32_t>(count), false);
        PipeBarrier<PIPE_V>();
        ReduceSum(score_[2U * kReductionStride], sortTmp_, merge_, static_cast<int32_t>(count));
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        const float minimum = score_.GetValue(kReductionStride);
        const float maximum = score_.GetValue(0U);
        const float total = score_.GetValue(2U * kReductionStride);
        if (minimum == maximum && maximum > kInvalidScore &&
            total == maximum * static_cast<float>(count)) {
            selectionOutput_ = SelectionOutput::ConsecutiveIds;
            // 单窗口路径直接返回连续编号。
            return;
        }
    }

    __aicore__ __attribute__((always_inline)) inline void SortAscendingIds(
        LocalTensor<uint32_t> ids, LocalTensor<float> scratch, uint32_t repeats)
    {
        Sort<float, true>(merge_, orderValues_, ids, scratch, repeats);
        PipeBarrier<PIPE_V>();
        ExtractAscendingIds(reinterpret_cast<__ubuf__ uint32_t *>(orderIndices_.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint32_t *>(merge_.GetPhyAddr()), topK_);
    }

    __aicore__ inline void TryAscendingRadixIds(LocalTensor<uint32_t> ids, LocalTensor<uint32_t> keys, uint32_t count)
    {
        // 无效候选已填充负无穷及无效编号，统一按编号进行向量排序。
        const uint32_t alignedTopK = (topK_ + 63U) / 64U * 64U;
        PipeBarrier<PIPE_V>();
        PrepareIdsSort<IdSortLayout::IndexedKeys>(
            reinterpret_cast<__ubuf__ float *>(orderValues_.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint32_t *>(orderIndices_.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint32_t *>(keys.GetPhyAddr()), topK_, alignedTopK,
            reinterpret_cast<__ubuf__ uint32_t *>(ids.GetPhyAddr()), count);
        PipeBarrier<PIPE_V>();
        SortAscendingIds(orderIndices_, sortTmp_, alignedTopK / 32U);
        selectionOutput_ = SelectionOutput::AscendingIds;
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
    }

    __aicore__ inline float DecodeRadixKey(uint32_t key) const
    {
        const uint32_t bits = (key & 0x80000000U) != 0U
            ? key ^ 0x80000000U : ~key;
        return __builtin_bit_cast(float, bits);
    }

    // 小 K 每块基数筛选后合入小堆，避免重复基数合并。
    __aicore__ inline void SelectHistoryTopKRadixHeapSmall(uint32_t group, uint32_t token,
                                                           uint32_t history, uint32_t &retained)
    {
        const uint64_t rowOffset = ScoreOffset(group, token);
        LocalTensor<uint32_t> ids = sortTmp_.ReinterpretCast<uint32_t>();
        LocalTensor<uint32_t> keys = merge_.ReinterpretCast<uint32_t>();
        retained = 0U;
        for (uint32_t start = 0U; start < history; start += kRadixTile) {
            const uint32_t count = Min(kRadixTile, history - start);
            const uint32_t aligned = AlignUp(count, kRadixBlockElements);
            QueueScoreTile(merge_, rowOffset + start, count, EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            SparseTopK::PrepareFp32Keys(reinterpret_cast<__ubuf__ uint32_t *>(keys.GetPhyAddr()), count, aligned, kInvalidScore);
            PipeBarrier<PIPE_V>();
            if (count > topK_) {
                FilterRadixCandidates(ids, keys, aligned);
            }
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            CollectRadixHeapCandidates(ids, keys, count, start, retained);
        }
    }

    __aicore__ inline void QueueScoreTile(LocalTensor<float> tile, uint64_t row, uint32_t count, int32_t event)
    {
        DataCopyExtParams cp{1U, count * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
        DataCopyPadExtParams<float> pad{false, 0U, 0U, 0.0f};
        DataCopyPad(tile, scores_[row], cp, pad);
        SetFlag<HardEvent::MTE2_V>(event);
    }

    template <uint32_t Scan>
    __aicore__ inline bool TryStreamTopK(uint32_t group, uint32_t token,
        uint32_t history)
    {
        using WS = StreamTopKWorkspace;
        using Offsets = SparseTopK::DefaultHighPrefixWorkspace;
        auto base = ub_.Get<uint8_t>();
        auto keys = reinterpret_cast<__ubuf__ uint32_t *>(base.GetPhyAddr());
        auto ids = reinterpret_cast<__ubuf__ uint32_t *>(base[WS::kIds].GetPhyAddr());
        auto tile = base[WS::kTile].ReinterpretCast<float>();
        auto raw = reinterpret_cast<__ubuf__ uint32_t *>(tile.GetPhyAddr());
        auto h = base[WS::kHistogram].ReinterpretCast<uint32_t>();
        auto hist = reinterpret_cast<__ubuf__ uint32_t *>(h.GetPhyAddr());
        auto output = reinterpret_cast<__ubuf__ uint32_t *>(orderIndices_.GetPhyAddr());
        const uint64_t row = ScoreOffset(group, token);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        QueueScoreTile(tile, row, WS::kSeed, EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        SparseTopK::PrepareFp32Keys(raw, WS::kSeed, WS::kSeed, kInvalidScore);
        SparseTopK::Detail::SelectHighPrefixVF<Offsets, false>(
            raw, nullptr, hist, WS::kSeed, topK_);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        uint32_t key = (h.GetValue(Offsets::kBucket0Offset) << SparseTopK::kHighByteShift) |
            (h.GetValue(Offsets::kBucket1Offset) << SparseTopK::kSecondByteShift);
        if (key == 0U) return false;
        const uint32_t seedCount = topK_ + h.GetValue(Offsets::kRankOffset) - 1U;
        bool uniform = false;
        if (seedCount == WS::kSeed) {
            auto stage = tile.ReinterpretCast<uint32_t>();
            const uint32_t seedKey = stage.GetValue(0U);
            DetectStreamUniformSeed(raw, hist + Offsets::kCountOffset, WS::kSeed, seedKey);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            uniform = h.GetValue(Offsets::kCountOffset) == 0U;
            if (uniform) {
                key = seedKey;
                InitUniformStream(keys, ids, topK_, key);
            }
        }
        if (!uniform) {
            CompactWideHighPrefix(ids, raw, hist, WS::kSeed);
            PipeBarrier<PIPE_V>();
            GatherStreamCandidates<false,false>(keys, ids, raw, nullptr, ids, seedCount, 0U);
            const uint32_t padded = AlignUp(seedCount, SparseTopK::kKeyLanes);
            const uint32_t seedAligned = AlignUp(padded, kRadixBlockElements);
            if (seedAligned != padded) {
                Duplicate(base[padded * sizeof(uint32_t)].ReinterpretCast<uint32_t>(), 0U, seedAligned - padded);
            }
            RankStreamCandidates<StreamRankMode::Seed>(keys, ids, output, hist, seedCount, seedAligned, topK_);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            key = h.GetValue(Offsets::kRankOffset);
        }
        uint32_t size = AlignUp(topK_, SparseTopK::kKeyLanes);
        float futureFloor = kInvalidScore;
        bool triedFutureFloor = false;
        auto tiles = tile;
        uint32_t stage = 0U;
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        QueueScoreTile(tiles, row + WS::kSeed, Min(history - WS::kSeed, Scan), EVENT_ID0);
        for (uint32_t begin = WS::kSeed; begin < history; begin += Scan) {
            const uint32_t count = Min(history - begin, Scan);
            WaitFlag<HardEvent::MTE2_V>(stage == 0U ? EVENT_ID0 : EVENT_ID1);
            const uint32_t next = begin + count;
            if (next < history) {
                QueueScoreTile(tiles[(1U - stage) * Scan], row + next,
                    Min(history - next, Scan), stage == 0U ? EVENT_ID1 : EVENT_ID0);
            }
            if (size + AlignUp(count, SparseTopK::kKeyLanes) > WS::kCapacity ||
                (topK_ <= kNativeTopK && history >= 2U * WidePrefixWorkspace::kMaxElements &&
                 size > topK_ + WS::kRefreshSlack)) {
                const uint32_t aligned = AlignUp(size, kRadixBlockElements);
                if (aligned != size)
                    Duplicate(base[size * sizeof(uint32_t)].ReinterpretCast<uint32_t>(), 0U, aligned - size);
                bool prefixReady = false;
                bool compacted = false;
                // The final ping1 DMA has finished, so ping0 is free for positions.
                if (preferFinalPrefix_ && Scan == WS::kScan && stage == 1U && next == history &&
                    size + AlignUp(count, SparseTopK::kKeyLanes) > WS::kCapacity) {
                    SparseTopK::Detail::SelectHighPrefixVF<Offsets, false>(
                        keys, nullptr, hist, aligned, topK_);
                    SetFlag<HardEvent::V_S>(EVENT_ID0);
                    WaitFlag<HardEvent::V_S>(EVENT_ID0);
                    prefixReady = true;
                    const uint32_t compactCount = topK_ + h.GetValue(Offsets::kRankOffset) - 1U;
                    const uint32_t padded = AlignUp(compactCount, SparseTopK::kKeyLanes);
                    if (compactCount <= Scan &&
                        padded + AlignUp(count, SparseTopK::kKeyLanes) <= WS::kCapacity) {
                        const uint32_t pivot =
                            (h.GetValue(Offsets::kBucket0Offset) << SparseTopK::kHighByteShift) |
                            (h.GetValue(Offsets::kBucket1Offset) << SparseTopK::kSecondByteShift);
                        CompactWideHighPrefix(raw, keys, hist, aligned);
                        PipeBarrier<PIPE_V>();
                        GatherStreamCandidates<false, true>(
                            keys, ids, keys, ids, raw, compactCount, 0U);
                        PipeBarrier<PIPE_V>();
                        key = key > pivot ? key : pivot;
                        size = padded;
                        compacted = true;
                    }
                }
                if (!compacted) {
                    if (prefixReady) {
                        RankStreamCandidates<StreamRankMode::RefreshAfterPrefix>(
                            keys, ids, output, hist, size, aligned, topK_);
                    } else {
                        RankStreamCandidates<StreamRankMode::Refresh>(
                            keys, ids, output, hist, size, aligned, topK_);
                    }
                    SetFlag<HardEvent::V_S>(EVENT_ID0);
                    WaitFlag<HardEvent::V_S>(EVENT_ID0);
                    key = h.GetValue(Offsets::kRankOffset);
                    size = AlignUp(topK_, SparseTopK::kKeyLanes);
                }
            }
            auto chunk = reinterpret_cast<__ubuf__ uint32_t *>(tiles[stage*Scan].GetPhyAddr());
            if (uniform) {
                AppendStreamCandidates<Scan, false, true>(keys + size, ids + size, chunk, ids + size,
                    hist + Offsets::kCountOffset, count, begin, DecodeRadixKey(key), futureFloor);
            } else if (history >= 4U * WidePrefixWorkspace::kMaxElements &&
                       (key & SparseTopK::kKeySignBit) != 0U) {
                AppendStreamCandidates<Scan, true>(keys + size, ids + size, chunk, ids + size,
                    hist + Offsets::kCountOffset, count, begin, DecodeRadixKey(key), futureFloor);
            } else {
                AppendStreamCandidates<Scan, false>(keys + size, ids + size, chunk, ids + size,
                    hist + Offsets::kCountOffset, count, begin, DecodeRadixKey(key), futureFloor);
            }
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            const uint32_t accepted = h.GetValue(Offsets::kCountOffset) / sizeof(uint32_t);
            size += AlignUp(accepted, SparseTopK::kKeyLanes);
            uniform = uniform && accepted == 0U;
            if (!triedFutureFloor && topK_ == kNativeTopK && next < history &&
                accepted > WS::kRefreshSlack) {
                triedFutureFloor = true;
                // The consumed ping slot is dead; the next DMA owns the other slot.
                // K valid future scores certify that a winner cannot lie below their minimum.
                auto certificate = tiles[stage * Scan];
                const auto event = stage == 0U ? EVENT_ID0 : EVENT_ID1;
                SetFlag<HardEvent::V_MTE2>(event);
                WaitFlag<HardEvent::V_MTE2>(event);
                QueueScoreTile(certificate, row + history - topK_, topK_, event);
                WaitFlag<HardEvent::MTE2_V>(event);
                auto words = reinterpret_cast<__ubuf__ uint32_t *>(certificate.GetPhyAddr());
                SparseTopK::PrepareFp32Keys(words, topK_, topK_, kInvalidScore);
                FindStreamFutureFloor(words, hist + Offsets::kCountOffset, topK_);
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
                const uint32_t floorKey = h.GetValue(Offsets::kCountOffset);
                if (floorKey != 0U) futureFloor = DecodeRadixKey(floorKey);
            }
            stage = 1U - stage;
        }
        const uint32_t aligned = AlignUp(size, kRadixBlockElements);
        if (aligned != size) {
            Duplicate(base[size * sizeof(uint32_t)].ReinterpretCast<uint32_t>(), 0U, aligned - size);
        }
        if (size == AlignUp(topK_, SparseTopK::kKeyLanes)) {
            CopyPaddedWords(output, ids, topK_);
        } else {
            RankStreamCandidates<StreamRankMode::Final>(keys, ids, output, hist, size, aligned, topK_);
        }
        selectionOutput_ = SelectionOutput::AscendingIds;
        return true;
    }

    // Wide rows keep their bounded positions workspace and exact underfill handling.
    __aicore__ inline void FinishWidePrefixTopK(LocalTensor<uint8_t> base,
        uint32_t history, uint32_t aligned)
    {
        using Offsets = SparseTopK::DefaultHighPrefixWorkspace;
        auto keys = base.ReinterpretCast<uint32_t>();
        auto positions = base[WidePrefixWorkspace::kPositions].ReinterpretCast<uint32_t>();
        auto hist = base[WidePrefixWorkspace::kHistogram].ReinterpretCast<uint32_t>();
        auto input = reinterpret_cast<__ubuf__ uint32_t *>(keys.GetPhyAddr());
        auto mapping = reinterpret_cast<__ubuf__ uint32_t *>(positions.GetPhyAddr());
        auto histogram = reinterpret_cast<__ubuf__ uint32_t *>(hist.GetPhyAddr());
        SparseTopK::Detail::SelectHighPrefixVF<Offsets, false>(
            input, nullptr, histogram, aligned, topK_);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        // After subtracting lower bins, rank - 1 is the number of extra prefix candidates.
        const uint32_t compactCount = topK_ + hist.GetValue(Offsets::kRankOffset) - 1U;
        auto output = reinterpret_cast<__ubuf__ uint32_t *>(orderIndices_.GetPhyAddr());
        if (compactCount > WidePrefixWorkspace::kMaxPositions) {
            // Key zero marks invalid entries. Valid scores are greater than kInvalidScore,
            // whose sortable key has a nonzero high halfword.
            if ((hist.GetValue(Offsets::kBucket0Offset) | hist.GetValue(Offsets::kBucket1Offset)) == 0U) {
                Duplicate(orderIndices_, UINT32_MAX, topK_);
                PipeBarrier<PIPE_V>();
                CompactValidIds<uint32_t>(output, input, history, 0U);
            } else {
                SparseTopK::Detail::SelectLowSuffixVF<Offsets, true>(
                    input, nullptr, histogram, output, history, aligned, topK_);
            }
        } else {
            CompactWideHighPrefix(mapping, input, histogram, aligned);
            SparseTopK::Detail::SelectLowSuffixVF<>(input, mapping, histogram, output,
                compactCount, AlignUp(compactCount, kRadixBlockElements), topK_);
        }
    }

    template <WholeRowPrefixMode Mode, class Workspace = SparseTopK::DefaultHighPrefixWorkspace>
    __aicore__ inline void SelectWholeRowPrefixTopK(uint32_t group, uint32_t token,
        uint32_t history)
    {
        auto base = ub_.Get<uint8_t>();
        auto keys = base.ReinterpretCast<uint32_t>();
        const uint32_t aligned = AlignUp(history, kRadixBlockElements);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        QueueScoreTile(keys.ReinterpretCast<float>(), ScoreOffset(group, token), history, EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        SparseTopK::PrepareFp32Keys(reinterpret_cast<__ubuf__ uint32_t *>(keys.GetPhyAddr()), history, aligned, kInvalidScore);
        if constexpr (Mode == WholeRowPrefixMode::Wide) {
            FinishWidePrefixTopK(base, history, aligned);
        } else {
            // Dispatch guarantees supported dimensions; PadUnderfill makes sparse rows succeed.
            SparseTopK::SelectHighPrefixIds<SparseTopK::NoMask, Workspace, true>(
                base, orderIndices_, history, topK_);
        }
        selectionOutput_ = SelectionOutput::AscendingIds;
    }

    __aicore__ __attribute__((noinline)) inline void SelectSingleSuffixPrefixTopK(
        uint32_t group, uint32_t token, uint32_t history)
    {
        using Workspace = SparseTopK::HighPrefixWorkspace<
            StreamTopKWorkspace::kSeed + StreamTopKWorkspace::kScan, kNativeTopK>;
        static_assert(Workspace::kWorkspaceBytes <= SelectionWorkspace::kOrderIds);
        SelectWholeRowPrefixTopK<WholeRowPrefixMode::Compact, Workspace>(group, token, history);
    }

    // A row with at most K candidates only needs preparation and final ordering.
    __aicore__ inline void SelectHistoryTopKShortRow(uint32_t group, uint32_t token,
        uint32_t history)
    {
        auto raw = merge_.ReinterpretCast<float>();
        DataCopyExtParams copy{1U, history * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
        DataCopyPadExtParams<float> pad{false, 0U, 0U, 0.0F};
        DataCopyPad(raw, scores_[ScoreOffset(group, token)], copy, pad);
        Duplicate(orderIndices_, UINT32_MAX, topK_);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        PipeBarrier<PIPE_V>();
        CompactValidIds<float>(reinterpret_cast<__ubuf__ uint32_t *>(orderIndices_.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float *>(raw.GetPhyAddr()), history, kInvalidScore);
        selectionOutput_ = SelectionOutput::AscendingIds;
    }

    // Both window fallbacks share raw tiles bounded by the existing combined-key region.
    __aicore__ inline void SelectHistoryTopKWindows(uint32_t group, uint32_t token,
        uint32_t history)
    {
        constexpr uint32_t combinedCapacity =
            (SelectionWorkspace::kOrderValues - SelectionWorkspace::kMerge) / sizeof(uint32_t);
        constexpr uint32_t incomingCapacity =
            (SelectionWorkspace::kMerge - SelectionWorkspace::kRetained) / sizeof(uint32_t);
        static_assert(combinedCapacity % kRadixBlockElements == 0U);
        static_assert(kRadixBlockElements % SparseTopK::kKeyLanes == 0U);
        static_assert(combinedCapacity > kMaxTopK);
        static_assert(incomingCapacity >= kRadixTile);
        // Prefix <= AlignUp(K, histogram block), so prefix + tile <= combinedCapacity.
        // At K=4096: combined capacity 10240, tile 6144, padded merge <=10240.
        static_assert((combinedCapacity - kMaxTopK) / kRadixBlockElements *
            kRadixBlockElements == 6144U);
        const uint32_t capacityTile = (combinedCapacity - topK_) / kRadixBlockElements *
            kRadixBlockElements;
        const uint32_t tile = Min(kRadixTile, capacityTile);
        const uint64_t row = ScoreOffset(group, token);
        auto positions = sortTmp_.ReinterpretCast<uint32_t>();
        auto keys = merge_.ReinterpretCast<uint32_t>();
        auto ranked = orderValues_.ReinterpretCast<uint32_t>();
        auto previousIds = orderIndices_;
        auto mergedIds = ub_.Get<uint8_t>()[SelectionWorkspace::kOrdinaryIds].ReinterpretCast<uint32_t>();
        const uint32_t tiles = history / tile + (history % tile != 0U);
        if ((tiles & 1U) != 0U) {
            previousIds = mergedIds;
            mergedIds = orderIndices_;
        }
        uint32_t retained = 0U;
        previousIds.SetValue(0U, UINT32_MAX);
        auto outKeys = reinterpret_cast<__ubuf__ uint32_t *>(ranked.GetPhyAddr());
        auto pos = reinterpret_cast<__ubuf__ uint32_t *>(positions.GetPhyAddr());
        auto input = reinterpret_cast<__ubuf__ uint32_t *>(keys.GetPhyAddr());
        for (uint32_t start = 0U; start < history;) {
            auto oldIds = reinterpret_cast<__ubuf__ uint32_t *>(previousIds.GetPhyAddr());
            auto outIds = reinterpret_cast<__ubuf__ uint32_t *>(mergedIds.GetPhyAddr());
            const uint32_t count = Min(tile, history - start);
            const uint32_t physicalPrefix = AlignUp(retained, SparseTopK::kKeyLanes);
            const uint32_t combined = physicalPrefix + count;
            const uint32_t alignedCombined = AlignUp(combined, kRadixBlockElements);
            DataCopyExtParams copy{1U, static_cast<uint32_t>(count * sizeof(float)), 0U, 0U, 0U};
            DataCopyPadExtParams<float> pad{false, 0U, 0U, 0.0F};
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0); WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            DataCopyPad(merge_[physicalPrefix], scores_[row + start], copy, pad);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            if (retained != 0U) {
                // Prefix copy and incoming DMA write disjoint aligned regions.
                CopyPaddedWords(input, outKeys, physicalPrefix);
            }
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            SparseTopK::PrepareFp32Keys(input + physicalPrefix,
                count, alignedCombined - physicalPrefix, kInvalidScore);
            PipeBarrier<PIPE_V>();
            FilterRadixCandidates(positions, keys, alignedCombined);
            PipeBarrier<PIPE_V>();
            const bool terminal = start + count == history;
            if (terminal) {
                GatherMergedCandidates<GatherResult::SortKeys>(
                    outKeys, outIds, pos, input, oldIds, retained, physicalPrefix, topK_, combined, start);
            } else {
                GatherMergedCandidates<>(
                    outKeys, outIds, pos, input, oldIds, retained, physicalPrefix, topK_, combined, start);
            }
            PipeBarrier<PIPE_V>();
            if (terminal) {
                // Candidate buffers are dead here; retained_ holds the final ID sort scratch.
                static_assert(SelectionWorkspace::kMerge - SelectionWorkspace::kRetained >=
                    kMaxTopK * kPairElements * sizeof(float));
                const uint32_t aligned = Align32(topK_);
                SortAscendingIds(mergedIds, retained_, aligned / 32U);
                selectionOutput_ = SelectionOutput::AscendingIds;
            }
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            auto swapIds = previousIds;
            previousIds = mergedIds;
            mergedIds = swapIds;
            retained = topK_;
            start += count;
        }
    }

    __aicore__ inline void SelectHistoryTopKRadix(uint32_t group, uint32_t token,
                                                   uint32_t history)
    {
        const uint64_t rowOffset = ScoreOffset(group, token);
        LocalTensor<uint32_t> keys = sortTmp_.ReinterpretCast<uint32_t>();
        LocalTensor<uint32_t> ids = merge_.ReinterpretCast<uint32_t>();
        const uint32_t aligned = AlignUp(history, kRadixBlockElements);
        QueueScoreTile(sortTmp_, rowOffset, history, EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        CheckUniformRadixTile(history);
        if (selectionOutput_ == SelectionOutput::ConsecutiveIds) {
            return;
        }
        SparseTopK::PrepareFp32Keys(reinterpret_cast<__ubuf__ uint32_t *>(keys.GetPhyAddr()), history, aligned, kInvalidScore);
        PipeBarrier<PIPE_V>();
        FilterRadixCandidates(ids, keys, aligned);
        TryAscendingRadixIds(ids, keys, history);
    }

    __aicore__ inline void SortIds(uint32_t retained)
    {
        const uint32_t aligned = Align32(topK_);
        auto values = reinterpret_cast<__ubuf__ float *>(orderValues_.GetPhyAddr());
        auto indices = reinterpret_cast<__ubuf__ uint32_t *>(orderIndices_.GetPhyAddr());
        // 负编号降序对应逻辑编号升序。
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        PrepareIdsSort<IdSortLayout::HeapLiveIds>(values, indices, indices, retained, aligned);
        PipeBarrier<PIPE_V>();
        SortAscendingIds(orderIndices_, sortTmp_, aligned / 32U);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
    }

    __aicore__ inline void Store(uint32_t row, uint32_t retained)
    {
        if (selectionOutput_ == SelectionOutput::ConsecutiveIds) {
            ArithProgression<int32_t>(orderIndices_.ReinterpretCast<int32_t>(), 0, 1, topK_);
        }
        const bool idsFromVector = selectionOutput_ == SelectionOutput::ConsecutiveIds ||
            selectionOutput_ == SelectionOutput::AscendingIds;
        if (!idsFromVector) {
            SortIds(retained);
        }
        if (gbsaOutput_) {
            auto ids = orderIndices_.ReinterpretCast<int32_t>();
            const bool alignedTail = idsFromVector && topK_ % 64U == 0U;
            if (idsFromVector) {
                if (alignedTail) {
                    Duplicate(ids[topK_], -1, selectedStride_ - topK_);
                }
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
            }
            StoreGbsa(row, ids, cachedCurrentRegion_, alignedTail);
            return;
        }
        if (idsFromVector) {
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        } else {
            SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        }
        DataCopyExtParams copy{1U, static_cast<uint32_t>(topK_ * sizeof(int32_t)), 0U, 0U, 0U};
        DataCopyPad(selectedIds_[SelectedOffset(row)], orderIndices_.ReinterpretCast<int32_t>(), copy);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }

    __aicore__ inline void StoreGbsa(uint32_t row, LocalTensor<int32_t> ids, int32_t current, bool tailPadded)
    {
        uint32_t live = topK_;
        if (ids.GetValue(topK_ - 1U) == -1) {
            uint32_t begin = 0U;
            while (begin < live) {
                const uint32_t middle = begin + (live - begin) / 2U;
                if (ids.GetValue(middle) == -1) {
                    live = middle;
                } else {
                    begin = middle + 1U;
                }
            }
        }
        uint64_t globalRow = static_cast<uint64_t>(row) + batchBegin_;
        if (groups_ > 1U && tokens_ != totalTokens_) {
            globalRow += static_cast<uint64_t>(row / tokens_) * (totalTokens_ - tokens_);
        }
        if (!tailPadded) {
            for (uint32_t column = topK_; column < selectedStride_; ++column) {
                ids.SetValue(column, -1);
            }
        }
        ids.SetValue(live, current);
        // The previous row used the other UB slice. Retire its DMA before
        // issuing the next write so that only one completion event is live.
        if (gbsaStorePending_) {
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        DataCopyExtParams copy{1U, selectedStride_ * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
        DataCopyPad(selectedIds_[globalRow * selectedStride_], ids, copy);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        // Each row owns one int32; bypass DCache avoids sharing cached lines
        // between the AIVs that own adjacent rows.
        WriteGmBypassDCache(counts_ + globalRow, static_cast<int32_t>(live + 1U));
        if (overlapGbsaStores_) {
            gbsaStorePending_ = true;
        } else {
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        }
    }

    __aicore__ inline void ProcessRow(uint32_t row)
    {
        selectionOutput_ = SelectionOutput::SelectedIds;
        const uint32_t group = row / tokens_;
        const uint32_t token = row - group * tokens_ + batchBegin_;
        const uint32_t history = HistoryLength(token);

        uint32_t retained = 0U;
        if (history != 0U) {
            SelectHistoryTopK(group, token, history, retained);
        }
        Store(row, retained);
    }

    __aicore__ inline uint64_t ScoreOffset(uint32_t group, uint32_t globalToken) const
    {
        return static_cast<uint64_t>(group) * scoreStrideGroup_ +
            static_cast<uint64_t>(globalToken - batchBegin_) * scoreStrideToken_;
    }

    __aicore__ inline uint64_t SelectedOffset(uint32_t batchRow) const
    {
        if (batchScratch_ || (batchBegin_ == 0U && tokens_ == totalTokens_)) {
            return static_cast<uint64_t>(batchRow) * selectedStride_;
        }
        const uint32_t group = batchRow / tokens_;
        const uint32_t token = batchRow - group * tokens_ + batchBegin_;
        return (static_cast<uint64_t>(group) * totalTokens_ + token) * selectedStride_;
    }

    uint32_t totalTokens_ = 0U;
    uint32_t batchBegin_ = 0U;
    bool batchScratch_ = false;
    bool preferFinalPrefix_ = false;
    bool gbsaOutput_ = false;
    bool overlapGbsaStores_ = false;
    bool tokenMajor_ = false;
    bool gbsaStorePending_ = false;
    uint32_t groups_ = 0U;
    uint32_t tokens_ = 0U;
    uint64_t scoreStrideGroup_ = 0U;
    uint64_t scoreStrideToken_ = 0U;
    uint32_t maxRegionLen_ = 0U;
    uint32_t topK_ = 0U;
    uint32_t selectedStride_ = 0U;
    uint32_t maskMode_ = 0U;
    uint32_t regionSize_ = 0U;
    SelectionOutput selectionOutput_ = SelectionOutput::SelectedIds;
    uint32_t numRequests_ = 0U;
    uint32_t usedCubeCores_ = 0U;
    TPipe *pipe_ = nullptr;
    TBuf<TPosition::VECCALC> ub_;
    GlobalTensor<float> scores_;
    GlobalTensor<int32_t> selectedIds_;
    __gm__ int32_t *counts_ = nullptr;
    __gm__ int32_t *actualKvLengths_ = nullptr;
    __gm__ int32_t *cuSeqLens_ = nullptr;
    mutable uint32_t cachedRequest_ = 0U;
    mutable int64_t cachedFirstPosition_ = 0;
    mutable int32_t cachedCurrentRegion_ = 0;
    LocalTensor<float> score_, sortTmp_, chunkSorted_, retained_, merge_, orderValues_;
    LocalTensor<uint32_t> index_, orderIndices_;
};

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510) && \
    defined(ORIG_DTYPE_QUERY) && defined(DT_FLOAT16) && defined(DT_BF16) && \
    ((ORIG_DTYPE_QUERY == DT_FLOAT16) || (ORIG_DTYPE_QUERY == DT_BF16))
// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
// Shares Selector state and general selection primitives.

struct IdCompactBatchPolicy {
    static constexpr uint32_t kUnderKBatchCapacity = 4U;
    static constexpr uint32_t kUnderKSlotElements = kNativeTopK;
    struct UnderKBatchRow {
        uint64_t scoreOffset;
        uint32_t row;
        uint32_t history;
        int32_t currentRegion;
    };
    struct UnderKBatch {
        UnderKBatchRow rows[kUnderKBatchCapacity];
        uint32_t count;
        uint32_t group;
        uint32_t request;
    };
    static_assert(sizeof(UnderKBatch) <= 128U, "underK descriptors exceed frozen budget");

    __aicore__ static inline void Process(Selector &selector)
    {
        Selector::RowPartition partition;
        if (!selector.PrepareRows(partition)) {
            return;
        }
        const uint64_t ownedUnits = 1U + (partition.rowUnits - 1U - partition.worker) / partition.workerCount;
        const uint32_t savedRequest = selector.cachedRequest_;
        const int64_t savedFirstPosition = selector.cachedFirstPosition_;
        bool allLegacy = false;
        if (selector.batchBegin_ == 0U && selector.tokens_ == selector.totalTokens_ &&
            selector.maskMode_ == 3U && selector.numRequests_ != 0U &&
            static_cast<uint64_t>(selector.numRequests_) < ownedUnits) {
            if (selector.cuSeqLens_ == nullptr) {
                allLegacy = selector.numRequests_ == 1U && selector.HistoryLength(0U) > selector.topK_;
            } else {
                bool complete = true;
                bool hasRows = false;
                uint32_t previousEnd = 0U;
                for (uint32_t request = 0U; request < selector.numRequests_; ++request) {
                    const int32_t requestBegin = selector.cuSeqLens_[request];
                    const int32_t requestEnd = selector.cuSeqLens_[request + 1U];
                    if (requestBegin < 0 || requestEnd < requestBegin ||
                        static_cast<uint32_t>(requestBegin) != previousEnd ||
                        static_cast<uint32_t>(requestEnd) > selector.tokens_) {
                        complete = false;
                        break;
                    }
                    previousEnd = static_cast<uint32_t>(requestEnd);
                    if (requestBegin == requestEnd) {
                        continue;
                    }
                    hasRows = true;
                    // Every later history in this request is at least its first history.
                    if (selector.HistoryLength(static_cast<uint32_t>(requestBegin)) <= selector.topK_) {
                        complete = false;
                        break;
                    }
                }
                allLegacy = complete && hasRows && previousEnd == selector.tokens_;
            }
        }
        selector.cachedRequest_ = savedRequest;
        selector.cachedFirstPosition_ = savedFirstPosition;
        if (allLegacy) {
            selector.ProcessRows(partition);
            return;
        }
        UnderKBatch batch{};
        for (uint64_t unit = partition.worker; unit < partition.rowUnits; unit += partition.workerCount) {
            const uint64_t begin = unit * partition.rowsPerUnit;
            const uint64_t end = Min(static_cast<uint32_t>(partition.rows - begin), partition.rowsPerUnit) + begin;
            for (uint64_t row = begin; row < end; ++row) {
                const uint32_t group = static_cast<uint32_t>(row) / selector.tokens_;
                const uint32_t token = static_cast<uint32_t>(row) - group * selector.tokens_ + selector.batchBegin_;
                const uint32_t request = selector.FindRequest(token);
                const uint32_t history = selector.HistoryLength(token);
                if (batch.count != 0U &&
                    (batch.group != group || batch.request != request || history > selector.topK_)) {
                    Flush(selector, batch);
                }
                if (history > selector.topK_) {
                    selector.ProcessRow(static_cast<uint32_t>(row));
                    continue;
                }
                batch.group = group;
                batch.request = request;
                batch.rows[batch.count++] = {
                    selector.ScoreOffset(group, token),
                    static_cast<uint32_t>(row), history, selector.cachedCurrentRegion_};
                if (batch.count == kUnderKBatchCapacity) {
                    Flush(selector, batch);
                }
            }
        }
        Flush(selector, batch);
        selector.FinishGbsaWrites();
    }

    __aicore__ static inline void Flush(Selector &selector, UnderKBatch &batch)
    {
        if (batch.count == 0U) {
            return;
        }
        LocalTensor<uint8_t> base = selector.ub_.Get<uint8_t>();
        const uint32_t idSlotElements = kUnderKSlotElements + (selector.gbsaOutput_ ? 8U : 0U);
        for (uint32_t slot = 0U; slot < batch.count; ++slot) {
            const uint32_t history = batch.rows[slot].history;
            if (history != 0U) {
                LocalTensor<float> scores = base[SelectionWorkspace::kSort + slot * kUnderKSlotElements * sizeof(float)].ReinterpretCast<float>();
                DataCopyExtParams copy{1U, static_cast<uint32_t>(history * sizeof(float)), 0U, 0U, 0U};
                DataCopyPadExtParams<float> pad{false, 0U, 0U, 0.0F};
                DataCopyPad(scores, selector.scores_[batch.rows[slot].scoreOffset], copy, pad);
            }
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        for (uint32_t slot = 0U; slot < batch.count; ++slot) {
            LocalTensor<uint32_t> ids = base[SelectionWorkspace::kOrderIds + slot * idSlotElements * sizeof(uint32_t)].ReinterpretCast<uint32_t>();
            Duplicate(ids, 0xffffffffU, idSlotElements);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t slot = 0U; slot < batch.count; ++slot) {
            if (batch.rows[slot].history != 0U) {
                CompactValidIds<float>(
                    reinterpret_cast<__ubuf__ uint32_t *>(base[SelectionWorkspace::kOrderIds + slot * idSlotElements * sizeof(uint32_t)].GetPhyAddr()),
                    reinterpret_cast<__ubuf__ float *>(base[SelectionWorkspace::kSort + slot * kUnderKSlotElements * sizeof(float)].GetPhyAddr()),
                    batch.rows[slot].history, kInvalidScore);
            }
        }
        if (selector.gbsaOutput_) {
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
        } else {
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        }
        DataCopyExtParams copy{1U, static_cast<uint32_t>(selector.topK_ * sizeof(int32_t)), 0U, 0U, 0U};
        for (uint32_t slot = 0U; slot < batch.count; ++slot) {
            LocalTensor<int32_t> ids = base[SelectionWorkspace::kOrderIds + slot * idSlotElements * sizeof(uint32_t)].ReinterpretCast<int32_t>();
            if (selector.gbsaOutput_) {
                selector.StoreGbsa(batch.rows[slot].row, ids, batch.rows[slot].currentRegion, true);
            } else {
                DataCopyPad(selector.selectedIds_[selector.SelectedOffset(batch.rows[slot].row)], ids, copy);
            }
        }
        if (!selector.gbsaOutput_) {
            SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        }
        batch.count = 0U;
    }
};

template <class Arguments>
__aicore__ __attribute__((noinline)) static void RunIdCompactBatch(const Arguments &arguments)
{
    if ASCEND_IS_AIC {
        return;
    }
    Selector selector;
    arguments.InitSelector(selector);
    IdCompactBatchPolicy::Process(selector);
}


#endif

// 评分与寻址资源释放并全核同步后，运行独立 AIV 选择流水。
template <class Arguments>
__aicore__ inline void Run(const Arguments &arguments)
{
    if ASCEND_IS_AIC {
        return;
    }
    Selector selector;
    arguments.InitSelector(selector);
    selector.ProcessRequests(arguments.requestPlan);
}

// 二次全核同步后压紧私有对齐行，共享搬运单元按原分组处理。
__aicore__ inline void Compact(GM_ADDR scratch, GM_ADDR selectedIds,
                               uint32_t groups, uint32_t tokens, uint32_t topK,
                               uint32_t usedCubeCores, TPipe *pipe,
                               uint32_t batchBegin = 0U, uint32_t batchCount = 0U)
{
    // 仅活动 AIV 复制，每轮双向同步后复用缓冲区。
    if ASCEND_IS_AIC {
        return;
    }
    if (topK == 0U || usedCubeCores == 0U) {
        return;
    }
    const uint32_t workerCount = usedCubeCores * GetTaskRation();
    const uint32_t worker = GetBlockIdx();
    if (worker >= workerCount) {
        return;
    }
    const uint32_t paddedK = (topK + 7U) / 8U * 8U;
    const uint32_t rowsPerUnit = RowsPerDmaUnit(topK);
    const bool partial = batchCount != 0U;
    const uint32_t spans = partial ? groups : 1U;
    const uint64_t spanRows = partial ? batchCount : static_cast<uint64_t>(groups) * tokens;
    // Own GLOBAL output DMA units even when a batch or group boundary cuts a
    // row unit, so adjacent unaligned rows never acquire different AIV owners.
    GlobalTensor<int32_t> source, destination;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(scratch));
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(selectedIds));
    TBuf<TPosition::VECCALC> ub;
    pipe->InitBuffer(ub, paddedK * sizeof(int32_t));
    LocalTensor<int32_t> values = ub.Get<int32_t>();
    DataCopyExtParams copy{1U, static_cast<uint32_t>(topK * sizeof(int32_t)),
                           0U, 0U, 0U};
    DataCopyPadExtParams<int32_t> pad{false, 0U, 0U, 0};
    for (uint32_t span = 0U; span < spans; ++span) {
        const uint64_t firstRow = partial ? static_cast<uint64_t>(span) * tokens + batchBegin : 0U;
        const uint64_t sourceFirstRow = static_cast<uint64_t>(span) * spanRows;
        const uint64_t lastRow = firstRow + spanRows;
        const uint64_t firstUnit = firstRow / rowsPerUnit;
        const uint64_t endUnit = (lastRow + rowsPerUnit - 1U) / rowsPerUnit;
        const uint64_t ownedFirstUnit = firstUnit +
            (worker + workerCount - firstUnit % workerCount) % workerCount;
        for (uint64_t unit = ownedFirstUnit; unit < endUnit; unit += workerCount) {
            const uint64_t unitBegin = unit * rowsPerUnit;
            const uint64_t begin = unitBegin < firstRow ? firstRow : unitBegin;
            const uint64_t unitEnd = unitBegin + rowsPerUnit;
            const uint64_t end = unitEnd < lastRow ? unitEnd : lastRow;
            for (uint64_t row = begin; row < end; ++row) {
                const uint64_t sourceRow = sourceFirstRow + row - firstRow;
                DataCopyPad(values, source[sourceRow * paddedK], copy, pad);
                SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                DataCopyPad(destination[row * topK], values, copy);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        }
    }
}

} // 命名空间结束。
} // 命名空间结束。

#endif // 头文件保护结束。
