#ifndef FLASHINFER_IRS_RESIDENT_SCORE_OPS_HPP
#define FLASHINFER_IRS_RESIDENT_SCORE_OPS_HPP

namespace IndexerRegionScorePaged {

struct TopKRequestCosts {
    uint32_t values[32];
    uint32_t count = 0U;
    bool valid = true;
    bool uniform = true;

    __aicore__ inline void Observe(uint32_t request, uint32_t begin, uint32_t end, uint32_t visible)
    {
        valid = valid && request == count && request < 32U &&
            begin == request * 4U && end == (request + 1U) * 4U;
        if (!valid) return;
        // Reuse Score's exact visible length, including the streaming seed cost.
        values[request] = visible + (visible > SparseTopK::kMaxElements ?
            IndexerRegionScore::FusedSelect::kRadixTile : 0U);
        uniform = uniform && (request == 0U || values[request] == values[0U]);
        ++count;
    }
};

} // namespace IndexerRegionScorePaged

namespace IndexerRegionScorePaged::ResidentScoreOps {

__aicore__ __attribute__((always_inline)) inline void BeginBatch(
    PagedTilingData &t, uint32_t begin, GM_ADDR workspace, GM_ADDR &output)
{
    if (t.batchTokens != 0U) {
        t.batchBegin = begin;
        t.batchCount = PagedMin(t.batchTokens, t.totalTokens - begin);
        output = workspace + t.scorePoolOffset;
    }
}

template <class Sync>
__aicore__ __attribute__((always_inline)) inline bool AdvanceBatch(
    const PagedTilingData &t, uint32_t &begin, TPipe *pipe)
{
    if (t.batchTokens == 0U) {
        return false;
    }
    Sync::GlobalBarrier();
    begin += t.batchCount;
    if (begin < t.totalTokens) {
        ResetScorePipe(pipe);
    }
    return begin < t.totalTokens;
}

__aicore__ __attribute__((always_inline)) inline void LoadNz(LocalTensor<QkInputType> dst, LocalTensor<QkInputType> src,
                                    uint32_t rowStart, uint32_t pitch, uint32_t rows)
{
    LoadData2DParamsV2 params;
    params.mStartPosition = rowStart / 16U;
    params.kStartPosition = 0U;
    params.mStep = rows / 16U;
    params.kStep = PAGED_D / kPagedInputC0;
    params.srcStride = pitch / 16U;
    params.dstStride = rows / 16U;
    params.ifTranspose = false;
    LoadData(dst, src, params);
}

template <uint32_t ROWS, uint32_t DST_PITCH = PAGED_NR>
__simd_vf__ inline void ReduceDualRows(__ubuf__ float *dst, __ubuf__ float *src,
                                      __ubuf__ float *weights)
{
    MicroAPI::MaskReg mask = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
    MicroAPI::RegTensor<float> zero;
    MicroAPI::Duplicate(zero, 0.0F, mask);
    for (uint16_t row = 0; row < ROWS; ++row) {
        auto source = src + row * PAGED_H * PAGED_NR;
        auto rowWeights = weights + row * PAGED_H4_WEIGHT_ROW_STRIDE;
        MicroAPI::RegTensor<float> inputLo, inputHi, weight, lo, hi;
        MicroAPI::LoadAlign(inputLo, source);
        MicroAPI::LoadAlign(inputHi, source + 64U);
        MicroAPI::Max(inputLo, inputLo, zero, mask);
        MicroAPI::Max(inputHi, inputHi, zero, mask);
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_BRC_B32>(weight, rowWeights);
        MicroAPI::Mul(lo, inputLo, weight, mask);
        MicroAPI::Mul(hi, inputHi, weight, mask);
        for (uint16_t head = 1; head < PAGED_H; ++head) {
            MicroAPI::LoadAlign(inputLo, source + head * PAGED_NR);
            MicroAPI::LoadAlign(inputHi, source + head * PAGED_NR + 64U);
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

template <class Visibility, class Tile>
__aicore__ __attribute__((always_inline)) inline void StorePrefixRows(
    const PagedTilingData &t, TEventID storeReady, GlobalTensor<float> &output,
    LocalTensor<float> score, int64_t position, uint32_t query, uint32_t localRows, const Tile &tile)
{
    SetFlag<HardEvent::V_MTE3>(storeReady);
    WaitFlag<HardEvent::V_MTE3>(storeReady);
    for (uint32_t row = 0U; row < localRows; ++row) {
        const uint32_t visible = Visibility::Visible(t, position + row);
        if (visible > tile.key) {
            const uint32_t columns = PagedMin(visible - tile.key, tile.columns);
            const DataCopyExtParams params{1U, static_cast<uint32_t>(columns * sizeof(float)),
                0U, 0U, 0U};
            const uint64_t offset = static_cast<uint64_t>(query + row - t.batchBegin) *
                t.outputStrideToken + tile.key;
            DataCopyPad(output[offset], score[row * PAGED_NR], params);
        }
    }
}

template <class Sync, bool DUAL>
__aicore__ __attribute__((always_inline)) inline void PublishScore(
    LocalTensor<float> destination, LocalTensor<float> source, TEventID resultFree,
    uint32_t m, uint32_t n, uint32_t slot)
{
    if constexpr (DUAL) {
        Sync::AicWaitCubeReady(slot);
    } else {
        CrossCoreWaitFlag<Sync::kSyncMode, PIPE_FIX>(Sync::kVecToCube + slot);
    }
    FixpipeParamsC310<CO2Layout::ROW_MAJOR> params;
    RegionScoreBlockMmad::InitFixpipe<DUAL>(params, m, n, m);
    Fixpipe<float, float, PAGED_FIX_TO_UB_ROW_MAJOR>(destination, source, params);
    if constexpr (DUAL) {
        Sync::AicArriveCubeDone(slot);
    } else {
        CrossCoreSetFlag<Sync::kSyncMode, PIPE_FIX>(Sync::kCubeToVec + slot);
    }
    SetFlag<HardEvent::FIX_M>(resultFree);
}

} // namespace IndexerRegionScorePaged::ResidentScoreOps

#endif
