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

#define IRS_SPLIT_KEY_PAGE_DMA 1
#include "resident_page_table_dma.inc"
#undef IRS_SPLIT_KEY_PAGE_DMA

#define IRS_PACKED_KEY_STAGES 1
#include "resident_page_dma_stages.inc"
#undef IRS_PACKED_KEY_STAGES

} // namespace IndexerRegionScorePaged::GuardedResidentScoreTrial::PackedKeyDma

#endif
