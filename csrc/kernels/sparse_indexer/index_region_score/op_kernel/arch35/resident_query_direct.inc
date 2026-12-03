// Included in the direct and guarded namespaces with their original policies.
// Shared and Packed DMA stages continue to own their separate slot protocols.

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
#if IRS_QUERY_RESIDENT_GUARDED
constexpr uint32_t kMinFullMacrosPerPair = 9U;
#endif
constexpr uint32_t kDecodeRows = 4U;
constexpr int64_t kDecodeHistory = 131072;
constexpr uint32_t kDecodeRegionSize = 8U;
constexpr uint32_t kDecodeColumns = static_cast<uint32_t>(kDecodeHistory) / kDecodeRegionSize;
constexpr uint32_t kDimension = PAGED_D;
constexpr uint32_t kSlots = PAGED_PIPE_SLOTS;
constexpr uint32_t kWeightPitch = PAGED_H4_WEIGHT_ROW_STRIDE;
constexpr uint32_t kSharedRows = kRowsPerVec * kHeadCount;
static_assert((kSlots * (kQueryBand * kHeadCount + kMacroColumns)) * kDimension <= 512U * 1024U);

#define IRS_ADAPTIVE_RESIDENT_WORK 0
#include "resident_score_work.inc"
#undef IRS_ADAPTIVE_RESIDENT_WORK

#define IRS_ADAPTIVE_RESIDENT_STAGES 0
#include "resident_score_stages.inc"
#undef IRS_ADAPTIVE_RESIDENT_STAGES
