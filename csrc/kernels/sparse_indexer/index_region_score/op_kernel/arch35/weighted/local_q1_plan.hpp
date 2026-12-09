#ifndef IRS_WEIGHTED_LOCAL_Q1_PLAN_HPP
#define IRS_WEIGHTED_LOCAL_Q1_PLAN_HPP

constexpr uint32_t LOCAL_Q1_REQUESTS = 128U;

// Q1 has one complete Q band per request. A cut may cross the Key-load
// component, but the unchanged K-major iterator always owns complete macros.
__aicore__ inline DeviceScoreCut LocalQ1Cut(const uint64_t *prefix,
    uint32_t requests, uint64_t target, uint32_t keyCost, uint32_t tileCost)
{
    const uint32_t first = SparseIndexer::Common::Block::FindScoreWorkItem(prefix, requests, target);
    if (first == requests) return {requests, 0U, 0U};
    const uint32_t cost = keyCost + tileCost;
    constexpr uint32_t width = PAGED_K_MACRO / PAGED_NR;
    const uint64_t fullCost = static_cast<uint64_t>(width) * cost;
    const uint64_t local = target - prefix[first];
    const uint64_t microtiles = (prefix[first + 1U] - prefix[first]) / cost;
    const uint32_t macros = static_cast<uint32_t>(microtiles / width + (microtiles % width != 0U));
    uint32_t macro = PagedMin(static_cast<uint32_t>(local / fullCost), macros - 1U);
    const uint64_t remaining = microtiles - static_cast<uint64_t>(macro) * width;
    const uint32_t activeWidth = remaining < width ? static_cast<uint32_t>(remaining) : width;
    if (local - static_cast<uint64_t>(macro) * fullCost > static_cast<uint64_t>(keyCost) * activeWidth) {
        ++macro;
    }
    return {first, macro, 0U};
}

// Return true only when every participant can solve the same Q1 problem from
// immutable input metadata. All other shapes retain the shared planner.
__aicore__ __attribute__((noinline)) static bool TryLocalQ1Partition(
    const PagedTilingData &tiling, GM_ADDR cu, GM_ADDR kv, uint32_t pair,
    ScoreWorkCosts costs, ScorePartition &partition, bool *prepare = nullptr)
{
    const uint32_t requests = tiling.numRequests;
    if (tiling.maskMode != 3U || requests < 2U || requests > LOCAL_Q1_REQUESTS ||
        tiling.totalTokens != requests || cu == nullptr || kv == nullptr ||
        tiling.usedCubeCores == 0U || pair >= tiling.usedCubeCores ||
        tiling.qShardCount == 0U || tiling.kShardCount == 0U || tiling.qTile == 0U ||
        tiling.regionSize == 0U || tiling.seqK == 0U || tiling.pageCols == 0U ||
        (tiling.batchTokens != 0U && tiling.batchTokens < tiling.totalTokens)) {
        return false;
    }
    auto bounds = reinterpret_cast<__gm__ const int32_t *>(cu);
    auto lengths = reinterpret_cast<__gm__ const int32_t *>(kv);
    if (bounds[0] != 0) return false;
    uint64_t prefix[LOCAL_Q1_REQUESTS + 1U];
    prefix[0U] = 0U;
    // Charge the actual one-row M16 geometry instead of the full qBand tile.
    const uint32_t tileCost = tiling.groups * ((tiling.headsPerGroup + 15U) / 16U);
    const uint32_t combined = costs.key + tileCost;
    const bool shiftRegions = (tiling.regionSize & (tiling.regionSize - 1U)) == 0U;
    const uint32_t regionShift = static_cast<uint32_t>(__builtin_ctz(tiling.regionSize));
    const uint32_t maxMicrotiles = tiling.seqK / PAGED_NR + (tiling.seqK % PAGED_NR != 0U);
    for (uint32_t request = 0U; request < requests; ++request) {
        if (bounds[request + 1U] != static_cast<int32_t>(request + 1U)) return false;
        const int32_t length = lengths[request];
        const uint32_t position = length > 1 ? static_cast<uint32_t>(length - 1) : 0U;
        const uint32_t visible = PagedMin(tiling.seqK, shiftRegions ?
            position >> regionShift : position / tiling.regionSize);
        const uint32_t macros = visible / PAGED_K_MACRO + (visible % PAGED_K_MACRO != 0U);
        const uint32_t microtiles = PagedMin(macros * (PAGED_K_MACRO / PAGED_NR), maxMicrotiles);
        prefix[request + 1U] = prefix[request] + static_cast<uint64_t>(microtiles) * combined;
    }
    const uint32_t qTiles = requests / tiling.qTile + (requests % tiling.qTile != 0U);
    const uint32_t rowsPerShard = (qTiles / tiling.qShardCount) * tiling.qTile;
    const uint32_t extraShards = qTiles % tiling.qShardCount;
    const uint32_t activeShards = PagedMin(qTiles, tiling.qShardCount);
    uint64_t gridPeak = 0U;
    uint32_t begin = 0U;
    for (uint32_t shard = 0U; shard < activeShards; ++shard) {
        const uint32_t end = PagedMin(requests,
            begin + rowsPerShard + (shard < extraShards ? tiling.qTile : 0U));
        const uint64_t cost = prefix[end] - prefix[begin];
        gridPeak = cost > gridPeak ? cost : gridPeak;
        begin = end;
    }
    // Ceil division is monotonic, so the maximum is shared only once.
    gridPeak = tiling.kShardCount == 1U ? gridPeak : ShareScoreGridWork(gridPeak, tiling.kShardCount);
    if (prepare != nullptr) {
        if (tiling.usedCubeCores <= 1U) {
            *prepare = false;
            partition = {};
            return true;
        }
        // Reproduce the dispatch prescreen separately from the local cut
        // decision. Its full-Q-band rounding and publication allowance differ.
        const uint64_t qTileCount = (static_cast<uint64_t>(tiling.totalTokens) + tiling.qTile - 1U) / tiling.qTile;
        const uint64_t maxQ = (qTileCount + tiling.qShardCount - 1U) / tiling.qShardCount * tiling.qTile;
        const uint64_t kMacros = (tiling.seqK + PAGED_K_MACRO - 1U) / PAGED_K_MACRO;
        const uint64_t maxN = ((kMacros + tiling.kShardCount - 1U) / tiling.kShardCount) *
            (PAGED_K_MACRO / PAGED_NR);
        const uint64_t planningCost = 8U * tiling.usedCubeCores + (requests + 1U) / 2U;
        const uint64_t fragments = maxQ < requests ? maxQ : requests;
        *prepare = maxN * (costs.key * fragments + costs.tile * maxQ) > planningCost;
        if (*prepare && requests <= SCORE_METADATA_CHUNK / 4U) {
            *prepare = PreferScoreCuts(prefix[requests], gridPeak, tiling.usedCubeCores, costs, planningCost);
        }
        if (!*prepare) {
            partition = {};
            return true;
        }
    }
    const ScoreWorkCosts actual{costs.key, tileCost};
    const uint64_t scanCost = 4U * tiling.usedCubeCores + (requests + 1U) / 2U;
    if (!PreferScoreCuts(prefix[requests], gridPeak, tiling.usedCubeCores, actual, scanCost)) {
        partition = {};
        return true;
    }
    const auto range = SplitWideScoreWork(prefix[requests], tiling.usedCubeCores, pair);
    partition = {
        LocalQ1Cut(prefix, requests, range.first, costs.key, tileCost),
        LocalQ1Cut(prefix, requests, range.end, costs.key, tileCost),
        true};
    return true;
}

// A complete one-band request needs only two scalar cuts per participant.
// Bound replicated metadata work by the existing single-window capacity.
template <bool CAUSAL>
__aicore__ __attribute__((noinline)) static bool TryLocalRequestPartition(
    const PagedTilingData &tiling, GM_ADDR cu, GM_ADDR kv, uint32_t qBand,
    uint32_t pair, ScoreWorkCosts costs, ScorePartition &partition)
{
    const uint32_t requests = tiling.numRequests;
    if (requests <= SCORE_METADATA_CHUNK / 4U || requests > SCORE_METADATA_CHUNK ||
        cu == nullptr || (CAUSAL && kv == nullptr) || qBand == 0U ||
        tiling.usedCubeCores == 0U || pair >= tiling.usedCubeCores ||
        tiling.qShardCount == 0U || tiling.kShardCount == 0U || tiling.regionSize == 0U ||
        tiling.totalTokens % requests != 0U || tiling.batchBegin != 0U ||
        (tiling.batchTokens != 0U && tiling.batchTokens < tiling.totalTokens)) {
        return false;
    }
    const uint32_t rows = tiling.totalTokens / requests;
    if (rows == 0U || rows > qBand || tiling.qTile == 0U || tiling.qTile % rows != 0U) return false;
    const auto bounds = reinterpret_cast<__gm__ const int32_t *>(cu);
    const auto lengths = reinterpret_cast<__gm__ const int32_t *>(kv);
    if (bounds[0] != 0) return false;
    uint64_t prefix[SCORE_METADATA_CHUNK + 1U];
    prefix[0U] = 0U;
    const DeviceScoreEpoch all{0U, tiling.totalTokens, 0U, requests};
    uint32_t tileCost = 0U;
    for (uint32_t request = 0U; request < requests; ++request) {
        const uint32_t begin = request * rows, end = begin + rows;
        if (bounds[request + 1U] != static_cast<int32_t>(end)) return false;
        const auto shape = MakeScoreWorkShape<CAUSAL>(tiling, all, static_cast<int32_t>(begin),
            static_cast<int32_t>(end), CAUSAL ? lengths[request] : 0, qBand);
        tileCost = TailBandCost(shape, costs.tile);
        prefix[request + 1U] = prefix[request] + ScoreWork(shape, costs);
    }
    uint64_t gridPeak = 0U;
    uint32_t first = 0U;
    for (uint32_t shard = 0U; shard < tiling.qShardCount; ++shard) {
        const uint32_t end = ScoreGridQEnd(tiling, all, shard + 1U) / rows;
        const uint64_t work = prefix[end] - prefix[first];
        gridPeak = work > gridPeak ? work : gridPeak;
        first = end;
    }
    // A Q shard's total divided among its K owners is a lower bound on
    // the old peak, so the gate cannot overstate an imbalance benefit.
    gridPeak = ShareScoreGridWork(gridPeak, tiling.kShardCount);
    const ScoreWorkCosts actual{costs.key, tileCost};
    const uint64_t scanCost = 4U * tiling.usedCubeCores + (requests + 1U) / 2U;
    partition = {};
    if (PreferScoreCuts(prefix[requests], gridPeak, tiling.usedCubeCores, actual, scanCost)) {
        const auto range = SplitWideScoreWork(prefix[requests], tiling.usedCubeCores, pair);
        partition = {LocalQ1Cut(prefix, requests, range.first, costs.key, tileCost),
            LocalQ1Cut(prefix, requests, range.end, costs.key, tileCost), true};
    }
    return true;
}

#endif
