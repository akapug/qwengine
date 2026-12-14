#pragma once

// Session snapshots for prompt-prefix reuse across requests (single sequence).
//
// The engine tracks the token sequence `seq` whose state the runtime holds: every prompt token
// plus every generated token, including the not-yet-processed pending anchor (the MTP KV of the
// last processed position was built with it). A snapshot taken at position p holds the
// non-position-addressed state after seq[0..p); the position-addressed KV/indexer caches stay
// valid for positions < p while seq[0..p] is unchanged.
//
// Invariant: every stored snapshot matches the current `seq` prefix. Whenever the sequence is
// rewound to position p (restore or reset), snapshots above p are dropped.
//
// Reuse rule for a new prompt with longest common prefix L against `seq`: restore the snapshot
// with the largest position p <= min(L - 1, prompt_len - 1) (strictly below L: token p must be
// unchanged because the MTP KV at p - 1 was built with it; at least one prompt token must be
// prefilled to produce logits).

#include "core/arena.h"
#include "io/ple_store.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace qwengine::model {
class ModelRuntime;
}

namespace qwengine::engine {

// Minimum distance between snapshots taken at prefill chunk boundaries.
inline constexpr std::int32_t kSnapshotInterval = 4096;

// Longest common prefix of two token sequences.
[[nodiscard]] std::size_t common_prefix(std::span<const std::int32_t> a,
                                        std::span<const std::int32_t> b) noexcept;

// Index of the snapshot to restore (largest position <= min(lcp - 1, prompt_len - 1), position
// > 0), or nullopt.
[[nodiscard]] std::optional<std::size_t> select_snapshot(std::span<const std::int32_t> positions,
                                                         std::size_t lcp, std::size_t prompt_len);

class SessionStore {
public:
    explicit SessionStore(std::uint32_t slots);
    ~SessionStore();
    SessionStore(const SessionStore&)            = delete;
    SessionStore& operator=(const SessionStore&) = delete;

    // Pre-allocates one pinned snapshot slot at startup so the first request's TTFT does not
    // stall on cudaHostAlloc.
    void preallocate(std::size_t snapshot_bytes);

    struct Entry {
        std::int32_t position = 0;
        io::NgramHistory history{};
        std::uint64_t last_use = 0;
        std::unique_ptr<PinnedHostBuffer> buffer;
    };

    // Full parked branch snapshot (non-position state + active QSA KV & indexer planes) so
    // diverging requests (subagents, title generation, parallel chats) do not evict a long
    // conversation's KV prefix.
    struct Branch {
        std::uint64_t id       = 0;
        std::int32_t position  = 0;
        io::NgramHistory history{};
        std::uint64_t last_use = 0;
        std::vector<std::int32_t> tokens;
        std::vector<std::uint8_t> data;
    };

    struct BranchMatch {
        std::uint64_t id      = 0;
        std::int32_t position = 0;
    };

    // Pure query: position that restore_best() would reuse for (lcp, prompt_len), or 0.
    [[nodiscard]] std::int32_t preview_live_reuse(std::size_t lcp, std::size_t prompt_len) const;

    // Restores into `rt` the best snapshot for a prompt (see the reuse rule); returns the restored
    // position or 0 when none applies (the caller then resets the sequence).
    std::int32_t restore_best(model::ModelRuntime& rt, std::size_t lcp, std::size_t prompt_len);

    // Queries parked branches for the deepest reusable prefix match against `prompt`.
    [[nodiscard]] std::optional<BranchMatch> find_best_branch(
        std::span<const std::int32_t> prompt) const;

    // Parks the live runtime state + `seq` into the LRU branch cache before a diverging request
    // overwrites GPU KV/GDN state. If `protect_branch_id != 0`, that branch will not be evicted.
    bool park_branch(const model::ModelRuntime& rt, std::span<const std::int32_t> seq,
                     std::uint64_t protect_branch_id = 0);

    // Restores full GPU state from the parked branch with `branch_id`, returning its position (or
    // 0 if not found). Clears stale linear snapshots and records a fresh linear snapshot at that
    // position.
    std::int32_t restore_branch(model::ModelRuntime& rt, std::uint64_t branch_id);

    // Snapshots the runtime at rt.position() (> 0). Replaces a snapshot at the same position;
    // otherwise uses a free slot (pinned buffer allocated lazily) or evicts the least recently
    // used one. Returns false when no pinned buffer could be allocated.
    bool take(model::ModelRuntime& rt);

    // Begins an asynchronous D2H snapshot on rt.bg_stream() (overlapping with first_token()).
    // Caller MUST call sync_async() before any subsequent kernel mutates snapshot_regions().
    bool take_async(model::ModelRuntime& rt);
    void sync_async();

    // Drops snapshots with position > `position` (their state is past a divergence point).
    void drop_above(std::int32_t position);
    void clear() { drop_above(0); }

    [[nodiscard]] std::uint32_t slots() const noexcept { return slots_; }
    [[nodiscard]] std::uint32_t occupied() const noexcept {
        return static_cast<std::uint32_t>(entries_.size());
    }
    [[nodiscard]] std::size_t branch_count() const noexcept { return branches_.size(); }
    [[nodiscard]] std::size_t branch_bytes() const noexcept { return branch_bytes_; }
    [[nodiscard]] std::optional<std::int32_t> newest_position() const noexcept;
    [[nodiscard]] std::size_t pinned_bytes() const noexcept;

private:
    std::uint32_t slots_;
    std::uint64_t clock_          = 0;
    std::uint64_t next_branch_id_ = 1;
    std::size_t branch_budget_bytes_ = 0;
    std::size_t max_branches_        = 4;
    std::size_t branch_bytes_        = 0;
    std::vector<Entry> entries_;
    std::vector<std::unique_ptr<PinnedHostBuffer>> free_;
    std::vector<Branch> branches_;
    cudaEvent_t async_ready_ = nullptr;
    cudaEvent_t async_done_  = nullptr;
    bool pending_async_      = false;
};

} // namespace qwengine::engine
