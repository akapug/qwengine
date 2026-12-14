#include "engine/session.h"

#include "model/runtime.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstdlib>
#include <exception>

namespace qwengine::engine {

namespace {
constexpr std::int32_t kMinBranchPosition = 256;
constexpr std::size_t kDefaultBranchBudgetBytes = 1536ULL << 20;  // 1.5 GiB pageable host RAM
} // namespace

SessionStore::SessionStore(std::uint32_t slots) : slots_(slots) {
    branch_budget_bytes_ = slots_ > 0 ? kDefaultBranchBudgetBytes : 0;
    if (const char* env = std::getenv("QWENGINE_BRANCH_CACHE_MB")) {
        const long mb        = std::atol(env);
        branch_budget_bytes_ = mb > 0 ? (static_cast<std::size_t>(mb) << 20) : 0;
    }
}

SessionStore::~SessionStore() {
    if (pending_async_ && async_done_ != nullptr) {
        cudaEventSynchronize(async_done_);
        pending_async_ = false;
    }
    if (async_ready_ != nullptr) cudaEventDestroy(async_ready_);
    if (async_done_ != nullptr) cudaEventDestroy(async_done_);
}

void SessionStore::preallocate(std::size_t snapshot_bytes) {
    if (slots_ == 0 || snapshot_bytes == 0 || !free_.empty() || !entries_.empty()) return;
    try {
        free_.push_back(std::make_unique<PinnedHostBuffer>(snapshot_bytes));
    } catch (const std::exception& error) {
        spdlog::warn("session snapshot preallocation failed: {}", error.what());
    }
}

void SessionStore::sync_async() {
    if (!pending_async_) return;
    if (async_done_ != nullptr) {
        const cudaError_t err = cudaEventSynchronize(async_done_);
        if (err != cudaSuccess) {
            pending_async_ = false;
            throw std::runtime_error(std::string("session async snapshot sync failed: ") +
                                     cudaGetErrorString(err));
        }
    }
    pending_async_ = false;
}

std::size_t common_prefix(std::span<const std::int32_t> a,
                          std::span<const std::int32_t> b) noexcept {
    const std::size_t n = std::min(a.size(), b.size());
    std::size_t i       = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

std::optional<std::size_t> select_snapshot(std::span<const std::int32_t> positions,
                                           std::size_t lcp, std::size_t prompt_len) {
    if (lcp == 0 || prompt_len == 0) return std::nullopt;
    const std::size_t limit = std::min(lcp - 1, prompt_len - 1);
    std::optional<std::size_t> best;
    for (std::size_t i = 0; i < positions.size(); ++i) {
        const std::int32_t p = positions[i];
        if (p <= 0 || static_cast<std::size_t>(p) > limit) continue;
        if (!best || p > positions[*best]) best = i;
    }
    return best;
}

std::int32_t SessionStore::preview_live_reuse(std::size_t lcp, std::size_t prompt_len) const {
    std::vector<std::int32_t> positions;
    positions.reserve(entries_.size());
    for (const Entry& e : entries_) positions.push_back(e.position);
    const auto index = select_snapshot(positions, lcp, prompt_len);
    return index ? entries_[*index].position : 0;
}

std::int32_t SessionStore::restore_best(model::ModelRuntime& rt, std::size_t lcp,
                                        std::size_t prompt_len) {
    sync_async();
    std::vector<std::int32_t> positions;
    positions.reserve(entries_.size());
    for (const Entry& e : entries_) positions.push_back(e.position);
    const auto index = select_snapshot(positions, lcp, prompt_len);
    if (!index) return 0;
    Entry& entry   = entries_[*index];
    entry.last_use = ++clock_;
    rt.restore_from(entry.buffer->data(), entry.position, entry.history);
    return entry.position;
}

std::optional<SessionStore::BranchMatch>
SessionStore::find_best_branch(std::span<const std::int32_t> prompt) const {
    if (branches_.empty() || prompt.size() <= 1) return std::nullopt;
    std::optional<BranchMatch> best;
    for (const Branch& b : branches_) {
        const std::size_t lcp = common_prefix(b.tokens, prompt);
        if (lcp == 0) continue;
        const std::size_t limit = std::min(lcp - 1, prompt.size() - 1);
        if (b.position <= 0 || static_cast<std::size_t>(b.position) > limit) continue;
        if (!best || b.position > best->position) {
            best = BranchMatch{b.id, b.position};
        }
    }
    return best;
}

bool SessionStore::park_branch(const model::ModelRuntime& rt, std::span<const std::int32_t> seq,
                               std::uint64_t protect_branch_id) {
    sync_async();
    if (slots_ == 0 || branch_budget_bytes_ == 0) return false;
    const std::int32_t pos = rt.position();
    if (pos < kMinBranchPosition || static_cast<std::size_t>(pos) >= seq.size()) return false;
    const std::size_t need = rt.full_snapshot_bytes(pos);
    if (need == 0 || need > branch_budget_bytes_) return false;

    // Deduplicate: if a parked branch is an exact prefix of `seq` (earlier turn of the same
    // conversation) and is not protected, replace it in place.
    for (auto it = branches_.begin(); it != branches_.end();) {
        if (it->id != protect_branch_id && it->position <= pos &&
            common_prefix(it->tokens, seq) > static_cast<std::size_t>(it->position)) {
            branch_bytes_ -= it->data.size();
            it = branches_.erase(it);
        } else {
            ++it;
        }
    }

    // Evict LRU non-protected branches until within both slot and byte budgets.
    while (!branches_.empty() &&
           (branches_.size() >= max_branches_ || branch_bytes_ + need > branch_budget_bytes_)) {
        auto victim = branches_.end();
        for (auto it = branches_.begin(); it != branches_.end(); ++it) {
            if (it->id == protect_branch_id) continue;
            if (victim == branches_.end() || it->last_use < victim->last_use) victim = it;
        }
        if (victim == branches_.end()) return false;
        branch_bytes_ -= victim->data.size();
        branches_.erase(victim);
    }

    try {
        Branch b;
        b.id       = next_branch_id_++;
        b.position = pos;
        b.history  = rt.ngram_history();
        b.last_use = ++clock_;
        b.tokens.assign(seq.begin(), seq.begin() + static_cast<std::ptrdiff_t>(pos) + 1);
        b.data.resize(need);
        rt.snapshot_full_to(b.data.data(), pos);
        branch_bytes_ += b.data.size();
        branches_.push_back(std::move(b));
        spdlog::debug("parked branch {} at {} tokens ({:.1f} MiB, {} cached)",
                      branches_.back().id, pos, double(need) / double(1 << 20), branches_.size());
        return true;
    } catch (const std::exception& error) {
        spdlog::warn("branch cache park failed: {}", error.what());
        return false;
    }
}

std::int32_t SessionStore::restore_branch(model::ModelRuntime& rt, std::uint64_t branch_id) {
    sync_async();
    auto it = std::find_if(branches_.begin(), branches_.end(),
                           [branch_id](const Branch& b) { return b.id == branch_id; });
    if (it == branches_.end()) return 0;
    it->last_use = ++clock_;
    const std::int32_t pos = it->position;
    rt.restore_full_from(it->data.data(), pos, it->history);
    clear();
    take(rt);
    return pos;
}

bool SessionStore::take(model::ModelRuntime& rt) {
    sync_async();
    if (slots_ == 0) return false;
    const std::int32_t position = rt.position();
    if (position <= 0) return false;
    Entry* target = nullptr;
    for (Entry& e : entries_) {
        if (e.position == position) target = &e;
    }
    if (target == nullptr) {
        if (entries_.size() < slots_) {
            std::unique_ptr<PinnedHostBuffer> buffer;
            if (!free_.empty()) {
                buffer = std::move(free_.back());
                free_.pop_back();
            } else {
                try {
                    buffer = std::make_unique<PinnedHostBuffer>(rt.snapshot_bytes());
                } catch (const std::exception& error) {
                    spdlog::warn("session snapshot buffer allocation failed: {}", error.what());
                    return false;
                }
            }
            entries_.push_back(Entry{.buffer = std::move(buffer)});
            target = &entries_.back();
        } else {
            target = &*std::min_element(entries_.begin(), entries_.end(),
                                        [](const Entry& a, const Entry& b) {
                                            return a.last_use < b.last_use;
                                        });
        }
    }
    rt.snapshot_to(target->buffer->data());
    target->position = position;
    target->history  = rt.ngram_history();
    target->last_use = ++clock_;
    return true;
}

bool SessionStore::take_async(model::ModelRuntime& rt) {
    sync_async();
    if (slots_ == 0) return false;
    const std::int32_t position = rt.position();
    if (position <= 0) return false;
    Entry* target = nullptr;
    for (Entry& e : entries_) {
        if (e.position == position) target = &e;
    }
    if (target == nullptr) {
        if (entries_.size() < slots_) {
            std::unique_ptr<PinnedHostBuffer> buffer;
            if (!free_.empty()) {
                buffer = std::move(free_.back());
                free_.pop_back();
            } else {
                try {
                    buffer = std::make_unique<PinnedHostBuffer>(rt.snapshot_bytes());
                } catch (const std::exception& error) {
                    spdlog::warn("session snapshot buffer allocation failed: {}", error.what());
                    return false;
                }
            }
            entries_.push_back(Entry{.buffer = std::move(buffer)});
            target = &entries_.back();
        } else {
            target = &*std::min_element(entries_.begin(), entries_.end(),
                                        [](const Entry& a, const Entry& b) {
                                            return a.last_use < b.last_use;
                                        });
        }
    }
    if (async_ready_ == nullptr) {
        if (cudaEventCreateWithFlags(&async_ready_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&async_done_, cudaEventDisableTiming) != cudaSuccess) {
            return take(rt);
        }
    }
    rt.snapshot_to_async(target->buffer->data(), async_ready_, async_done_);
    target->position = position;
    target->history  = rt.ngram_history();
    target->last_use = ++clock_;
    pending_async_   = true;
    return true;
}

void SessionStore::drop_above(std::int32_t position) {
    sync_async();
    for (auto it = entries_.begin(); it != entries_.end();) {
        if (it->position > position) {
            free_.push_back(std::move(it->buffer));
            it = entries_.erase(it);
        } else {
            ++it;
        }
    }
}

std::optional<std::int32_t> SessionStore::newest_position() const noexcept {
    std::optional<std::int32_t> best;
    for (const Entry& e : entries_) {
        if (!best || e.position > *best) best = e.position;
    }
    return best;
}

std::size_t SessionStore::pinned_bytes() const noexcept {
    std::size_t bytes = 0;
    for (const Entry& e : entries_) bytes += e.buffer->size();
    for (const auto& b : free_) bytes += b->size();
    return bytes;
}

} // namespace qwengine::engine
