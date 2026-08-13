#pragma once
#include <torch/torch.h>
#include <deque>
#include <mutex>
#include <random>
#include <vector>
#include <algorithm>
#include <numeric>

// ─────────────────────────────────────────────────────────────────────────────
// ReplayBuffer
//
// Stores high-reward manifold tensors (1-D, output_dim) on CPU.
// When sampled for the discriminator they are moved to the requested device.
// Eviction policy: when full, the lowest-reward entry is replaced.
// ─────────────────────────────────────────────────────────────────────────────
class ReplayBuffer {
public:
    explicit ReplayBuffer(int max_size)
        : max_size_(max_size), rng_(std::random_device{}()) {}

    // Push one manifold tensor + its reward (thread-safe).
    void push(torch::Tensor manifold_cpu, float reward) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (static_cast<int>(entries_.size()) >= max_size_) {
            auto it = std::min_element(entries_.begin(), entries_.end(),
                [](const Entry& a, const Entry& b){ return a.reward < b.reward; });
            if (it->reward >= reward) return;
            *it = {manifold_cpu.clone(), reward};
        } else {
            entries_.push_back({manifold_cpu.clone(), reward});
        }
    }

    // Sample `n` manifolds uniformly at random (thread-safe).
    torch::Tensor sample(int n, torch::Device device) {
        std::lock_guard<std::mutex> lk(mtx_);
        int avail = static_cast<int>(entries_.size());
        if (avail == 0) return torch::Tensor{};
        int take = std::min(n, avail);
        std::vector<int> idx(avail);
        std::iota(idx.begin(), idx.end(), 0);
        std::shuffle(idx.begin(), idx.end(), rng_);
        idx.resize(take);
        std::vector<torch::Tensor> vecs;
        vecs.reserve(take);
        for (int i : idx) vecs.push_back(entries_[i].tensor.unsqueeze(0));
        return torch::cat(vecs, 0).to(device);
    }

    int  size()          const { std::lock_guard<std::mutex> lk(mtx_); return static_cast<int>(entries_.size()); }
    bool ready(int min)  const { return size() >= min; }

    std::pair<torch::Tensor, float> best() const {
        std::lock_guard<std::mutex> lk(mtx_);
        if (entries_.empty()) return {};
        auto it = std::max_element(entries_.begin(), entries_.end(),
            [](const Entry& a, const Entry& b){ return a.reward < b.reward; });
        return {it->tensor, it->reward};
    }

    // ── Checkpointing ────────────────────────────────────────────────────────
    // Export all entries as two CPU tensors: [N, D] manifolds and [N] rewards.
    std::pair<torch::Tensor, torch::Tensor> exportAll() const {
        std::lock_guard<std::mutex> lk(mtx_);
        if (entries_.empty()) return {torch::Tensor{}, torch::Tensor{}};
        std::vector<torch::Tensor> ms;
        std::vector<float>         rs;
        ms.reserve(entries_.size());
        rs.reserve(entries_.size());
        for (const auto& e : entries_) {
            ms.push_back(e.tensor.unsqueeze(0));
            rs.push_back(e.reward);
        }
        return {
            torch::cat(ms, 0).cpu(),
            torch::tensor(rs, torch::kFloat).cpu()
        };
    }

    // Import entries from checkpointed tensors.
    // Clears the buffer first, then pushes each entry in reward order
    // (so low-reward entries that would be evicted are added last).
    void importAll(const torch::Tensor& manifolds, const torch::Tensor& rewards) {
        std::lock_guard<std::mutex> lk(mtx_);
        entries_.clear();
        int n = static_cast<int>(manifolds.size(0));
        // Sort descending by reward so best entries are added first
        std::vector<int> idx(n);
        std::iota(idx.begin(), idx.end(), 0);
        auto rw = rewards.accessor<float,1>();
        std::sort(idx.begin(), idx.end(), [&](int a, int b){
            return rw[a] > rw[b];
        });
        for (int i : idx) {
            if (static_cast<int>(entries_.size()) >= max_size_) break;
            entries_.push_back({manifolds[i].clone().cpu(), rw[i]});
        }
    }

private:
    struct Entry { torch::Tensor tensor; float reward; };
    std::deque<Entry>  entries_;
    int                max_size_;
    mutable std::mutex mtx_;
    std::mt19937       rng_;
};
