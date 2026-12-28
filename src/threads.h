#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace af0 {

// One caller per model. Dispatch independent strips of frames; the caller
// takes part and waits for all strips before exposing the next layer.
class Threads {
    std::vector<std::thread> workers;
    std::mutex mutex;
    std::condition_variable ready, done;
    alignas(64) std::atomic<unsigned> generation{0};
    alignas(64) std::atomic<int> pending{0};
    bool stopping = false;
    alignas(64) std::atomic<int> next{0};
    static constexpr int max_strip = 120;
    int grain, frames;
    const void *job;
    void (*execute)(const void *, int, int, int);

    // Leave several strips per worker to balance uneven core speeds.
    int strip_size(int n) const {
        if (workers.empty()) return max_strip;
        constexpr int strip = 12, strips_per_worker = 5;
        return std::min(max_strip, (1 + (n - 1) / (size() * strip * strips_per_worker)) * strip);
    }

    void consume(int slot) {
        for (;;) {
            const int t = next.fetch_add(grain, std::memory_order_relaxed);
            if (t >= frames) return;
            const int scratch = grain * size() < frames ? slot * grain : t;
            execute(job, t, std::min(frames, t + grain), scratch);
        }
    }

    // Most barriers are followed immediately by another short strip. Bound
    // the wait so idle pools and oversubscribed hosts can still park workers.
    template<class F>
    static bool spin(const F &ready_now) {
#if defined(__x86_64__) || defined(_M_X64)
        for (int i = 0; i < 8192; ++i) {
            if (ready_now()) return true;
            _mm_pause();
        }
#endif
        return ready_now();
    }

    void worker(int slot) {
        unsigned seen = 0;
        for (;;) {
            auto changed = [&] { return generation.load(std::memory_order_acquire) != seen; };
            if (!spin(changed)) {
                std::unique_lock<std::mutex> lock(mutex);
                ready.wait(lock, [&] { return stopping || changed(); });
                if (stopping) return;
            }
            seen = generation.load(std::memory_order_relaxed);
            consume(slot);
            if (pending.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> lock(mutex);
                done.notify_one();
            }
        }
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
        }
        ready.notify_all();
        for (auto &w : workers) w.join();
    }

public:
    explicit Threads(int count = 1) {
        try {
            workers.reserve(count - 1);
            for (int i = 1; i < count; ++i)
                workers.emplace_back([this, i] { worker(i); });
        } catch (...) {
            stop();
            throw;
        }
    }

    ~Threads() { stop(); }
    int size() const { return int(workers.size()) + 1; }

    // Each participant needs at most one strip of temporary rows. For small
    // jobs with fewer strips than participants, use the frame index directly.
    int scratch_rows(int n) const {
        return std::min(n, strip_size(n) * size());
    }

    // fn(first, end, scratch_row) must not throw. Strips align to both
    // pooling (4) and vectorized matrix products (2 or 6), including on the single-thread path.
    template<class F>
    void parallel(int n, const F &fn) {
        if (workers.empty() || n < 24) {
            for (int a = 0; a < n; a += max_strip)
                fn(a, std::min(n, a + max_strip), 0);
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            frames = n;
            grain = strip_size(n);
            next = 0;
            job = &fn;
            execute = [](const void *p, int a, int b, int s) { (*static_cast<const F *>(p))(a, b, s); };
            pending.store(int(workers.size()), std::memory_order_relaxed);
            generation.fetch_add(1, std::memory_order_release);
        }
        ready.notify_all();
        consume(0);
        auto complete = [&] { return !pending.load(std::memory_order_acquire); };
        if (!spin(complete)) {
            std::unique_lock<std::mutex> lock(mutex);
            done.wait(lock, complete);
        }
    }
};

} // namespace af0
