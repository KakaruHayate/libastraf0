#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

namespace af0 {

// One caller per model. Dispatch independent strips of frames; the caller
// takes part and waits for all strips before exposing the next layer.
class Threads {
    std::vector<std::thread> workers;
    std::mutex mutex;
    std::condition_variable ready, done;
    unsigned generation = 0;
    int pending = 0;
    bool stopping = false;
    std::atomic<int> next{0};
    int grain, frames;
    const void *job;
    void (*execute)(const void *, int, int);

    void consume() {
        for (;;) {
            const int t = next.fetch_add(grain, std::memory_order_relaxed);
            if (t >= frames) return;
            execute(job, t, std::min(frames, t + grain));
        }
    }

    void worker() {
        unsigned seen = 0;
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            ready.wait(lock, [&] { return stopping || seen != generation; });
            if (stopping) return;
            seen = generation;
            lock.unlock();
            consume();
            lock.lock();
            if (--pending == 0) done.notify_one();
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
                workers.emplace_back([this] { worker(); });
        } catch (...) {
            stop();
            throw;
        }
    }

    ~Threads() { stop(); }
    int size() const { return int(workers.size()) + 1; }

    // Kernels must not throw. Strips align to both pooling (4) and AVX2 (6).
    template<class F>
    void parallel(int n, const F &fn) {
        if (workers.empty() || n < 48) {
            fn(0, n);
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            frames = n;
            grain = std::min(120, (1 + (n - 1) / (size() * 24)) * 12);
            next = 0;
            job = &fn;
            execute = [](const void *p, int a, int b) { (*static_cast<const F *>(p))(a, b); };
            pending = int(workers.size());
            ++generation;
        }
        ready.notify_all();
        consume();
        std::unique_lock<std::mutex> lock(mutex);
        done.wait(lock, [&] { return pending == 0; });
    }
};

} // namespace af0
