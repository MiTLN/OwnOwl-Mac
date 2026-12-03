// les_native.cpp — native expert scheduler for the LES engine (Lookahead Expert Streaming).
// One call per MoE layer does: free deferred slots, rank touched experts, issue lookahead
// prefetch for the next layer, ensure (hit / prefetch-hit / demand read), wait for the I/O,
// write slot ids for every (token, k), drop wrong guesses, update the per-layer cache.
// Reads go with preadv() straight into slot memory owned by MLX (zero copies).
// Build: clang++ -O3 -std=c++17 -shared -fPIC -o les_native.dylib les_native.cpp
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>
#include <sys/uio.h>
#include <unistd.h>

namespace {
constexpr int MAXC = 16;  // max components per expert

struct Src { int fd; int64_t base; int64_t per; };
struct Job { int slot; uint32_t gen; int layer; int expert; int c0; int c1; };

enum : int { IDLE = 0, LOADING = 1, READY = 2 };

struct LES {
  int P, L, E, q, ncomp;
  std::vector<char*> comp_base;      // slot memory per component
  std::vector<int64_t> comp_per;     // bytes per slot per component
  std::vector<Src> src;              // [L * ncomp]
  // slot state
  std::vector<std::atomic<int>> state;
  std::vector<std::atomic<uint32_t>> gen;
  std::vector<std::atomic<int>> remaining;  // outstanding component jobs per slot
  std::vector<int> owner_l, owner_e;
  std::vector<int> where;            // [L*E] -> slot or -1
  std::vector<char> pending;         // [L*E] prefetched, not yet consumed
  std::vector<std::vector<int>> pend_list;  // per layer: experts with pending prefetch
  std::vector<std::vector<int>> cache;      // per layer: retained experts (priority order)
  std::vector<int> freel, deferred, zombies;
  // io
  std::vector<std::thread> workers;
  std::deque<Job> jobs;
  std::mutex mj, md;
  std::condition_variable cvj, cvd;
  bool stop = false;
  // stats
  int64_t st_hit = 0, st_pf_hit = 0, st_miss = 0, st_wasted = 0, st_pf_issued = 0, st_pf_skip = 0,
          st_evict = 0, st_bytes = 0, st_wait_us = 0;
  std::atomic<int64_t> st_read{0}, st_cancel{0};

  LES(int P_, int L_, int E_, int q_, int nc, int threads)
      : P(P_), L(L_), E(E_), q(q_), ncomp(nc), comp_base(nc), comp_per(nc), src(L_ * nc),
        state(P_), gen(P_), remaining(P_), owner_l(P_, -1), owner_e(P_, -1), where(L_ * E_, -1),
        pending(L_ * E_, 0), pend_list(L_), cache(L_) {
    for (int i = 0; i < P; ++i) { state[i] = IDLE; gen[i] = 0; remaining[i] = 0; freel.push_back(P - 1 - i); }
    for (int t = 0; t < threads; ++t) workers.emplace_back([this] { work(); });
  }
  ~LES() {
    { std::lock_guard<std::mutex> g(mj); stop = true; }
    cvj.notify_all();
    for (auto& w : workers) w.join();
  }

  void work() {
    for (;;) {
      Job j;
      {
        std::unique_lock<std::mutex> lk(mj);
        cvj.wait(lk, [&] { return stop || !jobs.empty(); });
        if (stop && jobs.empty()) return;
        j = jobs.front(); jobs.pop_front();
      }
      bool live = gen[j.slot].load() == j.gen;
      if (live) {
        for (int c = j.c0; c < j.c1; ++c) {
          const Src& s = src[j.layer * ncomp + c];
          struct iovec v{comp_base[c] + (int64_t)j.slot * comp_per[c], (size_t)s.per};
          int64_t off = s.base + (int64_t)j.expert * s.per, got = 0;
          while (got < s.per) {
            v.iov_base = comp_base[c] + (int64_t)j.slot * comp_per[c] + got;
            v.iov_len = (size_t)(s.per - got);
            ssize_t r = preadv(s.fd, &v, 1, off + got);
            if (r <= 0) break;
            got += r;
          }
          st_read += got;
        }
      } else {
        st_cancel += 1;
      }
      if (remaining[j.slot].fetch_sub(1) == 1) {
        {
          std::lock_guard<std::mutex> g(md);
          state[j.slot] = (live && gen[j.slot].load() == j.gen) ? READY : IDLE;
        }
        cvd.notify_all();
      }
    }
  }

  // split=true: one job per component (demand misses: lowest latency, jobs go to the front)
  void submit(int slot, int l, int e, bool split = false) {
    owner_l[slot] = l; owner_e[slot] = e;
    state[slot] = LOADING;
    uint32_t g = gen[slot].load();
    {
      std::lock_guard<std::mutex> lk(mj);
      if (split) {
        remaining[slot] = ncomp;
        for (int c = ncomp - 1; c >= 0; --c) jobs.push_front({slot, g, l, e, c, c + 1});
      } else {
        remaining[slot] = 1;
        jobs.push_back({slot, g, l, e, 0, ncomp});
      }
    }
    if (split) cvj.notify_all(); else cvj.notify_one();
    st_bytes += expert_bytes();
  }
  // prefetch split per component, appended at the back (behind demand reads)
  void submit_pf_split(int slot, int l, int e) {
    owner_l[slot] = l; owner_e[slot] = e;
    state[slot] = LOADING;
    uint32_t g = gen[slot].load();
    {
      std::lock_guard<std::mutex> lk(mj);
      remaining[slot] = ncomp;
      for (int c = 0; c < ncomp; ++c) jobs.push_back({slot, g, l, e, c, c + 1});
    }
    cvj.notify_all();
    st_bytes += expert_bytes();
  }
  int64_t expert_bytes() const { int64_t b = 0; for (int c = 0; c < ncomp; ++c) b += src[c].per; return b; }

  void reap() {
    std::vector<int> keep;
    for (int s : zombies) { if (state[s].load() == LOADING) keep.push_back(s); else { state[s] = IDLE; freel.push_back(s); } }
    zombies.swap(keep);
  }
  void release_now(int l, int e) {  // slot is not used by any pending GPU work
    int s = where[l * E + e]; if (s < 0) return;
    where[l * E + e] = -1;
    gen[s]++;
    if (state[s].load() == LOADING) zombies.push_back(s); else { state[s] = IDLE; freel.push_back(s); }
  }
  int acquire(int avoid) {
    reap();
    if (!freel.empty()) { int s = freel.back(); freel.pop_back(); return s; }
    for (int back = 1; back < L; ++back) {
      int l = ((avoid - back) % L + L) % L;
      if (!cache[l].empty()) {
        int e = cache[l].back(); cache[l].pop_back();
        release_now(l, e); st_evict++;
        reap();
        if (!freel.empty()) { int s = freel.back(); freel.pop_back(); return s; }
      }
    }
    return -1;
  }
  void sync_point() {
    for (int s : deferred) { state[s] = IDLE; freel.push_back(s); }
    deferred.clear();
  }
  void prefetch(int l, const int32_t* ex, int n) {
    if (l < 0 || l >= L) return;
    for (int i = 0; i < n; ++i) {
      int e = ex[i];
      if (e < 0 || e >= E || where[l * E + e] >= 0) continue;
      if ((int)freel.size() <= 4) { reap(); if ((int)freel.size() <= 4) { st_pf_skip++; continue; } }
      int s = freel.back(); freel.pop_back();
      where[l * E + e] = s; pending[l * E + e] = 1; pend_list[l].push_back(e);
      submit_pf_split(s, l, e); st_pf_issued++;
    }
  }
  // returns 0 ok, -1 exhausted
  int ensure(int l, const std::vector<int>& ex, std::vector<int>& slots) {
    slots.resize(ex.size());
    for (size_t i = 0; i < ex.size(); ++i) {
      int e = ex[i], k = l * E + e, s = where[k];
      if (s >= 0) {
        if (pending[k]) { pending[k] = 0; st_pf_hit++; } else st_hit++;
      } else {
        s = acquire(l);
        if (s < 0) return -1;
        where[k] = s; submit(s, l, e, true); st_miss++;
      }
      slots[i] = s;
    }
    auto t0 = std::chrono::steady_clock::now();
    {
      std::unique_lock<std::mutex> lk(md);
      cvd.wait(lk, [&] { for (int s : slots) if (state[s].load() != READY) return false; return true; });
    }
    st_wait_us += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
    return 0;
  }
  void drop_pending(int l) {
    for (int e : pend_list[l]) {
      int k = l * E + e;
      if (pending[k]) { pending[k] = 0; release_now(l, e); st_wasted++; }
    }
    pend_list[l].clear();
  }
  void retain(int l, const std::vector<int>& ranked) {
    std::vector<int> order; order.reserve(ranked.size() + cache[l].size());
    auto seen = [&](int e) { return std::find(order.begin(), order.end(), e) != order.end(); };
    for (int e : ranked) if (where[l * E + e] >= 0 && !seen(e)) order.push_back(e);
    for (int e : cache[l]) if (where[l * E + e] >= 0 && !seen(e)) order.push_back(e);
    cache[l].clear();
    for (size_t i = 0; i < order.size(); ++i) {
      int e = order[i];
      if ((int)i < q) cache[l].push_back(e);
      else { int s = where[l * E + e]; where[l * E + e] = -1; gen[s]++; deferred.push_back(s); }
    }
  }
};

void rank_touched(const int32_t* inds, const float* scores, int nk, int E, std::vector<int>& out) {
  std::vector<std::pair<float, int>> acc;
  for (int i = 0; i < nk; ++i) {
    int e = inds[i]; if (e < 0 || e >= E) continue;
    bool f = false;
    for (auto& p : acc) if (p.second == e) { p.first += scores[i]; f = true; break; }
    if (!f) acc.push_back({scores[i], e});
  }
  std::sort(acc.begin(), acc.end(), [](auto& a, auto& b) { return a.first > b.first; });
  out.clear(); for (auto& p : acc) out.push_back(p.second);
}
}  // namespace

extern "C" {
void* les_create(int P, int L, int E, int q, int ncomp, int threads) { return new LES(P, L, E, q, ncomp, threads); }
void les_destroy(void* h) { delete static_cast<LES*>(h); }
void les_set_comp(void* h, int c, void* base, int64_t per_slot) { auto* s = static_cast<LES*>(h); s->comp_base[c] = (char*)base; s->comp_per[c] = per_slot; }
void les_set_src(void* h, int l, int c, int fd, int64_t base, int64_t per) { auto* s = static_cast<LES*>(h); s->src[l * s->ncomp + c] = {fd, base, per}; }

// Decode-path layer step. inds/scores: [nk]; pred: next-layer guesses [npred] for layer pred_layer.
// out_slots: [nk] slot id for every (token, k). Returns 0 ok, -1 pool exhausted.
int les_layer(void* h, int l, const int32_t* inds, const float* scores, int nk,
              const int32_t* pred, int npred, int pred_layer, int32_t* out_slots) {
  auto* s = static_cast<LES*>(h);
  s->sync_point();
  std::vector<int> ranked; rank_touched(inds, scores, nk, s->E, ranked);
  s->prefetch(pred_layer, pred, npred);
  std::vector<int> slots;
  if (s->ensure(l, ranked, slots) != 0) return -1;
  int lut[1024];
  for (size_t i = 0; i < ranked.size(); ++i) lut[ranked[i]] = slots[i];
  for (int i = 0; i < nk; ++i) out_slots[i] = lut[inds[i]];
  s->drop_pending(l);
  s->retain(l, ranked);
  return 0;
}

// Prefill lookahead: start background reads for predicted experts of a later layer.
void les_prefetch(void* h, int l, const int32_t* ex, int n) {
  auto* s = static_cast<LES*>(h);
  s->prefetch(l, ex, n);
}

// Prefill helpers (many experts per layer): ensure a group, later release it.
int les_ensure_group(void* h, int l, const int32_t* ex, int n, int32_t* out_slots) {
  auto* s = static_cast<LES*>(h);
  s->sync_point();
  std::vector<int> v(ex, ex + n), slots;
  if (s->ensure(l, v, slots) != 0) return -1;
  for (int i = 0; i < n; ++i) out_slots[i] = slots[i];
  return 0;
}
void les_release_group(void* h, int l, const int32_t* ex, int n) {
  auto* s = static_cast<LES*>(h);
  for (int i = 0; i < n; ++i) s->release_now(l, ex[i]);
  s->drop_pending(l);
}
// Prefill whose experts all fitted in one group: keep up to q of them (by given order) in the
// layer cache instead of dropping everything (the rest is freed at the next sync point).
void les_retain_group(void* h, int l, const int32_t* ex, int n) {
  auto* s = static_cast<LES*>(h);
  std::vector<int> v(ex, ex + n);
  s->drop_pending(l);
  s->retain(l, v);
}
void les_stats(void* h, int64_t* out) {
  auto* s = static_cast<LES*>(h);
  int64_t v[9] = {s->st_hit, s->st_pf_hit, s->st_miss, s->st_wasted, s->st_pf_issued, s->st_pf_skip, s->st_evict, s->st_bytes, s->st_wait_us};
  std::memcpy(out, v, sizeof(v));
}
void les_reset_stats(void* h) {
  auto* s = static_cast<LES*>(h);
  s->st_read = 0; s->st_cancel = 0;
  s->st_hit = s->st_pf_hit = s->st_miss = s->st_wasted = s->st_pf_issued = s->st_pf_skip = s->st_evict = s->st_bytes = s->st_wait_us = 0;
}
}

extern "C" void les_stats2(void* h, int64_t* out) {  // bytes actually read from SSD, cancelled jobs
  LES* s = (LES*)h; out[0] = s->st_read.load(); out[1] = s->st_cancel.load();
}
