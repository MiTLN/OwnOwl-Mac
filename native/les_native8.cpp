// les_native.cpp — native expert scheduler for the LES engine (Lookahead Expert Streaming).
// One call per MoE layer does: free deferred slots, rank touched experts, issue lookahead
// prefetch for the next layer, ensure (hit / prefetch-hit / demand read), wait for the I/O,
// write slot ids for every (token, k), drop wrong guesses, update the per-layer cache.
// Reads go with preadv() straight into slot memory owned by MLX (zero copies).
// Build: clang++ -O3 -std=c++17 -shared -fPIC -o les_native.dylib les_native.cpp
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>
#include <sys/uio.h>
#include <unistd.h>

namespace {
constexpr int MAXC = 16;  // max components per expert

// per = stride between experts in the file, len = bytes of one expert's component (len <= per)
struct Src { int fd; int64_t base; int64_t per; int64_t len; };
struct Job { int slot; uint32_t gen; int layer; int expert; int c0; int c1; };

enum : int { IDLE = 0, LOADING = 1, READY = 2 };

struct LES {
  int P, L, E, q, ncomp;
  // elastic pool: slots [0, Pb) live in the base arrays, [Pb, Pact) in a separately allocated
  // extension (freed / reallocated by the host when the context reserve changes); P = capacity
  int Pb, Pact;
  std::vector<char*> ext_base;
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
  // retention policy: decayed use frequency per (layer, expert); decay 0 = old recency order
  float decay = 0.f; bool keep_unused = false;
  int64_t tok = 0;
  std::vector<float> score;
  std::vector<int64_t> last;
  float cur_score(int k) const { return score[k] * std::pow(decay, (float)(tok - last[k])); }
  void touch(int k) { score[k] = cur_score(k) + 1.f; last[k] = tok; }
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
  // SSD-side timeline: time with >=1 read in flight, time with every worker reading; stall per layer
  std::atomic<int> inflight{0};
  std::atomic<int64_t> busy_t0{0}, full_t0{0}, st_busy_us{0}, st_full_us{0};
  int nthreads = 0;
  double io_bps = getenv("LES_IO_MBPS") ? atof(getenv("LES_IO_MBPS")) * 1e6 : 0;  // simulation: cap disk bandwidth
  std::atomic<int64_t> io_next{0};
  std::vector<int64_t> wait_l;
  static int64_t now_us() { return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

  LES(int Pb_, int P_, int L_, int E_, int q_, int nc, int threads)
      : P(P_), L(L_), E(E_), q(q_), ncomp(nc), Pb(Pb_), Pact(Pb_), ext_base(nc, nullptr), comp_base(nc), comp_per(nc), src(L_ * nc),
        state(P_), gen(P_), remaining(P_), owner_l(P_, -1), owner_e(P_, -1), where(L_ * E_, -1),
        pending(L_ * E_, 0), pend_list(L_), cache(L_), score(L_ * E_, 0.f), last(L_ * E_, 0) {
    for (int i = 0; i < P; ++i) { state[i] = IDLE; gen[i] = 0; remaining[i] = 0; }
    for (int i = 0; i < Pb; ++i) freel.push_back(Pb - 1 - i);
    nthreads = threads; wait_l.assign(L_, 0);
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
      { int n = inflight.fetch_add(1) + 1; int64_t t = now_us(); if (n == 1) busy_t0 = t; if (n == nthreads) full_t0 = t; }
      int64_t thr_end = 0;  // simulation only (LES_IO_MBPS): emulate a slower drive, shared bandwidth pipe
      bool live = gen[j.slot].load() == j.gen;
      if (live) {
        for (int c = j.c0; c < j.c1; ++c) {
          const Src& s = src[j.layer * ncomp + c];
          char* dst = slot_ptr(c, j.slot);
          int64_t off = s.base + (int64_t)j.expert * s.per, got = 0;
          // direct read needs page-aligned offset, length and buffer (else macOS caches the pages);
          // otherwise read the aligned, padded extent into a per-thread aligned buffer and copy
          int64_t rlen = (s.len + 16383) / 16384 * 16384;
          bool direct = s.len % 16384 == 0 && ((uintptr_t)dst % 16384) == 0;
          char* rb = dst;
          if (!direct) {
            thread_local char* bounce = nullptr; thread_local int64_t bsz = 0;
            if (bsz < rlen) { free(bounce); posix_memalign((void**)&bounce, 16384, rlen); bsz = rlen; }
            rb = bounce;
          } else rlen = s.len;
          while (got < rlen) {
            struct iovec v{rb + got, (size_t)(rlen - got)};
            ssize_t r = preadv(s.fd, &v, 1, off + got);
            if (r <= 0) break;
            got += r;
          }
          if (!direct) std::memcpy(dst, rb, (size_t)s.len);
          st_read += got;
          if (io_bps > 0) {  // reserve got/bw seconds on one shared timeline, finish no earlier than that
            int64_t dur = (int64_t)(got * 1e6 / io_bps), t = now_us(), cur = io_next.load();
            int64_t st;
            do { st = std::max(t, cur); } while (!io_next.compare_exchange_weak(cur, st + dur));
            thr_end = std::max(thr_end, st + dur);
          }
        }
        if (thr_end) { int64_t w = thr_end - now_us(); if (w > 0) std::this_thread::sleep_for(std::chrono::microseconds(w)); }
      } else {
        st_cancel += 1;
      }
      { int n = inflight.fetch_sub(1); int64_t t = now_us(); if (n == nthreads) st_full_us += t - full_t0.load(); if (n == 1) st_busy_us += t - busy_t0.load(); }
      if (remaining[j.slot].fetch_sub(1) == 1) {
        {
          std::lock_guard<std::mutex> g(md);
          state[j.slot] = (live && gen[j.slot].load() == j.gen) ? READY : IDLE;
        }
        cvd.notify_all();
      }
    }
  }

  char* slot_ptr(int c, int s) const {
    return s < Pb ? comp_base[c] + (int64_t)s * comp_per[c] : ext_base[c] + (int64_t)(s - Pb) * comp_per[c];
  }
  // wait until no read is in flight (slot memory may be freed after this)
  void drain() {
    std::unique_lock<std::mutex> lk(md);
    cvd.wait(lk, [&] { for (int s = 0; s < P; ++s) if (state[s].load() == LOADING) return false; return true; });
  }
  // Drop every extension slot (contents and bookkeeping), then enable [Pb, n) and set the cache quota.
  // The host frees / reallocates the extension memory between resize(Pb) and resize(n).
  void resize(int n, int q_) {
    if (n < Pb) n = Pb;
    if (n > P) n = P;
    drain();
    sync_point();
    reap();
    for (int k = 0; k < L * E; ++k) {
      int s = where[k];
      if (s >= Pb) { where[k] = -1; pending[k] = 0; }
    }
    for (int l = 0; l < L; ++l) {
      std::vector<int> keep;
      for (int e : cache[l]) if (where[l * E + e] >= 0) keep.push_back(e);
      cache[l].swap(keep);
      std::vector<int> pk;
      for (int e : pend_list[l]) if (pending[l * E + e]) pk.push_back(e);
      pend_list[l].swap(pk);
    }
    std::vector<int> fl;
    for (int s : freel) if (s < Pb) fl.push_back(s);
    for (int s = Pb; s < P; ++s) { gen[s]++; state[s] = IDLE; owner_l[s] = owner_e[s] = -1; }
    for (int s = n - 1; s >= Pb; --s) fl.insert(fl.begin(), s);  // used after the base free slots
    freel.swap(fl);
    Pact = n; q = q_;
    for (int l = 0; l < L; ++l)
      while ((int)cache[l].size() > q) { int e = cache[l].back(); cache[l].pop_back(); release_now(l, e); }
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
  int64_t expert_bytes() const { int64_t b = 0; for (int c = 0; c < ncomp; ++c) b += src[c].len; return b; }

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
    { int64_t w = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count(); st_wait_us += w; if (l >= 0 && l < L) wait_l[l] += w; }
    return 0;
  }
  void drop_pending(int l) {
    for (int e : pend_list[l]) {
      int k = l * E + e;
      if (pending[k]) { pending[k] = 0; release_now(l, e); st_wasted++; }
    }
    pend_list[l].clear();
  }
  // unused prefetches of layer l that are kept (keep_unused): read already, may serve a later token
  void take_pending(int l, std::vector<int>& kept) {
    for (int e : pend_list[l]) {
      int k = l * E + e;
      if (pending[k]) { pending[k] = 0; kept.push_back(e); st_wasted++; }
    }
    pend_list[l].clear();
  }
  // order: experts used now (by router weight), then kept unused prefetches, then the old cache
  // (by decayed frequency if decay > 0, else by recency); everything past the quota q is freed
  void retain(int l, const std::vector<int>& ranked, const std::vector<int>& kept = {}) {
    std::vector<int> order; order.reserve(ranked.size() + kept.size() + cache[l].size());
    auto seen = [&](int e) { return std::find(order.begin(), order.end(), e) != order.end(); };
    for (int e : ranked) if (where[l * E + e] >= 0 && !seen(e)) order.push_back(e);
    for (int e : kept) if (where[l * E + e] >= 0 && !seen(e)) order.push_back(e);
    size_t old0 = order.size();
    for (int e : cache[l]) if (where[l * E + e] >= 0 && !seen(e)) order.push_back(e);
    if (decay > 0.f)
      std::stable_sort(order.begin() + old0, order.end(), [&](int a, int b) { return cur_score(l * E + a) > cur_score(l * E + b); });
    cache[l].clear();
    for (size_t i = 0; i < order.size(); ++i) {
      int e = order[i];
      if ((int)i < q) { cache[l].push_back(e); continue; }
      bool is_kept = std::find(kept.begin(), kept.end(), e) != kept.end();
      if (is_kept) release_now(l, e);  // not used by the GPU; may still be loading -> zombie
      else {
        int s = where[l * E + e]; where[l * E + e] = -1; gen[s]++;
        if (state[s].load() == LOADING) zombies.push_back(s); else deferred.push_back(s);
      }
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
void* les_create(int P, int L, int E, int q, int ncomp, int threads) { return new LES(P, P, L, E, q, ncomp, threads); }
// elastic pool: base slots Pb, capacity Pcap (extension slots start disabled)
void* les_create_elastic(int Pb, int Pcap, int L, int E, int q, int ncomp, int threads) { return new LES(Pb, Pcap, L, E, q, ncomp, threads); }
void les_set_ext(void* h, int c, void* base) { static_cast<LES*>(h)->ext_base[c] = (char*)base; }
void les_resize(void* h, int n, int q) { static_cast<LES*>(h)->resize(n, q); }
void les_destroy(void* h) { delete static_cast<LES*>(h); }
void les_set_comp(void* h, int c, void* base, int64_t per_slot) { auto* s = static_cast<LES*>(h); s->comp_base[c] = (char*)base; s->comp_per[c] = per_slot; }
void les_set_src(void* h, int l, int c, int fd, int64_t base, int64_t per) { auto* s = static_cast<LES*>(h); s->src[l * s->ncomp + c] = {fd, base, per, per}; }
void les_set_src2(void* h, int l, int c, int fd, int64_t base, int64_t stride, int64_t len) { auto* s = static_cast<LES*>(h); s->src[l * s->ncomp + c] = {fd, base, stride, len}; }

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
  if (l == 0) s->tok++;
  for (int e : ranked) s->touch(l * s->E + e);
  if (s->keep_unused) {
    std::vector<int> kept; s->take_pending(l, kept);
    s->retain(l, ranked, kept);
  } else {
    s->drop_pending(l);
    s->retain(l, ranked);
  }
  return 0;
}
void les_set_policy(void* h, float decay, int keep_unused) {
  auto* s = static_cast<LES*>(h); s->decay = decay; s->keep_unused = keep_unused != 0;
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
  s->st_read = 0; s->st_cancel = 0; s->st_busy_us = 0; s->st_full_us = 0; std::fill(s->wait_l.begin(), s->wait_l.end(), 0);
  s->st_hit = s->st_pf_hit = s->st_miss = s->st_wasted = s->st_pf_issued = s->st_pf_skip = s->st_evict = s->st_bytes = s->st_wait_us = 0;
}
}

extern "C" void les_stats2(void* h, int64_t* out) {  // bytes actually read from SSD, cancelled jobs
  LES* s = (LES*)h; out[0] = s->st_read.load(); out[1] = s->st_cancel.load();
}

// out: [0] us with >=1 read in flight, [1] us with all workers reading, [2..2+L) stall us per layer
extern "C" void les_stats3(void* h, int64_t* out) {
  LES* s = (LES*)h; out[0] = s->st_busy_us.load(); out[1] = s->st_full_us.load();
  for (int l = 0; l < s->L; ++l) out[2 + l] = s->wait_l[l];
}

// Debug: compare every resident, ready expert slot with its bytes on disk. Returns mismatching
// components; first few (layer, expert, slot, comp) written to out[4*i..].
extern "C" int les_check(void* h, int32_t* out, int maxout) {
  LES* s = (LES*)h;
  s->drain();
  int bad = 0;
  std::vector<char> fb;
  for (int l = 0; l < s->L; ++l)
    for (int e = 0; e < s->E; ++e) {
      int sl = s->where[l * s->E + e];
      if (sl < 0 || s->state[sl].load() != READY) continue;
      for (int c = 0; c < s->ncomp; ++c) {
        const Src& src = s->src[l * s->ncomp + c];
        fb.resize(src.len);
        int64_t got = 0, off = src.base + (int64_t)e * src.per;
        while (got < src.len) { ssize_t r = pread(src.fd, fb.data() + got, src.len - got, off + got); if (r <= 0) break; got += r; }
        if (std::memcmp(fb.data(), s->slot_ptr(c, sl), src.len) != 0) {
          if (bad < maxout) { out[4 * bad] = l; out[4 * bad + 1] = e; out[4 * bad + 2] = sl; out[4 * bad + 3] = c; }
          bad++;
        }
      }
    }
  return bad;
}
