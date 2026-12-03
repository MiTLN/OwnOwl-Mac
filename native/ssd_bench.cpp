// SSD throughput for the expert read pattern (F_NOCACHE, aligned, T threads, random experts).
// mode 0: current layout, 9 separate reads per expert (3 x 1.5 MiB + 6 x 96 KiB) at their own offsets
// mode 1: only the 96 KiB pieces; mode 2: one contiguous 5.06 MiB read per expert
// usage: ssd_bench <pack_file> <mode> <threads> <seconds>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <random>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>
int main(int argc, char** argv) {
  int fd = open(argv[1], O_RDONLY); fcntl(fd, F_NOCACHE, 1);
  int mode = atoi(argv[2]), T = atoi(argv[3]); double secs = atof(argv[4]);
  struct stat st; fstat(fd, &st); int64_t fsz = st.st_size;
  const int64_t BIG = 1572864, SMALL = 98304, EXP = 3 * BIG + 6 * SMALL;
  std::atomic<int64_t> bytes{0}, ops{0}; std::atomic<bool> stop{false};
  std::vector<std::thread> th;
  for (int t = 0; t < T; ++t) th.emplace_back([&, t] {
    std::mt19937_64 rng(t * 7919 + 1);
    char* buf; posix_memalign((void**)&buf, 16384, EXP);
    while (!stop) {
      auto rnd = [&](int64_t len) { return (int64_t)(rng() % ((fsz - len) / 16384)) * 16384; };
      if (mode == 2) { bytes += pread(fd, buf, EXP, rnd(EXP)); ops++; }
      else {
        if (mode == 0) for (int i = 0; i < 3; ++i) { bytes += pread(fd, buf, BIG, rnd(BIG)); ops++; }
        for (int i = 0; i < 6; ++i) { bytes += pread(fd, buf, SMALL, rnd(SMALL)); ops++; }
      }
    }
  });
  auto t0 = std::chrono::steady_clock::now();
  std::this_thread::sleep_for(std::chrono::duration<double>(secs)); stop = true;
  for (auto& x : th) x.join();
  double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  printf("mode %d threads %2d: %.2f GB/s, %.0f IOPS\n", mode, T, bytes / dt / 1e9, ops / dt);
}
