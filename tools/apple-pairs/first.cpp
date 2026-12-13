// First product in a fresh process. Compile separately from the warm harness.
#define ACCELERATE_NEW_LAPACK 1
#include <Accelerate/Accelerate.h>
#include <dlfcn.h>
#include <pthread.h>
#include <sys/qos.h>
#include <sys/sysctl.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <random>
#include <vector>

using Gemm = void (*)(int, int, int, const float *, int, const float *, int, float *, int);
using JitSize = size_t (*)(int, int, int);

static void require(bool test, const char *why)
{
    if (!test) {
        std::fprintf(stderr, "%s\n", why);
        std::exit(1);
    }
}

struct Buffer {
    size_t count;
    float *data;

    Buffer(int m, int n) : count(size_t(m) * n)
    {
        void *base = nullptr;
        require(!posix_memalign(&base, 128, (count + 128) * sizeof(float)), "allocation");
        data = static_cast<float *>(base) + 64;
        std::fill_n(data - 64, 64, 777.f);
        std::fill_n(data + count, 64, 777.f);
    }
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    void check() const
    {
        for (int i = 0; i < 64; ++i)
            require(data[i - 64] == 777 && data[count + i] == 777, "guard changed");
    }
    ~Buffer() { free(data - 64); }
};

int main(int argc, char **argv)
{
    require(argc == 7, "first M N K SEED LIBRARY SYMBOL");
    const int m = std::atoi(argv[1]), n = std::atoi(argv[2]), k = std::atoi(argv[3]);
    const unsigned seed = std::strtoul(argv[4], nullptr, 10);
    require(std::min({m, n, k}) > 0 && std::max({m, n, k}) <= 65536, "bad size");
    int supported = 0;
    size_t len = sizeof(supported);
    require(!sysctlbyname("hw.optional.arm.FEAT_SME2p1", &supported, &len, nullptr, 0) &&
            supported, "SME2.1");
    require(!pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0), "QoS");
    require(!BLASSetThreading(BLAS_THREADING_SINGLE_THREADED), "single-thread setting");
    void *lib = dlopen(argv[5], RTLD_NOW | RTLD_LOCAL | RTLD_FIRST);
    if (!lib) require(false, dlerror());
    auto serial = reinterpret_cast<int (*)()>(dlsym(lib, "apple_rank_serial"));
    require(!serial || serial(), "library setup");
    auto gemm = reinterpret_cast<Gemm>(dlsym(lib, argv[6]));
    require(gemm != nullptr, "missing entry");
    require(BLASGetThreading() == BLAS_THREADING_SINGLE_THREADED, "thread setting changed");

    Buffer a(m, k), b(k, n), c(m, n);
    const unsigned key = seed + m + 7u * n + 31u * k;
    std::mt19937 rng(key);
    auto value = [&]() { return float(rng() >> 8) * 0x1p-24f - .5f; };
    std::generate_n(a.data, a.count, value);
    std::generate_n(b.data, b.count, value);
    std::fill_n(c.data, c.count, NAN);

    // Nothing above dispatches a kernel, computes a product or requests JIT code.
    const auto process = clock_gettime_nsec_np(CLOCK_PROCESS_CPUTIME_ID);
    const auto caller = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);
    const auto start = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
    gemm(m, n, k, a.data, k, b.data, n, c.data, n);
    const auto elapsed = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) - start;
    const auto thread_time = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) - caller;
    const auto cpu_time = clock_gettime_nsec_np(CLOCK_PROCESS_CPUTIME_ID) - process;

    a.check();
    b.check();
    c.check();
    require(BLASGetThreading() == BLAS_THREADING_SINGLE_THREADED, "thread setting changed");
    auto info = reinterpret_cast<JitSize>(dlsym(lib, "apple_rank_jit"));
    const size_t code_size = info ? info(m, n, k) : 0;
    require(!info || code_size, "invalid JIT kernel");
    rng.seed(key);
    for (const Buffer *buf : {&a, &b})
        for (size_t i = 0; i < buf->count; ++i)
            require(buf->data[i] == value(), "input changed");
    std::vector<double> ad(a.data, a.data + a.count), bd(b.data, b.data + b.count), ref(c.count);
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1., ad.data(), k, bd.data(),
                n, 0., ref.data(), n);
    double maximum = 0, squared = 0;
    for (size_t i = 0; i < c.count; ++i) {
        const double d = std::abs(c.data[i] - ref[i]);
        require(d <= .002, "failed FP64 comparison");
        maximum = std::max(maximum, d);
        squared += d * d;
    }
    std::printf("%.3f,%.3f,%.3f,%.11g,%.11g,%zu\n", elapsed * .001, cpu_time * .001,
                thread_time * .001, maximum, std::sqrt(squared / c.count), code_size);
}
