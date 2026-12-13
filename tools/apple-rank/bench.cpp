// Measure complete calls to the public FP32 API on Apple Silicon.
#define ACCELERATE_NEW_LAPACK 1
#include <Accelerate/Accelerate.h>
#include <dlfcn.h>
#include <pthread.h>
#include <sys/qos.h>
#include <sys/sysctl.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <random>
#include <set>
#include <string>
#include <vector>

using Gemm = void (*)(int, int, int, const float *, int, const float *, int, float *, int);
struct Method {
    std::string name;
    Gemm call;
    double error = 0;
    float sample = 0;
};

[[noreturn]] static void fail(const char *msg)
{
    std::fprintf(stderr, "%s\n", msg);
    std::exit(1);
}

static Method load(std::string arg)
{
    auto delimiter = arg.find('=');
    if (delimiter == std::string::npos) fail("expected name=library[:entry]");
    auto name = arg.substr(0, delimiter);
    if (name.empty() ||
        name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_-") != std::string::npos)
        fail("bad method name");
    auto path = arg.substr(delimiter + 1);
    auto colon = path.find(':');
    auto entry = colon == std::string::npos ? "cob_sgemm_rowmajor" : path.substr(colon + 1);
    auto handle = dlopen(path.substr(0, colon).c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_FIRST);
    if (!handle) fail(dlerror());
    // Static OpenBLAS initializes its dynamic CPU choice in a constructor.
    // Wait until dlopen has run every constructor before checking that choice.
    auto configure = reinterpret_cast<int (*)()>(dlsym(handle, "apple_rank_serial"));
    if (configure && !configure()) fail("CBLAS core or thread count mismatch");
    auto call = reinterpret_cast<Gemm>(dlsym(handle, entry.c_str()));
    if (!call) fail(dlerror());
    return {name, call};
}

static constexpr float guard = 777.f;
struct Matrix {
    float *data;
    size_t size;
    Matrix(int rows, int cols) : size(size_t(rows) * cols)
    {
        void *base = nullptr;
        if (posix_memalign(&base, 128, (size + 128) * sizeof(float))) fail("out of memory");
        data = static_cast<float *>(base) + 64;
        std::fill_n(data - 64, 64, guard);
        std::fill_n(data + size, 64, guard);
    }
    void check() const
    {
        for (int i = 0; i < 64; i++)
            if (data[i - 64] != guard || data[size + i] != guard) fail("guard changed");
    }
    ~Matrix() { free(data - 64); }
    Matrix(const Matrix &) = delete;
    Matrix &operator=(const Matrix &) = delete;
};

static void run(const char *family, int m, int n, int k, unsigned seed, int index, int rounds,
                double work, std::vector<Method> &methods)
{
    Matrix a(m, k), b(k, n), c(m, n);
    const unsigned key = seed + m + 7u * n + 31u * k;
    std::mt19937 rng(key);
    auto sample = [&]() { return float(rng() >> 8) * 0x1p-24f - 0.5f; };
    std::generate_n(a.data, a.size, sample);
    std::generate_n(b.data, b.size, sample);
    const int batch = static_cast<int>(std::clamp(work / (double(m) * n * k), 1., 65536.));
    const int count = int(methods.size());
    const int start = (seed + index) % count;
    const auto call = [&](Gemm f) { f(m, n, k, a.data, k, b.data, n, c.data, n); };
    {
        std::vector<double> ad(a.data, a.data + a.size), bd(b.data, b.data + b.size), ref(c.size);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1., ad.data(), k, bd.data(),
                    n, 0., ref.data(), n);
        for (auto &method : methods) {
            std::fill_n(c.data, c.size, NAN);
            call(method.call);
            a.check();
            b.check();
            c.check();
            if (!std::equal(ad.begin(), ad.end(), a.data) ||
                !std::equal(bd.begin(), bd.end(), b.data))
                fail("input changed before timing");
            method.error = 0;
            for (size_t i = 0; i < c.size; ++i) {
                double d = std::abs(c.data[i] - ref[i]);
                if (!std::isfinite(d)) fail("nonfinite error");
                method.error = std::max(method.error, d);
            }
            if (method.error > 0.002) {
                std::fprintf(stderr, "%s %dx%dx%d max error %.9g\n", method.name.c_str(), m, n, k,
                             method.error);
                fail("failed FP64 comparison");
            }
            method.sample = c.data[c.size / 2];
        }
    }
    // A Williams design balances position and the immediately preceding
    // method. With an odd number of methods, pair forward and reverse sweeps.
    // Rotating the method list leaves the set of orders unchanged.
    for (int r = 0; r < rounds; ++r) {
        for (int p = 0; p < count; ++p) {
            const int pos = seed % 2 ? p : count - 1 - p;
            const int step = pos % 2 ? (pos + 1) / 2 : count - pos / 2;
            auto &method = methods[(start + r + step) % count];
            auto f = method.call;
            const auto cpu = clock_gettime_nsec_np(CLOCK_PROCESS_CPUTIME_ID);
            const auto thread = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);
            const auto begin = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
            for (int q = 0; q < batch; ++q) call(f);
            const auto dt = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) - begin;
            const auto thread_time = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) - thread;
            const auto cpu_time = clock_gettime_nsec_np(CLOCK_PROCESS_CPUTIME_ID) - cpu;
            if (c.data[c.size / 2] != method.sample) fail("output changed after preflight");
            c.check();
            std::printf("%s,%d,%d,%d,%u,%d,%d,%s,%d,%.7f,%.10g,%.7f,%.7f\n", family, m, n, k, seed,
                        r, p, method.name.c_str(), batch, dt / (1000. * batch), method.error,
                        cpu_time / (1000. * batch), thread_time / (1000. * batch));
        }
    }
    a.check();
    b.check();
    rng.seed(key);
    for (const auto *matrix : {&a, &b})
        for (size_t i = 0; i < matrix->size; ++i)
            if (matrix->data[i] != sample()) fail("input changed during timing");
    if (BLASGetThreading() != BLAS_THREADING_SINGLE_THREADED) fail("thread setting changed");
    if (std::fflush(stdout) != 0) fail("could not write output");
}

int main(int argc, char **argv)
{
    if (argc < 6) fail("bench seed rounds macs-per-batch name=lib ... < panel.txt");
    int supported = 0;
    size_t size = sizeof supported;
    if (sysctlbyname("hw.optional.arm.FEAT_SME2p1", &supported, &size, nullptr, 0) || !supported)
        fail("requires SME2.1");
    if (pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0)) fail("QoS");
    if (BLASSetThreading(BLAS_THREADING_SINGLE_THREADED) ||
        BLASGetThreading() != BLAS_THREADING_SINGLE_THREADED)
        fail("BLAS threading");
    const unsigned seed = std::strtoul(argv[1], nullptr, 10);
    const int rounds = std::atoi(argv[2]);
    const double work = std::atof(argv[3]);
    if (rounds < 1 || rounds > 65536 || !(work > 0 && work <= 1e12))
        fail("invalid timing parameters");
    std::vector<Method> methods;
    std::set<std::string> names;
    for (int i = 4; i < argc; ++i) {
        methods.push_back(load(argv[i]));
        if (!names.insert(methods.back().name).second) fail("duplicate method");
    }
    if (rounds % methods.size()) fail("use a whole number of balanced cycles");
    char name[64];
    int m, n, k, idx = 0;
    std::puts("family,m,n,k,seed,round,position,name,batch,us,error,process_us,thread_us");
    while (std::scanf("%63s%d%d%d", name, &m, &n, &k) == 4) {
        if (std::min({m, n, k}) < 1 || std::max({m, n, k}) > 65536) fail("invalid dimensions");
        run(name, m, n, k, seed, idx++, rounds, work, methods);
    }
    if (!idx || !std::feof(stdin)) fail("invalid panel");
}
