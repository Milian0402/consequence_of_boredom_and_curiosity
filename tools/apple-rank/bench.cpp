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
#include <memory>
#include <random>
#include <set>
#include <string>
#include <vector>

using Gemm = void (*)(int, int, int, const float *, int, const float *, int, float *, int);
using JitSize = size_t (*)(int, int, int);
struct Method {
    std::string name;
    Gemm call;
    JitSize jit;
    size_t code_size = 0;
    double error = 0;
    double squared_error = 0;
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
    auto jit = reinterpret_cast<JitSize>(dlsym(handle, "apple_rank_jit"));
    return {name, call, jit};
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

struct Product {
    Matrix a, b, c;
    std::vector<float> sample;
    unsigned key;
    Product(int m, int n, int k, size_t methods, unsigned seed)
        : a(m, k), b(k, n), c(m, n), sample(methods), key(seed)
    {
    }
};

static void run(const char *family, int m, int n, int k, unsigned seed, int index, int rounds,
                double work, std::vector<Method> &methods, bool rotating)
{
    const unsigned key = seed + m + 7u * n + 31u * k;
    const int count = int(methods.size());
    const int start = (seed + index) % count;
    const int target = static_cast<int>(std::clamp(work / (double(m) * n * k), 1., 65536.));
    // The control cycles through a full set of independent buffers each time.
    // Aim for 128 MiB of A+B+C, with at least three products.
    const size_t bytes = (size_t(m) * k + size_t(k) * n + size_t(m) * n) * sizeof(float);
    const int copies = rotating
        ? int(std::clamp<size_t>(((128u << 20) + bytes - 1) / bytes, 3, 1024)) : 1;
    const int cycles = std::max(1, target / copies), batch = copies * cycles;
    auto sample = [rotating](std::mt19937 &rng) {
        float v = float(rng() >> 8) * 0x1p-24f - 0.5f;
        return rotating ? 2 * v : v;
    };
    auto call = [&](Gemm f, Product &mat) {
        f(m, n, k, mat.a.data, k, mat.b.data, n, mat.c.data, n);
    };
    for (auto &method : methods) {
        method.error = method.squared_error = 0;
        if (method.jit) {
            method.code_size = method.jit(m, n, k);
            if (!method.code_size) fail("invalid JIT kernel");
        }
    }
    std::vector<std::unique_ptr<Product>> products;
    for (int copy = 0; copy < copies; ++copy) {
        products.push_back(std::make_unique<Product>(m, n, k, count, key + copy * 0x9e3779b9u));
        auto &mat = *products.back();
        auto &a = mat.a, &b = mat.b, &c = mat.c;
        std::mt19937 rng(mat.key);
        std::generate_n(a.data, a.size, [&]() { return sample(rng); });
        std::generate_n(b.data, b.size, [&]() { return sample(rng); });
        std::vector<double> ad(a.data, a.data + a.size), bd(b.data, b.data + b.size), ref(c.size);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1., ad.data(), k, bd.data(),
                    n, 0., ref.data(), n);
        for (int id = 0; id < count; ++id) {
            auto &method = methods[id];
            std::fill_n(c.data, c.size, NAN);
            call(method.call, mat);
            a.check();
            b.check();
            c.check();
            if (!std::equal(ad.begin(), ad.end(), a.data) ||
                !std::equal(bd.begin(), bd.end(), b.data))
                fail("input changed before timing");
            for (size_t i = 0; i < c.size; ++i) {
                double d = std::abs(c.data[i] - ref[i]);
                if (!std::isfinite(d)) {
                    std::fprintf(stderr, "%s %dx%dx%d nonfinite result at index %zu\n",
                                 method.name.c_str(), m, n, k, i);
                    fail("failed FP64 comparison");
                }
                method.error = std::max(method.error, d);
                method.squared_error += d * d;
            }
            if (method.error > 0.002) {
                std::fprintf(stderr, "%s %dx%dx%d max error %.9g\n", method.name.c_str(), m, n, k,
                             method.error);
                fail("failed FP64 comparison");
            }
            mat.sample[id] = c.data[c.size / 2];
        }
    }
    // A Williams design balances position and the immediately preceding
    // method. With an odd number of methods, pair forward and reverse sweeps.
    // Rotating the method list leaves the set of orders unchanged.
    for (int r = 0; r < rounds; ++r) {
        for (int p = 0; p < count; ++p) {
            const int pos = seed % 2 ? p : count - 1 - p;
            const int step = pos % 2 ? (pos + 1) / 2 : count - pos / 2;
            const int id = (start + r + step) % count;
            auto &method = methods[id];
            auto f = method.call;
            const auto cpu = clock_gettime_nsec_np(CLOCK_PROCESS_CPUTIME_ID);
            const auto thread = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);
            const auto begin = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
            if (rotating) {
                for (int q = 0; q < cycles; ++q)
                    for (auto &mat : products) call(f, *mat);
            } else {
                auto &mat = *products[0];
                for (int q = 0; q < batch; ++q) call(f, mat);
            }
            const auto dt = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) - begin;
            const auto thread_time = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) - thread;
            const auto cpu_time = clock_gettime_nsec_np(CLOCK_PROCESS_CPUTIME_ID) - cpu;
            for (auto &mat : products) {
                const auto &c = mat->c;
                if (c.data[c.size / 2] != mat->sample[id]) fail("output changed after preflight");
                c.check();
            }
            std::printf("%s,%d,%d,%d,%u,%d,%d,%s,%d,%.7f,%.10g,%.7f,%.7f,%d,%.10g,%zu\n", family, m, n, k, seed,
                        r, p, method.name.c_str(), batch, dt / (1000. * batch), method.error,
                        cpu_time / (1000. * batch), thread_time / (1000. * batch), copies,
                        std::sqrt(method.squared_error / (double(m) * n * copies)), method.code_size);
        }
    }
    for (auto &mat : products) {
        mat->a.check();
        mat->b.check();
        std::mt19937 rng(mat->key);
        for (const auto *matrix : {&mat->a, &mat->b})
            for (size_t i = 0; i < matrix->size; ++i)
                if (matrix->data[i] != sample(rng)) fail("input changed during timing");
    }
    if (BLASGetThreading() != BLAS_THREADING_SINGLE_THREADED) fail("thread setting changed");
    if (std::fflush(stdout) != 0) fail("could not write output");
}

int main(int argc, char **argv)
{
    const bool rotating = argc > 1 && std::string(argv[1]) == "--rotate";
    if (rotating) {
        ++argv;
        --argc;
    }
    if (argc < 6) fail("bench [--rotate] seed rounds macs-per-batch name=lib ... < panel.txt");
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
    std::puts("family,m,n,k,seed,round,position,name,batch,us,error,process_us,thread_us,copies,rms,jit_bytes");
    while (std::scanf("%63s%d%d%d", name, &m, &n, &k) == 4) {
        if (std::min({m, n, k}) < 1 || std::max({m, n, k}) > 65536) fail("invalid dimensions");
        run(name, m, n, k, seed, idx++, rounds, work, methods, rotating);
    }
    if (!idx || !std::feof(stdin)) fail("invalid panel");
}
