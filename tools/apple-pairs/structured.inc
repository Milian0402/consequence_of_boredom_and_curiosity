// Called from a private copy of the apple-rank driver. Each method receives
// the same FP32 matrices. Changing the data never changes the API contract.
struct Input {
    std::string kind;
    std::mt19937 rng;

    float next(int p, int k)
    {
        const unsigned u = rng() >> 8;
        const float unit = float(u) * 0x1p-24f;
        const float x = 2 * unit - 1;
        if (kind == "half") return float(_Float16(x));
        if (kind == "padded") return p < k - k / 8 ? x : 0;
        if (kind == "positive" || kind == "positivegram") return unit;
        if (kind == "relu") return std::max(x, 0.f);
        if (kind == "binary") return x < 0 ? -1.f : 1.f;
        if (kind == "q6") return (int(u >> 17) - 64) * 0x1p-6f;
        if (kind == "q7" || kind == "offgrid") return (int(u >> 16) - 128) * 0x1p-7f;
        if (kind == "gram" || kind == "almost" || kind == "signed" || kind == "strided") return x;
        fail("unknown distribution");
    }
};

static void run(const char *family, int m, int n, int k, unsigned seed, int index, int rounds,
                double work, std::vector<Method> &methods, bool rotating)
{
    Input gen{family, std::mt19937(seed + m + 7u * n + 31u * k)};
    const bool gram = gen.kind == "gram" || gen.kind == "positivegram";
    const bool transpose = gram || gen.kind == "almost";
    const bool strided = gen.kind == "strided";
    if (rotating || (transpose && (m != n || n < 2))) fail("invalid product");
    const int count = int(methods.size());
    const int batch = int(std::clamp(work / (double(m) * n * k), 1., 65536.));
    const int lda = k + (strided ? 7 : 0);
    const int ldb = n + (strided ? 17 : 0);
    const int ldc = n + (strided ? 11 : 0);
    Matrix a(m, lda), b(k, ldb), c(m, ldc);
    std::fill_n(a.data, a.size, guard);
    std::fill_n(b.data, b.size, guard);
    for (size_t i = 0; i < size_t(m); ++i)
        for (int p = 0; p < k; ++p) a.data[i * lda + p] = gen.next(p, k);
    for (size_t p = 0; p < size_t(k); ++p)
        for (size_t j = 0; j < size_t(n); ++j)
            b.data[p * ldb + j] = transpose ? a.data[j * lda + p] : gen.next(int(p), k);
    if (gen.kind == "offgrid") {
        // Ignoring this half-grid perturbation must change at least one
        // exact answer by more than the absolute error budget.
        bool sensitive = false;
        for (size_t i = 0; i < size_t(m); ++i)
            sensitive |= std::abs(a.data[i * lda + k - 1]) >= .75f;
        if (!sensitive) fail("weak off-grid probe");
        b.data[b.size - 1] += 0x1p-8f;
    }
    if (gen.kind == "almost") {
        float &last = b.data[b.size - 2];
        last += last < 0 ? .25f : -.25f;
    }

    auto call = [&](Gemm f) { f(m, n, k, a.data, lda, b.data, ldb, c.data, ldc); };
    const size_t center = size_t(m / 2) * ldc + n / 2;
    const std::vector<double> ad(a.data, a.data + a.size), bd(b.data, b.data + b.size);
    auto check_inputs = [&] {
        a.check();
        b.check();
        if (!std::equal(ad.begin(), ad.end(), a.data) || !std::equal(bd.begin(), bd.end(), b.data))
            fail("input changed");
    };
    auto check_output = [&] {
        c.check();
        if (strided)
            for (size_t i = 0; i < size_t(m); ++i)
                for (int j = n; j < ldc; ++j)
                    if (c.data[i * ldc + j] != guard) fail("output padding changed");
    };
    std::vector<double> ref(size_t(m) * n);
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1., ad.data(), lda, bd.data(),
                ldb, 0., ref.data(), n);
    std::vector<float> sample(count);
    for (int i = 0; i < count; ++i) {
        auto &method = methods[i];
        if (method.jit) fail("unexpected JIT method");
        if (!gram && (method.name == "ssyrk" || method.name == "dsyrk"))
            fail("symmetric shortcut on ordinary input");
        method.error = method.squared_error = 0;
        std::fill_n(c.data, c.size, guard);
        for (size_t row = 0; row < size_t(m); ++row) std::fill_n(c.data + row * ldc, n, NAN);
        call(method.call);
        check_inputs();
        check_output();
        for (size_t row = 0; row < size_t(m); ++row)
            for (int j = 0; j < n; ++j) {
                double d = std::abs(c.data[row * ldc + j] - ref[row * n + j]);
                if (!std::isfinite(d)) fail("nonfinite output");
                method.error = std::max(method.error, d);
                method.squared_error += d * d;
            }
        // Keep failed finite results visible. Eligibility is decided over all
        // four seeds by the same 0.002 absolute cutoff for every method.
        sample[i] = c.data[center];
    }
    const int start = (seed + index) % count;
    for (int r = 0; r < rounds; ++r)
        for (int p = 0; p < count; ++p) {
            const int pos = seed % 2 ? p : count - 1 - p;
            const int step = pos % 2 ? (pos + 1) / 2 : count - pos / 2;
            const int id = (start + r + step) % count;
            auto &method = methods[id];
            auto f = method.call;
            const auto cpu = clock_gettime_nsec_np(CLOCK_PROCESS_CPUTIME_ID);
            const auto thread = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);
            const auto begin = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
            for (int q = 0; q < batch; ++q) call(f);
            const auto dt = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) - begin;
            const auto thread_time = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) - thread;
            const auto cpu_time = clock_gettime_nsec_np(CLOCK_PROCESS_CPUTIME_ID) - cpu;
            if (sample[id] != c.data[center]) fail("output changed after preflight");
            check_output();
            std::printf("%s,%d,%d,%d,%u,%d,%d,%s,%d,%.7f,%.17g,%.7f,%.7f,1,%.17g,0\n", family, m, n,
                        k, seed, r, p, method.name.c_str(), batch, dt / (1000. * batch),
                        method.error, cpu_time / (1000. * batch), thread_time / (1000. * batch),
                        std::sqrt(method.squared_error / (double(m) * n)));
        }
    check_inputs();
    if (BLASGetThreading() != BLAS_THREADING_SINGLE_THREADED) fail("thread setting changed");
    if (std::fflush(stdout) != 0) fail("could not write output");
}
