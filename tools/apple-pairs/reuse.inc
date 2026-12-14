// Both libraries see the very same packed operands. Build these from the
// unmodified library and check the complete packed arrays after timing.
#include "cob_gemm.h"
#include <cstring>

struct Packed {
    void *lib = nullptr;
    cob_packed_a_f32 pa{};
    cob_packed_b_f32 pb{};
    std::vector<float> left, right;
    decltype(&cob_sgemm_free_packed_a) release_a;
    decltype(&cob_sgemm_free_packed_b) release_b;

    void prepare(int m, int n, int k, const float *a, const float *b)
    {
        const char *path = std::getenv("COB_PACK_PROVIDER");
        if (!path || pa.data || pb.data) fail("bad pack setup");
        lib = dlopen(path, RTLD_NOW | RTLD_LOCAL | RTLD_FIRST);
        if (!lib) fail(dlerror());
        auto pack_a = reinterpret_cast<decltype(&cob_sgemm_pack_a)>(dlsym(lib, "cob_sgemm_pack_a"));
        auto pack_b = reinterpret_cast<decltype(&cob_sgemm_pack_b)>(dlsym(lib, "cob_sgemm_pack_b"));
        release_a = reinterpret_cast<decltype(release_a)>(dlsym(lib, "cob_sgemm_free_packed_a"));
        release_b = reinterpret_cast<decltype(release_b)>(dlsym(lib, "cob_sgemm_free_packed_b"));
        if (!pack_a || !release_a || !pack_b || !release_b) fail("missing packing symbols");
        if (pack_b(&pb, k, n, b, n) || pb.nr != 32 || !pb.data ||
            pb.bytes != size_t((n + 31) / 32) * k * 32 * sizeof(float))
            fail("packed B layout");
        right.assign(pb.data, pb.data + pb.bytes / sizeof(float));
#if PACK_BOTH
        if (pack_a(&pa, m, k, a, k) || pa.mr != 32 || !pa.data ||
            pa.bytes != size_t((m + 31) / 32) * k * 32 * sizeof(float))
            fail("packed A layout");
        left.assign(pa.data, pa.data + pa.bytes / sizeof(float));
#else
        (void)m;
        (void)a;
#endif
    }
    void check() const
    {
        if (std::memcmp(pb.data, right.data(), pb.bytes) ||
            (pa.data && std::memcmp(pa.data, left.data(), pa.bytes)))
            fail("packed input changed");
    }
    ~Packed()
    {
        if (pa.data) release_a(&pa);
        if (pb.data) release_b(&pb);
        if (lib) dlclose(lib);
    }
};
