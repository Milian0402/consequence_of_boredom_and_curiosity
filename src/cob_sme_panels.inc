/* Apple SME feature detection and 16 x 64 kernels for packed and strided B. */

__attribute__((target("sme"))) static int cob_apple_sme_f32_lanes(void)
{
    return (int)svcntsw();
}

static int cob_apple_sme2p1_available(void)
{
    static atomic_int cached = ATOMIC_VAR_INIT(-1);
    const int cached_value = atomic_load_explicit(&cached, memory_order_acquire);
    if (cached_value >= 0) {
        return cached_value;
    }

    int value = 0;
    size_t size = sizeof(value);
    const int detected =
        sysctlbyname("hw.optional.arm.FEAT_SME2p1", &value, &size, NULL, 0) == 0 &&
        value != 0 && __arm_has_sme() && cob_apple_sme_f32_lanes() == 16;
    int expected = -1;
    if (atomic_compare_exchange_strong_explicit(
            &cached,
            &expected,
            detected,
            memory_order_release,
            memory_order_acquire)) {
        return detected;
    }
    return expected;
}

__arm_new("za") __arm_locally_streaming __attribute__((target("sme,sme2,sme2p1")))
static void cob_sgemm_16x64_sme_packed_b32(
    int a_panels16,
    int b_panels64,
    int k,
    const float* packed_a32,
    const float* packed_b32,
    float* c,
    int ldc)
{
    const svbool_t pg = svptrue_b32();
    const size_t b_panel_floats = (size_t)k * (size_t)COB_SGEMM_AMX_NR;

    for (int ap16 = 0; ap16 < a_panels16; ++ap16) {
        const int ap32 = ap16 / 2;
        const int a_offset = (ap16 & 1) * 16;
        const float* a_panel =
            packed_a32 + (size_t)ap32 * (size_t)k * (size_t)COB_SGEMM_AMX_MR +
            (size_t)a_offset;

        for (int bp64 = 0; bp64 < b_panels64; ++bp64) {
            const float* b_panel0 = packed_b32 + (size_t)(bp64 * 2) * b_panel_floats;
            const float* b_panel1 = b_panel0 + b_panel_floats;
            float* ct =
                c + (size_t)ap16 * 16u * (size_t)ldc + (size_t)bp64 * 64u;

            svzero_za();
            for (int p = 0; p < k; ++p) {
                const svfloat32_t av =
                    svld1(pg, a_panel + (size_t)p * (size_t)COB_SGEMM_AMX_MR);
                const float* b0 = b_panel0 + (size_t)p * (size_t)COB_SGEMM_AMX_NR;
                const float* b1 = b_panel1 + (size_t)p * (size_t)COB_SGEMM_AMX_NR;
                const svfloat32_t bv0 = svld1(pg, b0);
                const svfloat32_t bv1 = svld1(pg, b0 + 16);
                const svfloat32_t bv2 = svld1(pg, b1);
                const svfloat32_t bv3 = svld1(pg, b1 + 16);
                svmopa_za32_f32_m(0, pg, pg, av, bv0);
                svmopa_za32_f32_m(1, pg, pg, av, bv1);
                svmopa_za32_f32_m(2, pg, pg, av, bv2);
                svmopa_za32_f32_m(3, pg, pg, av, bv3);
            }

            for (int i = 0; i < 16; ++i) {
                float* row = ct + (size_t)i * (size_t)ldc;
                svst1(pg, row, svreadz_hor_za32_f32(0, (uint32_t)i));
                svst1(pg, row + 16, svreadz_hor_za32_f32(1, (uint32_t)i));
                svst1(pg, row + 32, svreadz_hor_za32_f32(2, (uint32_t)i));
                svst1(pg, row + 48, svreadz_hor_za32_f32(3, (uint32_t)i));
            }
        }
    }
}

__arm_new("za") __arm_locally_streaming __attribute__((target("sme,sme2,sme2p1")))
static void cob_sgemm_16x64_sme_strided_b32(
    int a_panels16,
    int b_panels64,
    int k,
    const float* packed_a32,
    const float* b,
    int ldb,
    float* c,
    int ldc,
    int accumulate)
{
    const svbool_t pg = svptrue_b32();
    const svcount_t pg4 = svptrue_c32();

    for (int ap16 = 0; ap16 < a_panels16; ++ap16) {
        const int ap32 = ap16 / 2;
        const int a_offset = (ap16 & 1) * 16;
        const float* a_panel =
            packed_a32 + (size_t)ap32 * (size_t)k * (size_t)COB_SGEMM_AMX_MR +
            (size_t)a_offset;

        for (int bp64 = 0; bp64 < b_panels64; ++bp64) {
            const int col0 = bp64 * 64;
            float* ct = c + (size_t)ap16 * 16u * (size_t)ldc + (size_t)col0;

            svzero_za();
            for (int p = 0; p < k; ++p) {
                const svfloat32_t av =
                    svld1(pg, a_panel + (size_t)p * (size_t)COB_SGEMM_AMX_MR);
                const float* brow = b + (size_t)p * (size_t)ldb + (size_t)col0;
                const svfloat32x4_t bv = svld1_x4(pg4, brow);
                const svfloat32_t bv0 = svget4(bv, 0);
                const svfloat32_t bv1 = svget4(bv, 1);
                const svfloat32_t bv2 = svget4(bv, 2);
                const svfloat32_t bv3 = svget4(bv, 3);
                svmopa_za32_f32_m(0, pg, pg, av, bv0);
                svmopa_za32_f32_m(1, pg, pg, av, bv1);
                svmopa_za32_f32_m(2, pg, pg, av, bv2);
                svmopa_za32_f32_m(3, pg, pg, av, bv3);
            }

            for (int i = 0; i < 16; ++i) {
                float* row = ct + (size_t)i * (size_t)ldc;
                svfloat32_t c0 = svreadz_hor_za32_f32(0, (uint32_t)i);
                svfloat32_t c1 = svreadz_hor_za32_f32(1, (uint32_t)i);
                svfloat32_t c2 = svreadz_hor_za32_f32(2, (uint32_t)i);
                svfloat32_t c3 = svreadz_hor_za32_f32(3, (uint32_t)i);
                if (accumulate) {
                    c0 = svadd_f32_x(pg, c0, svld1(pg, row));
                    c1 = svadd_f32_x(pg, c1, svld1(pg, row + 16));
                    c2 = svadd_f32_x(pg, c2, svld1(pg, row + 32));
                    c3 = svadd_f32_x(pg, c3, svld1(pg, row + 48));
                }
                svst1(pg, row, c0);
                svst1(pg, row + 16, c1);
                svst1(pg, row + 32, c2);
                svst1(pg, row + 48, c3);
            }
        }
    }
}

__arm_new("za") __arm_locally_streaming __attribute__((target("sme,sme2,sme2p1")))
static void cob_sgemm_16x64_sme_strided_b32_prefetch2(
    int a_panels16,
    int b_panels64,
    int k,
    const float* packed_a32,
    const float* b,
    int ldb,
    float* c,
    int ldc,
    int accumulate)
{
    const svbool_t pg = svptrue_b32();
    const svcount_t pg4 = svptrue_c32();

    for (int ap16 = 0; ap16 < a_panels16; ++ap16) {
        const int ap32 = ap16 / 2;
        const int a_offset = (ap16 & 1) * 16;
        const float* a_panel =
            packed_a32 + (size_t)ap32 * (size_t)k * (size_t)COB_SGEMM_AMX_MR +
            (size_t)a_offset;

        for (int bp64 = 0; bp64 < b_panels64; ++bp64) {
            const int col0 = bp64 * 64;
            float* ct = c + (size_t)ap16 * 16u * (size_t)ldc + (size_t)col0;

            svzero_za();
            for (int p = 0; p < k; ++p) {
                const svfloat32_t av =
                    svld1(pg, a_panel + (size_t)p * (size_t)COB_SGEMM_AMX_MR);
                const float* brow = b + (size_t)p * (size_t)ldb + (size_t)col0;
                if (p + COB_SGEMM_M64_SME_B_PREFETCH_DISTANCE < k) {
                    const float* pf =
                        b + (size_t)(p + COB_SGEMM_M64_SME_B_PREFETCH_DISTANCE) *
                            (size_t)ldb + (size_t)col0;
                    __builtin_prefetch(pf, 0, 1);
                    __builtin_prefetch(pf + 32, 0, 1);
                }
                const svfloat32x4_t bv = svld1_x4(pg4, brow);
                const svfloat32_t bv0 = svget4(bv, 0);
                const svfloat32_t bv1 = svget4(bv, 1);
                const svfloat32_t bv2 = svget4(bv, 2);
                const svfloat32_t bv3 = svget4(bv, 3);
                svmopa_za32_f32_m(0, pg, pg, av, bv0);
                svmopa_za32_f32_m(1, pg, pg, av, bv1);
                svmopa_za32_f32_m(2, pg, pg, av, bv2);
                svmopa_za32_f32_m(3, pg, pg, av, bv3);
            }

            for (int i = 0; i < 16; ++i) {
                float* row = ct + (size_t)i * (size_t)ldc;
                svfloat32_t c0 = svreadz_hor_za32_f32(0, (uint32_t)i);
                svfloat32_t c1 = svreadz_hor_za32_f32(1, (uint32_t)i);
                svfloat32_t c2 = svreadz_hor_za32_f32(2, (uint32_t)i);
                svfloat32_t c3 = svreadz_hor_za32_f32(3, (uint32_t)i);
                if (accumulate) {
                    c0 = svadd_f32_x(pg, c0, svld1(pg, row));
                    c1 = svadd_f32_x(pg, c1, svld1(pg, row + 16));
                    c2 = svadd_f32_x(pg, c2, svld1(pg, row + 32));
                    c3 = svadd_f32_x(pg, c3, svld1(pg, row + 48));
                }
                svst1(pg, row, c0);
                svst1(pg, row + 16, c1);
                svst1(pg, row + 32, c2);
                svst1(pg, row + 48, c3);
            }
        }
    }
}

__arm_new("za") __arm_locally_streaming __attribute__((target("sme,sme2,sme2p1")))
static void cob_sgemm_16x64_sme_strided_b_pack_b32(
    int b_panels64,
    int k,
    const float* a_panel,
    const float* b,
    int ldb,
    float* packed_b64,
    float* c,
    int ldc,
    int accumulate)
{
    const svbool_t pg = svptrue_b32();
    const size_t b_panel_floats = (size_t)k * 64u;

    for (int bp64 = 0; bp64 < b_panels64; ++bp64) {
        const int col0 = bp64 * 64;
        float* ct = c + (size_t)col0;
        float* packed_panel = packed_b64 + (size_t)bp64 * b_panel_floats;

        svzero_za();
        for (int p = 0; p < k; ++p) {
            const svfloat32_t av =
                svld1(pg, a_panel + (size_t)p * (size_t)COB_SGEMM_AMX_MR);
            const float* brow = b + (size_t)p * (size_t)ldb + (size_t)col0;
            float* pbrow = packed_panel + (size_t)p * 64u;
            const svfloat32_t bv0 = svld1(pg, brow);
            const svfloat32_t bv1 = svld1(pg, brow + 16);
            const svfloat32_t bv2 = svld1(pg, brow + 32);
            const svfloat32_t bv3 = svld1(pg, brow + 48);
            svmopa_za32_f32_m(0, pg, pg, av, bv0);
            svmopa_za32_f32_m(1, pg, pg, av, bv1);
            svmopa_za32_f32_m(2, pg, pg, av, bv2);
            svmopa_za32_f32_m(3, pg, pg, av, bv3);
            svst1(pg, pbrow, bv0);
            svst1(pg, pbrow + 16, bv1);
            svst1(pg, pbrow + 32, bv2);
            svst1(pg, pbrow + 48, bv3);
        }

        for (int i = 0; i < 16; ++i) {
            float* row = ct + (size_t)i * (size_t)ldc;
            svfloat32_t c0 = svreadz_hor_za32_f32(0, (uint32_t)i);
            svfloat32_t c1 = svreadz_hor_za32_f32(1, (uint32_t)i);
            svfloat32_t c2 = svreadz_hor_za32_f32(2, (uint32_t)i);
            svfloat32_t c3 = svreadz_hor_za32_f32(3, (uint32_t)i);
            if (accumulate) {
                c0 = svadd_f32_x(pg, c0, svld1(pg, row));
                c1 = svadd_f32_x(pg, c1, svld1(pg, row + 16));
                c2 = svadd_f32_x(pg, c2, svld1(pg, row + 32));
                c3 = svadd_f32_x(pg, c3, svld1(pg, row + 48));
            }
            svst1(pg, row, c0);
            svst1(pg, row + 16, c1);
            svst1(pg, row + 32, c2);
            svst1(pg, row + 48, c3);
        }
    }
}

__arm_new("za") __arm_locally_streaming __attribute__((target("sme,sme2,sme2p1")))
static void cob_sgemm_16x64_sme_from_packed_b64(
    int b_panels64,
    int k,
    const float* a_panel,
    const float* packed_b64,
    float* c,
    int ldc,
    int accumulate)
{
    const svbool_t pg = svptrue_b32();
    const size_t b_panel_floats = (size_t)k * 64u;

    for (int bp64 = 0; bp64 < b_panels64; ++bp64) {
        const int col0 = bp64 * 64;
        const float* packed_panel = packed_b64 + (size_t)bp64 * b_panel_floats;
        float* ct = c + (size_t)col0;

        svzero_za();
        for (int p = 0; p < k; ++p) {
            const svfloat32_t av =
                svld1(pg, a_panel + (size_t)p * (size_t)COB_SGEMM_AMX_MR);
            const float* pbrow = packed_panel + (size_t)p * 64u;
            const svfloat32_t bv0 = svld1(pg, pbrow);
            const svfloat32_t bv1 = svld1(pg, pbrow + 16);
            const svfloat32_t bv2 = svld1(pg, pbrow + 32);
            const svfloat32_t bv3 = svld1(pg, pbrow + 48);
            svmopa_za32_f32_m(0, pg, pg, av, bv0);
            svmopa_za32_f32_m(1, pg, pg, av, bv1);
            svmopa_za32_f32_m(2, pg, pg, av, bv2);
            svmopa_za32_f32_m(3, pg, pg, av, bv3);
        }

        for (int i = 0; i < 16; ++i) {
            float* row = ct + (size_t)i * (size_t)ldc;
            svfloat32_t c0 = svreadz_hor_za32_f32(0, (uint32_t)i);
            svfloat32_t c1 = svreadz_hor_za32_f32(1, (uint32_t)i);
            svfloat32_t c2 = svreadz_hor_za32_f32(2, (uint32_t)i);
            svfloat32_t c3 = svreadz_hor_za32_f32(3, (uint32_t)i);
            if (accumulate) {
                c0 = svadd_f32_x(pg, c0, svld1(pg, row));
                c1 = svadd_f32_x(pg, c1, svld1(pg, row + 16));
                c2 = svadd_f32_x(pg, c2, svld1(pg, row + 32));
                c3 = svadd_f32_x(pg, c3, svld1(pg, row + 48));
            }
            svst1(pg, row, c0);
            svst1(pg, row + 16, c1);
            svst1(pg, row + 32, c2);
            svst1(pg, row + 48, c3);
        }
    }
}

__arm_new("za") __arm_locally_streaming __attribute__((target("sme,sme2,sme2p1")))
static void cob_sgemm_16x64_sme_strided_b_pack_b32_tuple(
    int b_panels64,
    int k,
    const float* a_panel,
    const float* b,
    int ldb,
    float* packed_b64,
    float* c,
    int ldc,
    int accumulate)
{
    const svbool_t pg = svptrue_b32();
    const svcount_t pg4 = svptrue_c32();
    const size_t b_panel_floats = (size_t)k * 64u;

    for (int bp64 = 0; bp64 < b_panels64; ++bp64) {
        const int col0 = bp64 * 64;
        float* ct = c + (size_t)col0;
        float* packed_panel = packed_b64 + (size_t)bp64 * b_panel_floats;

        svzero_za();
        for (int p = 0; p < k; ++p) {
            const svfloat32_t av =
                svld1(pg, a_panel + (size_t)p * (size_t)COB_SGEMM_AMX_MR);
            const float* brow = b + (size_t)p * (size_t)ldb + (size_t)col0;
            float* pbrow = packed_panel + (size_t)p * 64u;
            const svfloat32x4_t bv = svld1_x4(pg4, brow);
            const svfloat32_t bv0 = svget4(bv, 0);
            const svfloat32_t bv1 = svget4(bv, 1);
            const svfloat32_t bv2 = svget4(bv, 2);
            const svfloat32_t bv3 = svget4(bv, 3);
            svmopa_za32_f32_m(0, pg, pg, av, bv0);
            svmopa_za32_f32_m(1, pg, pg, av, bv1);
            svmopa_za32_f32_m(2, pg, pg, av, bv2);
            svmopa_za32_f32_m(3, pg, pg, av, bv3);
            svst1(pg4, pbrow, bv);
        }

        for (int i = 0; i < 16; ++i) {
            float* row = ct + (size_t)i * (size_t)ldc;
            svfloat32_t c0 = svreadz_hor_za32_f32(0, (uint32_t)i);
            svfloat32_t c1 = svreadz_hor_za32_f32(1, (uint32_t)i);
            svfloat32_t c2 = svreadz_hor_za32_f32(2, (uint32_t)i);
            svfloat32_t c3 = svreadz_hor_za32_f32(3, (uint32_t)i);
            if (accumulate) {
                c0 = svadd_f32_x(pg, c0, svld1(pg, row));
                c1 = svadd_f32_x(pg, c1, svld1(pg, row + 16));
                c2 = svadd_f32_x(pg, c2, svld1(pg, row + 32));
                c3 = svadd_f32_x(pg, c3, svld1(pg, row + 48));
            }
            svst1(pg, row, c0);
            svst1(pg, row + 16, c1);
            svst1(pg, row + 32, c2);
            svst1(pg, row + 48, c3);
        }
    }
}

__arm_new("za") __arm_locally_streaming __attribute__((target("sme,sme2,sme2p1")))
static void cob_sgemm_16x64_sme_strided_b_pack_b32_tuple_prefetch2(
    int b_panels64,
    int k,
    const float* a_panel,
    const float* b,
    int ldb,
    float* packed_b64,
    float* c,
    int ldc,
    int accumulate)
{
    const svbool_t pg = svptrue_b32();
    const svcount_t pg4 = svptrue_c32();
    const size_t b_panel_floats = (size_t)k * 64u;

    for (int bp64 = 0; bp64 < b_panels64; ++bp64) {
        const int col0 = bp64 * 64;
        float* ct = c + (size_t)col0;
        float* packed_panel = packed_b64 + (size_t)bp64 * b_panel_floats;

        svzero_za();
        for (int p = 0; p < k; ++p) {
            const svfloat32_t av =
                svld1(pg, a_panel + (size_t)p * (size_t)COB_SGEMM_AMX_MR);
            const float* brow = b + (size_t)p * (size_t)ldb + (size_t)col0;
            float* pbrow = packed_panel + (size_t)p * 64u;
            if (p + COB_SGEMM_M64_SME_PACK_B_PREFETCH_DISTANCE < k) {
                const float* pf =
                    b + (size_t)(p + COB_SGEMM_M64_SME_PACK_B_PREFETCH_DISTANCE) *
                        (size_t)ldb + (size_t)col0;
                __builtin_prefetch(pf, 0, 1);
                __builtin_prefetch(pf + 32, 0, 1);
            }
            const svfloat32x4_t bv = svld1_x4(pg4, brow);
            const svfloat32_t bv0 = svget4(bv, 0);
            const svfloat32_t bv1 = svget4(bv, 1);
            const svfloat32_t bv2 = svget4(bv, 2);
            const svfloat32_t bv3 = svget4(bv, 3);
            svmopa_za32_f32_m(0, pg, pg, av, bv0);
            svmopa_za32_f32_m(1, pg, pg, av, bv1);
            svmopa_za32_f32_m(2, pg, pg, av, bv2);
            svmopa_za32_f32_m(3, pg, pg, av, bv3);
            svst1(pg4, pbrow, bv);
        }

        for (int i = 0; i < 16; ++i) {
            float* row = ct + (size_t)i * (size_t)ldc;
            svfloat32_t c0 = svreadz_hor_za32_f32(0, (uint32_t)i);
            svfloat32_t c1 = svreadz_hor_za32_f32(1, (uint32_t)i);
            svfloat32_t c2 = svreadz_hor_za32_f32(2, (uint32_t)i);
            svfloat32_t c3 = svreadz_hor_za32_f32(3, (uint32_t)i);
            if (accumulate) {
                c0 = svadd_f32_x(pg, c0, svld1(pg, row));
                c1 = svadd_f32_x(pg, c1, svld1(pg, row + 16));
                c2 = svadd_f32_x(pg, c2, svld1(pg, row + 32));
                c3 = svadd_f32_x(pg, c3, svld1(pg, row + 48));
            }
            svst1(pg, row, c0);
            svst1(pg, row + 16, c1);
            svst1(pg, row + 32, c2);
            svst1(pg, row + 48, c3);
        }
    }
}

__arm_new("za") __arm_locally_streaming __attribute__((target("sme,sme2,sme2p1")))
static void cob_sgemm_16x64_sme_from_packed_b64_tuple(
    int b_panels64,
    int k,
    const float* a_panel,
    const float* packed_b64,
    float* c,
    int ldc,
    int accumulate)
{
    const svbool_t pg = svptrue_b32();
    const svcount_t pg4 = svptrue_c32();
    const size_t b_panel_floats = (size_t)k * 64u;

    for (int bp64 = 0; bp64 < b_panels64; ++bp64) {
        const int col0 = bp64 * 64;
        const float* packed_panel = packed_b64 + (size_t)bp64 * b_panel_floats;
        float* ct = c + (size_t)col0;

        svzero_za();
        for (int p = 0; p < k; ++p) {
            const svfloat32_t av =
                svld1(pg, a_panel + (size_t)p * (size_t)COB_SGEMM_AMX_MR);
            const float* pbrow = packed_panel + (size_t)p * 64u;
            const svfloat32x4_t bv = svld1_x4(pg4, pbrow);
            const svfloat32_t bv0 = svget4(bv, 0);
            const svfloat32_t bv1 = svget4(bv, 1);
            const svfloat32_t bv2 = svget4(bv, 2);
            const svfloat32_t bv3 = svget4(bv, 3);
            svmopa_za32_f32_m(0, pg, pg, av, bv0);
            svmopa_za32_f32_m(1, pg, pg, av, bv1);
            svmopa_za32_f32_m(2, pg, pg, av, bv2);
            svmopa_za32_f32_m(3, pg, pg, av, bv3);
        }

        for (int i = 0; i < 16; ++i) {
            float* row = ct + (size_t)i * (size_t)ldc;
            svfloat32_t c0 = svreadz_hor_za32_f32(0, (uint32_t)i);
            svfloat32_t c1 = svreadz_hor_za32_f32(1, (uint32_t)i);
            svfloat32_t c2 = svreadz_hor_za32_f32(2, (uint32_t)i);
            svfloat32_t c3 = svreadz_hor_za32_f32(3, (uint32_t)i);
            if (accumulate) {
                c0 = svadd_f32_x(pg, c0, svld1(pg, row));
                c1 = svadd_f32_x(pg, c1, svld1(pg, row + 16));
                c2 = svadd_f32_x(pg, c2, svld1(pg, row + 32));
                c3 = svadd_f32_x(pg, c3, svld1(pg, row + 48));
            }
            svst1(pg, row, c0);
            svst1(pg, row + 16, c1);
            svst1(pg, row + 32, c2);
            svst1(pg, row + 48, c3);
        }
    }
}

static int cob_sgemm_rowmajor_sme_pack_b_reuse(
    int m,
    int n,
    int k,
    const float* a,
    int lda,
    const float* b,
    int ldb,
    float* c,
    int ldc)
{
    const int use_m64 = m == 64;
    const int use_m96_128_k512 =
        (m == 96 || m == 128) && n >= COB_SGEMM_M96_128_SME_REUSE_K512_MIN_N && k == 512;
    const int use_m96_128_k1024 =
        (m == 96 || m == 128) && n >= COB_SGEMM_M96_128_SME_REUSE_K1024_MIN_N && k >= 1024;
    const int use_m512_medium = m == 512 && n == 1216 && k == 3072;
    const int use_medium_high_k_reuse =
        (((m == 768 || m == 1024 || m == 1280 || (m == 1536 && n == 512)) &&
             (n == 512 || n == 768) && k == 4096) ||
            (m >= 512 && m <= 896 && (m % COB_SGEMM_AMX_MR) == 0 &&
                n >= 1024 && n <= 1280 && k >= 3072));
    const int use_long_n_k512 =
        (use_m64 && n >= COB_SGEMM_M64_SME_LONG_N_K512_MIN_N && k == 512) ||
        use_m96_128_k512;
    const int use_n4096_large_k = use_m64 && n == 4096 && k >= 7168;
    const int use_wide = use_m64 && cob_sgemm_m64_sme_wide_reuse_shape(n, k);
    const int use_m64_subpanel = COB_SGEMM_M64_SME_SUBPANEL &&
        use_m64 && n >= 192 && n <= 512 && (n % 64) == 0 && k >= 3072 && ldb > n;
    const int use_k1536_midwide_prefetch =
        k == 1536 && n >= 5120 && n <= 7680;
    const int use_wide_prefetch_pack = use_m64_subpanel ||
        (use_wide && (k == 2048 || use_k1536_midwide_prefetch ||
            (n == 24576 && k == 1536) ||
            (n == 7168 && k >= 8192)));
    if ((!use_m64 && !use_m96_128_k512 && !use_m96_128_k1024 &&
            !use_m512_medium && !use_medium_high_k_reuse) ||
        (!use_long_n_k512 && !use_n4096_large_k && !use_wide && !use_m64_subpanel &&
            !use_m96_128_k1024 && !use_m512_medium && !use_medium_high_k_reuse) ||
        lda != k || (!use_m64_subpanel && ldb != n) || ldb < n ||
        (n % 64) != 0 || !cob_apple_sme2p1_available()) {
        return 0;
    }

    const int a32_panels = m / COB_SGEMM_AMX_MR;
    const int a16_panels = m / 16;
    const int nc_max =
        use_m512_medium ? COB_SGEMM_M512_SME_REUSE_NC :
        use_medium_high_k_reuse ? COB_SGEMM_M768_2048_SME_REUSE_NC :
        use_m64_subpanel ? n :
        (use_wide && n >= 24576 && k == 1536) ?
            COB_SGEMM_M64_SME_LONG_WIDE_NC : COB_SGEMM_M64_SME_REUSE_NC;
    if (nc_max < 64 || (nc_max % 64) != 0) {
        return 0;
    }
    const int use_m96_128_large_kc = use_m96_128_k1024 && (k == 1024 || n >= 8192);
    const int use_large_kc = use_m96_128_large_kc || (use_m64 && use_wide && k == 1024);
    const int kc_max =
        use_m64_subpanel ? COB_SGEMM_M64_SME_SUBPANEL_KC :
        use_long_n_k512 ? k :
        use_m512_medium ? COB_SGEMM_M512_SME_REUSE_KC :
        use_medium_high_k_reuse ? COB_SGEMM_M768_2048_SME_REUSE_KC :
        use_large_kc ? COB_SGEMM_SKINNY_SME_LARGE_KC :
        (use_wide && k == 1536) ? COB_SGEMM_M64_SME_WIDE_K1536_KC :
        (use_wide && k >= 8192) ? COB_SGEMM_M64_SME_WIDE_LARGE_KC :
        (use_wide && k >= 1536) ? COB_SGEMM_M64_SME_WIDE_KC : COB_SGEMM_SKINNY_SME_KC;
    const size_t a_panel_floats =
        (size_t)kc_max * (size_t)COB_SGEMM_AMX_MR;
    float* packed_a =
        (float*)cob_aligned_alloc(128, (size_t)a32_panels * a_panel_floats * sizeof(float));
    float* packed_b64 =
        (float*)cob_aligned_alloc(128, (size_t)nc_max * (size_t)kc_max * sizeof(float));
    if (packed_a == NULL || packed_b64 == NULL) {
        free(packed_a);
        free(packed_b64);
        return 0;
    }

    for (int pc = 0; pc < k; pc += kc_max) {
        const int kc = cob_min_i32(kc_max, k - pc);
        const size_t a_kc_panel_floats = (size_t)kc * (size_t)COB_SGEMM_AMX_MR;
        cob_amx_set();
        for (int ap = 0; ap < a32_panels; ++ap) {
            const int ic = ap * COB_SGEMM_AMX_MR;
            cob_sgemm_pack_a32_full(
                packed_a + (size_t)ap * a_kc_panel_floats,
                kc,
                a + (size_t)ic * (size_t)lda + pc,
                lda);
        }
        cob_amx_clr();

        for (int jc = 0; jc < n; jc += nc_max) {
            const int nc = cob_min_i32(nc_max, n - jc);
            const int b_panels64 = nc / 64;
            if (use_long_n_k512) {
                cob_sgemm_16x64_sme_strided_b_pack_b32(
                    b_panels64, kc, packed_a, b + (size_t)pc * (size_t)ldb + jc,
                    ldb, packed_b64, c + jc, ldc, pc != 0);
                for (int a16 = 1; a16 < a16_panels; ++a16) {
                    const int a32 = a16 / 2;
                    const int row = a16 * 16;
                    const float* ap =
                        packed_a + (size_t)a32 * a_kc_panel_floats + (size_t)(a16 & 1) * 16u;
                    cob_sgemm_16x64_sme_from_packed_b64(
                        b_panels64, kc, ap, packed_b64,
                        c + (size_t)row * (size_t)ldc + jc, ldc, pc != 0);
                }
            } else {
                if (use_n4096_large_k || use_wide_prefetch_pack ||
                    use_m512_medium || use_medium_high_k_reuse) {
                    cob_sgemm_16x64_sme_strided_b_pack_b32_tuple_prefetch2(
                        b_panels64, kc, packed_a, b + (size_t)pc * (size_t)ldb + jc,
                        ldb, packed_b64, c + jc, ldc, pc != 0);
                } else {
                    cob_sgemm_16x64_sme_strided_b_pack_b32_tuple(
                        b_panels64, kc, packed_a, b + (size_t)pc * (size_t)ldb + jc,
                        ldb, packed_b64, c + jc, ldc, pc != 0);
                }
                for (int a16 = 1; a16 < a16_panels; ++a16) {
                    const int a32 = a16 / 2;
                    const int row = a16 * 16;
                    const float* ap =
                        packed_a + (size_t)a32 * a_kc_panel_floats + (size_t)(a16 & 1) * 16u;
                    cob_sgemm_16x64_sme_from_packed_b64_tuple(
                        b_panels64, kc, ap, packed_b64,
                        c + (size_t)row * (size_t)ldc + jc, ldc, pc != 0);
                }
            }
        }
    }

    free(packed_a);
    free(packed_b64);
    return 1;
}

static int cob_sgemm_rowmajor_sme_from_packed_b32(
    int m,
    int n,
    int k,
    const float* a,
    int lda,
    const cob_packed_b_f32* packed_b,
    float* c,
    int ldc)
{
    if (packed_b->nr != COB_SGEMM_AMX_NR || m < 512 || n < 512 || k < 512 ||
        n > COB_SGEMM_SME_PACKED_MAX_N ||
        cob_sgemm_sme_packed_b_excluded_shape(m, n, k) ||
        (m % COB_SGEMM_AMX_MR) != 0 || (n % 64) != 0 ||
        !cob_apple_sme2p1_available()) {
        return 0;
    }

    const int max_a32_panels = COB_SGEMM_AMX_MC / COB_SGEMM_AMX_MR;
    const size_t a_panel_floats = (size_t)k * (size_t)COB_SGEMM_AMX_MR;
    float* packed_a_block =
        (float*)cob_aligned_alloc(128, (size_t)max_a32_panels * a_panel_floats * sizeof(float));
    if (packed_a_block == NULL) {
        return 0;
    }

    const int b_panels64 = n / 64;

    for (int ib = 0; ib < m; ib += COB_SGEMM_AMX_MC) {
        const int mc = cob_min_i32(COB_SGEMM_AMX_MC, m - ib);
        const int a32_panels = mc / COB_SGEMM_AMX_MR;
        cob_amx_set();
        for (int ap = 0; ap < a32_panels; ++ap) {
            const int ic = ib + ap * COB_SGEMM_AMX_MR;
            cob_sgemm_pack_a32_full(
                packed_a_block + (size_t)ap * a_panel_floats,
                k,
                a + (size_t)ic * (size_t)lda,
                lda);
        }
        cob_amx_clr();

        cob_sgemm_16x64_sme_packed_b32(
            a32_panels * 2,
            b_panels64,
            k,
            packed_a_block,
            packed_b->data,
            c + (size_t)ib * (size_t)ldc,
            ldc);
    }

    free(packed_a_block);
    return 1;
}

static int cob_sgemm_rowmajor_sme_medium_contiguous_strided_b32(
    int m,
    int n,
    int k,
    const float* a,
    int lda,
    const float* b,
    int ldb,
    float* c,
    int ldc)
{
    const int use_square_384 = m == 384 && n == 384 && k == 384;
    const int use_square_768 = m == 768 && n == 768 && k == 768;
    const int use_extra_n = cob_sgemm_sme_direct_extra_n_shape(m, n, k);
    /* Tuned for medium contiguous cases where skipping one-shot B packing wins. */
    if ((!use_square_384 && !use_square_768 && !use_extra_n &&
            (m < 832 || m > COB_SGEMM_SME_DIRECT_MAX_N ||
                n < 832 || n > COB_SGEMM_SME_DIRECT_MAX_N ||
                k < 832 || k > COB_SGEMM_SME_DIRECT_MAX_N)) ||
        (n == 1024 && !use_extra_n) || lda != k || ldb != n ||
        (m % COB_SGEMM_AMX_MR) != 0 ||
        (n % 64) != 0 || !cob_apple_sme2p1_available()) {
        return 0;
    }

    const int b_panels64 = n / 64;
    const int max_a32_panels = COB_SGEMM_SME_DIRECT_MC / COB_SGEMM_AMX_MR;
    const size_t a_panel_floats = (size_t)k * (size_t)COB_SGEMM_AMX_MR;
    float* packed_a =
        (float*)cob_aligned_alloc(128, (size_t)max_a32_panels * a_panel_floats * sizeof(float));
    if (packed_a == NULL) {
        return 0;
    }

    for (int ib = 0; ib < m; ib += COB_SGEMM_SME_DIRECT_MC) {
        const int mc = cob_min_i32(COB_SGEMM_SME_DIRECT_MC, m - ib);
        const int a32_panels = mc / COB_SGEMM_AMX_MR;
        cob_amx_set();
        for (int ap = 0; ap < a32_panels; ++ap) {
            const int ic = ib + ap * COB_SGEMM_AMX_MR;
            cob_sgemm_pack_a32_full(
                packed_a + (size_t)ap * a_panel_floats,
                k,
                a + (size_t)ic * (size_t)lda,
                lda);
        }
        cob_amx_clr();

        cob_sgemm_16x64_sme_strided_b32(
            a32_panels * 2,
            b_panels64,
            k,
            packed_a,
            b,
            ldb,
            c + (size_t)ib * (size_t)ldc,
            ldc,
            0);
    }

    free(packed_a);
    return 1;
}

static int cob_sgemm_rowmajor_sme_skinny_contiguous_strided_b32(
    int m,
    int n,
    int k,
    const float* a,
    int lda,
    const float* b,
    int ldb,
    float* c,
    int ldc)
{
    const int use_large_k_skinny =
        (n >= 1024 && n <= 4096 && k >= 2048) ||
        (n == 1024 && k == 1536) ||
        (n >= 1408 && n <= 4096 && k == 1536);
    const int use_mid_n_k512 =
        n >= 2048 && n < COB_SGEMM_M64_SME_LONG_N_K512_MIN_N &&
        (n % 512) == 0;
    const int use_long_n_k512 =
        (use_mid_n_k512 || n >= COB_SGEMM_M64_SME_LONG_N_K512_MIN_N) && k == 512;
    const int use_prefetch = use_large_k_skinny && cob_sgemm_m64_sme_direct_prefetch_shape(n, k);
    if (m != 64 || (!use_large_k_skinny && !use_long_n_k512) ||
        lda != k || ldb != n ||
        (m % COB_SGEMM_AMX_MR) != 0 ||
        (n % 64) != 0 || !cob_apple_sme2p1_available()) {
        return 0;
    }

    const int a32_panels = m / COB_SGEMM_AMX_MR;
    const int kc_max =
        use_large_k_skinny && cob_sgemm_m64_sme_large_kc_shape(n, k) ?
            COB_SGEMM_SKINNY_SME_LARGE_KC : COB_SGEMM_SKINNY_SME_KC;
    const int use_direct_nc = use_large_k_skinny && cob_sgemm_m64_sme_direct_nc_shape(n, k);
    const int nc_max =
        (COB_SGEMM_M64_SME_DIRECT_NC >= 64 && use_direct_nc) ?
            COB_SGEMM_M64_SME_DIRECT_NC : n;
    const size_t a_panel_floats =
        (size_t)kc_max * (size_t)COB_SGEMM_AMX_MR;
    float* packed_a =
        (float*)cob_aligned_alloc(128, (size_t)a32_panels * a_panel_floats * sizeof(float));
    if (packed_a == NULL) {
        return 0;
    }

    for (int pc = 0; pc < k; pc += kc_max) {
        const int kc = cob_min_i32(kc_max, k - pc);
        const size_t a_kc_panel_floats = (size_t)kc * (size_t)COB_SGEMM_AMX_MR;
        cob_amx_set();
        for (int ap = 0; ap < a32_panels; ++ap) {
            const int ic = ap * COB_SGEMM_AMX_MR;
            cob_sgemm_pack_a32_full(
                packed_a + (size_t)ap * a_kc_panel_floats,
                kc,
                a + (size_t)ic * (size_t)lda + pc,
                lda);
        }
        cob_amx_clr();

        for (int jc = 0; jc < n; jc += nc_max) {
            const int nc = cob_min_i32(nc_max, n - jc);
            const int b_panels64 = nc / 64;
            if (use_prefetch) {
                cob_sgemm_16x64_sme_strided_b32_prefetch2(
                    a32_panels * 2,
                    b_panels64,
                    kc,
                    packed_a,
                    b + (size_t)pc * (size_t)ldb + jc,
                    ldb,
                    c + jc,
                    ldc,
                    pc != 0);
            } else {
                cob_sgemm_16x64_sme_strided_b32(
                    a32_panels * 2,
                    b_panels64,
                    kc,
                    packed_a,
                    b + (size_t)pc * (size_t)ldb + jc,
                    ldb,
                    c + jc,
                    ldc,
                    pc != 0);
            }
        }
    }

    free(packed_a);
    return 1;
}
