/* Apple AMX products with caller-packed operands or temporary B panels. */

static int cob_sgemm_rowmajor_amx_from_packed_ab32(
    int m,
    int n,
    int k,
    const cob_packed_a_f32* packed_a,
    const cob_packed_b_f32* packed_b,
    float* c,
    int ldc)
{
    if (packed_a->mr != COB_SGEMM_AMX_MR || packed_b->nr != COB_SGEMM_AMX_NR) {
        return 0;
    }
    if (packed_a->k != k || packed_b->k != k || packed_a->m < m ||
        packed_b->n < n || ldc < n) {
        return 0;
    }

    const int a_panels = (m + COB_SGEMM_AMX_MR - 1) / COB_SGEMM_AMX_MR;
    const int b_panels = (n + COB_SGEMM_AMX_NR - 1) / COB_SGEMM_AMX_NR;
    const size_t a_panel_floats = (size_t)k * (size_t)COB_SGEMM_AMX_MR;
    const size_t b_panel_floats = (size_t)k * (size_t)COB_SGEMM_AMX_NR;

    cob_amx_set();
    if (m >= COB_SGEMM_AMX_MC && cob_sgemm_amx_large_block_shape(m, n, k) &&
        k >= 512 && m % COB_SGEMM_AMX_MR == 0 && n % COB_SGEMM_AMX_NR == 0) {
        const int packed_mc = cob_sgemm_amx_packed_b_mc(m, n, k);
        for (int ib = 0; ib < m; ib += packed_mc) {
            const int mc = cob_min_i32(packed_mc, m - ib);
            const int block_a_panels = mc / COB_SGEMM_AMX_MR;
            for (int bpanel = 0; bpanel < b_panels; ++bpanel) {
                const int jc = bpanel * COB_SGEMM_AMX_NR;
                const float* bp = packed_b->data + (size_t)bpanel * b_panel_floats;
                for (int ap = 0; ap < block_a_panels; ++ap) {
                    const int ic = ib + ap * COB_SGEMM_AMX_MR;
                    const int apanel = ic / COB_SGEMM_AMX_MR;
                    const float* aptr = packed_a->data + (size_t)apanel * a_panel_floats;
                    cob_sgemm_32x32_amx_packed_full(
                        k,
                        aptr,
                        bp,
                        c + (size_t)ic * (size_t)ldc + jc,
                        ldc);
                }
            }
        }
        cob_amx_clr();
        return 1;
    }

    if (m % COB_SGEMM_AMX_MR == 0 && n % COB_SGEMM_AMX_NR == 0) {
        for (int bpanel = 0; bpanel < b_panels; ++bpanel) {
            const int jc = bpanel * COB_SGEMM_AMX_NR;
            const float* bp = packed_b->data + (size_t)bpanel * b_panel_floats;
            for (int apanel = 0; apanel < a_panels; ++apanel) {
                const int ic = apanel * COB_SGEMM_AMX_MR;
                const float* ap = packed_a->data + (size_t)apanel * a_panel_floats;
                cob_sgemm_32x32_amx_packed_full(
                    k,
                    ap,
                    bp,
                    c + (size_t)ic * (size_t)ldc + jc,
                    ldc);
            }
        }
        cob_amx_clr();
        return 1;
    }

    for (int apanel = 0; apanel < a_panels; ++apanel) {
        const int ic = apanel * COB_SGEMM_AMX_MR;
        const int mr = cob_min_i32(COB_SGEMM_AMX_MR, m - ic);
        const float* ap = packed_a->data + (size_t)apanel * a_panel_floats;
        for (int bpanel = 0; bpanel < b_panels; ++bpanel) {
            const int jc = bpanel * COB_SGEMM_AMX_NR;
            const int nr = cob_min_i32(COB_SGEMM_AMX_NR, n - jc);
            const float* bp = packed_b->data + (size_t)bpanel * b_panel_floats;
            float* ct = c + (size_t)ic * (size_t)ldc + jc;
            if (mr == COB_SGEMM_AMX_MR && nr == COB_SGEMM_AMX_NR) {
                cob_sgemm_32x32_amx_packed_full(k, ap, bp, ct, ldc);
            } else {
                cob_sgemm_32x32_amx_packed_partial(k, ap, bp, ct, ldc, mr, nr);
            }
        }
    }
    cob_amx_clr();
    return 1;
}

static int cob_sgemm_rowmajor_amx_from_packed_b32(
    int m,
    int n,
    int k,
    const float* a,
    int lda,
    const cob_packed_b_f32* packed_b,
    float* c,
    int ldc)
{
    if (packed_b->nr != COB_SGEMM_AMX_NR) {
        return 0;
    }

    const size_t a_panel_floats = (size_t)k * (size_t)COB_SGEMM_AMX_MR;
    const int b_panels = (n + COB_SGEMM_AMX_NR - 1) / COB_SGEMM_AMX_NR;
    const size_t b_panel_floats = (size_t)k * (size_t)COB_SGEMM_AMX_NR;

    const int packed_mc = cob_sgemm_amx_packed_b_mc(m, n, k);
    if (m >= packed_mc &&
        cob_sgemm_amx_large_block_shape(m, n, k) &&
        k >= 512 &&
        m % COB_SGEMM_AMX_MR == 0 && n % COB_SGEMM_AMX_NR == 0) {
        const int max_a_panels = packed_mc / COB_SGEMM_AMX_MR;
        const size_t a_block_floats = (size_t)max_a_panels * a_panel_floats;
        float* packed_a_block = (float*)cob_aligned_alloc(128, a_block_floats * sizeof(float));
        if (packed_a_block == NULL) {
            return 0;
        }

        cob_amx_set();
        for (int ib = 0; ib < m; ib += packed_mc) {
            const int mc = cob_min_i32(packed_mc, m - ib);
            const int a_panels = mc / COB_SGEMM_AMX_MR;
            for (int ap = 0; ap < a_panels; ++ap) {
                const int ic = ib + ap * COB_SGEMM_AMX_MR;
                cob_sgemm_pack_a32_full(
                    packed_a_block + (size_t)ap * a_panel_floats,
                    k,
                    a + (size_t)ic * (size_t)lda,
                    lda);
            }

            for (int panel = 0; panel < b_panels; ++panel) {
                const int jc = panel * COB_SGEMM_AMX_NR;
                const float* bp = packed_b->data + (size_t)panel * b_panel_floats;
                for (int ap = 0; ap < a_panels; ++ap) {
                    const int ic = ib + ap * COB_SGEMM_AMX_MR;
                    cob_sgemm_32x32_amx_packed_full(
                        k,
                        packed_a_block + (size_t)ap * a_panel_floats,
                        bp,
                        c + (size_t)ic * (size_t)ldc + jc,
                        ldc);
                }
            }
        }
        cob_amx_clr();

        free(packed_a_block);
        return 1;
    }

    const int use_small_bouter =
        m % COB_SGEMM_AMX_MR == 0 && n % COB_SGEMM_AMX_NR == 0 &&
        ((m == 64 && n >= 2048 && k >= 1536) ||
            (m >= 96 && m <= 128 && n >= 4096 && k >= 1024));
    const int scratch_a_panels = use_small_bouter ? m / COB_SGEMM_AMX_MR : 1;
    float* packed_a = (float*)cob_aligned_alloc(
        128,
        (size_t)scratch_a_panels * a_panel_floats * sizeof(float));
    if (packed_a == NULL) {
        return 0;
    }

    if (use_small_bouter) {
        cob_amx_set();
        for (int ap = 0; ap < scratch_a_panels; ++ap) {
            const int ic = ap * COB_SGEMM_AMX_MR;
            cob_sgemm_pack_a32_full(
                packed_a + (size_t)ap * a_panel_floats,
                k,
                a + (size_t)ic * (size_t)lda,
                lda);
        }

        for (int panel = 0; panel < b_panels; ++panel) {
            const int jc = panel * COB_SGEMM_AMX_NR;
            const float* bp = packed_b->data + (size_t)panel * b_panel_floats;
            for (int ap = 0; ap < scratch_a_panels; ++ap) {
                const int ic = ap * COB_SGEMM_AMX_MR;
                cob_sgemm_32x32_amx_packed_full(
                    k,
                    packed_a + (size_t)ap * a_panel_floats,
                    bp,
                    c + (size_t)ic * (size_t)ldc + jc,
                    ldc);
            }
        }
        cob_amx_clr();

        free(packed_a);
        return 1;
    }

    if (m % COB_SGEMM_AMX_MR == 0 && n % COB_SGEMM_AMX_NR == 0) {
        cob_amx_set();
        for (int ic = 0; ic < m; ic += COB_SGEMM_AMX_MR) {
            cob_sgemm_pack_a32_full(packed_a, k, a + (size_t)ic * (size_t)lda, lda);
            for (int panel = 0; panel < b_panels; ++panel) {
                cob_sgemm_32x32_amx_packed_full(
                    k,
                    packed_a,
                    packed_b->data + (size_t)panel * b_panel_floats,
                    c + (size_t)ic * (size_t)ldc +
                        (size_t)panel * (size_t)COB_SGEMM_AMX_NR,
                    ldc);
            }
        }
        cob_amx_clr();

        free(packed_a);
        return 1;
    }

    cob_amx_set();
    for (int ic = 0; ic < m; ic += COB_SGEMM_AMX_MR) {
        const int mr = cob_min_i32(COB_SGEMM_AMX_MR, m - ic);
        if (mr == COB_SGEMM_AMX_MR) {
            cob_sgemm_pack_a32_full(packed_a, k, a + (size_t)ic * (size_t)lda, lda);
        } else {
            cob_sgemm_pack_a32_partial(packed_a, k, a + (size_t)ic * (size_t)lda, lda, mr);
        }

        for (int panel = 0; panel < b_panels; ++panel) {
            const int jc = panel * COB_SGEMM_AMX_NR;
            const int nr = cob_min_i32(COB_SGEMM_AMX_NR, n - jc);
            const float* bp = packed_b->data + (size_t)panel * b_panel_floats;
            float* ct = c + (size_t)ic * (size_t)ldc + jc;
            if (mr == COB_SGEMM_AMX_MR && nr == COB_SGEMM_AMX_NR) {
                cob_sgemm_32x32_amx_packed_full(k, packed_a, bp, ct, ldc);
            } else {
                cob_sgemm_32x32_amx_packed_partial(k, packed_a, bp, ct, ldc, mr, nr);
            }
        }
    }
    cob_amx_clr();

    free(packed_a);
    return 1;
}

static int cob_sgemm_rowmajor_amx_from_packed_b8(
    int m,
    int n,
    int k,
    const float* a,
    int lda,
    const cob_packed_b_f32* packed_b,
    float* c,
    int ldc)
{
    const int m32 = (m / COB_SGEMM_AMX_MR) * COB_SGEMM_AMX_MR;
    const int n32 = (n / COB_SGEMM_AMX_NR) * COB_SGEMM_AMX_NR;
    if (m32 == 0 || n32 == 0 || packed_b->nr != COB_SGEMM_NR) {
        return 0;
    }

    const int b32_panels = n32 / COB_SGEMM_AMX_NR;
    const size_t a_bytes =
        (size_t)k * (size_t)COB_SGEMM_AMX_MR * sizeof(float);
    const size_t b32_panel_floats = (size_t)k * (size_t)COB_SGEMM_AMX_NR;
    const size_t b32_bytes = (size_t)b32_panels * b32_panel_floats * sizeof(float);

    float* packed_a = (float*)cob_aligned_alloc(128, a_bytes);
    float* packed_b32 = (float*)cob_aligned_alloc(128, b32_bytes);
    if (packed_a == NULL || packed_b32 == NULL) {
        free(packed_a);
        free(packed_b32);
        return 0;
    }

    for (int panel32 = 0; panel32 < b32_panels; ++panel32) {
        float* dst_panel = packed_b32 + (size_t)panel32 * b32_panel_floats;
        for (int p = 0; p < k; ++p) {
            float* dst = dst_panel + (size_t)p * (size_t)COB_SGEMM_AMX_NR;
            for (int chunk = 0; chunk < 4; ++chunk) {
                const int panel8 = panel32 * 4 + chunk;
                const float* src = packed_b->data +
                    ((size_t)panel8 * (size_t)k + (size_t)p) *
                        (size_t)COB_SGEMM_NR;
                memcpy(dst + chunk * COB_SGEMM_NR, src, COB_SGEMM_NR * sizeof(float));
            }
        }
    }

    cob_amx_set();
    for (int ic = 0; ic < m32; ic += COB_SGEMM_AMX_MR) {
        cob_sgemm_pack_a32_full(packed_a, k, a + (size_t)ic * (size_t)lda, lda);
        for (int panel = 0; panel < b32_panels; ++panel) {
            cob_sgemm_32x32_amx_packed_full(
                k,
                packed_a,
                packed_b32 + (size_t)panel * b32_panel_floats,
                c + (size_t)ic * (size_t)ldc +
                    (size_t)panel * (size_t)COB_SGEMM_AMX_NR,
                ldc);
        }
    }
    cob_amx_clr();

    free(packed_a);
    free(packed_b32);

    if (n32 < n) {
        cob_packed_b_f32 tail_b = *packed_b;
        tail_b.n = packed_b->n - n32;
        tail_b.data = packed_b->data +
            (size_t)(n32 / COB_SGEMM_NR) * (size_t)k * (size_t)COB_SGEMM_NR;
        tail_b.bytes = packed_b->bytes -
            (size_t)(n32 / COB_SGEMM_NR) * (size_t)k *
                (size_t)COB_SGEMM_NR * sizeof(float);

        cob_sgemm_rowmajor_packed_b_fallback(
            m32,
            n - n32,
            k,
            a,
            lda,
            &tail_b,
            c + n32,
            ldc);
    }
    if (m32 < m) {
        cob_sgemm_rowmajor_packed_b_fallback(
            m - m32,
            n,
            k,
            a + (size_t)m32 * (size_t)lda,
            lda,
            packed_b,
            c + (size_t)m32 * (size_t)ldc,
            ldc);
    }

    return 1;
}

static void cob_sgemm_pack_b32_chunk_panels(
    float* packed,
    int k,
    int n,
    const float* b,
    int ldb)
{
    const int panels = (n + COB_SGEMM_AMX_NR - 1) / COB_SGEMM_AMX_NR;
    for (int panel = 0; panel < panels; ++panel) {
        const int col0 = panel * COB_SGEMM_AMX_NR;
        const int nr = cob_min_i32(COB_SGEMM_AMX_NR, n - col0);
        float* dst_panel = packed + (size_t)panel * (size_t)k * (size_t)COB_SGEMM_AMX_NR;
        if (nr == COB_SGEMM_AMX_NR) {
            cob_sgemm_pack_b32_panel_full(dst_panel, k, b + col0, ldb);
        } else {
            cob_sgemm_pack_b32_panel_partial(dst_panel, k, b + col0, ldb, nr);
        }
    }
}

static int cob_sgemm_rowmajor_amx_source_b_panel_reuse(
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
    const int selected_shape =
        (n == 896 && (m == 384 || m == 512 || m == 768)) ||
        (n == 1152 && m == 512) ||
        (n == 1280 && (m == 384 || m == 512));
    if (!selected_shape || k != 2048 || lda != k || ldb != n ||
        (m % COB_SGEMM_AMX_MR) != 0 || (n % COB_SGEMM_AMX_NR) != 0) {
        return 0;
    }

    const int a_panels = m / COB_SGEMM_AMX_MR;
    const int b_panels = n / COB_SGEMM_AMX_NR;
    const size_t a_panel_floats = (size_t)k * (size_t)COB_SGEMM_AMX_MR;
    float* packed_a =
        (float*)cob_aligned_alloc(128, (size_t)a_panels * a_panel_floats * sizeof(float));
    if (packed_a == NULL) {
        return 0;
    }

    cob_amx_set();
    for (int ap = 0; ap < a_panels; ++ap) {
        const int ic = ap * COB_SGEMM_AMX_MR;
        cob_sgemm_pack_a32_full(
            packed_a + (size_t)ap * a_panel_floats,
            k,
            a + (size_t)ic * (size_t)lda,
            lda);
    }

    for (int panel = 0; panel < b_panels; ++panel) {
        const int jc = panel * COB_SGEMM_AMX_NR;
        const float* bp = b + jc;
        for (int ap = 0; ap < a_panels; ++ap) {
            const int ic = ap * COB_SGEMM_AMX_MR;
            cob_sgemm_32x32_amx_strided_b_full(
                k,
                packed_a + (size_t)ap * a_panel_floats,
                bp,
                ldb,
                c + (size_t)ic * (size_t)ldc + jc,
                ldc);
        }
    }
    cob_amx_clr();

    free(packed_a);
    return 1;
}

static int cob_sgemm_rowmajor_amx_skinny_pack_b_chunks(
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
    const int use_skinny = m >= 96 && m <= 128 && n >= 1024 && k >= 512;
    const int use_m512 =
        m == 512 && k == 2048 && (n == 896 || n == 1024 || n == 1152 || n == 1280);
    if ((!use_skinny && !use_m512) || lda != k || ldb != n ||
        (m % COB_SGEMM_AMX_MR) != 0 || (n % COB_SGEMM_AMX_NR) != 0) {
        return 0;
    }

    const int skinny_nc = (m == 128 && k >= 1024) ? 512 : 256;
    const int a_panels = m / COB_SGEMM_AMX_MR;
    const int max_b_panels = skinny_nc / COB_SGEMM_AMX_NR;
    const size_t a_panel_floats = (size_t)k * (size_t)COB_SGEMM_AMX_MR;
    const size_t b_panel_floats = (size_t)k * (size_t)COB_SGEMM_AMX_NR;
    float* packed_a =
        (float*)cob_aligned_alloc(128, (size_t)a_panels * a_panel_floats * sizeof(float));
    float* packed_b =
        (float*)cob_aligned_alloc(128, (size_t)max_b_panels * b_panel_floats * sizeof(float));
    if (packed_a == NULL || packed_b == NULL) {
        free(packed_a);
        free(packed_b);
        return 0;
    }

    cob_amx_set();
    for (int ap = 0; ap < a_panels; ++ap) {
        const int ic = ap * COB_SGEMM_AMX_MR;
        cob_sgemm_pack_a32_full(
            packed_a + (size_t)ap * a_panel_floats,
            k,
            a + (size_t)ic * (size_t)lda,
            lda);
    }

    for (int jc = 0; jc < n; jc += skinny_nc) {
        const int nc = cob_min_i32(skinny_nc, n - jc);
        const int b_panels = nc / COB_SGEMM_AMX_NR;
        cob_sgemm_pack_b32_chunk_panels(packed_b, k, nc, b + jc, ldb);

        for (int panel = 0; panel < b_panels; ++panel) {
            const int col = jc + panel * COB_SGEMM_AMX_NR;
            const float* bp = packed_b + (size_t)panel * b_panel_floats;
            for (int ap = 0; ap < a_panels; ++ap) {
                const int ic = ap * COB_SGEMM_AMX_MR;
                cob_sgemm_32x32_amx_packed_full(
                    k,
                    packed_a + (size_t)ap * a_panel_floats,
                    bp,
                    c + (size_t)ic * (size_t)ldc + col,
                    ldc);
            }
        }
    }
    cob_amx_clr();

    free(packed_a);
    free(packed_b);
    return 1;
}
