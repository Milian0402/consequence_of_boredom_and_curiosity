/* Choose a strided or packed Apple kernel before falling back to AMX tiles. */

static int cob_sgemm_rowmajor_amx(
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
    if (m == 1 || (n == 1 && ldb == 1)) {
        const size_t c_span = (size_t)(m - 1) * ldc + n;
        if (!cob_f32_ranges_overlap(c, c_span, a, (size_t)(m - 1) * lda + k) &&
            !cob_f32_ranges_overlap(c, c_span, b, (size_t)(k - 1) * ldb + n)) {
            if (n == 1 && ldb == 1) {
                cob_sgemm_matrix_vector(m, k, a, lda, b, c, ldc);
            } else {
                cob_sgemm_vector_matrix(n, k, a, b, ldb, c);
            }
            return 1;
        }
    }
    const int b_panels = (n + COB_SGEMM_AMX_NR - 1) / COB_SGEMM_AMX_NR;
    const size_t a_panel_floats = (size_t)k * (size_t)COB_SGEMM_AMX_MR;
    const size_t b_panel_floats = (size_t)k * (size_t)COB_SGEMM_AMX_NR;
    const size_t b_bytes = (size_t)b_panels * b_panel_floats * sizeof(float);
    const int use_large_block =
        m >= COB_SGEMM_AMX_MC &&
        cob_sgemm_amx_large_block_shape(m, n, k) &&
        k >= 512 &&
        m % COB_SGEMM_AMX_MR == 0 && n % COB_SGEMM_AMX_NR == 0;
    const int use_strided_b_large_extra =
        n == COB_SGEMM_AMX_STRIDED_B_EXTRA_N3 || n == COB_SGEMM_AMX_STRIDED_B_EXTRA_N4;
    const int use_strided_b_skinny_extra = m <= 128 && n >= 1024;
    const int use_strided_b_extra =
        n <= COB_SGEMM_AMX_STRIDED_B_MAX_N || n == COB_SGEMM_AMX_STRIDED_B_EXTRA_N ||
        n == COB_SGEMM_AMX_STRIDED_B_EXTRA_N2 || use_strided_b_large_extra ||
        use_strided_b_skinny_extra;
    const int use_sme_before_strided_n1152 =
        n == COB_SGEMM_AMX_STRIDED_B_EXTRA_N3 && k == 832 && (m == 1024 || m == 1088);
    const int use_strided_b =
        (!use_large_block || use_strided_b_large_extra) && use_strided_b_extra &&
        !use_sme_before_strided_n1152 &&
        !cob_sgemm_amx_strided_b_prefers_packed_shape(m, n, k) &&
        ldb != COB_SGEMM_AMX_STRIDED_B_CONFLICT_LDB &&
        m % COB_SGEMM_AMX_MR == 0 && n % COB_SGEMM_AMX_NR == 0;
    const int large_mc = cob_sgemm_amx_one_shot_large_mc(m, n, k);
    const int max_a_panels = large_mc / COB_SGEMM_AMX_MR;
    const size_t a_block_floats = (size_t)max_a_panels * a_panel_floats;
    const size_t a_scratch_floats = use_large_block ? a_block_floats : a_panel_floats;
    const size_t scratch_bytes = b_bytes + a_scratch_floats * sizeof(float);

#if defined(COB_USE_APPLE_SME)
    if (cob_sgemm_rowmajor_sme_pack_b_reuse(m, n, k, a, lda, b, ldb, c, ldc)) {
        return 1;
    }
#endif

    if (cob_sgemm_rowmajor_amx_source_b_panel_reuse(m, n, k, a, lda, b, ldb, c, ldc)) {
        return 1;
    }

    if (cob_sgemm_rowmajor_amx_skinny_pack_b_chunks(m, n, k, a, lda, b, ldb, c, ldc)) {
        return 1;
    }

#if defined(COB_USE_APPLE_SME)
    if (cob_sgemm_rowmajor_sme_skinny_contiguous_strided_b32(m, n, k, a, lda, b, ldb, c, ldc)) {
        return 1;
    }

    if (((m == 384 && n == 384 && k == 384) || (m == 768 && n == 768 && k == 768)) &&
        cob_sgemm_rowmajor_sme_medium_contiguous_strided_b32(m, n, k, a, lda, b, ldb, c, ldc)) {
        return 1;
    }
#endif

    if (use_strided_b) {
        float* packed_a = (float*)cob_aligned_alloc(128, a_panel_floats * sizeof(float));
        if (packed_a == NULL) {
            return 0;
        }

        cob_amx_set();
        for (int ic = 0; ic < m; ic += COB_SGEMM_AMX_MR) {
            cob_sgemm_pack_a32_full(packed_a, k, a + (size_t)ic * (size_t)lda, lda);
            for (int panel = 0; panel < b_panels; ++panel) {
                const int jc = panel * COB_SGEMM_AMX_NR;
                cob_sgemm_32x32_amx_strided_b_full(
                    k,
                    packed_a,
                    b + jc,
                    ldb,
                    c + (size_t)ic * (size_t)ldc + jc,
                    ldc);
            }
        }
        cob_amx_clr();

        free(packed_a);
        return 1;
    }

#if defined(COB_USE_APPLE_SME)
    if (cob_sgemm_rowmajor_sme_medium_contiguous_strided_b32(m, n, k, a, lda, b, ldb, c, ldc)) {
        return 1;
    }
#endif

    float* scratch = (float*)cob_aligned_alloc(128, scratch_bytes);
    if (scratch == NULL) {
        return 0;
    }
    float* packed_b = scratch;
    float* packed_a_scratch = scratch + (size_t)b_panels * b_panel_floats;

    for (int panel = 0; panel < b_panels; ++panel) {
        const int jc = panel * COB_SGEMM_AMX_NR;
        const int nr = cob_min_i32(COB_SGEMM_AMX_NR, n - jc);
        if (nr == COB_SGEMM_AMX_NR) {
            cob_sgemm_pack_b32_panel_full(
                packed_b + (size_t)panel * b_panel_floats,
                k,
                b + jc,
                ldb);
        } else {
            cob_sgemm_pack_b32_panel_partial(
                packed_b + (size_t)panel * b_panel_floats,
                k,
                b + jc,
                ldb,
                nr);
        }
    }

#if defined(COB_USE_APPLE_SME)
    if (n == COB_SGEMM_AMX_STRIDED_B_CONFLICT_LDB &&
        !(m == 768 && k == 1536) &&
        m % COB_SGEMM_AMX_MR == 0 && k >= 512 && k < 2048) {
        cob_packed_b_f32 packed_b_view;
        packed_b_view.k = k;
        packed_b_view.n = n;
        packed_b_view.nr = COB_SGEMM_AMX_NR;
        packed_b_view.bytes = b_bytes;
        packed_b_view.data = packed_b;
        if (cob_sgemm_rowmajor_sme_from_packed_b32(
                m, n, k, a, lda, &packed_b_view, c, ldc)) {
            free(scratch);
            return 1;
        }
    }
#endif

    if (use_large_block) {
        float* packed_a_block = packed_a_scratch;
        cob_amx_set();
        for (int ib = 0; ib < m; ib += large_mc) {
            const int mc = cob_min_i32(large_mc, m - ib);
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
                const float* bp = packed_b + (size_t)panel * b_panel_floats;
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

        free(scratch);
        return 1;
    }

    float* packed_a = packed_a_scratch;

    if (m % COB_SGEMM_AMX_MR == 0 && n % COB_SGEMM_AMX_NR == 0) {
        cob_amx_set();
        for (int ic = 0; ic < m; ic += COB_SGEMM_AMX_MR) {
            cob_sgemm_pack_a32_full(packed_a, k, a + (size_t)ic * (size_t)lda, lda);
            for (int panel = 0; panel < b_panels; ++panel) {
                cob_sgemm_32x32_amx_packed_full(
                    k,
                    packed_a,
                    packed_b + (size_t)panel * b_panel_floats,
                    c + (size_t)ic * (size_t)ldc +
                        (size_t)panel * (size_t)COB_SGEMM_AMX_NR,
                    ldc);
            }
        }
        cob_amx_clr();

        free(scratch);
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
            const float* bp = packed_b + (size_t)panel * b_panel_floats;
            float* ct = c + (size_t)ic * (size_t)ldc + jc;
            if (mr == COB_SGEMM_AMX_MR && nr == COB_SGEMM_AMX_NR) {
                cob_sgemm_32x32_amx_packed_full(k, packed_a, bp, ct, ldc);
            } else {
                cob_sgemm_32x32_amx_packed_partial(k, packed_a, bp, ct, ldc, mr, nr);
            }
        }
    }
    cob_amx_clr();

    free(scratch);

    return 1;
}
