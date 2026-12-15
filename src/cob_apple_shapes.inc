/* Shape thresholds for the Apple AMX and SME panel kernels. */

static int cob_sgemm_sme_direct_extra_n_shape(int m, int n, int k)
{
    if (m >= 160 && m <= 384 && (m % 32) == 0 && n >= 1280 && n <= 1472 &&
        k >= 768 && k <= 1152) {
        return 1;
    }
    if (m >= 160 && m <= 320 && (m % 32) == 0 && n == 1536 &&
        k >= 832 && k <= 1152) {
        return 1;
    }
    if (m >= 160 && m <= 256 && (m % 32) == 0 && n == 1600 &&
        k >= 768 && k <= 1152) {
        return 1;
    }
    if (m >= 416 && m <= 480 && (m % 32) == 0 && n >= 1280 && n <= 1472 &&
        k >= 768 && k <= 1152) {
        return 1;
    }
    if (m == 512 && n == 896 && k >= 832 && k <= 1536) {
        return 1;
    }
    if (m == 512 && n >= 1280 && n <= 1408 &&
        (k == 768 || k == 832 || k == 960)) {
        return 1;
    }
    if (m == 544 && n >= 1280 && n <= 1408 &&
        (k == 768 || k == 832 || k == 960)) {
        return 1;
    }
    if (m == 576 && n >= 1280 && n <= 1408 &&
        (k == 768 || k == 832 || k == 960)) {
        return 1;
    }
    if (m == 608) {
        return (n == 1280 || n == 1408) && (k == 768 || k == 832 || k == 960);
    }
    if (m == 640 && n >= 1280 && n <= 1408 &&
        (k == 768 || k == 832 || k == 960)) {
        return 1;
    }
    if (m == 672) {
        if (n == 1280) {
            return k == 768 || k == 832 || k == 960;
        }
        if (n == 1344) {
            return k == 768 || k == 832;
        }
        return n == 1408 && (k == 768 || k == 832 || k == 960);
    }
    if (m == 704 && n >= 1280 && n <= 1408 && k >= 768 && k <= 960) {
        return 1;
    }
    if (m == 736 && n >= 1280 && n <= 1408 &&
        (k == 768 || k == 832 || k == 960)) {
        return 1;
    }
    if (m == 512 && n == 1024 && k == 1536) {
        return 1;
    }
    if (m == 512 && n == 512 && k == 2048) {
        return 1;
    }
    if (m == 512 && n == 512 && k == 3072) {
        return 1;
    }
    if (m == 512 && n == 512 && k == 4096) {
        return 1;
    }
    if (m == 384 && n == 512 && k == 3072) {
        return 1;
    }
    if (m == 384 && n == 896 && k == 1536) {
        return 1;
    }
    if (m == 512 && n == 1280 && k == 1536) {
        return 1;
    }
    if (m == 384 && n == 1280 && k == 1024) {
        return 1;
    }
    if (m == 384 && n == 1280 && k == 1536) {
        return 1;
    }
    if (n < COB_SGEMM_SME_DIRECT_EXTRA_N_MIN ||
        n > COB_SGEMM_SME_DIRECT_EXTRA_N_MAX ||
        ((n - COB_SGEMM_SME_DIRECT_EXTRA_N_MIN) % 64) != 0) {
        return 0;
    }
    if (m == 768) {
        if (n == 1280) {
            return k == 768 || k == 832 || k == 960;
        }
        if (n == 1344 || n == 1408) {
            return k >= 768 && k <= 1152;
        }
        return n == 1472 && (k == 768 || k == 832);
    }
    if (m == 800) {
        if (n == 1280) {
            return k == 768 || k == 832 || k == 960;
        }
        if (n == 1344 || n == 1408) {
            return k >= 768 && k <= 1152;
        }
        return n == 1472 && (k == 768 || k == 832);
    }
    if (m == 992) {
        if (n == 1280) {
            return k == 832 || k == 960;
        }
        if (n == 1344) {
            return k >= 832 && k <= 1152;
        }
        return n == 1472 && (k == 832 || k == 960);
    }
    if (m == 1024) {
        if (n == 1280) {
            return k == 832 || k == 960;
        }
        if (n == 1344) {
            return k >= 832 && k <= 1152;
        }
        return n == 1472 && (k == 832 || k == 960);
    }
    if (m == 1056) {
        if (n == 1280) {
            return k == 832 || k == 960;
        }
        if (n == 1344) {
            return k >= 832 && k <= 1152;
        }
        return n == 1472 && (k == 832 || k == 960);
    }
    if (m == 1088) {
        if (n == 1280) {
            return k == 832 || k == 960;
        }
        if (n == 1344) {
            return k >= 832 && k <= 1152;
        }
        return n == 1472 && (k == 832 || k == 960);
    }
    if (m == 1120) {
        if (n == 1280) {
            return k == 832 || k == 960;
        }
        if (n == 1344) {
            return k >= 832 && k <= 1152;
        }
        return n == 1472 && k == 960;
    }
    if (m == 1152) {
        return n == 1280 && (k == 832 || k == 960);
    }
    if (m == 1184) {
        return n == 1280 && (k == 832 || k == 960);
    }
    if (k == 768 && m >= 832 && m <= 960 && !(m == 928 && n == 1280)) {
        return 1;
    }
    if (m >= 832 && m <= 960 && k >= 832 && k <= 1152) {
        return 1;
    }
    if (m == n && n <= 1408 && k >= 832 && k <= 960) {
        return 1;
    }
    return 0;
}

static int cob_sgemm_m64_sme_direct_prefetch_shape(int n, int k)
{
    if (n < 1088 || n > 4096 || (n % 512) == 0) {
        return 0;
    }
    if (k >= 2048) {
        return 1;
    }
    return k == 1536 && n >= 1408;
}

static int cob_sgemm_m64_sme_direct_nc_shape(int n, int k)
{
    if (n == 2560) {
        return k >= 12288;
    }
    if (n == 3072) {
        return k >= 4096;
    }
    return n >= 3584 && n < 4096 && k >= 7168;
}

static int cob_sgemm_m64_sme_wide_reuse_shape(int n, int k)
{
    if (k < 1024) {
        return 0;
    }
    if (n >= 4160) {
        return 1;
    }
    if (n == 4096) {
        return k < 7168;
    }
    if (n == 2560 && k == 3072) {
        return 1;
    }
    if (n >= 3072 && n < 4096 && k == 1024) {
        return 1;
    }
    if (n == 3584) {
        return k < 7168;
    }
    return 0;
}

static int cob_sgemm_m64_sme_large_kc_shape(int n, int k)
{
    if (n == 1024) {
        return 1;
    }
    if (k == 2048) {
        return (n >= 1088 && n <= 1280) || n == 1600;
    }
    return 0;
}

static int cob_sgemm_amx_strided_b_prefers_packed_shape(int m, int n, int k)
{
    if (m == COB_SGEMM_AMX_MC) {
        return (n >= COB_SGEMM_AMX_STRIDED_B_EXTRA_N3 && k >= 4096) ||
            (n == COB_SGEMM_AMX_STRIDED_B_EXTRA_N3 && k >= 3072) ||
            (n == COB_SGEMM_AMX_STRIDED_B_EXTRA_N4 &&
                (k >= 3072 || (m >= 768 && k >= 2048)));
    }
    return m >= 512 &&
        (k >= 4096 ||
            (n == COB_SGEMM_AMX_STRIDED_B_EXTRA_N4 &&
                (k >= 3072 || (m >= 768 && k >= 2048))) ||
            (n == COB_SGEMM_AMX_STRIDED_B_EXTRA_N3 &&
                (k >= 3072 || (m >= 512 && k == 2048))));
}

static int cob_sgemm_amx_packed_b_mc(int m, int n, int k)
{
    if (n >= 2048 && m == COB_SGEMM_AMX_MC && k >= 1024) {
        return COB_SGEMM_AMX_MC;
    }
    if (m == COB_SGEMM_AMX_PACKED_LARGE_MC && n == 1280 && k == 2048) {
        return COB_SGEMM_AMX_PACKED_LARGE_MC;
    }
    return n >= 2048 ? COB_SGEMM_AMX_PACKED_LARGE_MC : COB_SGEMM_AMX_MC;
}

static int cob_sgemm_amx_large_block_shape(int m, int n, int k)
{
    return n >= 1152 ||
        (n >= 768 && k >= 3072) ||
        (n == 512 && ((m == 768 && k == 4096) || (m >= 1024 && k >= 4096)));
}

static int cob_sgemm_sme_packed_b_excluded_shape(int m, int n, int k)
{
    if (n == 832 || n == 960 || n == 1088) {
        return 1;
    }
    if (m >= 1024 && n == 512 && k == 3072) {
        return 1;
    }
    if (n == 768 && (k == 2048 || k == 3072)) {
        return 1;
    }
    if ((n == 1024 && k >= 3072) || (n == 1024 && k == 2048)) {
        return 1;
    }
    if (m == 512 && n == 1024 && k == 1536) {
        return 1;
    }
    if (k >= 4096) {
        return 1;
    }
    if ((n == 1152 && k >= 2048) || (n == 1152 && k == 1536)) {
        return 1;
    }
    return 0;
}

static int cob_sgemm_amx_one_shot_large_mc(int m, int n, int k)
{
    if (k >= 4096 && m >= 768 && n >= 512 && n <= 1280) {
        return 256;
    }
    if (k >= 3072 && m == 512 && n >= 768 && n <= 1280) {
        return 256;
    }
    if (k >= 3072 && m >= 1024 && n >= 1152 && n <= 1280) {
        return 256;
    }
    if (m >= 768 && n == 768 && k >= 3072) {
        return 256;
    }
    if (m == 768 && n == 1024 && k == 3072) {
        return 256;
    }
    return COB_SGEMM_AMX_MC;
}
