// Keep Apple's inline overloads, bitfields and opaque structures in C.
#include <Accelerate/Accelerate.h>
#include <stdlib.h>
#include <stdio.h>
#include <time.h>
#include <string.h>

typedef struct {
    SparseMatrixStructure matrix;
    SparseOpaqueSymbolicFactorization symbolic;
    SparseOpaqueFactorization_Double numeric;
    bool started, profile;
    uint64_t analysis_ns, factor_ns, solve_ns;
    unsigned factors, solves;
} XepaSparse;

static void xepa_error(const char *message) {
    fprintf(stderr, "Accelerate sparse factorization: %s\n", message);
}

void xepa_sparse_free(XepaSparse *s) {
    if (s->profile && s->symbolic.status == SparseStatusOK) {
        fprintf(stderr, "Accelerate n=%d estimated_factor_bytes=%zu workspace_bytes=%zu analysis_ms=%.3f factors=%u factor_ms=%.3f solves=%u solve_ms=%.3f\n",
            s->matrix.rowCount, (size_t)s->symbolic.factorSize_Double, (size_t)s->symbolic.workspaceSize_Double,
            s->analysis_ns / 1e6, s->factors, s->factor_ns / 1e6, s->solves, s->solve_ns / 1e6);
    }
    if (s->started) SparseCleanup(s->numeric);
    SparseCleanup(s->symbolic);
    free(s);
}

// Request only a symbolic ordering. No numerical factor is allocated.
// All three index buffers belong to the caller and outlive SparseCleanup.
int xepa_sparse_order(int n, long *ptr, int *idx, int *order) {
    SparseMatrixStructure matrix = {
        .rowCount=n, .columnCount=n, .columnStarts=ptr, .rowIndices=idx,
        .attributes={.triangle=SparseLowerTriangle, .kind=SparseSymmetric},
        .blockSize=1
    };
    SparseSymbolicFactorOptions options = {
        .orderMethod=SparseOrderMetis, .order=order,
        .malloc=malloc, .free=free, .reportError=xepa_error
    };
    SparseOpaqueSymbolicFactorization symbolic =
        SparseFactor(SparseFactorizationLDLTSBK, matrix, options);
    int success = symbolic.status == SparseStatusOK;
    SparseCleanup(symbolic);
    return success;
}

XepaSparse *xepa_sparse_new(int n, long *ptr, int *idx, int metis, int spd, size_t budget, int *over_budget) {
    *over_budget = 0;
    XepaSparse *s = calloc(1, sizeof(*s));
    if (!s) return NULL;
    s->matrix = (SparseMatrixStructure){
        .rowCount=n, .columnCount=n, .columnStarts=ptr, .rowIndices=idx,
        .attributes={.triangle=SparseLowerTriangle, .kind=SparseSymmetric},
        .blockSize=1
    };
    SparseSymbolicFactorOptions options = {
        .orderMethod=metis ? SparseOrderMetis : SparseOrderAMD,
        .malloc=malloc, .free=free, .reportError=xepa_error
    };
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (__builtin_available(macOS 26.0, *)) {
        if (metis == 2)
            options.orderMethod = SparseOrderMTMetis;
    }
#endif
    const char *profile = getenv("XEPA_IPM_PROFILE");
    s->profile = profile && !strcmp(profile, "1");
    uint64_t start = s->profile ? clock_gettime_nsec_np(CLOCK_UPTIME_RAW) : 0;
    s->symbolic = SparseFactor(spd ? SparseFactorizationCholesky : SparseFactorizationLDLTSBK, s->matrix, options);
    if (s->profile) s->analysis_ns = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start;
    if (s->profile && s->symbolic.status == SparseStatusOK) {
        // Emit before numeric work so an interrupted run retains its estimate.
        fprintf(stderr, "Accelerate analysis n=%d factor_bytes=%zu workspace_bytes=%zu budget=%zu time_ms=%.3f\n",
                n, (size_t)s->symbolic.factorSize_Double,
                (size_t)s->symbolic.workspaceSize_Double, budget, s->analysis_ns / 1e6);
    }
    if (s->symbolic.status != SparseStatusOK ||
        s->symbolic.factorSize_Double > budget ||
        s->symbolic.workspaceSize_Double > budget - s->symbolic.factorSize_Double) {
        *over_budget = s->symbolic.status == SparseStatusOK;
        xepa_sparse_free(s);
        return NULL;
    }
    return s;
}

int xepa_sparse_factor(XepaSparse *s, double *values) {
    uint64_t start = s->profile ? clock_gettime_nsec_np(CLOCK_UPTIME_RAW) : 0;
    SparseMatrix_Double a = {.structure=s->matrix, .data=values};
    if (!s->started) {
        s->numeric = SparseFactor(s->symbolic, a);
        s->started = true;
    } else {
        SparseRefactor(a, &s->numeric);
    }
    if (s->profile) {
        ++s->factors;
        s->factor_ns += clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start;
    }
    return s->numeric.status;
}

void xepa_sparse_solve(XepaSparse *s, double *x) {
    uint64_t start = s->profile ? clock_gettime_nsec_np(CLOCK_UPTIME_RAW) : 0;
    SparseSolve(s->numeric, (DenseVector_Double){.count=s->matrix.rowCount,.data=x});
    if (s->profile) {
        ++s->solves;
        s->solve_ns += clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start;
    }
}
