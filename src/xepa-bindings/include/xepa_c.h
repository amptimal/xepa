#ifndef XEPA_C_H
#define XEPA_C_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Return nonzero to interrupt at a coordinator progress checkpoint. */
typedef int32_t (*XepaTick)(void *, double seconds, double incumbent, double bound);
typedef struct {
    size_t cols, rows, nnz;
    const int32_t *ptr, *index; /* zero based CSC, cols+1 and nnz */
    const double *value; /* nnz */
    const double *cost, *lower, *upper; /* cols */
    const double *row_lower, *row_upper; /* rows */
    const uint8_t *domain; /* optional cols, continuous=0, integer=1, binary=2 */
    const double *start; /* optional dense primal, cols */
    double offset, seconds, tolerance, gap;
    size_t threads;
    int32_t maximize, barrier;
    XepaTick tick; /* optional */
    void *context;
} XepaRequest;
typedef struct {
    double *x, *prices, *reduced; /* writable arrays of cols, rows, cols */
    double objective, bound;
    size_t iterations, nodes;
} XepaResponse;
/* 0 optimal, 1 feasible, 2 infeasible, 3 unbounded, 4 limit, 5 unresolved.
 * Negative codes are errors. Read arrays only on 0 or 1. MILP prices and
 * reduced costs are NaN. No array may overlap another or expire during solve. */
int32_t xepa_solve_v1(const XepaRequest *, XepaResponse *);
/* Synchronous coordinator callback for a MILP. Set request.tick to NULL.
 * The callback receives request.context. Neither pointer may be retained,
 * shared with other threads or used after return. Return 0 for success,
 * 1 to interrupt a progress event or a negative number for an error.
 * The original output sizes and xepa_solve_v1 status codes apply. */
enum XepaEventKind {
    XEPA_PROGRESS = 0, XEPA_INCUMBENT = 1, XEPA_NODE_LP = 2
};
typedef struct {
    int32_t kind;
    size_t cols;
    const double *x; /* cols entries, NULL on progress */
    double seconds; /* progress only */
    size_t nodes; /* progress only */
    double objective; /* incumbent value on progress and incumbent events */
    double bound; /* progress only */
} XepaMipEvent;
typedef struct XepaMipReply XepaMipReply;
typedef int32_t (*XepaMipCallback)(void *, const XepaMipEvent *, XepaMipReply *);
int32_t xepa_solve_callback_v1(const XepaRequest *, XepaMipCallback, XepaResponse *);
/* Progress only. Submit one feasible point in model order. */
int32_t xepa_mip_inject_v1(XepaMipReply *, size_t cols, const double *x);
/* On incumbent events add missing model rows. On node LP events submit
 * globally valid user cuts. Use sorted, distinct column indices. Arrays
 * are copied immediately. A nonempty batch must separate the point and
 * triggers a fresh tree within the same time budget. Any submission error
 * rejects the solve, including errors ignored by the callback. */
int32_t xepa_mip_submit_row_v1(XepaMipReply *, size_t nnz,
                               const int32_t *index, const double *value,
                               double lower, double upper);

/* Optional unit commitment dispatch with general MILP fallback.
 * Callbacks run on the coordinator before and after dispatch, then during
 * tree search. Uses the same ownership and return codes as xepa_solve_v1. */
int32_t xepa_solve_commitment_v1(const XepaRequest *, XepaResponse *);
/* Continuous min only, q[cols] is the diagonal of Q in c'x + x'Qx/2. */
int32_t xepa_solve_diagonal_v1(const XepaRequest *, const double *q, XepaResponse *);
/* Continuous min c'x + x'Qx/2 + offset. Supply the upper triangle (CSC)
 * of a Q certified positive semidefinite by Xepa. No starts or tick. */
int32_t xepa_solve_sparse_qp_v1(const XepaRequest *, size_t nnz, const int32_t *ptr,
                                 const int32_t *index, const double *value, XepaResponse *);
/* Same CSC contract, including integer variables. Quadratic variables
 * in a mixed model must have finite bounds. No starts or tick. */
int32_t xepa_solve_sparse_miqp_v1(const XepaRequest *, size_t nnz, const int32_t *ptr,
                                 const int32_t *index, const double *value, XepaResponse *);

/* Convex mixed-integer minimization with the same diagonal convention.
 * Quadratic columns require finite bounds. start and tick must be NULL.
 * The bound refers to the outer approximation. No MILP prices are returned. */
int32_t xepa_solve_mixed_diagonal_v1(const XepaRequest *, const double *q, XepaResponse *);

/* Persistent linear MILP. Single-owner handles copy inputs and options.
 * Set tick to NULL and barrier to zero. An optional dense start must be
 * integer feasible. Each solve has its own time budget. The result buffers
 * must include every appended row. Use zero-based CSC for added rows.
 * Edits return zero on success. No borrowed arrays survive a call. */
typedef struct XepaMipSession XepaMipSession;
XepaMipSession *xepa_mip_create_v1(const XepaRequest *);
int32_t xepa_mip_change_bounds_v1(XepaMipSession *, size_t col, double lo, double hi);
int32_t xepa_mip_change_row_bounds_v1(XepaMipSession *, size_t row, double lo, double hi);
/* Strictly increasing current row IDs. Remaining rows retain their order. */
int32_t xepa_mip_remove_rows_v1(XepaMipSession *, size_t count, const size_t *rows);
int32_t xepa_mip_change_cost_v1(XepaMipSession *, size_t col, double cost);
int32_t xepa_mip_change_coeff_v1(XepaMipSession *, size_t row, size_t col, double value);
int32_t xepa_mip_add_rows_v1(XepaMipSession *, size_t rows, size_t nnz,
                             const int32_t *ptr, const int32_t *index,
                             const double *value, const double *lo, const double *hi);
int32_t xepa_mip_solve_v1(XepaMipSession *, XepaResponse *);
/* Pass a pointer to NULL for the first snapshot. Subsequent calls reuse
 * the exclusive session. Starts and callbacks live for this call only.
 * The handle may move between threads between calls. Destroy once. */
int32_t xepa_mip_commitment_v1(XepaMipSession **, const XepaRequest *, XepaResponse *);
/* Fix the discrete variables to the last incumbent or start and solve
 * the continuous dispatch LP on every current row. Output prices and
 * status are for that LP only. A missing schedule returns an error. */
int32_t xepa_mip_price_commitment_v1(XepaMipSession *, XepaResponse *);
void xepa_mip_destroy_v1(XepaMipSession *);

/* Persistent continuous LP. Load copies the model and options. One owner
 * per session. Edits return zero on success. Prices need the new row count
 * after appending rows. The time limit applies to each call separately. */
typedef struct XepaLpSession XepaLpSession;
XepaLpSession *xepa_lp_create_v1(const XepaRequest *);
/* Reload model and options without a start or tick. Returns 0 for compatible
 * edits, 1 for a fresh model, negative for errors. Exclusive ownership may
 * transfer between threads when no call is in progress. */
int32_t xepa_lp_reload_v1(XepaLpSession *, const XepaRequest *);
/* Basis positions use column values and row activities Ax in model order.
 * Lengths must match the current model. Both functions return zero on
 * success, negative on failure. A failed get leaves both outputs unchanged.
 * A rejected set preserves the previous basis. Import checks rank and
 * bound compatibility. Call solve to establish feasibility and optimality. */
enum XepaBasisCode {
    XEPA_BASIC = 0, XEPA_LOWER = 1, XEPA_UPPER = 2,
    XEPA_FIXED = 3, XEPA_FREE = 4
};
int32_t xepa_lp_get_basis_v1(XepaLpSession *, size_t cols, uint8_t *col_status,
                             size_t rows, uint8_t *row_status);
int32_t xepa_lp_set_basis_v1(XepaLpSession *, size_t cols, const uint8_t *col_status,
                             size_t rows, const uint8_t *row_status);
int32_t xepa_lp_change_bounds_v1(XepaLpSession *, size_t col, double lo, double hi);
int32_t xepa_lp_change_row_bounds_v1(XepaLpSession *, size_t row, double lo, double hi);
/* Strictly increasing current row IDs. Remaining rows retain their order. */
int32_t xepa_lp_remove_rows_v1(XepaLpSession *, size_t count, const size_t *rows);
int32_t xepa_lp_change_cost_v1(XepaLpSession *, size_t col, double cost);
int32_t xepa_lp_add_rows_v1(XepaLpSession *, size_t rows, size_t nnz,
                            const int32_t *ptr, const int32_t *index,
                            const double *value, const double *lo, const double *hi);
int32_t xepa_lp_solve_v1(XepaLpSession *, XepaResponse *);
void xepa_lp_destroy_v1(XepaLpSession *);
#ifdef __cplusplus
}
#endif
#endif
