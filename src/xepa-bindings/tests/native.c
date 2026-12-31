/* Exercise the public header with a real C compiler and shared library. */
#include "xepa_c.h"
#include <assert.h>
#include <math.h>

static int32_t separate(void *context, const XepaMipEvent *e, XepaMipReply *reply) {
    int *seen = context;
    assert(e->cols == 2);
    if (e->kind == XEPA_PROGRESS) {
        assert(!e->x && e->seconds >= 0);
        if (!(*seen & 1)) {
            const double x[] = {3, 1};
            *seen |= 1;
            return xepa_mip_inject_v1(reply, 2, x);
        }
    } else if (e->kind == XEPA_INCUMBENT && e->x[0] > 1) {
        const int32_t column = 0;
        const double coefficient = 1;
        *seen |= 2;
        return xepa_mip_submit_row_v1(reply, 1, &column, &coefficient, -INFINITY, 1);
    } else if (e->kind == XEPA_NODE_LP) {
        assert(e->x);
        *seen |= 4;
    }
    return 0;
}

static int32_t invalid(void *context, const XepaMipEvent *e, XepaMipReply *reply) {
    (void)context;
    assert(e->kind == XEPA_PROGRESS);
    assert(xepa_mip_inject_v1(reply, 2, NULL) < 0);
    return 0;
}

int main(void) {
    int32_t ptr[] = {0, 1, 2}, index[] = {0, 0};
    double one[] = {1, 1}, cost[] = {1, 2}, lo[] = {0, 0}, hi[] = {3, 4};
    double demand = 4, x[2], price[2], reduced[2];
    XepaRequest q = {
        .cols = 2, .rows = 1, .nnz = 2, .ptr = ptr, .index = index, .value = one,
        .cost = cost, .lower = lo, .upper = hi, .row_lower = &demand, .row_upper = &demand,
        .threads = 1, .seconds = 5, .tolerance = 1e-8, .gap = 1e-4
    };
    XepaResponse r = {.x = x, .prices = price, .reduced = reduced};
    assert(xepa_solve_v1(&q, &r) == 0 && fabs(r.objective - 5) < 1e-8);
    assert(xepa_solve_commitment_v1(&q, &r) == 0 && fabs(r.objective - 5) < 1e-8);
    assert(price[0] == 2 && reduced[0] == -1);
    XepaLpSession *lp = xepa_lp_create_v1(&q);
    uint8_t cb[2] = {99, 99}, rb[2] = {99, 99};
    assert(lp && xepa_lp_get_basis_v1(lp, 2, cb, 1, rb) < 0);
    assert(cb[0] == 99 && rb[0] == 99);
    assert(xepa_lp_solve_v1(lp, &r) == 0);
    assert(xepa_lp_get_basis_v1(lp, 2, cb, 1, NULL) < 0);
    assert(xepa_lp_get_basis_v1(lp, 1, cb, 1, rb) < 0);
    assert(cb[0] == 99 && rb[0] == 99);
    assert(xepa_lp_get_basis_v1(lp, 2, cb, 1, rb) == 0);
    assert(cb[0] == XEPA_UPPER && cb[1] == XEPA_BASIC && rb[0] == XEPA_FIXED);
    XepaLpSession *copy = xepa_lp_create_v1(&q);
    assert(xepa_lp_set_basis_v1(copy, 2, cb, 1, rb) == 0);
    cb[0] = 255;
    assert(xepa_lp_set_basis_v1(copy, 2, cb, 1, rb) < 0);
    assert(xepa_lp_set_basis_v1(copy, 2, NULL, 1, rb) < 0);
    assert(xepa_lp_set_basis_v1(copy, 2, cb, 2, rb) < 0);
    assert(xepa_lp_get_basis_v1(copy, 2, cb, 1, rb) == 0 && cb[0] == XEPA_UPPER);
    assert(xepa_lp_solve_v1(copy, &r) == 0 && r.iterations == 0);
    xepa_lp_destroy_v1(copy);
    assert(xepa_lp_change_bounds_v1(lp, 2, 0, 1) < 0);
    assert(xepa_lp_change_bounds_v1(lp, 0, 0, 2) == 0);
    assert(xepa_lp_solve_v1(lp, &r) == 0 && fabs(r.objective - 6) < 1e-8);
    int32_t added[] = {0, 1, 1};
    assert(xepa_lp_add_rows_v1(lp, 1, 1, added, index, one, lo, one) == 0);
    assert(xepa_lp_solve_v1(lp, &r) == 0 && fabs(r.objective - 7) < 1e-8);
    assert(xepa_lp_get_basis_v1(lp, 2, cb, 1, rb) < 0);
    assert(xepa_lp_get_basis_v1(lp, 2, cb, 2, rb) == 0);
    assert(rb[1] == XEPA_UPPER);
    assert(xepa_lp_change_cost_v1(lp, 0, 3) == 0);
    assert(xepa_lp_solve_v1(lp, &r) == 0 && fabs(r.objective - 8) < 1e-8);
    size_t lp_rows[] = {1, 1};
    assert(xepa_lp_remove_rows_v1(lp, 0, NULL) == 0);
    assert(xepa_lp_remove_rows_v1(lp, 1, NULL) < 0);
    assert(xepa_lp_remove_rows_v1(lp, 2, lp_rows) < 0);
    assert(xepa_lp_change_row_bounds_v1(lp, 2, 0, 1) < 0);
    assert(xepa_lp_change_row_bounds_v1(lp, 1, 1, 1) == 0);
    assert(xepa_lp_solve_v1(lp, &r) == 0 && fabs(r.objective - 9) < 1e-8);
    assert(xepa_lp_remove_rows_v1(lp, 1, lp_rows) == 0);
    assert(xepa_lp_solve_v1(lp, &r) == 0 && fabs(r.objective - 8) < 1e-8);
    assert(xepa_lp_reload_v1(lp, &q) == 0);
    assert(xepa_lp_solve_v1(lp, &r) == 0 && fabs(r.objective - 5) < 1e-8);
    double changed[] = {2,1};
    q.value = changed;
    assert(xepa_lp_reload_v1(lp, &q) == 1);
    q.value = NULL;
    assert(xepa_lp_reload_v1(lp, &q) < 0);
    assert(xepa_lp_solve_v1(lp, &r) == 0 && fabs(r.objective - 2) < 1e-8);
    q.value = one;
    xepa_lp_destroy_v1(lp);
    q.cost = lo;
    int32_t qp_ptr[] = {0, 1, 3}, qp_index[] = {0, 0, 1};
    double qp_value[] = {2, -1, 2};
    assert(xepa_solve_sparse_qp_v1(&q, 3, qp_ptr, qp_index, qp_value, &r) == 0);
    assert(fabs(r.objective - 4) < 1e-8 && fabs(price[0] - 2) < 1e-8);
    assert(xepa_solve_sparse_qp_v1(&q, 3, qp_ptr, NULL, qp_value, &r) < 0);
    qp_value[1] = 3;
    assert(xepa_solve_sparse_qp_v1(&q, 3, qp_ptr, qp_index, qp_value, &r) < 0);
    double diagonal[] = {1, 3};
    assert(xepa_solve_diagonal_v1(&q, diagonal, &r) == 0);
    assert(fabs(r.objective - 6) < 1e-8 && fabs(price[0] - 3) < 1e-8);
    uint8_t binary[] = {2, 0};
    q.domain = binary;
    q.cost = cost;
    assert(xepa_solve_v1(&q, &r) == 0 && x[0] == 1 && x[1] == 3);
    q.cost = lo;
    uint8_t integer[] = {1, 0};
    q.domain = integer;
    qp_value[1] = -1;
    assert(xepa_solve_sparse_qp_v1(&q, 3, qp_ptr, qp_index, qp_value, &r) < 0);
    assert(xepa_solve_sparse_miqp_v1(&q, 3, qp_ptr, qp_index, qp_value, &r) == 0);
    assert(fabs(r.objective - 4) < 1e-8 && fabs(r.bound - 4) < 1e-8 && isnan(price[0]));
    assert(xepa_solve_diagonal_v1(&q, diagonal, &r) < 0);
    assert(xepa_solve_mixed_diagonal_v1(&q, NULL, &r) < 0);
    assert(xepa_solve_mixed_diagonal_v1(&q, diagonal, &r) == 0);
    assert(x[0] == 3 && fabs(x[1] - 1) < 1e-8 && fabs(r.objective - 6) < 1e-8);
    int seen = 0;
    q.context = &seen;
    q.cost = cost;
    assert(xepa_solve_callback_v1(&q, NULL, &r) < 0);
    assert(xepa_solve_callback_v1(&q, invalid, &r) < 0);
    assert(xepa_solve_callback_v1(&q, separate, &r) == 0);
    assert(seen == 7 && x[0] == 1 && fabs(x[1] - 3) < 1e-8);
    assert(fabs(r.objective - 7) < 1e-8 && fabs(r.bound - 7) < 1e-8);
    assert(isnan(price[0]) && isnan(reduced[0]));
    XepaMipSession *security = NULL;
    assert(xepa_mip_commitment_v1(NULL, &q, &r) < 0);
    assert(xepa_mip_commitment_v1(&security, &q, &r) == 0 && r.objective == 5);
    XepaMipSession *first_round = security;
    assert(first_round && xepa_mip_commitment_v1(&security, NULL, &r) < 0);
    /* A positive sub-nanosecond budget expires during setup. The previous
       point still passes this model, but its old proof cannot carry over. */
    double saved_seconds = q.seconds;
    q.seconds = 1e-12;
    assert(xepa_mip_commitment_v1(&security, &q, &r) == 1);
    assert(r.nodes == 0 && r.objective == 5 && r.bound == -INFINITY);
    q.seconds = saved_seconds;
    assert(xepa_mip_commitment_v1(&security, &q, &r) == 0 && r.bound == 5);
    assert(first_round == security);
    assert(xepa_mip_price_commitment_v1(security, &r) == 0 && fabs(r.objective - 5) < 1e-8);
    assert(isfinite(price[0]) && isfinite(reduced[0]));
    assert(xepa_mip_price_commitment_v1(security, &r) == 0 && r.iterations == 0);
    xepa_mip_destroy_v1(security);
    XepaMipSession *mip = xepa_mip_create_v1(&q);
    assert(mip && xepa_mip_solve_v1(mip, &r) == 0 && r.objective == 5);
    assert(xepa_mip_change_bounds_v1(mip, 1, 1, 4) == 0);
    assert(xepa_mip_solve_v1(mip, &r) == 0 && r.nodes == 0);
    assert(xepa_mip_add_rows_v1(mip, 1, 1, added, index, one, lo, one) == 0);
    assert(xepa_mip_solve_v1(mip, &r) == 0 && r.objective == 7);
    assert(xepa_mip_change_coeff_v1(mip, 1, 0, 0.5) == 0);
    assert(xepa_mip_change_cost_v1(mip, 2, 2) < 0);
    assert(xepa_mip_solve_v1(mip, &r) == 0 && r.objective == 6);
    assert(xepa_mip_change_cost_v1(mip, 0, 3) == 0);
    assert(xepa_mip_solve_v1(mip, &r) == 0 && r.objective == 8);
    size_t mip_rows[] = {1, 1};
    assert(xepa_mip_remove_rows_v1(mip, 0, NULL) == 0);
    assert(xepa_mip_remove_rows_v1(mip, 1, NULL) < 0);
    assert(xepa_mip_remove_rows_v1(mip, 2, mip_rows) < 0);
    assert(xepa_mip_change_row_bounds_v1(mip, 2, 0, 1) < 0);
    assert(xepa_mip_change_row_bounds_v1(mip, 1, 1, 1) == 0);
    assert(xepa_mip_solve_v1(mip, &r) == 0 && fabs(r.objective - 10) < 1e-8);
    assert(xepa_mip_remove_rows_v1(mip, 1, mip_rows) == 0);
    assert(xepa_mip_solve_v1(mip, &r) == 0 && fabs(r.objective - 8) < 1e-8);
    xepa_mip_destroy_v1(mip);
    q.domain = NULL;
    assert(!xepa_mip_create_v1(&q));
    index[0] = -1;
    assert(xepa_solve_v1(&q, &r) < 0);
    assert(!xepa_lp_create_v1(&q));
    return 0;
}
