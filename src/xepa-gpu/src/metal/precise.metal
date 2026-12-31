// Compensated arithmetic needs safe math, explicit FMA and no reassociation.
// Values are normalized high/low pairs. Open endpoints are never multiplied.
inline float2 pair_sum(float a, float b) {
    float s = a + b;
    float v = s - a;
    return float2(s, (a - (s - v)) + (b - v));
}
inline float2 pair_add(float2 a, float2 b) {
    float2 s = pair_sum(a.x, b.x);
    return pair_sum(s.x, s.y + (a.y + b.y));
}
inline float2 pair_mul(float2 a, float2 b) {
    float p = a.x * b.x;
    float e = fma(a.x, b.x, -p);
    return pair_sum(p, e + fma(a.x, b.y, a.y * b.x));
}
inline float2 pair_mul_f32(float a, float2 b) {
    float p = a * b.x;
    float e = fma(a, b.x, -p);
    return pair_sum(p, e + a * b.y);
}
inline bool pair_less(float2 a, float2 b) {
    return a.x < b.x || (a.x == b.x && a.y < b.y);
}
inline float2 anchored(float2 r, float2 anchor, constant uint* q) {
    float2 w(as_type<float>(q[1]), as_type<float>(q[3]));
    return pair_add(r, pair_mul(w, pair_add(anchor, -r)));
}
inline float2 pair_dot(device const uint* ptr, device const uint* idx,
                       device const float2* v, device const float2* x,
                       device const float2* products, uint id) {
    if (ptr[id+1] - ptr[id] > 64) return products[id];
    float2 sum(0);
    for (uint k = ptr[id]; k < ptr[id+1]; ++k)
        sum = pair_add(sum, pair_mul(v[k], x[idx[k]]));
    return sum;
}
inline float2 pair_dot_mixed(device const uint* ptr, device const uint* idx,
                             device const float* v, device const float2* x,
                             device const float2* products, uint id) {
    if (ptr[id+1] - ptr[id] > 64) return products[id];
    float2 sum(0);
    for (uint k = ptr[id]; k < ptr[id+1]; ++k)
        sum = pair_add(sum, pair_mul_f32(v[k], x[idx[k]]));
    return sum;
}
inline float2 simd_pair_sum(float2 sum) {
    for (ushort off = 16; off > 0; off >>= 1) {
        float2 other(simd_shuffle_down(sum.x, off), simd_shuffle_down(sum.y, off));
        sum = pair_add(sum, other);
    }
    return sum;
}
kernel void primal_pair(
    device const uint* p [[buffer(0)]], device const uint* i [[buffer(1)]],
    device const float2* v [[buffer(2)]], device const float2* spec [[buffer(3)]],
    device const float2* anchor [[buffer(4)]], device float2* x [[buffer(5)]],
    device const float2* y [[buffer(6)]], device float2* reflection [[buffer(7)]],
    device float2* proj [[buffer(8)]], device float* diff [[buffer(9)]],
    device const float2* products [[buffer(10)]], constant uint* q [[buffer(11)]],
    uint id [[thread_position_in_grid]]) {
    device const float2* c = spec + 4 * id;
    float2 sum = pair_dot(p, i, v, y, products, id);
    float2 step(c[3].x / as_type<float>(q[2]), 0);
    float2 prev = x[id];
    float2 z = pair_add(prev, pair_mul(step, pair_add(sum, -c[2])));
    if (pair_less(z, c[0])) z = c[0];
    if (pair_less(c[1], z)) z = c[1];
    float2 delta = pair_add(z, -prev);
    float2 r = pair_add(z, delta);
    reflection[id] = r;
    proj[id] = z;
    diff[id] = delta.x;
    x[id] = anchored(r, anchor[id], q);
}
kernel void dual_pair(
    device const uint* p [[buffer(0)]], device const uint* j [[buffer(1)]],
    device const float2* v [[buffer(2)]], device const float2* spec [[buffer(3)]],
    device const float2* anchor [[buffer(4)]], device float2* y [[buffer(5)]],
    device const float2* reflection [[buffer(6)]], device float2* proj [[buffer(7)]],
    device float* diff [[buffer(8)]], device const float2* products [[buffer(9)]],
    constant uint* q [[buffer(10)]], uint id [[thread_position_in_grid]]) {
    device const float2* h = spec + 4 * id;
    float2 sum = pair_dot(p, j, v, reflection, products, id);
    float2 step(h[2].x * as_type<float>(q[2]), 0);
    float2 prev = y[id], z(0);
    if (isfinite(h[0].x)) {
        float2 low = pair_add(prev, pair_mul(step, pair_add(h[0], -sum)));
        if (low.x > 0) z = low;
    }
    if (isfinite(h[1].x)) {
        float2 high = pair_add(prev, pair_mul(step, pair_add(h[1], -sum)));
        if (high.x < 0) z = high;
    }
    float2 delta = pair_add(z, -prev);
    proj[id] = z;
    diff[id] = delta.x;
    y[id] = anchored(pair_add(z, delta), anchor[id], q);
}
kernel void wide_pair(
    device const uint* p [[buffer(0)]], device const uint* idx [[buffer(1)]],
    device const float2* v [[buffer(2)]], device const uint* list [[buffer(3)]],
    device const float2* x [[buffer(4)]], device float2* products [[buffer(5)]],
    constant uint* q [[buffer(6)]], uint lane [[thread_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]) {
    uint i = list[group];
    float2 sum(0);
    for (uint k = p[i] + lane; k < p[i+1]; k += 128)
        sum = pair_add(sum, pair_mul(v[k], x[idx[k]]));
    sum = simd_pair_sum(sum);
    threadgroup float2 part[32];
    if (simd_lane == 0) part[simd_id] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        float2 tot(0);
        for (uint s = 0; s < simd_groups; ++s) tot = pair_add(tot, part[s]);
        products[i] = tot;
    }
}

// Exact-fp32 matrix + float2 Dekker-compensated accumulator kernels.
// Halves matrix bandwidth (8 B/nnz vs 12 B/nnz) with zero precision loss
// when all scaled matrix entries are bit-exact in IEEE 754 binary32.
kernel void primal_mixed(
    device const uint* p [[buffer(0)]], device const uint* i [[buffer(1)]],
    device const float* v [[buffer(2)]], device const float2* spec [[buffer(3)]],
    device const float2* anchor [[buffer(4)]], device float2* x [[buffer(5)]],
    device const float2* y [[buffer(6)]], device float2* reflection [[buffer(7)]],
    device float2* proj [[buffer(8)]], device float* diff [[buffer(9)]],
    device const float2* products [[buffer(10)]], constant uint* q [[buffer(11)]],
    uint id [[thread_position_in_grid]]) {
    device const float2* c = spec + 4 * id;
    float2 sum = pair_dot_mixed(p, i, v, y, products, id);
    float2 step(c[3].x / as_type<float>(q[2]), 0);
    float2 prev = x[id];
    float2 z = pair_add(prev, pair_mul(step, pair_add(sum, -c[2])));
    if (pair_less(z, c[0])) z = c[0];
    if (pair_less(c[1], z)) z = c[1];
    float2 delta = pair_add(z, -prev);
    float2 r = pair_add(z, delta);
    reflection[id] = r;
    proj[id] = z;
    diff[id] = delta.x;
    x[id] = anchored(r, anchor[id], q);
}
kernel void dual_mixed(
    device const uint* p [[buffer(0)]], device const uint* j [[buffer(1)]],
    device const float* v [[buffer(2)]], device const float2* spec [[buffer(3)]],
    device const float2* anchor [[buffer(4)]], device float2* y [[buffer(5)]],
    device const float2* reflection [[buffer(6)]], device float2* proj [[buffer(7)]],
    device float* diff [[buffer(8)]], device const float2* products [[buffer(9)]],
    constant uint* q [[buffer(10)]], uint id [[thread_position_in_grid]]) {
    device const float2* h = spec + 4 * id;
    float2 sum = pair_dot_mixed(p, j, v, reflection, products, id);
    float2 step(h[2].x * as_type<float>(q[2]), 0);
    float2 prev = y[id], z(0);
    if (isfinite(h[0].x)) {
        float2 low = pair_add(prev, pair_mul(step, pair_add(h[0], -sum)));
        if (low.x > 0) z = low;
    }
    if (isfinite(h[1].x)) {
        float2 high = pair_add(prev, pair_mul(step, pair_add(h[1], -sum)));
        if (high.x < 0) z = high;
    }
    float2 delta = pair_add(z, -prev);
    proj[id] = z;
    diff[id] = delta.x;
    y[id] = anchored(pair_add(z, delta), anchor[id], q);
}
kernel void wide_mixed(
    device const uint* p [[buffer(0)]], device const uint* idx [[buffer(1)]],
    device const float* v [[buffer(2)]], device const uint* list [[buffer(3)]],
    device const float2* x [[buffer(4)]], device float2* products [[buffer(5)]],
    constant uint* q [[buffer(6)]], uint lane [[thread_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]) {
    uint i = list[group];
    float2 sum(0);
    for (uint k = p[i] + lane; k < p[i+1]; k += 128)
        sum = pair_add(sum, pair_mul_f32(v[k], x[idx[k]]));
    sum = simd_pair_sum(sum);
    threadgroup float2 part[32];
    if (simd_lane == 0) part[simd_id] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        float2 tot(0);
        for (uint s = 0; s < simd_groups; ++s) tot = pair_add(tot, part[s]);
        products[i] = tot;
    }
}

// Compute the KKT summaries for one axis of a single LP. Work in the
// scaled minimization coordinates, undoing scaling for the two infinity
// norms. The objective and complementarity share a common scale.
// Each threadgroup emits six numbers instead of reading back all iterates.
inline float2 kkt_value(device const float* v, uint i, bool paired) {
    return paired ? float2(v[2*i], v[2*i+1]) : float2(v[i], 0);
}
kernel void kkt_axis(
    device const uint* ptr [[buffer(0)]], device const uint* idx [[buffer(1)]],
    device const float* val [[buffer(2)]], device const float* spec [[buffer(3)]],
    device const float* x [[buffer(4)]], device const float* y [[buffer(5)]],
    device const float* wide_products [[buffer(6)]], device const float* scale [[buffer(7)]],
    device const float* delta [[buffer(8)]], device float* output [[buffer(9)]],
    constant uint* q [[buffer(10)]], uint id [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint local_id [[thread_index_in_threadgroup]],
    uint groups [[simdgroups_per_threadgroup]]) {
    bool row = q[1] != 0;
    uint mode = q[2]; // 0 = f32, 1 = full float2, 2 = exact-f32 matrix + float2 iterates
    bool paired = mode != 0;
    bool mat_paired = mode == 1;
    float4 sums(0);
    float2 peaks(0);
    if (id < q[0]) {
        device const float* vector = row ? x : y;
        float2 dotv(0);
        if (ptr[id+1] - ptr[id] > 64) {
            dotv = kkt_value(wide_products, id, paired);
        } else if (mat_paired) {
            for (uint k = ptr[id]; k < ptr[id+1]; ++k)
                dotv = pair_add(dotv, pair_mul(kkt_value(val,k,true), kkt_value(vector,idx[k],true)));
        } else if (paired) {
            for (uint k = ptr[id]; k < ptr[id+1]; ++k)
                dotv = pair_add(dotv, pair_mul_f32(val[k], kkt_value(vector,idx[k],true)));
        } else {
            for (uint k = ptr[id]; k < ptr[id+1]; ++k)
                dotv.x = fma(val[k], vector[idx[k]], dotv.x);
        }
        float2 cost = kkt_value(spec, 4*id+2, paired);
        float2 v = row ? dotv : kkt_value(x,id,paired);
        float2 price = row ? kkt_value(y,id,paired) : pair_add(cost,-dotv);
        float2 lo = kkt_value(spec, 4*id, paired);
        float2 hi = kkt_value(spec, 4*id+1, paired);
        float l = isfinite(lo.x) ? pair_add(lo,-v).x : 0.f;
        float h = isfinite(hi.x) ? pair_add(v,-hi).x : 0.f;
        float2 bound = price.x >= 0 ? lo : hi;
        bool finite = isfinite(bound.x);
        float distance = finite ? pair_add(v,-bound).x : v.x;
        float factor = row ? 1.f/scale[id] : scale[id];
        peaks.x = max(0.f,max(l,h))*factor;
        peaks.y = finite ? 0.f : abs(price.x)/factor;
        sums = float4(row ? 0.f : cost.x*v.x, finite ? bound.x*price.x : 0.f,
                      abs(distance*price.x),delta[id]*delta[id]);
        if (!isfinite(v.x) || !isfinite(price.x) || !all(isfinite(sums))) peaks.x = INFINITY;
    }
    threadgroup float4 part[128];
    threadgroup float2 peak[128];
    sums = simd_sum(sums);
    peaks = simd_max(peaks);
    if (lane == 0) { part[simd] = sums; peak[simd] = peaks; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (local_id == 0) {
        float4 s(0);
        float2 p(0);
        for (uint i=0; i<groups; ++i) { s += part[i]; p = max(p,peak[i]); }
        uint base = 6*group;
        output[base] = s.x; output[base+1] = s.y; output[base+2] = s.z;
        output[base+3] = s.w; output[base+4] = p.x; output[base+5] = p.y;
    }
}
