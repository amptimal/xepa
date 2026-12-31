#include <metal_stdlib>
using namespace metal;
inline uint hash32(uint v){
    v^=v>>16; v*=0x7feb352du; v^=v>>15; v*=0x846ca68bu; return v^(v>>16);
}
inline float violation(float v,float l,float h){return max(0.f,max(l-v,v-h));}
// Initialize batched trajectory activities A[path * m + i] = (A_csr * X[path])[i]
// completely on GPU so the Primal Swarm never roundtrips activities through CPU.
kernel void jump_init_act(
    device const uint* rptr [[buffer(0)]],
    device const uint* rcol [[buffer(1)]],
    device const float* rval [[buffer(2)]],
    device const float* X [[buffer(3)]],
    device float* A [[buffer(4)]],
    constant uint* q [[buffer(5)]],
    uint id [[thread_position_in_grid]]) {
    uint n = q[0], m = q[1], b = q[2];
    if (id >= m * b) return;
    uint path = id / m;
    uint row = id % m;
    device const float* x = X + n * path;
    float sum = 0.f;
    for (uint k = rptr[row]; k < rptr[row + 1]; ++k)
        sum = fma(rval[k], x[rcol[k]], sum);
    A[id] = sum;
}

// One threadgroup owns the complete state of each trajectory. Uses hardware
// simd_max argmax reduction, 128-thread parallel column scatter, rotating scan
// window across full n, and emits per-trajectory total violation on GPU.
kernel void jump(device const uint* ptr [[buffer(0)]],device const uint* row [[buffer(1)]],
 device const float* val [[buffer(2)]],device const float4* cols [[buffer(3)]],
 device const float4* rows [[buffer(4)]],device float* X [[buffer(5)]],
 device float* A [[buffer(6)]],device uint* T [[buffer(7)]],
 device float* viol_out [[buffer(8)]],
 constant uint* q [[buffer(9)]],uint lane [[thread_index_in_threadgroup]],
 uint path [[threadgroup_position_in_grid]],
 uint simd_lane [[thread_index_in_simdgroup]],
 uint simd_id [[simdgroup_index_in_threadgroup]],
 uint simd_groups [[simdgroups_per_threadgroup]]){
    uint n=q[0],m=q[1];
    device float *x=X+n*path,*a=A+m*path;
    device uint *tabu=T+n*path;
    threadgroup float tg_score[32],tg_move[32];
    threadgroup uint tg_col[32];
    threadgroup float win_move;
    threadgroup uint win_col;
    threadgroup float win_score;
    float penalty=path%4==0?0.f:(path%4==1?0.001f:(path%4==2?0.03f:0.15f));
    uint scan_len=min(n,8192u);
    for(uint step=q[2];step<q[2]+q[3];step++){
        float best=-INFINITY,delta=0;
        uint win=n;
        uint base=hash32(step*1021+path*131)%n;
        for(uint k=lane;k<scan_len;k+=128){
            uint j=(base+k)%n;
            if(tabu[j]>step) continue;
            float4 c=cols[j];
            float old=x[j];
            float d=-sign(c.z);
            float worst=0;
            for(uint t=ptr[j];t<ptr[j+1];t++){
                uint i=row[t];float4 r=rows[i];
                float e=clamp(a[i],r.x,r.y)-a[i];
                float w=abs(e)*r.z;
                if(w>worst && val[t]!=0){d=e/val[t];worst=w;}
            }
            if(c.w>0)d=copysign(ceil(abs(d)),d);
            d=clamp(old+d,c.x,c.y)-old;
            if(!isfinite(d)||d==0)continue;
            float gain=0;
            for(uint t=ptr[j];t<ptr[j+1];t++){
                uint i=row[t];float4 r=rows[i];
                gain+=r.z*(violation(a[i],r.x,r.y)-violation(fma(val[t],d,a[i]),r.x,r.y));
            }
            float merit=gain-penalty*clamp(d*c.z,-4.f,4.f);
            if(merit>best){best=merit;win=j;delta=d;}
        }
        // Hardware simd_max argmax reduction inside each 32-thread simdgroup.
        float smax=simd_max(best);
        bool is_win=(best==smax);
        uint wcol=simd_min(is_win?win:n);
        float wmov=simd_max((is_win && win==wcol)?delta:-INFINITY);
        if(simd_lane==0){
            tg_score[simd_id]=smax;
            tg_col[simd_id]=wcol;
            tg_move[simd_id]=wmov;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(lane==0){
            float bs=-INFINITY,bm=0.f;
            uint bc=n;
            for(uint s=0;s<simd_groups;++s){
                if(tg_score[s]>bs || (tg_score[s]==bs && tg_col[s]<bc)){
                    bs=tg_score[s];bc=tg_col[s];bm=tg_move[s];
                }
            }
            win_score=bs;win_col=bc;win_move=bm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(win_col<n && (win_score>=0 || path%4!=0)){
            uint j=win_col;
            float mv=win_move;
            if(lane==0){
                x[j]+=mv;
                tabu[j]=step+3+path%9;
            }
            // 128-thread parallel column scatter into trajectory activity vector.
            for(uint t=ptr[j]+lane;t<ptr[j+1];t+=128){
                a[row[t]]=fma(val[t],mv,a[row[t]]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup|mem_flags::mem_device);
    }
    // Emit per-trajectory total scaled violation on GPU (eliminates CPU O(b*m) readback).
    float vsum=0.f;
    for(uint i=lane;i<m;i+=128){
        float4 r=rows[i];
        vsum+=violation(a[i],r.x,r.y)*r.z;
    }
    vsum=simd_sum(vsum);
    if(simd_lane==0) tg_score[simd_id]=vsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(lane==0){
        float tot=0.f;
        for(uint s=0;s<simd_groups;++s) tot+=tg_score[s];
        viol_out[path]=tot;
    }
}

// Reflected PDHG with a Halpern anchor. Components are adjacent across
// the batch. Each dispatch is an independent set of component updates.
kernel void primal(device const uint* p [[buffer(0)]],device const uint* i [[buffer(1)]],
 device const float* v [[buffer(2)]],device const float4* spec [[buffer(3)]],
 device const float* anchor [[buffer(4)]],device float* x [[buffer(5)]],
 device const float* y [[buffer(6)]],device float* reflection [[buffer(7)]],
 device float* proj [[buffer(8)]],device float* diff [[buffer(9)]],
 device const float* products [[buffer(10)]],constant uint* q [[buffer(11)]], uint id [[thread_position_in_grid]]){
 uint b=q[0],j=id/b,l=id%b;
 float4 c=spec[id];
 float sum=0.f;
 if(p[j+1]-p[j]>64)sum=products[id];else for(uint k=p[j];k<p[j+1];k++)sum=fma(v[k],y[i[k]*b+l],sum);
 float prev=x[id];
 float z=clamp(fma(c.w/as_type<float>(q[2]),sum-c.z,prev),c.x,c.y);
 float r=2*z-prev;
 reflection[id]=r;proj[id]=z;diff[id]=z-prev;
 x[id]=mix(r,anchor[id],as_type<float>(q[1]));
}
kernel void dual(device const uint* p [[buffer(0)]],device const uint* j [[buffer(1)]],
 device const float* v [[buffer(2)]],device const float4* spec [[buffer(3)]],
 device const float* anchor [[buffer(4)]],device float* y [[buffer(5)]],
 device const float* reflection [[buffer(6)]],device float* proj [[buffer(7)]],
 device float* diff [[buffer(8)]],device const float* products [[buffer(9)]],constant uint* q [[buffer(10)]],uint id [[thread_position_in_grid]]){
 uint b=q[0],i=id/b,l=id%b;
 float4 h=spec[i];
 float sum=0.f;
 if(p[i+1]-p[i]>64)sum=products[id];else for(uint k=p[i];k<p[i+1];k++)sum=fma(v[k],reflection[j[k]*b+l],sum);
 float prev=y[id],s=h.z*as_type<float>(q[2]);
 // Equivalent to y + s (projection(Axbar-y/s)-Axbar).
 float z=max(0.f,fma(s,h.x-sum,prev))+min(0.f,fma(s,h.y-sum,prev));
 proj[id]=z;diff[id]=z-prev;
 y[id]=mix(2*z-prev,anchor[id],as_type<float>(q[1]));
}

// A single dense linking row can otherwise serialize an entire dispatch.
// Uses hardware simd_sum reduction on Apple Silicon (1 threadgroup barrier instead of 7).
kernel void wide(device const uint* p [[buffer(0)]],device const uint* idx [[buffer(1)]],
 device const float* v [[buffer(2)]],device const uint* list [[buffer(3)]],
 device const float* x [[buffer(4)]],device float* products [[buffer(5)]],
 constant uint* q [[buffer(6)]],uint lane [[thread_index_in_threadgroup]],
 uint group [[threadgroup_position_in_grid]],
 uint simd_lane [[thread_index_in_simdgroup]],
 uint simd_id [[simdgroup_index_in_threadgroup]],
 uint simd_groups [[simdgroups_per_threadgroup]]){
 uint b=q[0],i=list[group/b],l=group%b;
 float sum=0;
 for(uint k=p[i]+lane;k<p[i+1];k+=128)sum=fma(v[k],x[idx[k]*b+l],sum);
 sum=simd_sum(sum);
 threadgroup float part[32];
 if(simd_lane==0)part[simd_id]=sum;
 threadgroup_barrier(mem_flags::mem_threadgroup);
 if(lane==0){
    float tot=0;
    for(uint s=0;s<simd_groups;++s)tot+=part[s];
    products[i*b+l]=tot;
 }
}

// GPU-priced column sifting: computes conservative lower bound on reduced cost
// `rc[j] = c[j] - sum_k a_kj * y[row[k]]` minus an fp32 rounding safety margin
// `1e-5 * (|c[j]| + sum_k |a_kj * y[row[k]]|)` so exact f64 verification never
// misses a negative-reduced-cost entering column.
kernel void price_cols(
    device const uint* ptr [[buffer(0)]],
    device const uint* row [[buffer(1)]],
    device const float* val [[buffer(2)]],
    device const float* cost [[buffer(3)]],
    device const float* y [[buffer(4)]],
    device float* rc_lb [[buffer(5)]],
    constant uint* q [[buffer(6)]],
    uint id [[thread_position_in_grid]]) {
    if (id >= q[0]) return;
    uint start = ptr[id], end = ptr[id + 1];
    if (end - start > 64) return;
    float sum = 0.f;
    float mag = abs(cost[id]);
    for (uint k = start; k < end; ++k) {
        float prod = val[k] * y[row[k]];
        sum += prod;
        mag += abs(prod);
    }
    float err = max(1e-5f, float((end - start) + 4u) * 2.5e-7f) * mag;
    rc_lb[id] = (cost[id] - sum) - err;
}

kernel void price_cols_wide(
    device const uint* ptr [[buffer(0)]],
    device const uint* row [[buffer(1)]],
    device const float* val [[buffer(2)]],
    device const float* cost [[buffer(3)]],
    device const float* y [[buffer(4)]],
    device const uint* list [[buffer(5)]],
    device float* rc_lb [[buffer(6)]],
    constant uint* q [[buffer(7)]],
    uint lane [[thread_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]) {
    uint j = list[group];
    float sum = 0.f;
    float mag = 0.f;
    for (uint k = ptr[j] + lane; k < ptr[j + 1]; k += 128) {
        float prod = val[k] * y[row[k]];
        sum += prod;
        mag += abs(prod);
    }
    sum = simd_sum(sum);
    mag = simd_sum(mag);
    threadgroup float psum[32];
    threadgroup float pmag[32];
    if (simd_lane == 0) { psum[simd_id] = sum; pmag[simd_id] = mag; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        float ts = 0.f, tm = abs(cost[j]);
        for (uint s = 0; s < simd_groups; ++s) { ts += psum[s]; tm += pmag[s]; }
        float err = max(1e-5f, float((ptr[j + 1] - ptr[j]) + 4u) * 2.5e-7f) * tm;
        rc_lb[j] = (cost[j] - ts) - err;
    }
}

// The projected displacements are fp32 even for compensated iterates.
// Only their product is used for step control. Never use it as a bound.
kernel void step_interaction(device const uint* p [[buffer(0)]],
    device const uint* j [[buffer(1)]], device const float* a [[buffer(2)]],
    device const float* dx [[buffer(3)]], device const float* dy [[buffer(4)]],
    device float* out [[buffer(5)]], constant uint* q [[buffer(6)]],
    uint row [[thread_position_in_grid]]) {
    float v=0;
    for(uint k=p[row]; k<p[row+1]; ++k)
        v=fma(a[q[0]*k],dx[j[k]],v);
    out[row]=v*dy[row];
}

// GPU-side vector copy for zero-CPU-stall Halpern restarts (copies `src` -> `dst1` and `dst2`).
kernel void restart_copy(
    device const float* src [[buffer(0)]],
    device float* dst1 [[buffer(1)]],
    device float* dst2 [[buffer(2)]],
    constant uint* q [[buffer(3)]],
    uint id [[thread_position_in_grid]]) {
    if (id < q[0]) {
        float v = src[id];
        dst1[id] = v;
        dst2[id] = v;
    }
}
