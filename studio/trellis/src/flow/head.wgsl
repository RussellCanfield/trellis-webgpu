// One flow attention head, two adjacent elements per lane. The learned
// gamma is [12,128]. The 64 rotation pairs are shared by all heads.
@group(0) @binding(0) var<storage, read_write> data: array<vec2f>;
@group(0) @binding(1) var<storage, read> gamma: array<vec2f>;
@group(0) @binding(2) var<storage, read> phases: array<vec2f>;
var<workgroup> norm: array<f32,64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    let channel = group.y * 64u + lane;
    let index = group.x * STRIDE + OFFSET + channel;
    let v = data[index];
    norm[lane] = dot(v, v);
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride >>= 1u) {
        if (lane < stride) { norm[lane] += norm[lane + stride]; }
        workgroupBarrier();
    }
    let r = v * (sqrt(128.0) / max(sqrt(norm[0]), 1e-12)) * gamma[channel];
    let cs = phases[group.x * 64u + lane];
    data[index] = r * cs.x + vec2f(-r.y, r.x) * cs.y;
}
