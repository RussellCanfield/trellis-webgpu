@group(0) @binding(0) var<storage,read> partials:array<vec4f>;
@group(0) @binding(1) var<storage,read> x:array<f32>;
@group(0) @binding(2) var<storage,read_write> ratio:array<f32>;
var<workgroup> sums:array<vec4f,256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lane:u32) {
    sums[lane] = partials[lane];
    workgroupBarrier();
    for (var stride=128u;stride>0u;stride>>=1u) {
        if (lane<stride) { sums[lane]+=sums[lane+stride]; }
        workgroupBarrier();
    }
    if (lane==0u) {
        let s=sums[0];
        // The unbiased degree-of-freedom correction cancels in the ratio.
        let v=max(s.zw - s.xy*s.xy / f32(arrayLength(&x)), vec2f(0));
        ratio[0]=select(1.0, sqrt(v.x/max(v.y,1e-20)), v.y > 1e-20);
    }
}
