// Pairwise reduction keeps the accumulation depth small using only f32.
// Sum and sum of squares for x0 from both raw and guided predictions.
@group(0) @binding(0) var<storage,read> x:array<f32>;
@group(0) @binding(1) var<storage,read> pos:array<f32>;
@group(0) @binding(2) var<storage,read> neg:array<f32>;
@group(0) @binding(3) var<storage,read> coeff:array<f32>;
@group(0) @binding(4) var<storage,read_write> partials:array<vec4f>;
var<workgroup> sums:array<vec4f,256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group:vec3u, @builtin(local_invocation_index) lane:u32) {
    var sum = vec4f(0);
    for (var j=group.x*256u+lane; j<arrayLength(&x); j+=65536u) {
        let v = pos[j];
        let guided = coeff[3]*v + (1.0-coeff[3])*neg[j];
        let p = coeff[1]*x[j] - coeff[2]*v;
        let g = coeff[1]*x[j] - coeff[2]*guided;
        sum += vec4f(p,g,p*p,g*g);
    }
    sums[lane] = sum;
    workgroupBarrier();
    for (var stride=128u;stride>0u;stride>>=1u) {
        if (lane<stride) { sums[lane]+=sums[lane+stride]; }
        workgroupBarrier();
    }
    if (lane==0u) {partials[group.x] = sums[0];}
}
