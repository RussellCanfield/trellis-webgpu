@group(0) @binding(0) var<storage,read_write> x:array<f32>;
@group(0) @binding(1) var<storage,read> pos:array<f32>;
@group(0) @binding(2) var<storage,read> neg:array<f32>;
@group(0) @binding(3) var<storage,read> coeff:array<f32>;
@group(0) @binding(4) var<storage,read> ratio:array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid:vec3u) {
    let i=gid.x;
    if (i>=arrayLength(&x)) {return;}
    let cfg=coeff[3]*pos[i] + (1.0-coeff[3])*neg[i];
    let a=coeff[1] * x[i];
    let x0=a - coeff[2]*cfg;
    let rescaled=mix(x0, x0*ratio[0], coeff[4]);
    let v=(a-rescaled)/coeff[2];
    x[i]-=coeff[0]*v;
}
