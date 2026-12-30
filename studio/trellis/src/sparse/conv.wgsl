// 32x32 output tile, 4x4 per thread. Gather directly from the 27-neighbour
// table so the [voxels,27*Cin] im2col activation never exists in memory.
// WGSL constants CI, CO, TK and read_w are specialized per weight layout.
@group(0) @binding(0) var<storage,read> src:array<vec4f>;
@group(0) @binding(1) var<storage,read> nbr:array<u32>;
@group(0) @binding(3) var<storage,read> bias:array<vec4f>;
@group(0) @binding(4) var<storage,read_write> dst:array<vec4f>;
@group(0) @binding(5) var<storage,read> params:array<u32>;

const V = TK / 4u;
var<workgroup> x_tile:array<vec4f,32u*V>;
var<workgroup> w_tile:array<vec4f,32u*V>;

@compute @workgroup_size(8,8)
fn main(@builtin(workgroup_id) group:vec3u, @builtin(local_invocation_id) id:vec3u,
        @builtin(local_invocation_index) lane:u32) {
    let row0 = group.y * 32u + params[0];
    let col0 = group.x * 32u;
    let row = id.y * 4u;
    let col = id.x * 4u;
    var s0 = vec4f(0);
    var s1 = vec4f(0);
    var s2 = vec4f(0);
    var s3 = vec4f(0);
    for(var tap = 0u; tap < 27u; tap++) {
        for(var k = 0u; k < CI/4u; k+=V) {
            // Every cooperative load reads a contiguous vector of channels.
            for(var j=lane; j<32u*V; j+=64u) {
                let r = j/V;
                let i = k + j%V;
                let ri = min(row0+r, params[1]-1u);
                let v = nbr[ri*27u + tap];
                var a = vec4f(0);
                if(v!=0xffffffffu) { a = src[v*(CI/4u)+i]; }
                x_tile[j] = a;
                w_tile[j] = read_w(((col0+r)*27u + tap)*(CI/4u)+i);
            }
            workgroupBarrier();
            for(var j=0u; j<V; j++) {
                let t = col*V + j;
                let w = mat4x4f(w_tile[t],w_tile[t+V],w_tile[t+2u*V],w_tile[t+3u*V]);
                let p = row*V+j;
                s0 += x_tile[p] * w;
                s1 += x_tile[p+V] * w;
                s2 += x_tile[p+2u*V] * w;
                s3 += x_tile[p+3u*V] * w;
            }
            workgroupBarrier();
        }
    }
    let r = row0 + row;
    let c = (col0 + col)/4u;
    let b = bias[c];
    if(r<params[1]) { store_row(r,c,s0+b); }
    if(r+1u<params[1]) { store_row(r+1u,c,s1+b); }
    if(r+2u<params[1]) { store_row(r+2u,c,s2+b); }
    if(r+3u<params[1]) { store_row(r+3u,c,s3+b); }
}
