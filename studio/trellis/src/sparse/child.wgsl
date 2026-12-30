// Reuse the parent's adjacency to build the child's table. Each offset
// consists of a parent-cell carry (-1/0/+1) and a three-bit child index.
@group(0) @binding(0) var<storage,read> prev:array<u32>;
@group(0) @binding(1) var<storage,read> slots:array<u32>;
@group(0) @binding(2) var<storage,read> inverse:array<u32>;
@group(0) @binding(3) var<storage,read_write> nbr:array<u32>;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid:vec3u) {
    let i=gid.x+gid.y*(65535u*128u);
    if(i>=N*27u){return;}
    let combined=slots[i/27u];
    let k=i%27u;
    let bits=vec3u(combined,combined>>1u,combined>>2u)&vec3u(1);
    let q=bits+vec3u(k/9u,k/3u%3u,k%3u)+vec3u(1);
    let p=q>>vec3u(1);
    let par=prev[(combined/8u)*27u+(p.x*3u+p.y)*3u+p.z];
    var neighbour=0xffffffffu;
    if(par!=0xffffffffu) {
        let s=(q.x&1u)+((q.y&1u)<<1u)+((q.z&1u)<<2u);
        neighbour=inverse[par*8u+s];
    }
    nbr[i]=neighbour;
}
