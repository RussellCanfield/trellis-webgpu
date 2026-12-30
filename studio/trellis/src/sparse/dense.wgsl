@group(0) @binding(0) var<storage,read_write> nbr:array<u32>;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid:vec3u){
    let i=gid.x;
    if(i>=G*G*G*27u){return;}
    let row=i/27u;
    let k=i%27u;
    let a=vec3u(row/(G*G),row/G%G,row%G);
    let p=a+vec3u(k/9u,k/3u%3u,k%3u)-vec3u(1);
    nbr[i]=select(0xffffffffu,(p.x*G+p.y)*G+p.z,all(p<vec3u(G)));
}
