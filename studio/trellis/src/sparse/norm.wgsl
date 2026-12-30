// Two-pass channel LayerNorm. Use a workgroup per voxel and keep the
// activation in registers through the reduction when possible.
@group(0) @binding(0) var<storage,read> src:array<vec4f>;
@group(0) @binding(1) var<storage,read_write> dst:array<vec4f>;
var<workgroup> partial:array<f32,LANES>;

fn reduce(i:u32,x:f32)->f32 {
    partial[i]=x;
    workgroupBarrier();
    for(var s=LANES/2u;s>0u;s>>=1u) {
        if(i<s) { partial[i]+=partial[i+s]; }
        workgroupBarrier();
    }
    let total=partial[0];
    workgroupBarrier();
    return total;
}

@compute @workgroup_size(LANES)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) i:u32) {
    let row=g.x+g.y*65535u;
    if(row>=N){return;}
    let base=row*(C/4u);
    var sum=vec4f(0);
    for(var j=i;j<C/4u;j+=LANES){sum+=src[base+j];}
    let mean=reduce(i,dot(sum,vec4f(1)))/f32(C);
    var squares=vec4f(0);
    for(var j=i;j<C/4u;j+=LANES){
        let d=src[base+j]-mean;
        squares+=d*d;
    }
    let scale=inverseSqrt(reduce(i,dot(squares,vec4f(1)))/f32(C)+EPS);
    for(var j=i;j<C/4u;j+=LANES){
        let x=(src[base+j]-mean)*scale;
        dst[base+j]=post(x,j);
    }
}
