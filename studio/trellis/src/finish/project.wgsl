// Select candidate cells for the original-surface projection. Keep ties
// so the worker can resolve shared edges in the original traversal order.
@group(0) @binding(0) var<storage,read> points: array<f32>;
@group(0) @binding(1) var<storage,read> faces: array<u32>;
@group(0) @binding(2) var<storage,read> heads: array<u32>;
@group(0) @binding(3) var<storage,read> links: array<u32>;
@group(0) @binding(4) var<storage,read> queries: array<f32>;
@group(0) @binding(5) var<storage,read_write> hits: array<vec2u>;

fn point(i:u32) -> vec3f {
    return vec3f(points[3u*i],points[3u*i+1u],points[3u*i+2u]);
}

fn segment(a:vec3f,b:vec3f,p:vec3f) -> f32 {
    let e=b-a;
    let v=p-a;
    let d=v-e*clamp(dot(v,e)/max(dot(e,e),1e-20),0.,1.);
    return dot(d,d);
}

fn distance2(a:vec3f,b:vec3f,c:vec3f,p:vec3f) -> f32 {
    let ab=b-a;
    let ac=c-a;
    let v=p-a;
    let u=dot(ab,ab);
    let w=dot(ac,ac);
    let r=dot(ab,ac);
    let s=dot(v,ab);
    let t=dot(v,ac);
    let det=u*w-r*r;
    let x=s*w-t*r;
    let y=t*u-s*r;
    if (det>1e-9 && x>=0. && y>=0. && x+y<=det) {
        let d=(a+ab*(x/det)+ac*(y/det))-p;
        return dot(d,d);
    }
    return min(segment(a,b,p),min(segment(b,c,p),segment(c,a,p)));
}

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id:vec3u) {
    let q=id.x;
    if (q>=arrayLength(&hits)) { return; }
    let p=vec3f(queries[q*3u],queries[q*3u+1u],queries[q*3u+2u]);
    let center=clamp(vec3i(floor(p*0.5)),vec3i(0),vec3i(255));
    var best=16.f;
    var winner=0xffffffffu;
    var mask=0u;
    var tied=false;
    // Squared voxel units. Allow for differences in f32 contraction on
    // different adapters. Ties occur frequently along shared mesh edges.
    const EPS=0.001;
    for (var k=0u; k<27u; k++) {
        let xyz=center+vec3i(vec3u(k/9u,k/3u%3u,k%3u))-vec3i(1);
        if (any(vec3u(xyz)>vec3u(255))) { continue; }
        var i=heads[u32(xyz.x*65536+xyz.y*256+xyz.z)];
        while (i!=0xffffffffu) {
            let a=point(faces[3u*i]);
            let b=point(faces[3u*i+1u]);
            let c=point(faces[3u*i+2u]);
            let delta=max(max(min(a,min(b,c))-p,p-max(a,max(b,c))),vec3f(0));
            if (dot(delta,delta)<=best+EPS) {
                let d=distance2(a,b,c,p);
                if (d<=best+EPS) {
                    if (d<best-EPS) {
                        mask=0u;
                        tied=false;
                    } else {
                        tied=true;
                    }
                    mask |= 1u<<k;
                    if (d<best) { best=d; winner=i; }
                }
            }
            i=links[i];
        }
    }
    hits[q]=vec2u(winner,select(0u,mask,tied));
}
