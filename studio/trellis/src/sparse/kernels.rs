use crate::{Gpu, Tensor, Weights};

pub(super) fn dispatch(groups: usize) -> [usize; 3] {
    [groups.min(65535), groups.div_ceil(65535), 1]
}

pub(super) fn norm(
    gpu: &Gpu,
    w: &Weights,
    x: &Tensor,
    c: usize,
    affine: Option<&str>,
    eps: f32,
    silu: bool,
) -> Tensor {
    let n = x.len / c;
    let y = gpu.alloc(x.len);
    let mut inputs = vec![x, &y];
    let lanes = (c / 4).min(64);
    let mut code = format!("const N={n}u; const C={c}u; const LANES={lanes}u; const EPS={eps};\n");
    if let Some(name) = affine {
        inputs.push(w.get(&format!("{name}.weight")));
        inputs.push(w.get(&format!("{name}.bias")));
        code.push_str(
            "
          @group(0) @binding(2) var<storage,read> gamma:array<vec4f>;
          @group(0) @binding(3) var<storage,read> beta:array<vec4f>;
          fn post(x:vec4f,j:u32)->vec4f {let z=x*gamma[j]+beta[j];",
        );
    } else {
        code.push_str("fn post(x:vec4f,j:u32)->vec4f {let z=x;");
    }
    code.push_str(if silu {
        "return z/(vec4f(1)+exp(-z));}"
    } else {
        "return z;}"
    });
    code.push_str(include_str!("norm.wgsl"));
    gpu.run(&code, &inputs, dispatch(n));
    y
}

// Torch Conv3d is [Co,Ci,X,Y,Z]. Align it with the sparse checkpoints'
// contiguous [Co,X,Y,Z,Ci] layout. Only one layer's unpacked weights are live.
fn permute(gpu: &Gpu, w: &Tensor, ci: usize) -> Tensor {
    let out = gpu.alloc(w.len);
    let fetch = if w.dtype == "F16" {
        "@group(0) @binding(0) var<storage,read> src:array<u32>;
         fn read_one(i:u32)->f32{return unpack2x16float(src[i/2u])[i%2u];}"
    } else {
        "@group(0) @binding(0) var<storage,read> src:array<f32>;
         fn read_one(i:u32)->f32{return src[i];}"
    };
    let code = format!(
        "{fetch}
        @group(0) @binding(1) var<storage,read_write> dst:array<f32>;
        @compute @workgroup_size(128)
        fn main(@builtin(global_invocation_id) gid:vec3u) {{
            let i=gid.x+gid.y*8388480u;
            if(i>={len}u){{return;}}
            let m=i/{ci}u;
            dst[i]=read_one(((m/27u)*{ci}u+i%{ci}u)*27u+m%27u);
        }}",
        len = w.len
    );
    gpu.run(&code, &[w, &out], dispatch(w.len.div_ceil(128)));
    out
}

// Dense occupancy head: one logit per voxel. Avoid a mostly empty GEMM tile.
fn logits(gpu: &Gpu, x: &Tensor, nbr: &Tensor, w: &Tensor, b: &Tensor, y: &Tensor) {
    gpu.run(
        "
      @group(0) @binding(0) var<storage,read> src:array<vec4f>;
      @group(0) @binding(1) var<storage,read> nbr:array<u32>;
      @group(0) @binding(2) var<storage,read> w:array<vec4f>;
      @group(0) @binding(3) var<storage,read> bias:array<f32>;
      @group(0) @binding(4) var<storage,read_write> dst:array<f32>;
      @compute @workgroup_size(128)
      fn main(@builtin(global_invocation_id) gid:vec3u) {
        let row=gid.x;
        var a=vec4f(0);
        for(var k=0u;k<27u;k++) {
            let v=nbr[row*27u+k];
            if(v!=0xffffffffu) {
                for(var j=0u;j<8u;j++){a+=w[k*8u+j]*src[v*8u+j];}
            }
        }
        dst[row]=dot(a,vec4f(1))+bias[0];
      }",
        &[x, nbr, w, b, y],
        dispatch(y.len / 128),
    );
}

pub(super) enum Output<'a> {
    Plain,
    // [n, 8*Cout] -> [m, Cout] without materializing inactive children.
    Subdivide(&'a Tensor, usize),
}

pub(super) fn conv(
    gpu: &Gpu,
    w: &Weights,
    x: &Tensor,
    nbr: &Tensor,
    name: &str,
    mode: Output,
) -> Tensor {
    let raw = w.get(&format!("{name}.weight"));
    let b = w.get(&format!("{name}.bias"));
    let co = raw.shape[0];
    let ci = raw.len / (co * 27);
    let n = x.len / ci;
    let permuted = (raw.shape[1] == ci).then(|| permute(gpu, raw, ci));
    let wt = permuted.as_ref().unwrap_or(raw);
    let len = match mode {
        Output::Plain => n * co,
        Output::Subdivide(_, m) => m * (co / 8),
    };
    let y = gpu.alloc(len);
    if co == 1 {
        logits(gpu, x, nbr, wt, b, &y);
    } else {
        assert_eq!(co % 32, 0);
        let mut code = format!("const CI={ci}u;const CO={co}u;const TK={}u;\n", ci.min(32));
        code.push_str(if wt.dtype=="F16" {
           "@group(0) @binding(2) var<storage,read> weights:array<vec2u>;
            fn read_w(i:u32)->vec4f{let p=weights[i];return vec4f(unpack2x16float(p.x),unpack2x16float(p.y));}"
        } else {
           "@group(0) @binding(2) var<storage,read> weights:array<vec4f>;
            fn read_w(i:u32)->vec4f{return weights[i];}"
        });
        code.push_str(include_str!("conv.wgsl"));
        code.push_str(match mode {
            Output::Plain => "fn store_row(r:u32,c:u32,v:vec4f){dst[r*(CO/4u)+c]=v;}",
            Output::Subdivide(..) => {
                "
            @group(0) @binding(6) var<storage,read> inverse:array<u32>;
            fn store_row(r:u32,c:u32,v:vec4f){
                let width=CO/32u;
                let child=inverse[r*8u+c/width];
                if(child!=0xffffffffu){dst[child*width+c%width]=v;}
            }"
            }
        });
        // Bound dispatch duration. Compute the MAC limit in u64 even in WASM32.
        let chunk = ((1u64 << 35) / (27 * ci * co) as u64 / 32).max(1) as usize * 32;
        for start in (0..n).step_by(chunk) {
            let params = gpu.upload_u32(&[start as u32, n as u32]);
            let mut entries = vec![x, nbr, wt, b, &y, &params];
            if let Output::Subdivide(table, _) = mode {
                entries.push(table);
            }
            gpu.run(
                &code,
                &entries,
                [co / 32, (n - start).min(chunk).div_ceil(32), 1],
            );
            gpu.submit();
            gpu.free(&params);
        }
    }
    if let Some(t) = permuted {
        gpu.free(&t);
    }
    y
}

pub(super) fn residual(gpu: &Gpu, x: &Tensor, y: &Tensor, slots: Option<(&Tensor, usize, usize)>) {
    let mut entries = vec![x, y];
    let mut code = String::from(
        "
        @group(0) @binding(0) var<storage,read> x:array<f32>;
        @group(0) @binding(1) var<storage,read_write> y:array<f32>;",
    );
    if let Some((s, ci, co)) = slots {
        entries.push(s);
        let short = ci / 8;
        let repeat = co / short;
        code.push_str(&format!(
            "
          @group(0) @binding(2) var<storage,read> slots:array<u32>;
          fn skip_at(i:u32)->u32{{return slots[i/{co}u]*{short}u+(i%{co}u)/{repeat}u;}}"
        ));
    } else {
        code.push_str("fn skip_at(i:u32)->u32{return i;}");
    }
    code.push_str(&format!(
        "
        @compute @workgroup_size(128)
        fn main(@builtin(global_invocation_id) gid:vec3u){{
            let i=gid.x+gid.y*8388480u;
            if(i<{}u){{y[i]+=x[skip_at(i)];}}
        }}",
        y.len
    ));
    gpu.run(&code, &entries, dispatch(y.len.div_ceil(128)));
}
