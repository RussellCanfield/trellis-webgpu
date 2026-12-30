use crate::math::{linear, Act};
use crate::{Gpu, Tensor, Weights};

/// Scratch buffers belong to one invocation of the encoder or sampler. The
/// output tensor is allocated separately and survives this workspace.
pub(super) struct Scratch<'a> {
    gpu: &'a Gpu,
    owned: Vec<Tensor>,
}

impl<'a> Scratch<'a> {
    pub fn new(gpu: &'a Gpu) -> Self {
        Self {
            gpu,
            owned: Vec::new(),
        }
    }

    pub fn alloc(&mut self, count: usize) -> Tensor {
        let t = self.gpu.alloc(count);
        self.owned.push(t.clone());
        t
    }

    pub fn upload(&mut self, data: &[f32]) -> Tensor {
        let t = self.gpu.upload(data);
        self.owned.push(t.clone());
        t
    }
}

impl Drop for Scratch<'_> {
    fn drop(&mut self) {
        for t in &self.owned {
            self.gpu.free(t);
        }
    }
}

pub(super) fn project(
    g: &Gpu,
    w: &Weights,
    name: &str,
    x: &Tensor,
    y: &Tensor,
    n: usize,
    act: Act,
) {
    let weights = w.get(&format!("{name}.weight"));
    let bias = w.get(&format!("{name}.bias"));
    let cols = bias.len;
    let k = weights.len / cols;
    debug_assert!(x.len >= n * k && y.len >= n * cols);
    linear(g, x, weights, Some(bias), y, n, k, cols, act);
}

pub(super) enum Norm<'a> {
    Plain,
    Affine(&'a Tensor, &'a Tensor),
    Adaptive(&'a Tensor, usize),
}

pub(super) fn normalize(g: &Gpu, x: &Tensor, y: &Tensor, n: usize, c: usize, mode: Norm) {
    debug_assert!(c == 1024 || c == 1536);
    let mut bindings = vec![x, y];
    let affine = match mode {
        Norm::Plain => "fn affine(x:vec4f, i:u32) -> vec4f {return x;}".to_owned(),
        Norm::Affine(gamma, beta) => {
            bindings.extend([gamma, beta]);
            "@group(0) @binding(2) var<storage,read> gamma:array<vec4f>;
             @group(0) @binding(3) var<storage,read> beta:array<vec4f>;
             fn affine(x:vec4f, i:u32) -> vec4f {return x * gamma[i] + beta[i];}"
                .to_owned()
        }
        Norm::Adaptive(params, shift) => {
            bindings.push(params);
            format!(
                "@group(0) @binding(2) var<storage,read> params:array<vec4f>;
                fn affine(x:vec4f, i:u32) -> vec4f {{
                    let j = i + {shift}u * WIDTH;
                    return x * (1.0 + params[j + WIDTH]) + params[j];
                }}"
            )
        }
    };
    let eps = if c == 1024 || bindings.len() == 2 {
        "1e-5"
    } else {
        "1e-6"
    };
    let code = format!(
        "const WIDTH={}u; const EPS={eps};\n{affine}\n{}",
        c / 4,
        include_str!("norm.wgsl")
    );
    g.run(&code, &bindings, [n, 1, 1]);
}

/// Apply layer scale (DINO) or the current adaptive gate (flow) to the residual.
pub(super) fn residual(
    g: &Gpu,
    x: &Tensor,
    delta: &Tensor,
    n: usize,
    c: usize,
    gate: Option<(&Tensor, usize)>,
) {
    let mut inputs = vec![x, delta];
    let (declaration, scale) = match gate {
        None => ("", String::new()),
        Some((t, off)) => {
            inputs.push(t);
            (
                "@group(0) @binding(2) var<storage,read> gate:array<vec4f>;",
                format!(" * gate[i.x + {}u]", off * c / 4),
            )
        }
    };
    let code = format!(
        "@group(0) @binding(0) var<storage,read_write> x:array<vec4f>;
        @group(0) @binding(1) var<storage,read> delta:array<vec4f>;
        {declaration}
        @compute @workgroup_size(128)
        fn main(@builtin(global_invocation_id) i:vec3u) {{
            let j = i.y * {}u + i.x;
            x[j] += delta[j]{scale};
        }}",
        c / 4
    );
    g.run(&code, &inputs, [c / 512, n, 1]);
}
