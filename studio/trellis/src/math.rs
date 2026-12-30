//! Dense projections and attention shared by DINOv3, the flow transformers,
//! and the sparse decoder. Activations, reductions, and nonlinearities use f32.
use crate::{Gpu, Tensor};

#[derive(Clone, Copy)]
pub enum Act {
    None,
    Silu,
    Gelu,
    GeluTanh,
}

impl Act {
    fn wgsl(self) -> &'static str {
        match self {
            Act::None => "return v;",
            Act::Silu => "return v / (1.0 + exp(-v));",
            // sigmoid(2x) = (1+tanh(x))/2. This also avoids NaNs from
            // overflow in Metal implementations of tanh on large logits.
            Act::GeluTanh => {
                "return v / (1.0 + exp(-1.5957691216 * v * (1.0 + 0.044715 * v * v)));"
            }
            // Abramowitz & Stegun 7.1.26 for erf(x/sqrt(2)). DINO uses
            // erf-based GELU while the flow MLP uses the tanh variant.
            Act::Gelu => {
                "
                let t = 1.0 / (1.0 + 0.231641888 * abs(v));
                let p = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
                            - 0.284496736) * t + 0.254829592) * t;
                return 0.5 * v * (1.0 + sign(v) * (1.0 - p * exp(-0.5 * v * v)));"
            }
        }
    }
}

/// x[rows, k] times the transpose of weight[c, k]. Both kernels decode
/// weights four at a time directly from their packed storage buffers.
#[allow(clippy::too_many_arguments)]
pub fn linear(
    gpu: &Gpu,
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    out: &Tensor,
    rows: usize,
    k: usize,
    c: usize,
    act: Act,
) {
    linear_into(gpu, x, weight, bias, out, rows, k, c, act, Store::Replace);
}

// The tiled kernel can write directly to the hidden state. Each output
// element belongs to exactly one invocation, including partial tiles.
pub(crate) enum Store<'a> {
    Replace,
    Add,
    Gated(&'a Tensor, usize),
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn linear_into(
    gpu: &Gpu,
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    out: &Tensor,
    rows: usize,
    k: usize,
    c: usize,
    act: Act,
    store: Store<'_>,
) {
    assert!(k > 0 && k.is_multiple_of(4) && c > 0);
    assert!(x.len >= rows * k && weight.len >= c * k && out.len >= rows * c);
    if rows == 0 {
        return;
    }
    let (kind, read) = match weight.dtype.as_str() {
        "F32" => ("vec4f", "return w[i];"),
        "BF16" => ("vec2u", "let p = w[i];
            return bitcast<vec4f>(vec4u(p.x << 16u, p.x & 0xffff0000u, p.y << 16u, p.y & 0xffff0000u));"),
        "F16" => ("vec2u", "let p = w[i]; return vec4f(unpack2x16float(p.x), unpack2x16float(p.y));"),
        // One u32 per four signed values, followed by two BF16 maxima per
        // word. Eight adjacent lanes in a tile share the same maximum.
        "Q8" => {
            assert!(k.is_multiple_of(32) && weight.len == c * k);
            ("u32", "let pair = w[C * K4 + (i >> 4u)];
                let max_bits = select(pair << 16u, pair & 0xffff0000u, (i & 8u) != 0u);
                return unpack4x8snorm(w[i]) * bitcast<f32>(max_bits);")
        }
        other => panic!("unsupported linear weight {other}"),
    };
    // Residual projections use the vec4 epilogue even for a single
    // occupied cell. Only the ordinary projection supports scalar tails.
    let narrow = (rows == 1 && matches!(store, Store::Replace)) || c < 16 || !c.is_multiple_of(4);
    let (ty, get_bias, kernel, grid) = if narrow {
        let groups = (rows * c).div_ceil(64);
        (
            "f32",
            "bias1",
            include_str!("math/narrow.wgsl"),
            [groups.min(65535), groups.div_ceil(65535), 1],
        )
    } else {
        (
            "vec4f",
            "bias4",
            include_str!("math/linear.wgsl"),
            [c.div_ceil(64), rows.div_ceil(64), 1],
        )
    };
    let mut bindings = vec![x, weight, out];
    let bias_code = if let Some(b) = bias {
        assert!(b.len >= c && b.dtype == "F32");
        bindings.push(b);
        format!(
            "@group(0) @binding(3) var<storage, read> bias: array<{ty}>;
                 fn {get_bias}(i: u32) -> {ty} {{ return bias[i]; }}"
        )
    } else {
        format!("fn {get_bias}(i: u32) -> {ty} {{ return {ty}(0); }}")
    };
    let store_code = if narrow {
        assert!(matches!(store, Store::Replace));
        String::new()
    } else {
        let (decl, body) = match store {
            Store::Replace => (String::new(), "y[j] = v;".to_owned()),
            Store::Add => (String::new(), "y[j] += v;".to_owned()),
            Store::Gated(gate, slot) => {
                assert!(gate.len >= (slot + 1) * c);
                let binding = bindings.len();
                bindings.push(gate);
                (
                    format!("@group(0) @binding({binding}) var<storage,read> gate:array<vec4f>;"),
                    format!("y[j] += v * gate[col + {}u];", slot * c / 4),
                )
            }
        };
        format!("{decl} fn write_output(j:u32,col:u32,v:vec4f){{ {body} }}")
    };
    let code = format!(
        "
        const ROWS = {rows}u;
        const C = {c}u;
        const K4 = {}u;
        @group(0) @binding(0) var<storage, read> x: array<vec4f>;
        @group(0) @binding(1) var<storage, read> w: array<{kind}>;
        @group(0) @binding(2) var<storage, read_write> y: array<{ty}>;
        fn read_weight(i: u32) -> vec4f {{ {read} }}
        fn activate(v: vec4f) -> vec4f {{ {} }}
        {bias_code}
        {store_code}
        {kernel}",
        k / 4,
        act.wgsl()
    );
    gpu.run(&code, &bindings, grid);
}

/// Token-major, unmasked attention. Offsets and strides are in scalar elements.
/// Both superposed [Q|K|V] and split Q + [K|V] layouts are read in place.
#[allow(clippy::too_many_arguments)]
pub fn attention(
    gpu: &Gpu,
    q: &Tensor,
    q_stride: usize,
    q_offset: usize,
    kv: &Tensor,
    kv_stride: usize,
    k_offset: usize,
    v_offset: usize,
    out: &Tensor,
    n: usize,
    m: usize,
    heads: usize,
    d: usize,
) {
    assert!(matches!(d, 64 | 128) && heads > 0 && m > 0);
    if n == 0 {
        return;
    }
    assert!([q_stride, q_offset, kv_stride, k_offset, v_offset]
        .iter()
        .all(|n| n % 4 == 0));
    assert!(q.len >= (n - 1) * q_stride + q_offset + heads * d);
    assert!(kv.len >= (m - 1) * kv_stride + k_offset.max(v_offset) + heads * d);
    assert!(out.len >= n * heads * d);
    // Keep 32 query elements and 32 accumulators per lane. Use the real
    // subgroup IDs, since WGSL does not require lanes to follow local indices.
    let (entry, lanes, group_size) = if gpu.subgroups() {
        (include_str!("math/subgroup.wgsl"), d / 32, 128)
    } else {
        (include_str!("math/portable.wgsl"), 1, 64)
    };
    // Scale before taking the dot product so the entire inner loop uses exp2.
    let scale = std::f32::consts::LOG2_E / (d as f32).sqrt();
    let code = format!(
        "
        {entry}
        const LANES = {lanes}u;
        const WG = {group_size}u;
        const ROWS = {n}u;
        const N_KEYS = {m}u;
        const HEADS = {heads}u;
        const D4 = {}u;
        const Q_STRIDE = {}u;
        const Q_OFFSET = {}u;
        const KV_STRIDE = {}u;
        const K_OFFSET = {}u;
        const V_OFFSET = {}u;
        const SCALE = {scale}f;
        {}",
        d / 4,
        q_stride / 4,
        q_offset / 4,
        kv_stride / 4,
        k_offset / 4,
        v_offset / 4,
        include_str!("math/attention.wgsl")
    );
    gpu.run(
        &code,
        &[q, kv, out],
        [n.div_ceil(group_size / lanes), heads, 1],
    );
}

#[cfg(all(feature = "diagnostics", not(feature = "native")))]
mod diagnostics;
