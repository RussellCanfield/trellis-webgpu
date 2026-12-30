//! Tiny deterministic network fragments for browser parity tests. The scalar
//! CPU calculations are independent of WGSL tiling and online normalization.
use super::{attention, linear, linear_into, Act, Store};
use crate::{gpu::Host, Gpu};
use wasm_bindgen::prelude::*;

fn values(len: usize, phase: f32) -> Vec<f32> {
    (0..len)
        .map(|i| (i as f32 * 1.237 + phase).sin() * 2.5)
        .collect()
}

fn activation(x: f64, act: Act) -> f64 {
    match act {
        Act::None => x,
        Act::Silu => x / (1. + (-x).exp()),
        Act::GeluTanh => 0.5 * x * (1. + (0.7978845608 * x * (1. + 0.044715 * x * x)).tanh()),
        Act::Gelu => {
            // Integrate the normal PDF with Simpson's rule for an independent
            // reference for the WGSL erf approximation.
            if x.abs() > 8. {
                return x.max(0.);
            }
            let h = x / 64.;
            let pdf = |t: f64| (-t * t * 0.5).exp() / std::f64::consts::TAU.sqrt();
            let mut integral = pdf(0.) + pdf(x);
            for i in 1..64 {
                integral += pdf(i as f64 * h) * if i % 2 == 0 { 2. } else { 4. };
            }
            x * (0.5 + h * integral / 3.)
        }
    }
}

fn error(actual: f32, expected: f64) -> f32 {
    if !actual.is_finite() || !expected.is_finite() {
        return f32::INFINITY;
    }
    ((actual as f64 - expected).abs() / (1. + expected.abs())) as f32
}

async fn projection(
    gpu: &Gpu,
    dtype: &str,
    n: usize,
    k: usize,
    c: usize,
    act: Act,
    bias: bool,
) -> f32 {
    let x = values(n * k, 1.);
    let b = values(c, 4.);
    let x_gpu = gpu.upload(&x);
    let b_gpu = gpu.upload(&b);
    let output = gpu.alloc(n * c);
    let index = |i: usize| (i + i / 5 + i / 11) % 4;
    let mut w: Vec<f32> = (0..k * c)
        .map(|i| [0.5, -1.25, -0.375, 1.75][index(i)])
        .collect();
    let weight = if dtype == "F32" {
        gpu.upload(&w)
    } else if dtype == "Q8" {
        // Vary the maximum across adjacent blocks and include signed extrema.
        let mut bytes = vec![0u8; w.len()];
        for (block, xs) in w.chunks_exact_mut(32).enumerate() {
            let max = [0.5f32, 1., 0., 2.][block % 4];
            bytes.extend_from_slice(&max.to_le_bytes()[2..]);
            for (j, x) in xs.iter_mut().enumerate() {
                let i = block * 32 + j;
                let q = [-127i8, -4, 63, 127][index(i)];
                bytes[i] = q as u8;
                *x = f32::from(q) * max / 127.;
            }
        }
        let words: Vec<_> = bytes
            .chunks_exact(4)
            .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
            .collect();
        let mut t = gpu.upload_u32(&words);
        t.dtype = dtype.into();
        t.len = w.len();
        t
    } else {
        let packed: Vec<u16> = (0..k * c)
            .map(|i| {
                if dtype == "BF16" {
                    (w[i].to_bits() >> 16) as u16
                } else {
                    [0x3800, 0xbd00, 0xb600, 0x3f00][index(i)]
                }
            })
            .collect();
        let words: Vec<u32> = packed
            .chunks_exact(2)
            .map(|pair| u32::from(pair[0]) | (u32::from(pair[1]) << 16))
            .collect();
        let mut t = gpu.upload_u32(&words);
        t.dtype = dtype.into();
        t.len = w.len();
        t
    };

    linear(
        gpu,
        &x_gpu,
        &weight,
        bias.then_some(&b_gpu),
        &output,
        n,
        k,
        c,
        act,
    );
    let result = gpu.read(&output).await;
    for t in [&x_gpu, &b_gpu, &output, &weight] {
        gpu.free(t);
    }

    let mut worst = 0f32;
    for i in 0..n {
        for j in 0..c {
            let mut v = if bias { b[j] as f64 } else { 0. };
            for l in 0..k {
                v += x[i * k + l] as f64 * w[j * k + l] as f64;
            }
            worst = worst.max(error(result[i * c + j], activation(v, act)));
        }
    }
    worst
}

// Nonzero hidden state, partial tiles, and a modulation table where the
// gate lives in the final slot. Compare both fused stores to x + gate*(Wz+b).
async fn residual(gpu: &Gpu, n: usize, gated: bool) -> f32 {
    let (k, c) = (36, 68);
    let x = values(n * k, 0.7);
    let w = values(c * k, 1.4);
    let b = values(c, 0.2);
    let gate = values(c * 6, 0.5);
    let h = values(n * c, 3.5);
    let buffers = [&x, &w, &b, &gate, &h].map(|v| gpu.upload(v));
    let [input, weight, bias, gates, out] = &buffers;
    let store = if gated {
        Store::Gated(gates, 5)
    } else {
        Store::Add
    };
    linear_into(
        gpu,
        input,
        weight,
        Some(bias),
        out,
        n,
        k,
        c,
        Act::None,
        store,
    );
    let result = gpu.read(out).await;
    for t in &buffers {
        gpu.free(t);
    }
    let mut worst = 0f32;
    for i in 0..n {
        for j in 0..c {
            let mut v = b[j] as f64;
            for l in 0..k {
                v += x[i * k + l] as f64 * w[j * k + l] as f64;
            }
            let scale = if gated { gate[5 * c + j] as f64 } else { 1. };
            worst = worst.max(error(result[i * c + j], h[i * c + j] as f64 + v * scale));
        }
    }
    worst
}

async fn attend(gpu: &Gpu, d: usize, m: usize) -> f32 {
    let n = 67;
    let heads = 2;
    let width = heads * d;
    let (qs, ks, ko) = if n == m {
        (3 * width, 3 * width, width)
    } else {
        (width, 2 * width, 0)
    };
    let queries = values(n * qs, 2.);
    let keys = values(m * ks, 5.);
    let kv = if n == m { &queries } else { &keys };
    let q_gpu = gpu.upload(&queries);
    let kv_gpu = if n == m {
        q_gpu.clone()
    } else {
        gpu.upload(kv)
    };
    let output = gpu.alloc(n * width);
    attention(
        gpu,
        &q_gpu,
        qs,
        0,
        &kv_gpu,
        ks,
        ko,
        ko + width,
        &output,
        n,
        m,
        heads,
        d,
    );
    let result = gpu.read(&output).await;
    gpu.free(&output);
    gpu.free(&q_gpu);
    if n != m {
        gpu.free(&kv_gpu);
    }

    let mut scores = vec![0f64; m];
    let mut worst = 0f32;
    for i in 0..n {
        for h in 0..heads {
            for j in 0..m {
                let mut s = 0.;
                for l in h * d..(h + 1) * d {
                    s += queries[i * qs + l] as f64 * kv[j * ks + ko + l] as f64;
                }
                scores[j] = s / (d as f64).sqrt();
            }
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            for s in &mut scores {
                *s = (*s - max).exp();
            }
            let denom: f64 = scores.iter().sum();
            for l in h * d..(h + 1) * d {
                let mut v = 0.;
                for j in 0..m {
                    v += scores[j] * kv[j * ks + ko + width + l] as f64;
                }
                worst = worst.max(error(result[i * width + l], v / denom));
            }
        }
    }
    worst
}

/// Max relative errors on odd token counts, unaligned K and C tiles, and a
/// masked tail with only one valid key. No checkpoints or image required.
#[wasm_bindgen]
pub async fn validate_math(host: Host) -> Vec<f32> {
    let gpu = Gpu(host);
    vec![
        projection(&gpu, "F32", 69, 20, 68, Act::Gelu, true).await,
        projection(&gpu, "BF16", 69, 96, 84, Act::GeluTanh, true).await,
        projection(&gpu, "F16", 71, 128, 68, Act::Silu, false).await,
        projection(&gpu, "BF16", 1, 256, 128, Act::Silu, true).await,
        projection(&gpu, "F32", 65, 64, 7, Act::None, true).await,
        projection(&gpu, "Q8", 69, 96, 68, Act::GeluTanh, true).await,
        projection(&gpu, "Q8", 1, 64, 128, Act::None, false).await,
        residual(&gpu, 69, false).await,
        residual(&gpu, 69, true).await,
        residual(&gpu, 1, true).await,
        attend(&gpu, 64, 67).await,
        attend(&gpu, 128, 67).await,
        attend(&gpu, 128, 35).await,
        attend(&gpu, 128, 1).await,
    ]
}
