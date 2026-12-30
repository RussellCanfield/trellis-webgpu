//! TRELLIS.2-4B image conditioning. Equivalent to Trellis2ImagePrep.cs,
//! retaining Pillow's two 8-bit resize passes and half-even crop bounds.
use anyhow::{ensure, Result};
use std::f32::consts::PI;

const SIDE: usize = 512;

fn lanczos(x: f32) -> f32 {
    if x == 0.0 {
        return 1.0;
    }
    if x.abs() >= 3.0 {
        return 0.0;
    }
    let p = PI * x;
    (p.sin() / p) * ((p / 3.0).sin() / (p / 3.0))
}

fn taps(n: usize) -> Vec<Vec<(usize, f32)>> {
    let scale = n as f32 / SIDE as f32;
    let width = scale.max(1.0);
    (0..SIDE)
        .map(|i| {
            let c = (i as f32 + 0.5) * scale;
            let start = (c - 3.0 * width + 0.5) as usize;
            let end = n.min((c + 3.0 * width + 0.5) as usize);
            let mut weights: Vec<_> = (start..end)
                .map(|j| (j, lanczos((j as f32 - c + 0.5) / width)))
                .collect();
            let sum: f32 = weights.iter().map(|&(_, w)| w).sum();
            for (_, weight) in &mut weights {
                *weight /= sum;
            }
            weights
        })
        .collect()
}

pub fn prepare(rgba: &[u8], w: usize, h: usize) -> Result<Vec<f32>> {
    ensure!(
        (1..=4096).contains(&w) && (1..=4096).contains(&h) && rgba.len() == w * h * 4,
        "Invalid image dimensions"
    );
    let (mut l, mut t, mut r, mut b) = (w, h, 0, 0);
    for (i, p) in rgba.chunks_exact(4).enumerate() {
        if p[3] > 204 {
            l = l.min(i % w);
            r = r.max(i % w);
            t = t.min(i / w);
            b = b.max(i / w);
        }
    }
    ensure!(
        r > l && b > t,
        "No clear subject. Try a transparent PNG or turn off background removal."
    );
    let radius = ((r - l).max(b - t) / 2) as f32;
    ensure!(radius >= 1.0, "The foreground is too small.");
    let size = radius as usize * 2;
    let ox = ((l + r) as f32 * 0.5 - radius).round_ties_even() as isize;
    let oy = ((t + b) as f32 * 0.5 - radius).round_ties_even() as isize;
    let weights = taps(size);
    let mut horizontal = vec![[0u8; 3]; size * SIDE];
    for j in 0..size {
        let y = (j as isize + oy) as usize;
        if y >= h {
            continue;
        }
        for (i, taps) in weights.iter().enumerate() {
            let mut sum = [0.0f32; 3];
            for &(k, weight) in taps {
                let x = (k as isize + ox) as usize;
                if x >= w {
                    continue;
                }
                let p = 4 * (y * w + x);
                let alpha = rgba[p + 3] as f32 / 255.0;
                for c in 0..3 {
                    sum[c] += weight * (rgba[p + c] as f32 / 255.0 * alpha * 255.0).floor();
                }
            }
            horizontal[j * SIDE + i] = sum.map(|v| v.round() as u8);
        }
    }
    let mut out = vec![0.0f32; SIDE * SIDE * 3];
    for (y, taps) in weights.iter().enumerate() {
        for x in 0..SIDE {
            for c in 0..3 {
                let mut value = 0.0;
                for &(k, a) in taps {
                    value += a * horizontal[k * SIDE + x][c] as f32;
                }
                out[c * SIDE * SIDE + y * SIDE + x] = ((value.round() as u8) as f32 / 255.0
                    - [0.485, 0.456, 0.406][c])
                    / [0.229, 0.224, 0.225][c];
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_invisible_and_bad_sizes() {
        assert!(prepare(&[0; 400], 10, 10).is_err());
        assert!(prepare(&[0; 4], 2, 2).is_err());
    }
    #[test]
    fn normalizes_rgb_in_chw_order() {
        let result = prepare(&[255, 0, 0, 255].repeat(100), 10, 10).unwrap();
        for (n, expected) in [0.515 / 0.229, -0.456 / 0.224, -0.406 / 0.225]
            .iter()
            .enumerate()
        {
            assert!(result[n * SIDE * SIDE..(n + 1) * SIDE * SIDE]
                .iter()
                .all(|v| (*v - expected).abs() < 1e-5));
        }
    }
}
