use serde::Deserialize;

/// Parameters from the published TRELLIS.2 512 pipeline.
#[derive(Deserialize)]
pub(super) struct Pipeline {
    pub args: Config,
}
#[derive(Deserialize)]
pub(super) struct Config {
    pub sparse_structure_sampler: Sampler,
    pub shape_slat_sampler: Sampler,
    pub tex_slat_sampler: Sampler,
    pub shape_slat_normalization: Stats,
    pub tex_slat_normalization: Stats,
}
#[derive(Deserialize)]
pub(super) struct Stats {
    pub mean: [f32; 32],
    pub std: [f32; 32],
}

#[derive(Deserialize)]
pub(super) struct Sampler {
    args: Sigma,
    params: Params,
}
#[derive(Deserialize)]
struct Sigma {
    sigma_min: f32,
}
#[derive(Deserialize)]
struct Params {
    guidance_strength: f32,
    guidance_rescale: f32,
    guidance_interval: [f64; 2],
    rescale_t: f64,
}

pub(super) struct Step {
    pub t1000: f32,
    pub guided: bool,
    pub coefficients: [f32; 5],
}

impl Sampler {
    pub fn steps(&self, count: usize) -> Vec<Step> {
        // Match numpy.linspace in f64. Rounding to f32 before deciding whether
        // t is in the guidance interval can drop the boundary step at 0.6.
        let p = &self.params;
        let scale = p.rescale_t;
        let time = |i: usize| {
            let s = if i == count {
                0.0
            } else {
                1.0 + i as f64 * (-1.0 / count as f64)
            };
            scale * s / (1.0 + (scale - 1.0) * s)
        };
        let sigma = self.args.sigma_min;
        let [lo, hi] = p.guidance_interval;
        (0..count)
            .map(|i| {
                let t = time(i);
                Step {
                    t1000: (1000.0 * t) as f32,
                    guided: p.guidance_strength != 1.0 && lo <= t && t <= hi,
                    coefficients: [
                        (t - time(i + 1)) as f32,
                        1.0 - sigma,
                        sigma + (1.0 - sigma) * t as f32,
                        p.guidance_strength,
                        p.guidance_rescale,
                    ],
                }
            })
            .collect()
    }
}

pub(super) fn embeddings(schedule: &[Step]) -> Vec<f32> {
    let mut all = vec![0.; 256 * schedule.len()];
    for (t, e) in schedule.iter().zip(all.chunks_exact_mut(256)) {
        for j in 0..128 {
            let phase = t.t1000 * (-10000f32.ln() * j as f32 / 128.).exp();
            e[j] = phase.cos();
            e[j + 128] = phase.sin();
        }
    }
    all
}

/// Counter-based noise matching SpawnDev FlowSampler.RandnImpl. Dense
/// structure starts out channel-first, while the DiT always uses token rows.
pub(super) fn noise(seed: u32, stage: u64, n: usize, c: usize) -> Vec<f32> {
    const STEP: u64 = 0x9E3779B97F4A7C15;
    fn mix(mut x: u64) -> u64 {
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
        x ^ (x >> 31)
    }
    let start = u64::from(seed) * 7919 + stage;
    (0..n * c)
        .map(|index| {
            let i = if stage == 1 {
                index % c * n + index / c
            } else {
                index
            };
            let z = mix(start.wrapping_add((i as u64).wrapping_mul(STEP)));
            let w = mix(z.wrapping_add(STEP));
            let u = ((z >> 40) as f32 + 0.5) / 16777216.;
            let v = (w >> 40) as f32 / 16777216.;
            (-2. * u.ln()).sqrt() * (std::f32::consts::TAU * v).cos()
        })
        .collect()
}

/// Interleaved (cos,sin), 21 adjacent pairs per spatial axis and one identity pair.
pub(super) fn phases(coords: &[u32]) -> Vec<f32> {
    let mut table = [[0f32; 42]; 32];
    for (x, row) in table.iter_mut().enumerate() {
        for i in 0..21 {
            let angle = x as f32 / 10000f32.powf(i as f32 / 21.);
            row[2 * i] = angle.cos();
            row[2 * i + 1] = angle.sin();
        }
    }
    let mut result = Vec::with_capacity(coords.len() / 3 * 128);
    for xyz in coords.chunks_exact(3) {
        for &x in xyz {
            result.extend_from_slice(&table[x as usize]);
        }
        result.extend([1., 0.]);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guidance_windows() {
        let cfg: Pipeline = serde_json::from_str(include_str!("../pipeline.json")).unwrap();
        let stages = [
            &cfg.args.sparse_structure_sampler,
            &cfg.args.shape_slat_sampler,
            &cfg.args.tex_slat_sampler,
        ];
        let expected = [10, 9, 0];
        for (stage, count) in stages.into_iter().zip(expected) {
            let schedule = stage.steps(12);
            assert_eq!(schedule[0].t1000, 1000.);
            assert_eq!(schedule.iter().filter(|s| s.guided).count(), count);
            assert!((schedule.iter().map(|s| s.coefficients[0]).sum::<f32>() - 1.).abs() < 1e-6);
            let embeds = embeddings(&schedule);
            for row in embeds.chunks_exact(256) {
                assert!((row.iter().map(|v| v * v).sum::<f32>() - 128.).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn rotary_layout() {
        let rot = phases(&[0, 1, 2, 3, 4, 5]);
        assert_eq!(rot.len(), 256);
        assert_eq!(&rot[..2], &[1., 0.]);
        assert_eq!(&rot[42..44], &[1f32.cos(), 1f32.sin()]);
        assert_eq!(&rot[84..86], &[2f32.cos(), 2f32.sin()]);
        assert_eq!(&rot[126..128], &[1., 0.]);
    }

    #[test]
    fn noise_uses_channels_first_for_structure() {
        let dense = noise(42, 1, 3, 2);
        let original = noise(42, 1, 6, 1);
        assert_eq!(
            dense,
            vec![
                original[0],
                original[3],
                original[1],
                original[4],
                original[2],
                original[5]
            ]
        );
        assert_ne!(dense, noise(42, 2, 3, 2));
        let random = noise(42, 2, 4096, 32);
        assert!(random.iter().sum::<f32>().abs() / (random.len() as f32) < 0.01);
        assert!(
            (random.iter().map(|x| x * x).sum::<f32>() / random.len() as f32 - 1.).abs() < 0.02
        );
    }
}
