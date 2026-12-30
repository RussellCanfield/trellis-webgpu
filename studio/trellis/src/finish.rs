//! Surface reconstruction, topology-preserving reduction and PBR baking.
mod atlas;
mod repair;
pub(crate) use atlas::bake;
pub(crate) type Repair<'a> = repair::Repair<'a>;
pub(crate) type V = [f32; 3];
pub(crate) type Tri = [u32; 3];

pub(crate) fn normals(p: &[V], f: &[Tri]) -> Vec<V> {
    let mut out = vec![[0.; 3]; p.len()];
    for &t in f {
        let n = normal(p, t);
        for i in t {
            add(&mut out[i as usize], n, 1.);
        }
    }
    for n in &mut out {
        *n = unit(*n);
    }
    out
}
fn dot(a: V, b: V) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn add(a: &mut V, b: V, w: f32) {
    for k in 0..3 {
        a[k] += b[k] * w;
    }
}
fn unit(v: V) -> V {
    let l = dot(v, v).sqrt().max(1e-18);
    v.map(|x| x / l)
}
fn normal(p: &[V], t: Tri) -> V {
    let [a, b, c] = t.map(|i| p[i as usize]);
    let [x, y, z] = sub(b, a);
    let [u, v, w] = sub(c, a);
    [y * w - z * v, z * u - x * w, x * v - y * u]
}

// Bilateral approximation of the upstream normal filter. Average the
// local planes with area weighting and suppress contributions across a
// crease. Move along the filtered normals, preserving tangential detail.
fn denoise(p: &mut [V], f: &[Tri]) {
    let mut vertex = vec![[0.; 3]; p.len()];
    let mut update = vertex.clone();
    let mut weight = vec![0.0_f32; p.len()];
    for _ in 0..4 {
        vertex.fill([0.; 3]);
        update.fill([0.; 3]);
        weight.fill(0.);
        for &t in f {
            let n = normal(p, t);
            for i in t {
                add(&mut vertex[i as usize], n, 1.);
            }
        }
        vertex.iter_mut().for_each(|n| *n = unit(*n));
        for &t in f {
            let mut center = [0.; 3];
            let n = unit(normal(p, t));
            let mut sum = n;
            for i in t {
                let u = vertex[i as usize];
                let s = dot(u, n).max(0.);
                add(&mut sum, u, 2. * s * s * s * s);
                add(&mut center, p[i as usize], 1. / 3.);
            }
            let filtered = unit(sum);
            for i in t.map(|i| i as usize) {
                add(&mut update[i], filtered, dot(filtered, sub(center, p[i])));
                weight[i] += 1.;
            }
        }
        for i in 0..p.len() {
            add(&mut p[i], update[i], 1.5 / weight[i].max(1.));
        }
    }
}
