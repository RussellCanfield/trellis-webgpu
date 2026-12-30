// Timestep vectors and narrow latent/output projections, including 6- and
// 7-channel VAE heads. No padding is needed on the output channel axis.
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) block: vec3u, @builtin(local_invocation_index) lane: u32) {
    let idx = (block.y * 65535u + block.x) * 64u + lane;
    if (idx >= ROWS * C) { return; }
    let row = idx / C;
    let col = idx % C;
    var acc = vec4f(0);
    for (var k = 0u; k < K4; k++) {
        acc += x[row*K4+k] * read_weight(col*K4+k);
    }
    y[idx] = activate(vec4f(dot(acc, vec4f(1.0)) + bias1(col))).x;
}
