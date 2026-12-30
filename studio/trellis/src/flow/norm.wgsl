// A row is exactly 2 (DINO) or 3 (flow) vec4s per lane. Center the
// activations before accumulating variance to preserve small residuals.
@group(0) @binding(0) var<storage, read> source: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> result: array<vec4f>;
var<workgroup> scratch: array<f32,128>;

fn sum_rows(x: f32, lane: u32) -> f32 {
    scratch[lane] = x;
    workgroupBarrier();
    for (var stride = 64u; stride > 0u; stride >>= 1u) {
        if (lane < stride) { scratch[lane] += scratch[lane + stride]; }
        workgroupBarrier();
    }
    let total = scratch[0];
    workgroupBarrier();
    return total;
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    let row = group.x * WIDTH;
    var values: array<vec4f, 3>;
    var sum = 0.0;
    for (var k = 0u; k < WIDTH / 128u; k++) {
        values[k] = source[row + lane + k * 128u];
        sum += dot(values[k], vec4f(1));
    }
    let mean = sum_rows(sum, lane) / f32(WIDTH * 4u);
    var squares = 0.0;
    for (var k = 0u; k < WIDTH / 128u; k++) {
        values[k] -= vec4f(mean);
        squares += dot(values[k], values[k]);
    }
    let scale = inverseSqrt(sum_rows(squares, lane) / f32(WIDTH * 4u) + EPS);
    for (var k = 0u; k < WIDTH / 128u; k++) {
        let col = lane + k * 128u;
        result[row + col] = affine(values[k] * scale, col);
    }
}
