// One 64 × 64 tile per workgroup, staged in strips of 32 input channels.
// A lane holds an 8 × 4 output tile. Shared storage totals 16 KiB.
var<workgroup> a: array<vec4f, 512>;
var<workgroup> b: array<vec4f, 512>;
const FULL_ROWS = ROWS % 64u == 0u;
const FULL_COLS = C % 64u == 0u;
const FULL_K = K4 % 8u == 0u;

fn write_tile(row: u32, col: u32, acc: mat4x4f) {
    if (!FULL_COLS && col >= C / 4u) { return; }
    let shift = bias4(col);
    for (var i = 0u; i < 4u; i++) {
        if (FULL_ROWS || row + i < ROWS) {
            write_output((row + i) * (C / 4u) + col, col, activate(acc[i] + shift));
        }
    }
}

struct Tile {
    upper: mat4x4f,
    lower: mat4x4f,
}

fn accumulate(prev: Tile, i: u32, j: u32) -> Tile {
    let a0 = mat4x4f(a[i], a[i+1u], a[i+2u], a[i+3u]);
    let a1 = mat4x4f(a[i+32u], a[i+33u], a[i+34u], a[i+35u]);
    let w = transpose(mat4x4f(b[j], b[j+1u], b[j+2u], b[j+3u]));
    return Tile(prev.upper + w * a0, prev.lower + w * a1);
}

@compute @workgroup_size(16, 8)
fn main(@builtin(workgroup_id) block: vec3u, @builtin(local_invocation_id) lane: vec3u,
        @builtin(local_invocation_index) tid: u32) {
    let row = block.y * 64u;
    let col = block.x * 64u;
    let r = lane.y * 4u;
    let c = lane.x * 4u;
    var acc: Tile;

    for (var start = 0u; start < K4; start += 8u) {
        let k = start + tid % 8u;
        for (var i = 0u; i < 64u; i += 16u) {
            let j = i + tid / 8u;
            let addr = (tid % 8u) * 64u + j;
            var input = vec4f(0.0);
            var weight = vec4f(0.0);
            if ((FULL_ROWS || row + j < ROWS) && (FULL_K || k < K4)) {
                input = x[(row + j) * K4 + k];
            }
            if ((FULL_COLS || col + j < C) && (FULL_K || k < K4)) {
                weight = read_weight((col + j) * K4 + k);
            }
            a[addr] = input;
            b[addr] = weight;
        }
        workgroupBarrier();
        // Constant offsets allow Metal to schedule adjacent shared reads
        // before the preceding matrix product finishes.
        acc = accumulate(acc, r, c);
        acc = accumulate(acc, r + 64u, c + 64u);
        acc = accumulate(acc, r + 128u, c + 128u);
        acc = accumulate(acc, r + 192u, c + 192u);
        acc = accumulate(acc, r + 256u, c + 256u);
        acc = accumulate(acc, r + 320u, c + 320u);
        acc = accumulate(acc, r + 384u, c + 384u);
        acc = accumulate(acc, r + 448u, c + 448u);
        workgroupBarrier();
    }
    let group_col = block.x * 16u + lane.x;
    write_tile(row + r, group_col, acc.upper);
    write_tile(row + r + 32u, group_col, acc.lower);
}
