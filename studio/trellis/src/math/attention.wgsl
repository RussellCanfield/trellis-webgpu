// Online scaled dot product attention, one row per LANES invocations. Only a small
// key/value tile lives in shared memory. The running numerator and denominator
// are rescaled whenever the row maximum increases, before adding each tile.
@group(0) @binding(0) var<storage, read> q: array<vec4f>;
@group(0) @binding(1) var<storage, read> kv: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> out: array<vec4f>;

const TILE = 16u;
const PART = D4 / LANES;
var<workgroup> keys: array<vec4f, TILE * D4>;
var<workgroup> values: array<vec4f, TILE * D4>;

fn flash(block: vec3u, lane: u32) {
    let row = (block.x * WG + lane) / LANES;
    let channel = lane % LANES;
    let head = block.y;
    let qbase = min(row, ROWS - 1u) * Q_STRIDE + Q_OFFSET + head * D4;
    var query: array<vec4f, PART>;
    var acc: array<vec4f, PART>;
    for (var i = 0u; i < PART; i++) {
        query[i] = q[qbase+i*LANES+channel] * SCALE;
    }
    var max_score = -3.4e38f;
    var denom = 0.0;
    for (var start = 0u; start < N_KEYS; start += TILE) {
        for (var t = lane; t < TILE * D4; t += WG) {
            let key = min(start + t / D4, N_KEYS - 1u);
            let addr = key * KV_STRIDE + head * D4 + t % D4;
            keys[t] = kv[addr + K_OFFSET];
            values[t] = kv[addr + V_OFFSET];
        }
        workgroupBarrier();
        for (var j = 0u; j < TILE; j += 4u) {
            var scores = vec4f(0);
            for (var i = 0u; i < PART; i++) {
                let k = j * D4 + i * LANES + channel;
                let a = mat4x4f(keys[k], keys[k+D4], keys[k+2u*D4], keys[k+3u*D4]);
                scores += transpose(a) * query[i];
            }
            scores = sum_scores(scores);
            let valid = start + j + vec4u(0u, 1u, 2u, 3u) < vec4u(N_KEYS);
            scores = select(vec4f(-3.4e38f), scores, valid);
            let next = max(max_score, max(max(scores.x, scores.y), max(scores.z, scores.w)));
            let correction = exp2(max_score - next);
            let p = exp2(scores - next);
            max_score = next;
            denom = denom * correction + dot(p, vec4f(1));
            for (var i = 0u; i < PART; i++) {
                let k = j * D4 + i * LANES + channel;
                let v = mat4x4f(values[k], values[k+D4], values[k+2u*D4], values[k+3u*D4]);
                acc[i] = acc[i] * correction + v * p;
            }
        }
        workgroupBarrier();
    }
    if (row < ROWS) {
        for (var i = 0u; i < PART; i++) {
            out[(row * HEADS + head) * D4 + i*LANES+channel] = acc[i] / denom;
        }
    }
}
