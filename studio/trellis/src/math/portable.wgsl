fn sum_scores(v: vec4f) -> vec4f {
    return v;
}

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) block: vec3u, @builtin(local_invocation_index) lane: u32) {
    flash(block, lane);
}
