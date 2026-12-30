enable subgroups;

fn sum_scores(v: vec4f) -> vec4f {
    let pair = v + subgroupShuffleXor(v, 1u);
    if (LANES == 2u) { return pair; }
    return pair + subgroupShuffleXor(pair, 2u);
}

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) block: vec3u, @builtin(subgroup_invocation_id) lane: u32,
        @builtin(subgroup_id) group: u32, @builtin(subgroup_size) size: u32) {
    flash(block, group * size + lane);
}
