// Derive all 256 Marching Cubes cases at build time. Each corner's low
// three bits encode x, y, z, respectively. Faces are wound looking out
// from inside the cell. Edges follow the rolling caches in src/finish/repair.rs.
use std::{env, fs, path::Path};

const FACES: [[u8; 4]; 6] = [
    [0, 1, 3, 2],
    [4, 6, 7, 5],
    [0, 4, 5, 1],
    [2, 3, 7, 6],
    [0, 2, 6, 4],
    [1, 5, 7, 3],
];

const EDGES: [[u8; 2]; 12] = [
    [0, 1],
    [2, 3],
    [4, 5],
    [6, 7],
    [0, 2],
    [1, 3],
    [4, 6],
    [5, 7],
    [0, 4],
    [1, 5],
    [2, 6],
    [3, 7],
];

fn edge(a: u8, b: u8) -> usize {
    EDGES
        .iter()
        .position(|e| e.contains(&a) && e.contains(&b))
        .unwrap()
}

// No new diagonal may lie in a shared face. Otherwise adjacent cells can
// produce overlapping triangles in an ambiguous case.
fn triangulate(polygon: &[usize], out: &mut Vec<[usize; 3]>) -> bool {
    if polygon.len() == 3 {
        out.push(polygon.try_into().unwrap());
        return true;
    }
    for (i, &b) in polygon.iter().enumerate() {
        let a = polygon[(i + polygon.len() - 1) % polygon.len()];
        let c = polygon[(i + 1) % polygon.len()];
        if FACES
            .iter()
            .any(|face| EDGES[a].iter().chain(&EDGES[c]).all(|p| face.contains(p)))
        {
            continue;
        }
        let mut rest = polygon.to_vec();
        rest.remove(i);
        if triangulate(&rest, out) {
            out.push([a, b, c]);
            return true;
        }
    }
    false
}

fn case(mask: u8) -> Vec<[usize; 3]> {
    let inside = |p: u8| mask & (1 << p) != 0;
    let mut next = [None; 12];
    for f in FACES {
        for i in 0..4 {
            if inside(f[i]) && !inside(f[(i + 1) % 4]) {
                // On a checkerboard face, connect around each inside
                // corner. Both cells sharing the face make the same choice.
                let mut j = i;
                while inside(f[j]) {
                    j = (j + 3) % 4;
                }
                next[edge(f[i], f[(i + 1) % 4])] = Some(edge(f[j], f[(j + 1) % 4]));
            }
        }
    }
    let mut tris = vec![];
    while let Some(start) = next.iter().position(Option::is_some) {
        let mut current = start;
        let mut polygon = vec![];
        while let Some(end) = next[current].take() {
            polygon.push(current);
            current = end;
        }
        assert_eq!(current, start);
        assert!(triangulate(&polygon, &mut tris));
    }
    tris
}

fn main() {
    let cases = (0..=255)
        .map(|mask| format!("&{:?}", case(mask)))
        .collect::<Vec<_>>();
    let path = Path::new(&env::var("OUT_DIR").unwrap()).join("cases.rs");
    fs::write(
        path,
        format!(
            "static CASES: [&[[usize; 3]]; 256] = [{}];",
            cases.join(",\n")
        ),
    )
    .unwrap();
    println!("cargo:rerun-if-changed=build.rs");
}
