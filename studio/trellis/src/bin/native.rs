//! Reproduce the dense Scout benchmark using a local wgpu device.
use anyhow::{ensure, Result};
use serde_json::json;
use std::{fs::File, io::Write, time::Instant};

fn png_map(bytes: &[u8]) -> Result<Vec<u8>> {
    let mut data = Vec::new();
    let mut enc = png::Encoder::new(&mut data, 2048, 2048);
    enc.set_color(png::ColorType::Rgba);
    enc.write_header()?.write_image_data(bytes)?;
    Ok(data)
}
fn main() -> Result<()> {
    let start = Instant::now();
    let args: Vec<_> = std::env::args().collect();
    ensure!(
        args.len() == 3,
        "Usage: trellis-native input.png output.glb"
    );
    let mut reader = png::Decoder::new(File::open(&args[1])?).read_info()?;
    ensure!(reader.output_buffer_size() <= 2048 * 2048 * 4);
    let mut pixels = vec![0; reader.output_buffer_size()];
    let info = reader.next_frame(&mut pixels)?;
    ensure!(
        info.color_type == png::ColorType::Rgba && info.bit_depth == png::BitDepth::Eight,
        "Use an RGBA8 cutout"
    );
    let mut model = pollster::block_on(trellis_webgpu::native(
        &pixels,
        info.width as usize,
        info.height as usize,
    ))?;
    let vertices = model.positions();
    let indices = model.indices();
    let n = vertices.len() / 3;
    eprintln!(
        "{} vertices, {} faces, {:?}",
        n,
        indices.len() / 3,
        start.elapsed()
    );
    let mut min = [f32::MAX; 3];
    let mut max = [f32::MIN; 3];
    for v in vertices.chunks_exact(3) {
        for i in 0..3 {
            min[i] = min[i].min(v[i]);
            max[i] = max[i].max(v[i]);
        }
    }
    let mut bin = vec![];
    let mut views = vec![];
    let mut push = |data: &[u8]| {
        views.push(json!({"buffer":0,"byteOffset":bin.len(),"byteLength":data.len()}));
        bin.extend_from_slice(data);
        bin.resize(bin.len().next_multiple_of(4), 0);
    };
    push(bytemuck::cast_slice(&vertices));
    push(bytemuck::cast_slice(&model.normals()));
    push(bytemuck::cast_slice(&model.uv()));
    push(bytemuck::cast_slice(&indices));
    push(&png_map(&model.base_color())?);
    push(&png_map(&model.metallic_roughness())?);
    let mut header = serde_json::to_vec(&json!({
    "asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],
    "meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2},"indices":3,"material":0}]}],
    "accessors":[{"bufferView":0,"componentType":5126,"type":"VEC3","count":n,"min":min,"max":max},
    {"bufferView":1,"componentType":5126,"type":"VEC3","count":n},
    {"bufferView":2,"componentType":5126,"type":"VEC2","count":n},
    {"bufferView":3,"componentType":5125,"type":"SCALAR","count":indices.len()}],
    "materials":[{"doubleSided":true,"pbrMetallicRoughness":{"baseColorTexture":{"index":0},"metallicRoughnessTexture":{"index":1}}}],
    "textures":[{"source":0},{"source":1}],"images":[{"bufferView":4,"mimeType":"image/png"},{"bufferView":5,"mimeType":"image/png"}],
    "bufferViews":views,"buffers":[{"byteLength":bin.len()}]
    }))?;
    header.resize(header.len().next_multiple_of(4), b' ');
    let mut out = File::create(&args[2])?;
    out.write_all(b"glTF\x02\0\0\0")?;
    out.write_all(&((28 + header.len() + bin.len()) as u32).to_le_bytes())?;
    for (tag, data) in [(b"JSON", header), (b"BIN\0", bin)] {
        out.write_all(&(data.len() as u32).to_le_bytes())?;
        out.write_all(tag)?;
        out.write_all(&data)?;
    }
    eprintln!("Total {:?}", start.elapsed());
    Ok(())
}
