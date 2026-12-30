//! Offline conversion of one verified TRELLIS.2 BF16 flow checkpoint.
//! Keep the I8 matrix and its BF16 block maxima adjacent in SafeTensors
//! so the browser can read both into a single aligned WebGPU allocation.
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Write},
};

#[derive(Deserialize, Serialize)]
struct Tensor {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

fn pack(src: &[u8]) -> Vec<u8> {
    let n = src.len() / 2;
    let mut packed = vec![0; n + n / 16];
    let (values, maxima) = packed.split_at_mut(n);
    for (i, block) in src.chunks_exact(64).enumerate() {
        // Positive BF16 bit patterns are ordered by magnitude.
        let mut bits = [0u16; 32];
        let mut max = 0;
        for (v, pair) in bits.iter_mut().zip(block.chunks_exact(2)) {
            *v = u16::from_le_bytes([pair[0], pair[1]]);
            max = max.max(*v & 0x7fff);
        }
        if max == 0 {
            continue;
        }
        maxima[i * 2..i * 2 + 2].copy_from_slice(&max.to_le_bytes());
        let bf = |x: u16| f32::from_bits(u32::from(x) << 16);
        let scale = 127.0 / bf(max);
        for (dst, x) in values[i * 32..].iter_mut().zip(bits) {
            *dst = (bf(x) * scale).round() as i8 as u8;
        }
    }
    packed
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().collect();
    ensure!(args.len() == 3, "usage: quantize SOURCE DESTINATION");
    let mut input = File::open(&args[1])?;
    let mut len = [0; 8];
    input.read_exact(&mut len)?;
    let length = u64::from_le_bytes(len);
    ensure!(length <= 4194304);
    let tensors: BTreeMap<String, Tensor> =
        serde_json::from_reader(Read::by_ref(&mut input).take(length))?;
    let mut ordered: Vec<_> = tensors.into_iter().collect();
    ordered.sort_by_key(|(_, t)| t.data_offsets[0]);

    let mut header = BTreeMap::new();
    let mut plan = vec![];
    let (mut offset, mut pos) = (0, 0);
    for (name, mut t) in ordered {
        let [a, b] = t.data_offsets;
        ensure!(a == pos && b > a && b - a <= 256 << 20);
        pos = b;
        let q8 = name.ends_with(".weight")
            && t.dtype == "BF16"
            && matches!(t.shape.as_slice(), [_, cols] if cols % 32 == 0);
        plan.push((b - a, q8));
        if q8 {
            let n = (b - a) / 2;
            ensure!(n == t.shape[0] * t.shape[1] && n % 64 == 0);
            t.dtype = "I8".into();
            t.data_offsets = [offset, offset + n];
            offset += n;
            header.insert(
                format!("{name}.absmax"),
                Tensor {
                    dtype: "BF16".into(),
                    shape: vec![t.shape[0], t.shape[1] / 32],
                    data_offsets: [offset, offset + n / 16],
                },
            );
            offset += n / 16;
        } else {
            t.data_offsets = [offset, offset + b - a];
            offset += b - a;
        }
        header.insert(name, t);
    }
    ensure!(pos as u64 + length + 8 == input.metadata()?.len());
    let mut json = serde_json::to_vec(&header)?;
    json.resize(json.len().next_multiple_of(8), b' ');
    let mut output = File::create_new(&args[2])?;
    output.write_all(&(json.len() as u64).to_le_bytes())?;
    output.write_all(&json)?;
    for (bytes, q8) in plan {
        let mut data = vec![0; bytes];
        input.read_exact(&mut data)?;
        if q8 {
            data = pack(&data);
        }
        output.write_all(&data)?;
    }
    Ok(())
}

#[test]
fn signed_blocks_and_zero_tail() {
    let mut input = vec![0u8; 192];
    for (i, x) in [(0, -2f32), (1, 1.), (31, 2.), (32, 0.25), (33, -0.125)] {
        input[i * 2..i * 2 + 2].copy_from_slice(&x.to_le_bytes()[2..]);
    }
    let bytes = pack(&input);
    assert_eq!(bytes.len(), 102);
    assert_eq!(
        [bytes[0] as i8, bytes[1] as i8, bytes[31] as i8],
        [-127, 64, 127]
    );
    assert_eq!([bytes[32] as i8, bytes[33] as i8], [127, -64]);
    assert_eq!(&bytes[64..96], &[0; 32]);
    assert_eq!(&bytes[96..], &[0, 64, 128, 62, 0, 0]);
}
