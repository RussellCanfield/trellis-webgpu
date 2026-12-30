//! Experimental dense checkpoint host for the same graph used by the web worker.
use super::*;
use anyhow::{ensure, Result};
use std::{cell::RefCell, fs::File, io::Read};
use wgpu::*;

#[derive(Default)]
struct State {
    next: u32,
    buffers: HashMap<u32, Buffer>,
    pool: HashMap<u64, Vec<Buffer>>,
    kernels: HashMap<String, ComputePipeline>,
    encoder: Option<CommandEncoder>,
    count: usize,
}
pub struct Host {
    device: Device,
    queue: Queue,
    state: RefCell<State>,
}
impl Host {
    pub async fn new() -> Result<Self> {
        let adapter = Instance::default()
            .request_adapter(&RequestAdapterOptions {
                power_preference: PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await?;
        eprintln!("{:?}", adapter.get_info());
        let limits = adapter.limits();
        ensure!(
            limits.max_storage_buffer_binding_size >= 512 << 20,
            "Requires 512 MiB storage bindings"
        );
        let (device, queue) = adapter
            .request_device(&DeviceDescriptor {
                required_limits: limits,
                ..Default::default()
            })
            .await?;
        Ok(Self {
            device,
            queue,
            state: Default::default(),
        })
    }
    pub fn feature(&self, _: &str) -> bool {
        false
    }
    pub fn report(&self, message: &str) {
        eprintln!("{message}")
    }
    fn buffer(&self, size: u64, mapped: bool) -> Buffer {
        self.device.create_buffer(&BufferDescriptor {
            label: None,
            size,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            mapped_at_creation: mapped,
        })
    }
    fn keep(&self, b: Buffer) -> u32 {
        let mut s = self.state.borrow_mut();
        s.next += 1;
        let id = s.next;
        s.buffers.insert(id, b);
        id
    }
    pub fn allocate(&self, len: usize) -> u32 {
        let size = (4 * len) as u64;
        let b = self
            .state
            .borrow_mut()
            .pool
            .get_mut(&size)
            .and_then(Vec::pop);
        self.keep(b.unwrap_or_else(|| self.buffer(size, false)))
    }
    fn write(&self, data: &[u8]) -> u32 {
        let b = self.buffer(data.len().next_multiple_of(4) as u64, true);
        b.slice(..).get_mapped_range_mut()[..data.len()].copy_from_slice(data);
        b.unmap();
        self.keep(b)
    }
    pub fn recycle(&self, id: u32) {
        let mut s = self.state.borrow_mut();
        let b = s.buffers.remove(&id).unwrap();
        s.pool.entry(b.size()).or_default().push(b);
    }
    pub fn clear(&self) {
        self.state.borrow_mut().pool.clear()
    }
    pub fn flush(&self) {
        let mut s = self.state.borrow_mut();
        if let Some(enc) = s.encoder.take() {
            self.queue.submit([enc.finish()]);
            s.count = 0
        }
    }
    pub fn transfer(&self, a: u32, i: usize, b: u32, j: usize, n: usize) {
        let State {
            encoder, buffers, ..
        } = &mut *self.state.borrow_mut();
        encoder
            .get_or_insert_with(|| self.device.create_command_encoder(&Default::default()))
            .copy_buffer_to_buffer(
                &buffers[&a],
                (4 * i) as u64,
                &buffers[&b],
                (4 * j) as u64,
                (4 * n) as u64,
            )
    }
    pub fn dispatch(&self, code: &str, ids: &[u32], x: usize, y: usize, z: usize) {
        let mut s = self.state.borrow_mut();
        let State {
            encoder,
            kernels,
            buffers,
            count,
            ..
        } = &mut *s;
        if !kernels.contains_key(code) {
            let module = self.device.create_shader_module(ShaderModuleDescriptor {
                label: None,
                source: ShaderSource::Wgsl(code.into()),
            });
            let kernel = self
                .device
                .create_compute_pipeline(&ComputePipelineDescriptor {
                    label: None,
                    layout: None,
                    module: &module,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                });
            kernels.insert(code.into(), kernel);
        }
        let kernel = &kernels[code];
        let entries: Vec<_> = ids
            .iter()
            .enumerate()
            .map(|(i, id)| BindGroupEntry {
                binding: i as u32,
                resource: buffers[id].as_entire_binding(),
            })
            .collect();
        let group = self.device.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &kernel.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut pass = encoder
            .get_or_insert_with(|| self.device.create_command_encoder(&Default::default()))
            .begin_compute_pass(&Default::default());
        pass.set_pipeline(kernel);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(x as u32, y as u32, z as u32);
        drop(pass);
        *count += 1;
        if *count >= 64 {
            drop(s);
            self.flush()
        }
    }
    fn wait(&self) {
        self.device.poll(PollType::wait_indefinitely()).unwrap();
    }
    fn read<T: bytemuck::Pod>(&self, t: &Tensor) -> Vec<T> {
        self.flush();
        let s = self.state.borrow();
        let b = &s.buffers[&t.id];
        let tmp = self.device.create_buffer(&BufferDescriptor {
            label: None,
            size: b.size(),
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(b, 0, &tmp, 0, b.size());
        self.queue.submit([enc.finish()]);
        tmp.slice(..).map_async(MapMode::Read, |r| r.unwrap());
        self.wait();
        let data = bytemuck::cast_slice(&tmp.slice(..).get_mapped_range()).to_vec();
        tmp.unmap();
        data
    }
}
impl Gpu {
    pub(super) fn write(&self, data: &[u8]) -> u32 {
        self.0.write(data)
    }
    pub async fn sync(&self) {
        self.submit();
        self.0.wait()
    }
    pub async fn read(&self, t: &Tensor) -> Vec<f32> {
        self.0.read(t)
    }
    pub async fn read_u32(&self, t: &Tensor) -> Vec<u32> {
        self.0.read(t)
    }
    pub async fn load(&self, key: &str) -> Result<Weights> {
        #[derive(Deserialize)]
        struct Entry {
            shape: Vec<usize>,
            dtype: String,
            data_offsets: [usize; 2],
        }
        let mut f = File::open(format!("models/{key}.safetensors"))?;
        let mut n = [0; 8];
        f.read_exact(&mut n)?;
        let n = u64::from_le_bytes(n);
        ensure!(n < 64 << 20);
        let mut header: serde_json::Value = serde_json::from_reader((&mut f).take(n))?;
        header.as_object_mut().unwrap().remove("__metadata__");
        let mut entries: Vec<_> = serde_json::from_value::<HashMap<String, Entry>>(header)?
            .into_iter()
            .collect();
        entries.sort_by_key(|(_, e)| e.data_offsets[0]);
        let mut offset = 0;
        let mut weights = HashMap::new();
        for (
            name,
            Entry {
                shape,
                mut dtype,
                data_offsets: [a, b],
            },
        ) in entries
        {
            let len = shape
                .iter()
                .try_fold(1usize, |v, x| v.checked_mul(*x))
                .ok_or_else(|| anyhow::anyhow!("Invalid shape"))?;
            ensure!(
                a == offset
                    && b > a
                    && b - a <= 256 << 20
                    && matches!(dtype.as_str(), "F16" | "F32" | "BF16")
                    && len.checked_mul(if dtype == "F32" { 4 } else { 2 }) == Some(b - a),
                "Invalid dense tensor {name}"
            );
            let mut bytes = vec![0; b - a];
            f.read_exact(&mut bytes)?;
            let id = if dtype != "F32" && (shape.len() < 2 || len <= 65536) {
                let floats: Vec<f32> = bytes
                    .chunks_exact(2)
                    .map(|p| {
                        let bits = u16::from_le_bytes([p[0], p[1]]);
                        if dtype == "F16" {
                            half::f16::from_bits(bits).to_f32()
                        } else {
                            half::bf16::from_bits(bits).to_f32()
                        }
                    })
                    .collect();
                dtype = "F32".into();
                self.write(bytemuck::cast_slice(&floats))
            } else {
                self.write(&bytes)
            };
            weights.insert(
                name,
                Tensor {
                    id,
                    len,
                    shape,
                    dtype,
                },
            );
            offset = b;
        }
        ensure!(offset as u64 + 8 + n == f.metadata()?.len());
        Ok(Weights(weights))
    }
}
