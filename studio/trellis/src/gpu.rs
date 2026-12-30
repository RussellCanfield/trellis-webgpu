//! Thin WebGPU bridge. Rust owns the graph and tensor lifetimes. The browser
//! owns storage buffers and streams weights without touching WASM memory.
use serde::Deserialize;
use std::collections::HashMap;
#[cfg(feature = "native")]
mod native;
#[cfg(feature = "native")]
pub use native::Host;
#[cfg(not(feature = "native"))]
use wasm_bindgen::prelude::*;

#[cfg(not(feature = "native"))]
#[wasm_bindgen]
extern "C" {
    pub type Host;
    #[wasm_bindgen(method)]
    fn allocate(this: &Host, len: usize) -> u32;
    #[wasm_bindgen(method)]
    fn recycle(this: &Host, id: u32);
    #[wasm_bindgen(method)]
    fn write(this: &Host, data: &js_sys::Uint8Array) -> u32;
    #[wasm_bindgen(method)]
    fn dispatch(this: &Host, code: &str, ids: &[u32], x: usize, y: usize, z: usize);
    #[wasm_bindgen(method)]
    fn transfer(this: &Host, a: u32, i: usize, b: u32, j: usize, n: usize);
    #[wasm_bindgen(method)]
    fn flush(this: &Host);
    #[wasm_bindgen(method)]
    fn done(this: &Host) -> js_sys::Promise;
    #[wasm_bindgen(method)]
    fn download(this: &Host, id: u32) -> js_sys::Promise;
    #[wasm_bindgen(method)]
    fn stage(this: &Host, key: &str) -> js_sys::Promise;
    #[wasm_bindgen(method)]
    fn report(this: &Host, text: &str);
    #[wasm_bindgen(method)]
    fn feature(this: &Host, name: &str) -> bool;
    #[wasm_bindgen(method)]
    fn clear(this: &Host);
}

#[derive(Clone, Debug, Deserialize)]
pub struct Tensor {
    id: u32,
    pub len: usize,
    pub shape: Vec<usize>,
    pub dtype: String,
}

impl Tensor {
    fn new(id: u32, len: usize, dtype: &str) -> Self {
        Self {
            id,
            len,
            shape: vec![len],
            dtype: dtype.into(),
        }
    }
}

#[derive(Deserialize)]
pub struct Weights(HashMap<String, Tensor>);
impl Weights {
    pub fn has(&self, name: &str) -> bool {
        self.0.contains_key(name)
    }
    pub fn get(&self, name: &str) -> &Tensor {
        self.0
            .get(name)
            .unwrap_or_else(|| panic!("missing tensor {name}"))
    }
    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.0.keys().map(String::as_str)
    }
}

pub struct Gpu(pub Host);
impl Gpu {
    pub fn alloc(&self, len: usize) -> Tensor {
        Tensor::new(self.0.allocate(len), len, "F32")
    }
    pub fn free(&self, t: &Tensor) {
        self.0.recycle(t.id);
    }
    pub fn submit(&self) {
        self.0.flush();
    }
    pub fn f16(&self) -> bool {
        self.0.feature("shader-f16")
    }
    pub fn subgroups(&self) -> bool {
        self.0.feature("subgroups")
    }
    pub fn status(&self, message: &str) {
        self.0.report(message);
    }

    #[cfg(not(feature = "native"))]
    fn write(&self, bytes: &[u8]) -> u32 {
        // SAFETY: writeBuffer synchronously copies this view. The host does
        // not retain it or re-enter WASM while it is live.
        self.0.write(&unsafe { js_sys::Uint8Array::view(bytes) })
    }
    pub fn upload(&self, data: &[f32]) -> Tensor {
        Tensor::new(self.write(bytemuck::cast_slice(data)), data.len(), "F32")
    }
    pub fn upload_u32(&self, data: &[u32]) -> Tensor {
        Tensor::new(self.write(bytemuck::cast_slice(data)), data.len(), "U32")
    }
    pub fn run(&self, code: &str, inputs: &[&Tensor], grid: [usize; 3]) {
        let ids: Vec<_> = inputs.iter().map(|t| t.id).collect();
        self.0.dispatch(code, &ids, grid[0], grid[1], grid[2]);
    }
    pub fn copy(&self, src: &Tensor, i: usize, dest: &Tensor, j: usize, count: usize) {
        assert!(i + count <= src.len && j + count <= dest.len);
        self.0.transfer(src.id, i, dest.id, j, count);
    }
    #[cfg(not(feature = "native"))]
    pub async fn sync(&self) {
        wasm_bindgen_futures::JsFuture::from(self.0.done())
            .await
            .unwrap_throw();
    }
    #[cfg(not(feature = "native"))]
    pub async fn read(&self, t: &Tensor) -> Vec<f32> {
        let v = wasm_bindgen_futures::JsFuture::from(self.0.download(t.id))
            .await
            .unwrap_throw();
        js_sys::Float32Array::new(&v).to_vec()
    }
    #[cfg(not(feature = "native"))]
    pub async fn read_u32(&self, t: &Tensor) -> Vec<u32> {
        let v = wasm_bindgen_futures::JsFuture::from(self.0.download(t.id))
            .await
            .unwrap_throw();
        js_sys::Uint32Array::new(&v).to_vec()
    }
    #[cfg(not(feature = "native"))]
    pub async fn load(&self, key: &str) -> anyhow::Result<Weights> {
        let result = wasm_bindgen_futures::JsFuture::from(self.0.stage(key))
            .await
            .map_err(|e| anyhow::anyhow!("Failed to load {key}: {e:?}"))?;
        Ok(serde_json::from_str(
            &result
                .as_string()
                .ok_or_else(|| anyhow::anyhow!("No tensor metadata"))?,
        )?)
    }
    pub async fn release(&self, weights: Weights) {
        self.sync().await;
        for t in weights.0.values() {
            self.free(t);
        }
        self.0.clear();
    }
}
