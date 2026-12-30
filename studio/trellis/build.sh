#!/bin/sh
set -eu
cd "$(dirname "$0")"
cargo build --target wasm32-unknown-unknown --release --features "${TRELLIS_FEATURES:-}"
wasm-bindgen --target web --out-dir pkg --out-name trellis target/wasm32-unknown-unknown/release/trellis_webgpu.wasm
