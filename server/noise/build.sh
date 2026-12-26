#!/bin/sh
# Local builds only. Keep the native PC extension outside all public web paths.
set -eu
umask 077
cd "$(dirname "$0")"
export CARGO_TARGET_DIR="$PWD/target"
export RUSTFLAGS="--remap-path-prefix=$PWD=/airm/noise --remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=/cargo"
export PYO3_PYTHON="$PWD/../.venv/bin/python"
test "$("$PYO3_PYTHON" -c 'import sys; print(sys.version_info[:2])')" = "(3, 14)"
test "$(wasm-bindgen --version)" = "wasm-bindgen 0.2.131"
cargo build --release --locked
cargo build --release --locked --target wasm32-unknown-unknown
wasm-bindgen --target web --out-dir ../../web/noise --out-name channel \
  target/wasm32-unknown-unknown/release/airm_noise.wasm
install -m 600 target/release/libairm_noise.so ../airm/remote/_noise.so.new
mv -f ../airm/remote/_noise.so.new ../airm/remote/_noise.so
