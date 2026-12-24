#!/bin/bash
# Builds NeuralScale and puts it in a folder, laid out the way it's installed.
#
#   scripts/build.sh FOLDER [PART...]
#
#   layer    the Vulkan layer, for this kind of computer
#   aarch64  the layer for ARM games
#   x86_64   the layer for x86 games
#   dll      the DLL that Windows games load
#   assets   the shaders and the networks
#
# Without a PART it's layer, dll and assets.
#
# The Rust compiler needs its standard library for each of them: aarch64-unknown-linux-gnu,
# x86_64-unknown-linux-gnu, and x86_64-pc-windows-gnullvm. For the DLL, x86_64-pc-windows-gnu will
# do as well, with NEURALSCALE_DLL_TARGET set to it. Cargo takes the linker for another kind of
# computer from CARGO_TARGET_<NAME>_LINKER, and what it needs from CARGO_TARGET_<NAME>_RUSTFLAGS.
set -euo pipefail
[ $# -ge 1 ] || { sed -n '2,/^set/s/^# \{0,1\}//p' "$0" | sed '$d'; exit 2; }
root="$(cd "$(dirname "$0")/.." && pwd)" to="$(mkdir -p "$1" && cd "$1" && pwd)"; shift
[ $# -gt 0 ] || set -- layer dll assets
cd "${root}"
target="$(cargo metadata --format-version 1 --no-deps | sed 's/.*"target_directory":"\([^"]*\)".*/\1/')"

# The layer brings its own part of libgcc, so that it loads in every container.
mkdir -p "${target}/static"
echo 'INPUT(-lgcc_eh -lgcc)' > "${target}/static/libgcc_s.so"

layer() {  # $1 the target, $2 what to add to the library's name
  local name="VkLayer_steamling_neuralscale"
  local json="${to}/usr/share/vulkan/explicit_layer.d/${name}.${1%%-*}.json"
  cargo rustc --release --locked -p neuralscale-layer --target "$1" -- -L "native=${target}/static"
  install -Dm755 "${target}/$1/release/libneuralscale.so" "${to}/usr/lib/lib${name}$2.so"
  mkdir -p "$(dirname "${json}")"
  sed "s|@LIBRARY@|/usr/lib/lib${name}$2.so|" layer/VkLayer_steamling_neuralscale.json.in > "${json}"
}

dll() {
  local windows="${NEURALSCALE_DLL_TARGET:-x86_64-pc-windows-gnullvm}" name
  # with the compiler's own library inside, since no game has that one
  cargo rustc --release --locked -p neuralscale-bridge --target "${windows}" -- -C target-feature=+crt-static
  install -Dm644 "${target}/${windows}/release/neuralscale_bridge.dll" "${to}/usr/share/neuralscale/dll/nvngx.dll"
  ln -sf nvngx.dll "${to}/usr/share/neuralscale/dll/_nvngx.dll"
  # AMD's and Intel's libraries come with the game, in its own folder. Wine takes these instead
  # when WINEDLLPATH leads to them, but only if they carry the mark that its own have.
  local wine="${to}/usr/share/neuralscale/wine/x86_64-windows"
  install -Dm644 "${to}/usr/share/neuralscale/dll/nvngx.dll" "${wine}/libxess.dll"
  printf 'Wine builtin DLL\0' | dd of="${wine}/libxess.dll" bs=1 seek=64 conv=notrunc status=none
  for name in ffx_fsr2_api_x64 ffx_fsr3upscaler_x64 amd_fidelityfx_{vk,dx12,upscaler_vk,upscaler_dx12,loader_dx12}; do
    ln -sf libxess.dll "${wine}/${name}.dll"
  done
}

for part; do
  case "${part}" in
    layer) if [ "$(uname -m)" = x86_64 ]; then layer x86_64-unknown-linux-gnu _x86_64; else layer aarch64-unknown-linux-gnu ""; fi ;;
    aarch64) layer aarch64-unknown-linux-gnu "" ;;
    x86_64) layer x86_64-unknown-linux-gnu _x86_64 ;;
    dll) dll ;;
    assets) mkdir -p "${to}/usr/share/neuralscale" && cp -r assets/. "${to}/usr/share/neuralscale/" ;;
    *) echo "no such part: ${part}" >&2; exit 2 ;;
  esac
done
