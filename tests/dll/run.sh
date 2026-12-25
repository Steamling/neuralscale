#!/bin/bash
# Plays small games against the bridge DLL, one for each version of FSR, XeSS and DLSS, built with
# the headers AMD, Intel and NVIDIA publish. What arrives at the layer is compared with expected/.
#
#   run.sh BRIDGE.dll FAKE_VULKAN.dll [NAME...]
#
# Needs git, MinGW's g++, clang++, the Vulkan headers and Wine (WINE=..., if it isn't "wine").
# The headers are downloaded once, to $HEADERS. With UPDATE=1 the results become the expected ones.
set -u
here="$(cd "$(dirname "$0")" && pwd)"
bridge="$(realpath "$1")" vulkan="$(realpath "$2")"; shift 2
bridge_file="${bridge}"; [ -f "${bridge}" ] || bridge_file="${bridge}/nvngx.dll"
headers="${HEADERS:-${XDG_CACHE_HOME:-$HOME/.cache}/neuralscale-headers}"; mkdir -p "${headers}"
w="$(mktemp -d)"; [ "${KEEP:-0}" = 1 ] && echo "in ${w}" || trap 'rm -rf "${w}"' EXIT

fetch() {  # $1 folder, $2 repository, $3 tag or branch, rest: which of its folders
  local to="${headers}/$1" url="$2" tag="$3"; shift 3
  [ -d "${to}" ] && return
  git clone -q --depth 1 --filter=blob:none --sparse -c advice.detachedHead=false -b "${tag}" "https://github.com/${url}" "${to}.new" &&
    git -C "${to}.new" sparse-checkout set "$@" && mv "${to}.new" "${to}" || { echo "can't get ${url} ${tag}" >&2; exit 1; }
}
for t in v2.0.1a v2.1.2 v2.2.1; do fetch "fsr-${t}" GPUOpen-Effects/FidelityFX-FSR2 "${t}" src/ffx-fsr2-api; done
for t in fsr3-v3.0.4 v1.1.0 v1.1.4; do fetch "sdk-${t}" GPUOpen-LibrariesAndSDKs/FidelityFX-SDK "${t}" sdk/include ffx-api/include; done
fetch sdk-v2.0.0 GPUOpen-LibrariesAndSDKs/FidelityFX-SDK v2.0.0 Kits/FidelityFX/api/include Kits/FidelityFX/upscalers/include
fetch xess intel/xess v3.0.2 inc
fetch dlss NVIDIA/DLSS v310.9.16 include
# the Vulkan headers on their own, or MinGW would find Linux's in the same folder
mkdir "${w}/vulkan"; ln -s "${VULKAN_HEADERS:-/usr/include}"/{vulkan,vk_video} "${w}/vulkan/"
# only the class, which is all that has to be laid out as Microsoft would
sed -n '/^typedef struct NVSDK_NGX_Parameter$/,/^}/p' "${headers}/dlss/include/nvsdk_ngx_params.h" > "${w}/ngx_parameter.h"
clang++ --target=x86_64-pc-windows-msvc -O1 -fno-exceptions -fno-rtti -mno-stack-arg-probe -I"${w}" -c -o "${w}/params.o" "${here}/params.cpp" || exit 1

cp "${vulkan}" "${w}/vulkan-1.dll"
expected="${EXPECTED:-${here}/expected}"
good=0 bad=0
play() {  # $1 name, $2 source, $3 the DLL's name, $4 arguments or -, rest: compiler options
  local name="$1" source="$2" dll="$3" args="$4"; shift 4
  [ ${#only[@]} -eq 0 ] || [[ " ${only[*]} " = *" ${name} "* ]] || return
  if [ -d "${bridge}" ]; then cp "${bridge}/${dll}.dll" "${w}/"; else cp "${bridge}" "${w}/${dll}.dll"; fi
  x86_64-w64-mingw32-g++ -std=c++17 -w -fpermissive -static -I"${w}/vulkan" "$@" -o "${w}/${name}.exe" "${here}/${source}.cpp" $([ "${source}" = ngx ] && echo "${w}/params.o") || { bad=$((bad + 1)); return; }
  local layer out="${w}/${name}.txt"
  # with the layer there, and without
  for layer in 1 0; do
    echo "#### layer: ${layer}"
    (cd "${w}" && FAKE_LAYER=${layer} WINEDEBUG=-all WINEDLLOVERRIDES="vulkan-1=n${OVERRIDES:-}" timeout 120 ${WINE:-wine} "./${name}.exe" "${dll}.dll" $([ "${args}" = - ] || echo "${args}") 2>&1) || echo "exit $?"
  done | tr -d '\r' > "${out}"
  if [ "${UPDATE:-0}" = 1 ]; then mkdir -p "${expected}"; cp "${out}" "${expected}/"; echo "saved ${name}"
  elif diff -u "${expected}/${name}.txt" "${out}" > "${w}/diff"; then echo "same  ${name}"; good=$((good + 1))
  else echo "DIFFERENT ${name}"; head -"${LINES_SHOWN:-40}" "${w}/diff"; bad=$((bad + 1)); fi
}
only=("$@")
for t in v2.0.1a v2.1.2 v2.2.1; do play "fsr2-${t}" fsr2 ffx_fsr2_api_x64 - -I"${headers}/fsr-${t}/src/ffx-fsr2-api"; done
sdk="${headers}/sdk"
play fsr3-v3.0.4 fsr3 ffx_fsr3upscaler_x64 - -DDISPLAY=displaySize -DSHARED -I"${sdk}-fsr3-v3.0.4/sdk/include"
play fsr3-v3.1.0 fsr3 ffx_fsr3upscaler_x64 - -DDISPLAY=maxUpscaleSize -DUPSCALE_SIZE -I"${sdk}-v1.1.0/sdk/include"
play fsr3-v3.1.4 fsr3 ffx_fsr3upscaler_x64 - -DDISPLAY=maxUpscaleSize -DUPSCALE_SIZE -DSHARED -I"${sdk}-v1.1.4/sdk/include"
play fsr4-v3.1.4 fsr4 amd_fidelityfx_vk - -I"${sdk}-v1.1.4/ffx-api/include/ffx_api"
play fsr4-v4.0.2 fsr4 amd_fidelityfx_vk - -I"${sdk}-v2.0.0/Kits/FidelityFX/api/include" -I"${sdk}-v2.0.0/Kits/FidelityFX/upscalers/include"
play xess xess libxess - -I"${headers}/xess/inc"
play dlss ngx nvngx - -I"${headers}/dlss/include"
play dlss-old-names ngx nvngx old -I"${headers}/dlss/include"
# at most 42 percent of each side, whatever quality the game asks for
export NEURALSCALE_RENDER=42
play small-fsr2 fsr2 ffx_fsr2_api_x64 - -I"${headers}/fsr-v2.2.1/src/ffx-fsr2-api"
play small-fsr4 fsr4 amd_fidelityfx_vk - -I"${sdk}-v1.1.4/ffx-api/include/ffx_api"
play small-xess xess libxess - -I"${headers}/xess/inc"
play small-dlss ngx nvngx - -I"${headers}/dlss/include"
unset NEURALSCALE_RENDER

# The way a game gets it on Steamling: its own library stays where it is, and Wine takes ours.
api=(-I"${sdk}-v1.1.4/ffx-api/include/ffx_api")
mkdir -p "${w}/wine/x86_64-windows" "${w}/originals"
x86_64-w64-mingw32-g++ -shared -static -w "${api[@]}" -o "${w}/originals/amd_fidelityfx_vk_original.dll" "${here}/original.cpp" || exit 1
cp "${bridge_file}" "${w}/wine/x86_64-windows/amd_fidelityfx_vk.dll"
printf 'Wine builtin DLL\0' | dd of="${w}/wine/x86_64-windows/amd_fidelityfx_vk.dll" bs=1 seek=64 conv=notrunc status=none
bridge="${w}/game"; mkdir "${bridge}"; cp "${w}/originals/amd_fidelityfx_vk_original.dll" "${bridge}/amd_fidelityfx_vk.dll"
export WINEDLLPATH="${w}/wine" OVERRIDES=";amd_fidelityfx_vk=b,n" NEURALSCALE_ORIGINALS="${w}/originals"
play swap swap amd_fidelityfx_vk - "${api[@]}"
[ "${UPDATE:-0}" = 1 ] || { echo "${good} the same, ${bad} different"; [ "${bad}" = 0 ]; }
