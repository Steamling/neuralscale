#!/bin/bash
# Runs two builds of the layer on the same frames and compares every picture they produce and what
# they report. For changes that shouldn't show, or to see which scenes do change.
#
#   compare.sh OLD.so NEW.so [BACKEND...]
#
# A build with an assets folder next to it uses the shaders in there, for changes to those. Without
# one it uses the repository's.
#
# Needs cargo and a Vulkan driver. Mesa's lavapipe will do: VK_DRIVER_FILES=.../lvp_icd.json. With
# KEEP=1 the pictures stay in the folder it prints.
set -u
here="$(cd "$(dirname "$0")" && pwd)"
[ $# -ge 2 ] || { sed -n '2,/^set/s/^# \{0,1\}//p' "$0" | sed '$d'; exit 2; }
old="$(realpath "$1")" new="$(realpath "$2")"; shift 2
backends=("$@"); [ $# -gt 0 ] || backends=(sgsr2 steamling fsr3 fsr4_1_lite_gpu)
w="$(mktemp -d)"; [ "${KEEP:-0}" = 1 ] && echo "in ${w}" || trap 'rm -rf "${w}"' EXIT
replay="$(cd "${here}/.." && cargo build -q --release -p neuralscale-replay --message-format=json | sed -n 's/.*"executable":"\([^"]*\)".*/\1/p')"
[ -x "${replay}" ] || exit 1
for b in old new; do
  mkdir "${w}/${b}"
  assets="$(dirname "${!b}")/assets"
  ln -s "$([ -d "${assets}" ] && echo "${assets}" || realpath "${here}/../assets")" "${w}/${b}/assets"
  sed "s|@LIBRARY@|${!b}|" "${here}/../layer/VkLayer_steamling_neuralscale.json.in" > "${w}/${b}/layer.json"
done

run() {  # $1 old|new, $2 backend, $3 scenario, $4 frames, rest: VAR=value
  local to="${w}/$1" b="$2" s="$3" n="$4"; shift 4
  rm -f "${to}"/{pictures,status,log}
  env NEURALSCALE="${b}" NEURALSCALE_DIR="${to}/assets" NEURALSCALE_STATUS_FILE="${to}/status" NEURALSCALE_LOG=3 "$@" \
    VK_LAYER_PATH="${to}" VK_INSTANCE_LAYERS=VK_LAYER_STEAMLING_neuralscale \
    timeout 900 "${replay}" "${s}" "${n}" $([ "${KEEP:-0}" = 1 ] && echo "${to}/${b}-${s}") > "${to}/pictures" 2> "${to}/log" || echo "exit $?" >> "${to}/pictures"
  # not the clock and the measured times, nor how far the count was when it was last written
  sed -i -E '/^(gpu_us|npu_us|frames|ts_ms)=/d' "${to}/status" 2>/dev/null
}
good=0 bad=0
check() {
  local b name="$1 $2 ${*:4}"
  for b in old new; do run "${b}" "$@"; done
  if diff "${w}/old/pictures" "${w}/new/pictures" > "${w}/diff" && diff "${w}/old/status" "${w}/new/status" >> "${w}/diff"; then
    echo "same  ${name}: $(sed -n 's/^backend_tag=//p' "${w}/new/status")"; good=$((good + 1))
  else echo "DIFFERENT ${name}"; head -"${LINES_SHOWN:-6}" "${w}/diff"; bad=$((bad + 1)); fi
}
for b in "${backends[@]}"; do
  for s in perf quality displaymv masks resize ultra native; do check "${b}" "${s}" 5; done
  check "${b}" quality 3 NEURALSCALE_SHARPNESS=0 NEURALSCALE_COLOR=pq
  check "${b}" perf 3 NEURALSCALE_SHARPNESS=100 NEURALSCALE_COLOR=srgb NEURALSCALE_AUTO_EXPOSURE=1
  check "${b}" displaymv 3 NEURALSCALE_NO_DISPLAY_MV=1
  # FSR 4 always makes a 1080p picture, so what happens at that size and at others is worth a look
  [[ "${b}" != fsr4* ]] || for s in hd hdquality hddisplaymv qhd; do check "${b}" "${s}" 3; done
done
echo "${good} the same, ${bad} different"
[ "${bad}" = 0 ]
