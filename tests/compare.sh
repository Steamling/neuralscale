#!/bin/bash
# Runs two builds of the layer on the same frames and compares every Vulkan call they make, every
# picture they produce and what they report.
#
#   compare.sh OLD.so NEW.so [BACKEND...]
#
# Only the log messages may differ, and the order of calls where it can't matter (settle.py).
# Needs a Vulkan driver (Mesa's lavapipe will do: VK_DRIVER_FILES=.../lvp_icd.json), gcc and Python. With
# KEEP=1 the recordings stay in the folder it prints. OLD's results are kept in $CACHE, if set.
set -u
here="$(cd "$(dirname "$0")" && pwd)"
old="$(realpath "$1")" new="$(realpath "$2")"; shift 2
backends=("$@"); [ $# -gt 0 ] || backends=(sgsr2 fsr3 fsr4_1_lite_gpu fsr4_1_full_gpu)
w="$(mktemp -d)"; [ "${KEEP:-0}" = 1 ] && echo "recordings: ${w}" || trap 'rm -rf "${w}"' EXIT
gcc -O2 -w -I"${here}/../bridges" -o "${w}/replay" "${here}/replay.c" -lm || exit 1
gcc -O1 -w -fvisibility=hidden -shared -fPIC -o "${w}/librecord.so" "${here}/record.c" || exit 1
manifest() { printf '{"file_format_version":"1.2.0","layer":{"name":"%s","type":"GLOBAL","library_path":"%s","api_version":"1.3.0","implementation_version":"1","description":"test"}}\n' "$1" "$2"; }
declare -A layer
for b in old new; do
  mkdir "${w}/${b}"
  # the C version went by another name
  layer[$b]=VK_LAYER_STEAMLING_neuralscale; grep -q VK_LAYER_STEAMLING "${!b}" || layer[$b]=VK_LAYER_WINLATOR_fsr4_npu
  manifest "${layer[$b]}" "${!b}" > "${w}/${b}/layer.json"
  manifest VK_LAYER_TEST_record "${w}/librecord.so" > "${w}/${b}/record.json"
done
run() {  # $1 old|new, $2 backend, $3 scenario, $4 frames, rest: VAR=value
  local o="$1" b="$2" s="$3" n="$4"; shift 4
  # and had other names for its settings
  env WINLATOR_FSR4_BACKEND="${b}" WINLATOR_FSR4_STATUS_FILE="${w}/${o}/status" $(for v in "$@"; do old_name "${v}"; done) \
    NEURALSCALE="${b}" NEURALSCALE_DIR="${here}/../assets" NEURALSCALE_STATUS_FILE="${w}/${o}/status" NEURALSCALE_LOG=3 "$@" \
    VK_LAYER_PATH="${w}/${o}" VK_INSTANCE_LAYERS="${layer[$o]}:VK_LAYER_TEST_record" RECORD_FILE="${w}/${o}/calls" \
    timeout 900 "${w}/replay" "${s}" "${n}" > "${w}/${o}/pictures" 2> "${w}/${o}/log" || echo "exit $?" >> "${w}/${o}/pictures"
  python3 "${here}/settle.py" "${w}/${o}/calls"
}
# Only what both versions have, less what can't be the same: the clock and the measured GPU time,
# and how far the count got when the status was last written, which is four times a second.
tidy() {
  sed -i -E '1s/ on .*: hello/: hello/' "$1/pictures"
  sed -i -n -E 's/_gpu_(perf|qual)$/_gpu/; s/^(backend=(fsr3|sgsr2))_gpu$/\1/; /^(backend|backend_tag|sharpness|enabled|active|npu|api|quality|render|output|reason)=/p' "$1/status" 2>/dev/null
}
old_name() {
  case "$1" in
    NEURALSCALE_SHARPNESS=*) echo "WINLATOR_FSR4_SHARPNESS=$(awk "BEGIN { print ${1#*=} / 100 }")" ;;
    NEURALSCALE_COLOR=*) echo "WINLATOR_FSR4_NONLINEAR_COLOR=${1#*=}" ;;
    NEURALSCALE_AUTO_EXPOSURE=*) echo "WINLATOR_FSR4_FORCE_AUTO_EXPOSURE=${1#*=}" ;;
    NEURALSCALE_NO_DISPLAY_MV=*) echo "WINLATOR_FSR4_DISABLE_DISPLAY_RES_MV=${1#*=}" ;;
  esac
}
bad=0 good=0
check() {
  local f name="$1 $2 ${*:4}"; rm -f "${w}"/{old,new}/{calls,pictures,status,log}
  local c="${CACHE:-}/$(echo "$*" | tr -c 'A-Za-z0-9_=.\n' _)"
  if [ -n "${CACHE:-}" ] && [ -d "${c}" ]; then cp "${c}"/* "${w}/old/"; else
    run old "$@"; [ -n "${CACHE:-}" ] && { mkdir -p "${c}"; cp "${w}"/old/{calls,pictures,status,log} "${c}/" 2>/dev/null; }; fi
  run new "$@"; tidy "${w}/old"; tidy "${w}/new"
  local wrong=()
  for f in ${ONLY:-calls pictures status}; do cmp -s "${w}/old/${f}" "${w}/new/${f}" || wrong+=("${f}"); done
  if [ ${#wrong[@]} -gt 0 ]; then
    echo "DIFFERENT ${name}: ${wrong[*]}"; bad=$((bad + 1))
    for f in "${wrong[@]}"; do diff "${w}/old/${f}" "${w}/new/${f}" | head -"${LINES_SHOWN:-6}" | cut -c1-240; done; return
  fi
  good=$((good + 1)); echo "same  ${name}: $(wc -l < "${w}/new/calls") calls, $(grep -c '^frame' "${w}/new/pictures") pictures, $(sed -n 's/^backend_tag=//p' "${w}/new/status")"
}
for b in "${backends[@]}"; do
  for s in perf quality displaymv masks resize ultra native; do check "${b}" "${s}" 5; done
  check "${b}" quality 3 NEURALSCALE_SHARPNESS=0 NEURALSCALE_COLOR=pq
  check "${b}" perf 3 NEURALSCALE_SHARPNESS=100 NEURALSCALE_COLOR=srgb NEURALSCALE_AUTO_EXPOSURE=1
  check "${b}" displaymv 3 NEURALSCALE_NO_DISPLAY_MV=1
  case "${b}" in
    fsr4*) for s in hd hdquality hddisplaymv qhd; do check "${b}" "${s}" 3; done ;;
  esac
done
echo "${good} the same, ${bad} different"
[ "${bad}" = 0 ]
