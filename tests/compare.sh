#!/bin/bash
# Runs two builds of the layer on the same frames and compares every Vulkan call they make, every
# picture they produce and what they report.
#
#   compare.sh OLD.so NEW.so [BACKEND...]
#
# Only the log messages may differ, and the order things are destroyed in.
# Needs a Vulkan driver (Mesa's lavapipe will do: VK_DRIVER_FILES=.../lvp_icd.json) and gcc. With
# KEEP=1 the recordings stay in the folder it prints. OLD's results are kept in $CACHE, if set.
set -u
here="$(cd "$(dirname "$0")" && pwd)"
old="$(realpath "$1")" new="$(realpath "$2")"; shift 2
backends=("$@"); [ $# -gt 0 ] || backends=(sgsr2_gpu fsr3_gpu fsr4_1_lite_gpu fsr4_1_full_gpu)
w="$(mktemp -d)"; [ "${KEEP:-0}" = 1 ] && echo "recordings: ${w}" || trap 'rm -rf "${w}"' EXIT
gcc -O2 -w -I"${here}/../layer" -o "${w}/replay" "${here}/replay.c" -lm || exit 1
gcc -O1 -w -fvisibility=hidden -shared -fPIC -o "${w}/librecord.so" "${here}/record.c" || exit 1
manifest() { printf '{"file_format_version":"1.2.0","layer":{"name":"%s","type":"GLOBAL","library_path":"%s","api_version":"1.3.0","implementation_version":"1","description":"test"}}\n' "$1" "$2"; }
for b in old new; do
  mkdir "${w}/${b}"
  manifest VK_LAYER_WINLATOR_fsr4_npu "${!b}" > "${w}/${b}/layer.json"
  manifest VK_LAYER_TEST_record "${w}/librecord.so" > "${w}/${b}/record.json"
done
# Each run of destroy calls is sorted.
settle() {
  awk '/^(vkDestroy|vkFree|UnmapMemory)/ { print | "sort"; next } { close("sort"); print; fflush() }' "$1" > "$1.sorted" && mv "$1.sorted" "$1"
}
run() {  # $1 old|new, $2 backend, $3 scenario, $4 frames, rest: VAR=value
  local o="$1" b="$2" s="$3" n="$4"; shift 4
  env "$@" VK_LAYER_PATH="${w}/${o}" VK_INSTANCE_LAYERS=VK_LAYER_WINLATOR_fsr4_npu:VK_LAYER_TEST_record \
    WINLATOR_FSR4_BACKEND="${b}" WINLATOR_FSR4_STATUS_FILE="${w}/${o}/status" RECORD_FILE="${w}/${o}/calls" NEURALSCALE_LOG=3 \
    timeout 900 "${w}/replay" "${s}" "${n}" > "${w}/${o}/pictures" 2> "${w}/${o}/log" || echo "exit $?" >> "${w}/${o}/pictures"
  settle "${w}/${o}/calls"
  # the clock and the measured GPU time may differ, and so may how far the count got when the
  # status was last written: it's written at most four times a second
  sed -i -E 's/(ts_ms|gpu_us|htp_us|dispatches)=[0-9]+/\1=/g' "${w}/${o}/status" 2>/dev/null
}
bad=0 good=0
check() {
  local f name="$1 $2 ${*:4}"; rm -f "${w}"/{old,new}/{calls,pictures,status,log}
  local c="${CACHE:-}/$(echo "$*" | tr -c 'A-Za-z0-9_=.\n' _)"
  if [ -n "${CACHE:-}" ] && [ -d "${c}" ]; then cp "${c}"/* "${w}/old/"; else
    run old "$@"; [ -n "${CACHE:-}" ] && { mkdir -p "${c}"; cp "${w}"/old/{calls,pictures,status,log} "${c}/" 2>/dev/null; }; fi
  run new "$@"
  for f in calls pictures status; do
    if ! cmp -s "${w}/old/${f}" "${w}/new/${f}"; then
      echo "DIFFERENT ${name}: ${f}"; diff "${w}/old/${f}" "${w}/new/${f}" | head -"${LINES_SHOWN:-6}" | cut -c1-240; bad=$((bad + 1)); return
    fi
  done
  good=$((good + 1)); echo "same  ${name}: $(wc -l < "${w}/new/calls") calls, $(grep -c '^frame' "${w}/new/pictures") pictures, $(sed -n 's/^backend_tag=//p' "${w}/new/status")"
}
for b in "${backends[@]}"; do
  # lavapipe can't run FSR 4.1 Full past its first frame, so its later frames are only recorded
  many=(); [ "${b}" = fsr4_1_full_gpu ] && many=(REPLAY_DRY=1)
  for s in perf quality displaymv masks resize ultra native; do check "${b}" "${s}" 5 "${many[@]}"; done
  check "${b}" quality 3 WINLATOR_FSR4_SHARPNESS=0 WINLATOR_FSR4_NONLINEAR_COLOR=pq "${many[@]}"
  check "${b}" perf 3 WINLATOR_FSR4_SHARPNESS=1 WINLATOR_FSR4_NONLINEAR_COLOR=srgb WINLATOR_FSR4_FORCE_AUTO_EXPOSURE=1 "${many[@]}"
  check "${b}" displaymv 3 WINLATOR_FSR4_DISABLE_DISPLAY_RES_MV=1 "${many[@]}"
  case "${b}" in
    fsr4_1_full_gpu) for s in hd hdquality hddisplaymv qhd; do check "${b}" "${s}" 4 REPLAY_DRY=1; check "${b}" "${s}" 1; done; check "${b}" perf 1 ;;
    fsr4*) for s in hd hdquality hddisplaymv qhd; do check "${b}" "${s}" 3; done ;;
  esac
done
echo "${good} the same, ${bad} different"
[ "${bad}" = 0 ]
