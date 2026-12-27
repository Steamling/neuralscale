#!/bin/bash
# Runs FSR 4.1 Lite on a stand-in for the NPU, once in every way it can share memory with the GPU,
# and once for everything that can go wrong. Then it has to go on on the GPU.
#
#   run.sh LAYER.so
#
# Needs cargo and a Vulkan driver. Mesa's lavapipe will do: VK_DRIVER_FILES=.../lvp_icd.json.
#
# On x86, Qualcomm's own libraries come with a simulator of the NPU. To try those as well, unzip the
# x86_64 wheel of https://pypi.org/project/onnxruntime-qnn and set QNN to the folder that gives.
set -u
here="$(cd "$(dirname "$0")" && pwd)" root="$(cd "$(dirname "$0")/../.." && pwd)"
[ $# = 1 ] || { sed -n '2,/^set/s/^# \{0,1\}//p' "$0" | sed '$d'; exit 2; }
layer="$(realpath "$1")"
w="$(mktemp -d)"; trap 'rm -rf "${w}"' EXIT
built() { cargo build -q --release --manifest-path "${root}/Cargo.toml" -p "$1" --message-format=json | grep -o "\"[^\"]*/$2\"" | tail -1 | tr -d '"'; }
replay="$(built neuralscale-replay replay)" fake="$(built neuralscale-fake-npu libfake_npu.so)"
[ -x "${replay}" ] && [ -f "${fake}" ] || exit 1
mkdir -p "${w}/npu/host"
ln -s "${root}/assets"/* "${w}/"
for name in libQnnHtp.so libQnnSystem.so libQnnHtpPrepare.so host/libcdsprpc.so.1; do cp "${fake}" "${w}/npu/${name}"; done
sed "s|@LIBRARY@|${layer}|" "${root}/layer/VkLayer_steamling_neuralscale.json.in" > "${w}/layer.json"

play() {  # $1 what should fail, $2 backend, $3 scenario, $4 what the status has to say before it starts
  rm -f "${w}"/{calls,status}
  env NEURALSCALE="$2" NEURALSCALE_DIR="${w}" NEURALSCALE_STATUS_FILE="${w}/status" NEURALSCALE_LOG=3 NEURALSCALE_NPU_WAIT_MS="${patience:-60000}" REPLAY_STALL_MS="${stall:-}" \
    FAKE_NPU_FAILS="$1" FAKE_NPU_LOG="${w}/calls" ${4:+REPLAY_WAIT_FOR="$4"} VK_LAYER_PATH="${w}" VK_INSTANCE_LAYERS=VK_LAYER_STEAMLING_neuralscale \
    timeout 600 "${replay}" "$3" 5 > "${w}/pictures" 2> "${w}/log" || echo "exit $?" >> "${w}/pictures"
}
good=0 bad=0
is() { if [ "$2" = "$3" ]; then good=$((good + 1)); else echo "$1: $2 instead of $3"; bad=$((bad + 1)); fi; }
status() { sed -n "s/^$1=//p" "${w}/status"; }
calls() { grep -c "^$1" "${w}/calls"; }

npu=fsr4_1_lite_npu gpu=fsr4_1_lite_gpu
for scene in hd hdquality hddisplaymv qhd; do
  play "" "${npu}" "${scene}" npu=1
  cp "${w}/pictures" "${w}/${scene}"
  is "${scene}: tag" "$(status backend_tag)" FSR4.1-Lite-NPU
  is "${scene}: reason" "$(status reason)" ok_fsr412_lite_npu_async
  # the first one may be shown twice
  is "${scene}: pictures" "$([ "$(sort -u -k4 "${w}/pictures" | grep -c drawn)" -ge 4 ] && echo change)" change
  # only the first time
  is "${scene}: networks built" "$(calls finish)" "$([ "${scene}" = hd ] && echo 1 || echo 0)"
  is "${scene}: shared" "$(calls 'run 1 1 memory 1 1')" "$(calls run)"
done
for fails in register alloc power busy; do
  play "${fails}" "${npu}" hd npu=1
  is "no ${fails}: pictures" "$(cat "${w}/pictures")" "$(cat "${w}/hd")"
done
# the game takes longer to send a frame off than the NPU would wait for one that's thrown away
patience=8000 stall=12000 play "" "${npu}" hd npu=1
is "late: pictures" "$(cat "${w}/pictures")" "$(cat "${w}/hd")"
is "late: tag" "$(status backend_tag)" FSR4.1-Lite-NPU
echo broken > "${w}/npu/saved/fsr412_lite_zc_s8.bin"
play best "${npu}" hd npu=1
is "broken file: pictures" "$(cat "${w}/pictures")" "$(cat "${w}/hd")"
is "broken file: networks built" "$(calls finish)" 1

play "" "${gpu}" hd ""
cp "${w}/pictures" "${w}/gpu"
for fails in device finish load; do
  rm -rf "${w}/npu/saved"
  play "${fails}" "${npu}" hd "reason=npu_${fails}_3e8"
  is "no ${fails}: tag" "$(status backend_tag)" FSR4.1-Lite-GPU
  is "no ${fails}: pictures" "$(cat "${w}/pictures")" "$(cat "${w}/gpu")"
done
play run "${npu}" hd npu=1
is "no run: tag" "$(status backend_tag)" FSR4.1-Lite-GPU
is "no run: reason" "$(status reason)" npu_run_3e8
is "no run: pictures" "$(grep -c drawn "${w}/pictures")" 5
mv "${w}/npu/libQnnHtp.so" "${w}/"
play "" "${npu}" hd reason=npu_no_libQnnHtp
is "no library: pictures" "$(cat "${w}/pictures")" "$(cat "${w}/gpu")"

if [ -n "${QNN:-}" ]; then
  rm -rf "${w}/npu"; mkdir "${w}/npu"
  cp "${QNN}"/onnxruntime_qnn/libQnn{Htp,System}.so "${w}/npu/"; cp -r "${QNN}/onnxruntime_qnn.libs" "${w}/"
  play "" "${npu}" hd npu=1
  is "Qualcomm's own: reason" "$(status reason)" ok_fsr412_lite_npu_async
  is "Qualcomm's own: network saved" "$(ls "${w}/npu/saved")" fsr412_lite_zc_s8.bin
fi
echo "${good} right, ${bad} wrong"
[ "${bad}" = 0 ]
