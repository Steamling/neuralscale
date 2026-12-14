#!/usr/bin/env bash
# import-upstream.sh <Winlator-NeuralScale checkout> - bring a newer upstream in.
#
# The `upstream` branch holds upstream's files exactly as they were, one import commit per
# upstream commit taken; main is upstream plus our changes. This replaces layer/, bridges/ and
# assets/ on `upstream` with the checkout's copies and commits that, so `git merge upstream` on
# main then brings in only what upstream changed, on top of ours.
set -euo pipefail

src="${1:?usage: scripts/import-upstream.sh <Winlator-NeuralScale checkout>}"
here="$(cd "$(dirname "$0")/.." && pwd)"
sha="$(git -C "${src}" rev-parse HEAD)"
main="$(git -C "${here}" rev-parse --abbrev-ref HEAD)"

[ -z "$(git -C "${here}" status --porcelain)" ] || { echo "commit or stash your changes first" >&2; exit 1; }
git -C "${here}" checkout -q upstream
trap 'git -C "${here}" checkout -q "${main}"' EXIT

for pair in layer:app/src/main/cpp/fsr4npu bridges:app/src/main/cpp/fsr4npu_win assets:app/src/main/assets/fsr4; do
  ours="${here}/${pair%%:*}" theirs="${src}/${pair#*:}"
  [ -d "${theirs}" ] || { echo "${theirs} is missing: has upstream moved it?" >&2; exit 1; }
  # layer/compat and the layer manifest are ours, kept on main only.
  find "${ours}" -mindepth 1 -maxdepth 1 ! -name compat ! -name neuralscale_layer.json.in -exec rm -rf {} +
  cp -a "${theirs}/." "${ours}/"
done
# Qualcomm's binaries, not ours to pass on.
rm -rf "${here}/assets/adsp"

git -C "${here}" add -A layer bridges assets
if git -C "${here}" diff --cached --quiet; then
  echo "upstream ${sha} has nothing new for us"
  exit 0
fi
git -C "${here}" commit -q -m "Import upstream ${sha:0:12}" \
  -m "layer/, bridges/ and assets/ from Winlator-NeuralScale at ${sha}, unchanged except that the Hexagon skels in assets/adsp are left out."
# The EXIT trap puts main back.
echo "imported ${sha}; now run: git merge upstream"
