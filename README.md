# NeuralScale for Steamling

The in-game upscaler from
[Winlator-NeuralScale](https://github.com/michaelisomer-cyber/Winlator-NeuralScale), ported from
Android to Steamling (Arch Linux ARM on Snapdragon handhelds).

On Steamling, you use it from Governor's NeuralScale tab. See the
[Governor guide](https://github.com/Steamling/steamling/blob/main/docs/governor.md#neuralscale).

## How it works

When a Windows game asks for DLSS, FSR 2/3/4 or XeSS, small stand-in DLLs catch the request and
pass the game's frame, depth and motion vectors to a Vulkan layer. The layer runs one of these
upscalers on the handheld's GPU:

| Upscaler | What it is |
|---|---|
| FSR 4.1.2 Lite | A lighter version of AMD's INT8 machine-learning upscaler, as compute shaders |
| FSR 4.1.1 Full | AMD's full INT8 machine-learning upscaler, as compute shaders |
| FSR 3.1 | AMD's FidelityFX Super Resolution 3 |
| Snapdragon GSR 2 | Qualcomm's Snapdragon Game Super Resolution 2 |

> [!NOTE]
> On Hexagon v79 and v81 NPUs (Snapdragon 8 Elite and newer), upstream can also run FSR 4 on the
> NPU. That code is kept and builds on Linux, but stays off unless you supply Qualcomm's QNN runtime
> yourself, and hasn't been tested on any Steamling device.

## Contents

| Folder | What it is | License |
|---|---|---|
| `layer/` | The Vulkan layer, in C | GPL-3.0-or-later |
| `bridges/` | The stand-in Windows DLLs (`nvngx.dll`, `nvapi64.dll`, `amd_fidelityfx_*.dll`, `libxess.dll`, FSR 2/3) | GPL-3.0-or-later |
| `assets/` | SPIR-V shaders and INT8 weights | FSR: MIT (AMD). SGSR 2: BSD-3-Clause (Qualcomm) |

Qualcomm's QNN runtime and Hexagon skel libraries aren't included. They're Qualcomm's binaries,
under Qualcomm's terms.

`layer/README.md` is upstream's own notes for the Android build, kept unchanged.

## Building

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
cmake --install build --prefix /usr
```

| Option | Default | What it does |
|---|---|---|
| `NEURALSCALE_QNN` | On (aarch64), always off on x86-64 | Builds the NPU code. An x86 process can't talk to the DSP. |
| `NEURALSCALE_BRIDGES` | Off | Also builds the Windows DLLs. Needs `x86_64-w64-mingw32-gcc`, or another MinGW compiler in `NEURALSCALE_MINGW_CC` (such as llvm-mingw's `x86_64-w64-mingw32-clang`). |

## Updating from upstream

The `upstream` branch holds upstream's files, untouched. `main` is that plus Steamling's changes.

```sh
git clone https://github.com/michaelisomer-cyber/Winlator-NeuralScale /tmp/ns
scripts/import-upstream.sh /tmp/ns
git merge upstream
```

The script commits upstream's `layer/`, `bridges/` and `assets/` to `upstream` (without the
Qualcomm skels), so the merge brings in only what upstream changed. A conflict means upstream
changed a line Steamling changed too.

## Credits

All of the upscaling work is by michaelisomer-cyber (omer), who allowed it to be reused with
credit. The FSR shaders and weights come from AMD's FidelityFX SDK, and SGSR 2 from Qualcomm's
Snapdragon Game Studios. This fork only changes what it takes to build and run on desktop Linux.

It started from upstream commit `fbd2a01a044bbab3d866f79d72311931bd11d2fd`.
