# NeuralScale for Steamling

This is the in-game upscaler from [Winlator-NeuralScale](https://github.com/michaelisomer-cyber/Winlator-NeuralScale),
moved off Android so it runs on Steamling (Arch Linux ARM on Snapdragon handhelds).

When a Windows game asks for DLSS, FSR 2/3/4 or XeSS, small stand-in DLLs catch that request
and hand the game's frame, depth and motion vectors to a Vulkan layer. The layer then runs one
of these upscalers on the handheld's own GPU:

- FSR 4.1.2 Lite and FSR 4.1.1 Full (AMD's INT8 machine-learning upscaler, as compute shaders)
- FSR 3.1
- Snapdragon Game Super Resolution 2 (SGSR 2)

On phones with a Hexagon v79 or v81 NPU (Snapdragon 8 Elite and newer) the original can also
run FSR 4 on the NPU. That code is kept here and builds on Linux, but it stays off unless you
supply Qualcomm's QNN runtime yourself, and it has not been tested on any Steamling device.

## What is in here

| Folder     | What it is                                                          | License |
|------------|---------------------------------------------------------------------|---------|
| `layer/`   | The Vulkan layer, in C                                               | GPL-3.0-or-later |
| `bridges/` | The stand-in Windows DLLs (`nvngx.dll`, `nvapi64.dll`, `amd_fidelityfx_*.dll`, `libxess.dll`, FSR 2/3) | GPL-3.0-or-later |
| `assets/`  | SPIR-V shaders and INT8 weights for the upscalers                    | FSR material: MIT (AMD). SGSR 2: BSD-3-Clause (Qualcomm) |

Qualcomm's QNN runtime and the Hexagon skel libraries are not included. They are Qualcomm's
own binaries and come under Qualcomm's own terms.

## Building

```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
cmake --install build --prefix /usr
```

Options:

- `NEURALSCALE_QNN` (on by default on aarch64): build the NPU code. It is always off on x86-64,
  because an x86 process can't talk to the DSP.
- `NEURALSCALE_BRIDGES` (off by default): also build the Windows DLLs. This needs
  `x86_64-w64-mingw32-gcc`, or set `NEURALSCALE_MINGW_CC` to another MinGW compiler such as
  llvm-mingw's `x86_64-w64-mingw32-clang`.

## Taking a newer upstream

The `upstream` branch holds upstream's own files, untouched, and `main` is that plus our
changes. To bring in a newer upstream:

```
git clone https://github.com/michaelisomer-cyber/Winlator-NeuralScale /tmp/ns
scripts/import-upstream.sh /tmp/ns
git merge upstream
```

The script commits upstream's `layer/`, `bridges/` and `assets/` on `upstream` (without the
Qualcomm skels), so the merge only brings in what upstream changed. A conflict means upstream
touched a line we changed too.

## Credits

All of the upscaling work is michaelisomer-cyber's (omer), who allowed it to be reused with
credit. The FSR shaders and weights come from AMD's FidelityFX SDK, and SGSR 2 from Qualcomm's
Snapdragon Game Studios. This fork only changes what it takes to build and run on desktop Linux.

The upstream commit this fork started from is
`fbd2a01a044bbab3d866f79d72311931bd11d2fd`.
