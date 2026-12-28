<p align="center">
  <img src="docs/neuralscale-banner.png" alt="The steamling, Steamling's little red dragon, holding a blocky picture of himself that passes through a neural network and comes out sharp on a handheld" width="100%">
</p>

# NeuralScale for Steamling

Makes Windows games run faster on Snapdragon handhelds: the game draws a smaller picture, and
NeuralScale turns it into a big, sharp one. It works in games that support NVIDIA DLSS, and in many
that support AMD FSR or Intel XeSS.

On Steamling you switch it on in Governor, in the NeuralScale tab. The
[Governor guide](https://github.com/Steamling/steamling/blob/main/docs/governor.md#neuralscale)
shows how. Everything below is for people who want to build it or work on it.

## How it works

PC games ask NVIDIA's, AMD's or Intel's own library to upscale their picture. NeuralScale takes the
place of that library:

1. A small DLL answers the game, and passes on each frame with its depth and motion.
2. A Vulkan layer picks that up and runs one of the upscalers below on the handheld's GPU.

NVIDIA's library is found through Windows, so the DLL goes there. AMD's and Intel's come with the
game. Those files stay as they are: Wine takes NeuralScale's DLL instead when these are set, and
what isn't upscaling, such as AMD's frame generation, goes on to the game's own copy.

| Setting | What it does |
|---|---|
| `WINEDLLPATH=/usr/share/neuralscale/wine` | Where Wine finds the DLL |
| `WINEDLLOVERRIDES=libxess=b,n` | Which library it replaces, by the name of the file |
| `NEURALSCALE_ORIGINALS` | A folder with a copy of the game's own file, not a link, with `_original` added to its name. Only AMD's `amd_fidelityfx_...` files need it |

This can't reach a game that has FSR built into its program instead of in a file of its own.

[How NeuralScale is put together](docs/design.md) has the rest, and why it's done this way.

| Upscaler | What it is | Name in the settings |
|---|---|---|
| FSR 3.1 | Follows AMD's FSR 3.1, without machine learning. Fast, and works everywhere | `fsr3` |
| SGSR 2 | Qualcomm's own, made for Snapdragon | `sgsr2` |
| Steamling Upscaler | Our own, made for the Adreno GPUs in Snapdragon chips. Keeps thin lines and small details in one piece, and stays sharp when a game changes its resolution as it goes | `steamling` |
| FSR 4.1 Lite | AMD's machine-learning upscaler, with a smaller network. Looks best, costs most | `fsr4_1_lite_gpu` |
| FSR 4.1 Lite, NPU | FSR 4.1 Lite with its network on the NPU, so the GPU has more time for the game | `fsr4_1_lite_npu` |

The Steamling Upscaler draws instead of computing, which lets Adreno keep its pictures compressed,
and finishes in the game's own image instead of making a copy. Where a game's graphics driver can't
do that, SGSR 2 takes over.

FSR 4.1 Lite makes a 1080p picture, which is then scaled to the screen. If it can't handle a game,
FSR 3.1 takes over. AMD's full network isn't here: it takes 41 ms a frame on the Retroid Pocket 6, too
slow for any game.

> [!NOTE]
> The NPU needs Qualcomm's AI runtime (QNN). Its license doesn't let us include it, so you have to
> add it yourself. On the Retroid Pocket 6, it takes about half of the work of FSR 4.1 Lite off the
> GPU. No other handheld has been tried yet.

## What's in here

| Folder | What it is | License |
|---|---|---|
| `layer/` | The Vulkan layer, in Rust, and the shaders of the Steamling Upscaler, FSR 3.1 and SGSR 2 | GPL-3.0-or-later. SGSR 2: BSD-3-Clause (Qualcomm) |
| `bridges/` | The DLL that games load, in Rust. One file does DLSS, FSR 2, 3 and 4, and XeSS | GPL-3.0-or-later |
| `proto/` | What the DLL and the layer say to each other | GPL-3.0-or-later |
| `assets/` | The compiled shaders, and the FSR 4.1 Lite network | FSR: MIT (AMD). SGSR 2: BSD-3-Clause (Qualcomm) |
| `tests/` | Test games, and stand-ins for a Vulkan driver and an NPU | GPL-3.0-or-later |

## Building

You need Rust. The DLL also needs [llvm-mingw](https://github.com/mstorsjo/llvm-mingw) or MinGW.

```sh
rustup target add x86_64-pc-windows-gnu
NEURALSCALE_DLL_TARGET=x86_64-pc-windows-gnu scripts/build.sh out
```

That puts everything in `out/`, in the folders it's installed to. `scripts/build.sh` on its own
lists what else it can do, such as building for another kind of computer.

After changing a shader, compile it into `assets/`:

```sh
glslangValidator -V --target-env vulkan1.1 -o assets/steamling_build.spv layer/shaders/steamling_build.frag
```

## Settings

Set these in the environment of the game. On Steamling, Governor does it for you.

| Setting | What it does |
|---|---|
| `VK_INSTANCE_LAYERS=VK_LAYER_STEAMLING_neuralscale` | Loads the layer |
| `NEURALSCALE` | The upscaler, by its name in the table above. `auto` is the Steamling Upscaler, and `off` leaves the game alone but for `NEURALSCALE_TEXTURES` |
| `NEURALSCALE_SHARPNESS` | 0 to 100 |
| `NEURALSCALE_DIR` | Where the shaders are, if not in `/usr/share/neuralscale` |
| `NEURALSCALE_RENDER` | How many percent of the picture's width and height a game may draw at most, from 20. It gets that as its best quality, for games too heavy even at their own lowest |
| `NEURALSCALE_TEXTURES` | `low` or `lowest`: coarser textures and simpler filtering in any game, for less memory traffic |
| `NEURALSCALE_COLOR` | `srgb` or `pq`, for games whose colors come out wrong |
| `NEURALSCALE_AUTO_EXPOSURE=1` | Measures the brightness itself, for games that come out too dark or too bright |
| `NEURALSCALE_NO_DISPLAY_MV=1` | For games that smear or ghost when things move |
| `NEURALSCALE_OWN_CARD=1` | Lets the game see the real graphics card. Without it the game sees an RTX card, which is what makes it offer DLSS |
| `NEURALSCALE_VRAM_MB` | How much video memory the game gets to see. Without it, a game that sees an RTX card sees the 6 GB of one at most |
| `NEURALSCALE_RDR2=1` | Lets Red Dead Redemption 2 offer DLSS without an NVIDIA card |
| `NEURALSCALE_POWER` | `turbo` or `burst`: keeps the NPU fast instead of saving power |
| `NEURALSCALE_CTRL_FILE` | A file to change `backend`, `sharpness` and `enabled` while the game runs |
| `NEURALSCALE_STATUS_FILE` | A file to write what's going on to |
| `NEURALSCALE_TRIAL_FILE` | A file to delete once the game has run for a while, so a launcher can tell a game that never starts |
| `NEURALSCALE_LOG` | How much to say: `0` errors, `1` warnings, `2` everything |

## Tests

```sh
cargo test                                         # the parts that need no GPU
tests/compare.sh OLD.so NEW.so                     # do two builds make the same pictures?
tests/npu/run.sh NEW.so                            # FSR 4.1 Lite, on a stand-in for the NPU
tests/dll/run.sh neuralscale_bridge.dll vulkan.dll # games with each version of FSR, XeSS and DLSS
```

They don't need a real GPU: Mesa's software driver works too. Each script starts with what it needs.

`tests/replay` plays a small scene through the layer without a game. With `REPLAY_SCORE=1` it says how
close each upscaler comes to a picture drawn at full size. There's a street with brick walls, thin wires,
leaves, moving shadows and somebody walking past, and a road between houses with a fence, a rolling wheel
and rain:

```sh
NEURALSCALE=steamling REPLAY_SCORE=1 replay stroll 16
NEURALSCALE=steamling REPLAY_SCORE=1 replay drive 16
```

With `REPLAY_HURT=1`, or any other number, some frames come with sizes and values that make no sense.
Whatever a game sends, the layer has to stay inside the game's images and get back to a good picture.
With `REPLAY_OFF=12-18` and a `NEURALSCALE_CTRL_FILE` the upscaler is switched off for those frames.
With `REPLAY_STALL_MS=500` the third frame is sent off that much later, as in a game that has to wait
for its drive.

## Credits

NeuralScale started as
[Winlator-NeuralScale](https://github.com/michaelisomer-cyber/Winlator-NeuralScale) by
michaelisomer-cyber (omer), who allowed it to be reused with credit. The shaders, the network and
the way they're put to use come from there. The layer and the DLL have since been written again in
Rust, for Linux.

The FSR shaders and network are from AMD's FidelityFX SDK, and SGSR 2 is from Qualcomm's Snapdragon
Game Studios.
