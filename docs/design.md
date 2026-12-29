# How NeuralScale is put together

For people who work on NeuralScale, or want to know why it is the way it is. To use it, read
Steamling's [Governor guide](https://github.com/Steamling/steamling/blob/main/docs/governor.md#neuralscale).

## What it has to do

In this order. When two of them clash, the one further up wins.

| | Goal | What that means |
|---|---|---|
| 1 | **It works by itself** | Nobody should need to know what an upscaler is. A game that can be upscaled is. |
| 2 | **It never makes a game worse** | A game that ran before still runs, and there's always a picture, whatever breaks. |
| 3 | **Many games** | DLSS, FSR 2, 3 and 4 and XeSS, on DirectX 11 and 12 and Vulkan. |
| 4 | **It costs little** | It has to give back far more time and battery than it takes. |
| 5 | **It looks good** | Measured, not guessed. |

The handheld it's made for first is the Retroid Pocket 6: a Snapdragon 8 Gen 2 with an Adreno 740, 8
or 12 GB of memory shared by everything, and a 1920x1080 screen.

## The parts

```
 steamling-game-launch              which games, which upscaler, what goes where
        |  NEURALSCALE_... variables
        v
 +----------------------- the game's process -----------------------+
 |                                                                  |
 |  the game (x86-64, Windows)                                      |
 |     |  DLSS, FSR or XeSS, as the game knows them                 |
 |     v                                                            |
 |  bridge DLL (x86-64, Windows)     bridges/   says what's in a    |
 |     |                                        frame, draws nothing |
 |     |  a mailbox, and a doorbell  proto/                         |
 |     v                                                            |
 |  Vulkan layer (ARM64, Linux)      layer/     adds the upscaler's |
 |     |                                        work to the frame   |
 |     v                                                            |
 |  the graphics driver                                             |
 +------------------------------------------------------------------+
        |  status file                 ^  control file
        v                              |
 Governor                           shows what it does, and changes it while the game runs
```

**The DLL** answers the game in the library's own terms, so it has to match every struct AMD, Intel
and NVIDIA ever published. It's one file for all of them, and holds no upscaler.

**The mailbox** is a small buffer that both sides can see. The DLL describes a frame in it and records a
`vkCmdUpdateBuffer`. The layer sees that call, recognizes the buffer and records the upscaler's work in
its place. So the work lands exactly where the game wants it, on the game's own queue, and nothing has
to be waited for.

**The layer** is a native ARM library, so none of this runs through the x86 translation. It keeps the
upscalers behind one small interface (`Engine`): set up, start over, upscale one frame.

**The NPU** has a thread of its own, since some of what it does takes seconds. The GPU goes on with the
frame before while it works.

## What happens when something goes wrong

| What | Then |
|---|---|
| The upscaler isn't ready yet | It's set up on its own thread, from the moment the game loads the DLL. Until then the picture is stretched. After a switch, the one from before goes on. |
| An upscaler can't do a frame | The next in line does it: Steamling Upscaler, SGSR 2, FSR 3.1, and in the end a plain stretch. |
| The driver won't turn on what we ask for | The game gets its device without it. |
| The NPU stops answering | The GPU takes over for the rest of the game. |
| The layer isn't there | The DLL stretches the picture itself. |
| A frame makes no sense | Every size is checked against the real images, and numbers that can't be true are left out. A pixel that isn't a number is gone again with the next frame. |
| The game doesn't start with it | After two tries, Automatic leaves the game alone until something is updated. |

## Decisions

| Decision | Instead of | Because | The price |
|---|---|---|---|
| Take the place of the game's own library | A mod for each game | It works in games nobody has looked at | Can't reach FSR that's built into a game's program |
| Do the work in a Vulkan layer | Doing it in the DLL | Native code, and one place for three APIs | A doorbell and a fixed layout between two kinds of processor |
| Our own upscaler, which draws | Computing, like all others | Adreno keeps pictures it draws compressed, and it can finish in the game's own image | Needs dynamic rendering, and a queue that can draw |
| The Steamling Upscaler for everyone | FSR 4 Lite, the best looking by a little | It takes 1.6 ms a frame instead of 7.6 | A bit less detail in slow games |
| Measure how bright a frame is if the game doesn't say | Taking its colors as they are | Some games hand over light as it is outside, thousands of times brighter or darker than a screen. That cost up to 9 dB | A thousand looks at the picture a frame, all in one small shader |
| Change the past along with the exposure | Letting it catch up by itself | While a camera gets used to the light, the past would be too bright or too dark, and whatever moves would leave a trail. That cost 6 dB | One more small pass for games with an exposure image |
| Say it's an RTX 2060 | Saying what it is | Games only offer DLSS on an RTX card | Games may pick settings meant for one. DXVK and vkd3d still hear the truth |
| Read the settings from files | A connection to Governor | Works in a container, and nothing can hang | Up to a tenth of a second late |

## Upscaling for every kind of game

| The game | What it gets |
|---|---|
| Has DLSS, or FSR 2 or newer or XeSS in a file of its own | NeuralScale |
| Has none, and draws smaller than the screen | Snapdragon GSR 1 in Steamling's gamescope. It only sees the finished picture, so it can't add detail, but it's sharp, and works with everything. |
| Draws at the screen's size | Nothing. There's nothing to gain. |

A game that's too heavy even at its own lowest settings gets more help from Governor's Lower Graphics.
NeuralScale does two parts of that, since it sits below every API: `NEURALSCALE_RENDER` answers the game
with a smaller size to draw at, and `NEURALSCALE_TEXTURES` makes its textures coarser.

## How it's checked

Without a handheld, on Mesa's software driver:

- `tests/replay` plays a scene and says how close each upscaler comes to a picture drawn at full size.
  There's a street, where everything moves alike, and a road, where nothing does. Tune on one and check
  on the other: the first version of our own upscaler was only ever tried on the street, and left red
  smears on the road.
- The same with frames whose sizes and values make no sense, and with Vulkan's validation on.
- `tests/dll` builds small games with the headers of each version of FSR, XeSS and DLSS.
- `tests/npu` has a stand-in for the NPU that is slow, breaks or never answers.

How fast it is can only be measured on the handheld.

## What to look at again later

- **FSR inside a game's program.** Some games would need their code searched for it as they start.
- **Shading in blocks of 2x2.** The Adreno 740 can do that for a whole pass. It would make any heavy game
  lighter, but the right passes have to be picked, or the picture turns to mush.
- **Unreal Engine's own upscaler** for its games that ship no other. It's better than what gamescope can
  do from the finished picture.
- **A weaker card than the RTX 2060** to tell games about, if many of them turn out to start with
  settings that are too high.
- **The NPU for games without an upscaler.** It could sharpen the finished picture, a frame late.
