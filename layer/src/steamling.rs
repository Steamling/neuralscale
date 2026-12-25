//! The Steamling Upscaler, our own, made for Adreno. Like the others it builds each picture up from
//! what earlier frames saw. It gets by with less memory traffic, which is what a handheld is short
//! of: it draws instead of computing, so its pictures stay compressed, keeps one full-size picture
//! where SGSR 2 writes four, and finishes in the game's own image.
//!
//! Three drawings: `track` (where everything was a frame ago, and if it could be seen), `build`
//! (the past and this frame's pixels become the new picture) and `finish` (sharpen, and turn it
//! back into the game's colors).

use crate::gpu::{bind, bytes, descriptor_sets, Bind, Commands, DescriptorPool, Drawing, Gpu, Image, Old, Rect, Timer, Use, Views, SLOTS, TEXTURE};
use crate::inputs::{hand_over, Done, Inputs, Job, Params, Reason, Samplers, Steady};
use crate::say;
use crate::upscaler::Engine;
use ash::vk;
use neuralscale_proto::flag;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const HDR: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
/// How many textures each of the three can have, the exposure first.
const TEXTURES: usize = 7;

/// The push constants.
#[repr(C)]
#[derive(Clone, Copy)]
struct Frame {
    params: Params,
    last_render: [u32; 2],
}

/// Two images of a kind, each made from the other in turn.
type Pair = [Image; 2];

/// The images we keep.
struct Kept {
    track: Pair,
    picture: Pair,
}

/// `finish` for one format of the game's output.
struct Finish {
    format: vk::Format,
    drawing: Drawing,
}

pub struct Steamling {
    timer: Timer,
    kept: Option<Kept>,
    /// Where the finished picture goes if the game's own image can't be drawn into.
    aside: Option<Image>,
    empty: Image,
    _pool: DescriptorPool,
    /// For each slot, those of the three drawings.
    sets: [[vk::DescriptorSet; 3]; SLOTS],
    track: Drawing,
    build: Drawing,
    /// Games stay with one format, and seldom use a second.
    finish: Vec<Finish>,
    samplers: Samplers,
    steady: Steady,
    reset: bool,
    frames: u64,
    /// The render's size a frame ago.
    last_render: [u32; 2],
    /// Images of other sizes that the GPU may still be using.
    old: Old<[Option<Pair>; 2]>,
    old_aside: Old<Image>,
    assets: PathBuf,
    gpu: Arc<Gpu>,
}

fn drawing(gpu: &Arc<Gpu>, assets: &Path, name: &str, format: vk::Format) -> Option<Drawing> {
    Drawing::new(gpu, &assets.join("steamling.spv"), &assets.join(format!("steamling_{name}.spv")), TEXTURES as u32, size_of::<Frame>(), format)
}

impl Steamling {
    fn set_up(gpu: &Arc<Gpu>, assets: &Path) -> Option<Self> {
        let (track, build, finish) = (drawing(gpu, assets, "track", HDR)?, drawing(gpu, assets, "build", HDR)?, drawing(gpu, assets, "finish", HDR)?);
        let layouts = [[track.set(), build.set(), finish.set()]; SLOTS].as_flattened().to_vec();
        let sets = layouts.len() as u32;
        let (pool, sets) = descriptor_sets(gpu, sets, &[(TEXTURE, sets * TEXTURES as u32)], &layouts)?;
        Some(Self {
            timer: Timer::new(gpu),
            kept: None,
            aside: None,
            empty: Image::new(gpu, 1, 1, HDR, vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)?,
            _pool: pool,
            sets: std::array::from_fn(|slot| std::array::from_fn(|n| sets[slot * 3 + n])),
            track,
            build,
            finish: vec![Finish { format: HDR, drawing: finish }],
            samplers: Samplers::new(gpu)?,
            steady: Steady::default(),
            reset: true,
            frames: 0,
            last_render: [1; 2],
            old: Old::default(),
            old_aside: Old::default(),
            assets: assets.into(),
            gpu: gpu.clone(),
        })
    }

    /// Makes the images for these sizes, unless the ones there will do. Games with a dynamic
    /// resolution change their render size all the time, so what's as large as the render only ever
    /// grows, and the picture built up so far stays.
    fn resize(&mut self, render: (u32, u32), output: (u32, u32)) -> Option<()> {
        let size = |i: &Image| (i.w, i.h);
        let kept = self.kept.take();
        let had = kept.as_ref().map(|k| size(&k.track[0])).unwrap_or_default();
        let room = (had.0.max(render.0), had.1.max(render.1));
        let picture_fits = kept.as_ref().is_some_and(|k| size(&k.picture[0]) == output);
        if had == room && picture_fits {
            self.kept = kept;
            return Some(());
        }
        let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
        let two = |(w, h): (u32, u32)| Some([Image::new(&self.gpu, w, h, HDR, usage)?, Image::new(&self.gpu, w, h, HDR, usage)?]);
        let (track, picture) = kept.map(|k| (k.track, k.picture)).unzip();
        let (track, old_track) = if had == room { (track, None) } else { (None, track) };
        let (picture, old_picture) = if picture_fits { (picture, None) } else { (None, picture) };
        self.old.keep(self.frames, Some([old_track, old_picture]));
        self.reset |= !picture_fits;
        self.kept = Some(Kept { track: track.or_else(|| two(room))?, picture: picture.or_else(|| two(output))? });
        say!(INFO, "Steamling Upscaler: {}x{} to {}x{}", render.0, render.1, output.0, output.1);
        Some(())
    }

    /// Which `finish` goes with the game's output.
    fn finish_for(&mut self, format: vk::Format) -> Option<usize> {
        if let Some(i) = self.finish.iter().position(|f| f.format == format) {
            return Some(i);
        }
        let drawing = drawing(&self.gpu, &self.assets, "finish", format)?;
        self.finish.push(Finish { format, drawing });
        Some(self.finish.len() - 1)
    }

    /// Somewhere to finish the picture that isn't the game's image.
    fn aside(&mut self, output: (u32, u32)) -> Option<()> {
        if self.aside.as_ref().is_some_and(|a| (a.w, a.h) == output) {
            return Some(());
        }
        self.old_aside.keep(self.frames, self.aside.take());
        self.aside = Some(Image::new(&self.gpu, output.0, output.1, HDR, vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC)?);
        Some(())
    }
}

impl Engine for Steamling {
    fn new(gpu: &Arc<Gpu>, assets: &Path) -> Result<Self, Reason> {
        if !gpu.has.draw {
            return Err("steamling_cannot_draw".into());
        }
        Self::set_up(gpu, assets).ok_or("missing_steamling_shaders".into()).inspect(|_| say!(INFO, "Steamling Upscaler is ready"))
    }

    fn reset(&mut self) {
        self.reset = true;
        self.steady.forget();
    }

    fn upscale(&mut self, views: &mut Views, raw: vk::CommandBuffer, job: &Job) -> Result<Done, Reason> {
        let render = job.render;
        let output = (job.out_w, job.out_h);
        self.old.tidy(self.frames);
        self.old_aside.tidy(self.frames);
        self.resize(render, output).ok_or("steamling_alloc_failed")?;
        let inputs = Inputs::new(&self.gpu, views, job, true).ok_or("steamling_view_failed")?.for_drawing();
        let target = job.output.known().filter(|_| job.output_drawable);
        let target = target.and_then(|o| Some((views.get(&self.gpu, o.image, o.format, vk::ImageAspectFlags::COLOR)?, self.finish_for(o.format)?)));
        if target.is_none() {
            self.aside(output).ok_or("steamling_alloc_failed")?;
        }
        let Some(kept) = &mut self.kept else { return Err("steamling_alloc_failed".into()) };
        let cmd = Commands { gpu: &self.gpu, raw };

        let slot = self.frames as usize % SLOTS;
        let now = slot % 2;
        let before = now ^ 1;
        let reset = std::mem::take(&mut self.reset) || !kept.picture[before].ready || job.flag(flag::RESET);
        cmd.clear_if_fresh(&mut self.empty, Use::LOOK);
        cmd.clear_if_fresh(&mut kept.track[before], Use::LOOK);
        cmd.clear_if_fresh(&mut kept.picture[before], Use::LOOK);

        let [track, build, finish] = self.sets[slot];
        let exact = |view| Bind::Texture(self.samplers.exact.raw, view);
        let smooth = |view| Bind::Texture(self.samplers.smooth.raw, view);
        let empty = self.empty.view();
        let or_empty = |view: Option<_>| exact(view.unwrap_or(empty));
        let exposure = or_empty(inputs.exposure);
        let textures: [(_, &[Bind]); 3] = [
            (
                track,
                &[
                    exposure,
                    or_empty(inputs.depth),
                    or_empty(inputs.motion),
                    or_empty(inputs.reactive),
                    exact(kept.track[before].view()),
                    exact(inputs.color),
                    smooth(kept.picture[before].view()),
                ],
            ),
            (build, &[exposure, exact(inputs.color), exact(kept.track[now].view()), smooth(kept.picture[before].view())]),
            (finish, &[exposure, exact(kept.picture[now].view())]),
        ];
        // the bindings a shader doesn't have need something too
        let all = |(set, given): &(vk::DescriptorSet, &[Bind])| std::array::from_fn::<_, TEXTURES, _>(|i| (*set, i as u32, given.get(i).copied().unwrap_or(exact(empty))));
        bind(&self.gpu, &textures.iter().flat_map(all).collect::<Vec<_>>());
        inputs.take(&cmd);

        let sharpness = if job.sharpness.is_finite() { job.sharpness.clamp(0.0, 1.0) } else { 0.0 };
        let mut frame = Frame { params: Params::new(&mut self.steady, job, &inputs, render, reset, sharpness), last_render: self.last_render };
        self.last_render = [render.0, render.1];
        self.timer.begin(&cmd);

        for (drawing, set, images, (w, h)) in [(&self.track, track, &mut kept.track, render), (&self.build, build, &mut kept.picture, output)] {
            let image = &mut images[now];
            cmd.draw_next(image, Use::LOOK);
            image.ready = true;
            cmd.draw(drawing, set, bytes(&frame), image.view(), Rect::of(w, h));
            cmd.change(image.raw(), Use::DRAW, Use::LOOK);
        }

        let mut how = "ok_steamling";
        if let Some((view, which)) = target {
            let (to, given) = (job.output.image, &job.frame.output);
            let layout = given.layout_or(vk::ImageLayout::GENERAL);
            cmd.change(to, Use::game(layout), Use::DRAW);
            cmd.draw(&self.finish[which].drawing, finish, bytes(&frame), view, Rect { x: given.x.into(), y: given.y.into(), w: output.0, h: output.1 });
            cmd.change(to, Use::DRAW, Use::game(layout));
        } else if let Some(aside) = &mut self.aside {
            frame.params.output_origin = 0;
            cmd.draw_next(aside, Use::COPY_FROM);
            aside.ready = true;
            cmd.draw(&self.finish[0].drawing, finish, bytes(&frame), aside.view(), Rect::of(output.0, output.1));
            hand_over(&cmd, aside, Use::DRAW, job);
            how = "ok_steamling_copied";
        }
        inputs.give_back(&cmd);
        self.timer.end(&cmd);
        self.frames += 1;
        Ok(Done { gpu_us: self.timer.last_us, frames: self.frames, how: how.into() })
    }
}
