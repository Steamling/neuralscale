//! Frames that say things about themselves that can't be true, as a game with a bug may, or one that
//! uses a library in a way nobody thought of.

use neuralscale_proto::{Frame, ImageRef};

pub struct Hurt {
    /// For the random numbers (xorshift).
    state: u64,
}

impl Hurt {
    pub fn new(seed: u64) -> Self { Self { state: seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1 } }

    fn below(&mut self, n: usize) -> usize {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        (self.state >> 20) as usize % n
    }

    fn one_of<T: Copy>(&mut self, all: &[T]) -> T { all[self.below(all.len())] }

    /// Some places in an image that's `size` big, and what's there instead of what should be.
    pub fn pixels(&mut self, size: [u32; 2]) -> [(u32, u32, [f32; 4]); 5] {
        std::array::from_fn(|_| (self.below(size[0] as usize) as u32, self.below(size[1] as usize) as u32, [self.one_of(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -5.0, 60000.0]); 4]))
    }

    /// Changes one to four things about a frame.
    pub fn frame(&mut self, frame: &mut Frame) {
        for _ in 0..=self.below(4) {
            self.one_thing(frame);
        }
    }

    fn one_thing(&mut self, f: &mut Frame) {
        match self.below(6) {
            0 => {
                let size = self.one_of(&[&mut f.render_w as *mut u32, &mut f.render_h, &mut f.output_w, &mut f.output_h]);
                // they're all inside the frame
                let size = unsafe { &mut *size };
                *size = self.one_of(&[0, 1, 7, *size / 2, *size + 1, *size * 2, 20_000, u32::MAX]);
            }
            1 | 2 => {
                let number = self.one_of(&[&mut f.jitter_x as *mut f32, &mut f.jitter_y, &mut f.mv_scale_x, &mut f.mv_scale_y, &mut f.pre_exposure, &mut f.sharpness, &mut f.camera_fov_y]);
                let number = unsafe { &mut *number };
                *number = self.one_of(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -1.0, 1e-30, 1e30, f32::MAX]);
            }
            3 => f.flags ^= 1 << self.below(32),
            4 => (f.api, f.quality) = (self.one_of(&[0, 3, 99, u32::MAX]), self.one_of(&[0, 1, 5, 99, u32::MAX])),
            _ => {
                let image = self.one_of(&[&mut f.color as *mut ImageRef, &mut f.depth, &mut f.motion, &mut f.output, &mut f.reactive, &mut f.exposure]);
                let image = unsafe { &mut *image };
                match self.below(4) {
                    0 => *image = ImageRef::default(),
                    1 => (image.width, image.height) = (self.one_of(&[0, 1, 20_000, u32::MAX]), self.one_of(&[0, 1, 20_000, u32::MAX])),
                    2 => image.format = 0,
                    _ => (image.x, image.y) = (self.one_of(&[0, 1, 100, 5000, u16::MAX]), self.one_of(&[0, 1, 100, 5000, u16::MAX])),
                }
            }
        }
    }
}
