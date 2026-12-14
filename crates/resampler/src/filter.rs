//
// Copyright (c) 2026, Daily
//
// SPDX-License-Identifier: BSD 2-Clause License
//

//! The polyphase filter between two rates, and one-shot resampling with it.

use std::f64::consts::PI;
use std::sync::{Arc, Mutex, PoisonError, Weak};

use crate::Error;
use crate::kernel::Kernel;

/// How much the filter attenuates what the output rate can't carry, and how
/// much of the lower rate's band it keeps flat.
const ATTENUATION_DB: f64 = 90.0;
const PASSBAND: f64 = 0.9;

/// Largest filter, in taps across all phases, a pair of rates may need.
const MAX_TAPS: f64 = (1u64 << 22) as f64;

/// Filters with at most this many phases compute four outputs per pass,
/// where the kernel can. Every output of a filter is computed the same way,
/// so how the input is chunked doesn't change the result, and with more
/// phases too few outputs in a chunk share each phase for four at a time to
/// pay off. Where the four-wide pass gives each output exactly what the
/// one-wide pass does, any filter computes four at a time where four outputs
/// in a chunk share a phase, and one at a time elsewhere.
const BLOCK_MAX_UP: usize = 4;

/// Eight taps on a 32-byte boundary, so every phase starts on one.
#[derive(Clone, Copy)]
#[repr(C, align(32))]
struct Block([f32; 8]);

#[derive(Clone, Copy, Default)]
struct Phase {
    /// Symmetric taps, computed on mirrored pairs.
    fold: bool,
    /// Dense: taps, padded to a multiple of 8. Folded: taps spanned.
    len: usize,
    /// Folded: taps of the first half, padded to a multiple of 8.
    hp: usize,
    /// Where the taps start in the arena.
    start: usize,
}

/// The polyphase Kaiser-windowed sinc filter between two rates.
///
/// A filter never changes once made, so any number of resamplers and threads
/// can share one. [`Filter::shared`] hands out one filter per pair of rates
/// for the whole process.
pub struct Filter {
    in_rate: u32,
    out_rate: u32,
    passthrough: bool,
    up: usize,
    down: usize,
    width: usize,
    /// The middle tap, on the input upsampled by up.
    center: usize,
    step_whole: usize,
    step_frac: usize,
    phases: Vec<Phase>,
    arena: Vec<Block>,
    kernel: Kernel,
    /// Outputs that share a phase are computed four at a time.
    dot4: bool,
    /// Samples past the input that a four-wide pass may read.
    pad: usize,
}

impl Filter {
    /// Designs the filter between two rates in Hz.
    ///
    /// Fails if either rate is zero, or if the rates are so close to each
    /// other's multiples that the filter would be too large to hold.
    pub fn new(in_rate: u32, out_rate: u32) -> Result<Filter, Error> {
        if in_rate == 0 || out_rate == 0 {
            return Err(Error::InvalidRate);
        }
        let kernel = Kernel::choose();
        let mut f = Filter {
            in_rate,
            out_rate,
            passthrough: in_rate == out_rate,
            up: 1,
            down: 1,
            width: 0,
            center: 0,
            step_whole: 1,
            step_frac: 0,
            phases: Vec::new(),
            arena: Vec::new(),
            kernel,
            dot4: false,
            pad: 0,
        };
        if f.passthrough {
            return Ok(f);
        }

        let divisor = gcd(in_rate, out_rate);
        f.up = (out_rate / divisor) as usize;
        f.down = (in_rate / divisor) as usize;
        f.step_whole = f.down / f.up;
        f.step_frac = f.down % f.up;
        f.dot4 = kernel.has_dot4() && (f.up <= BLOCK_MAX_UP || kernel.exact4());
        f.pad = if f.dot4 && !kernel.exact4() {
            3 * f.down
        } else {
            0
        };

        let up_rate = in_rate as f64 * f.up as f64;
        let nyquist = in_rate.min(out_rate) as f64 / 2.0;
        let transition = nyquist * (1.0 - PASSBAND);
        let estimate = (ATTENUATION_DB - 7.95) / (2.285 * 2.0 * PI * transition / up_rate) + 1.0;
        let whole = estimate.ceil();
        if whole + f.up as f64 > MAX_TAPS {
            return Err(Error::FilterTooLarge);
        }
        // An odd number of taps puts the filter's middle, where each output
        // sits, on a whole upsampled sample. Zeros pad it to whole phases.
        let taps = whole as usize | 1;
        f.width = taps.div_ceil(f.up);
        f.center = (taps - 1) / 2;

        let h = f.design_taps(f.width * f.up, taps);
        let stride = round8(f.width + 8);
        f.phases = vec![Phase::default(); f.up];
        f.arena = vec![Block([0.0; 8]); stride * f.up / 8];
        let can_fold = kernel.folds() && !f.dot4;
        let mut row = vec![0.0f32; f.width];
        // Each output's phase is step_frac past the last one's, so the phases
        // are stored in that order, and a run of outputs reads their taps in
        // a line.
        for k in 0..f.up {
            let p = ((k as u64 * f.step_frac as u64) % f.up as u64) as usize;
            for (j, tap) in row.iter_mut().enumerate() {
                *tap = h[(f.width - 1 - j) * f.up + p] as f32;
            }
            f.phases[p] = f.set_up_phase(&row, can_fold, stride * k);
        }
        Ok(f)
    }

    /// The filter between two rates in Hz that every caller of `shared` gets
    /// while any of them still holds it, made on first use.
    ///
    /// The filter is freed when the last one goes. That saves the most with
    /// 44.1 kHz rates, where a filter takes about 200 KB and a few
    /// milliseconds to build.
    pub fn shared(in_rate: u32, out_rate: u32) -> Result<Arc<Filter>, Error> {
        let mut shared = SHARED.lock().unwrap_or_else(PoisonError::into_inner);
        shared.retain(|(_, filter)| filter.strong_count() > 0);
        let found = shared
            .iter()
            .find(|(rates, _)| *rates == (in_rate, out_rate))
            .and_then(|(_, filter)| filter.upgrade());
        if let Some(filter) = found {
            return Ok(filter);
        }
        let filter = Arc::new(Filter::new(in_rate, out_rate)?);
        shared.push(((in_rate, out_rate), Arc::downgrade(&filter)));
        Ok(filter)
    }

    /// Input sample rate in Hz.
    pub fn in_rate(&self) -> u32 {
        self.in_rate
    }

    /// Output sample rate in Hz.
    pub fn out_rate(&self) -> u32 {
        self.out_rate
    }

    /// The dot-product kernel this filter computes its outputs with.
    pub fn kernel(&self) -> Kernel {
        self.kernel
    }

    /// Input frames it takes for the last input to reach a streaming
    /// resampler's output.
    pub fn delay(&self) -> usize {
        if self.passthrough {
            0
        } else {
            self.center.div_ceil(self.up)
        }
    }

    /// Number of output frames a one-shot resample of `in_frames` frames
    /// gives: the clip's length at the output rate, rounded to the nearest
    /// frame.
    pub fn resample_len(&self, in_frames: usize) -> usize {
        if self.passthrough {
            return in_frames;
        }
        let (up, down) = (self.up as u128, self.down as u128);
        ((in_frames as u128 * 2 * up + down) / (2 * down)) as usize
    }

    /// Resamples a whole clip of `channels` interleaved channels into
    /// `output`, which holds `resample_len` frames, and returns the number of
    /// frames written.
    ///
    /// Output frame n is the clip at input frame n × in_rate / out_rate. The
    /// clip is taken to be silent before and after.
    pub(crate) fn resample(
        &self,
        channels: usize,
        input: &[i16],
        output: &mut [i16],
    ) -> Result<usize, Error> {
        let in_frames = input.len() / channels;
        let count = self.resample_len(in_frames);
        let samples = count * channels;
        if self.passthrough {
            output[..samples].copy_from_slice(input);
            return Ok(count);
        }
        if count == 0 {
            return Ok(0);
        }

        // Silence before the clip fills the first window, and silence after
        // it the windows that reach past its end. The padding lets the last
        // dot product read whole SIMD registers, and four-wide passes read
        // further.
        let hist = self.width - 1;
        let reach = (self.center + (count - 1) * self.down) / self.up + self.width;
        let len = reach.max(hist + in_frames) + 8 + self.pad;
        let mut b = zeros(len)?;
        for c in 0..channels {
            load_channel(&mut b[hist..hist + in_frames], input, channels, c);
            self.filter_channel(&b, self.center, count, channels, &mut output[c..samples]);
        }
        Ok(count)
    }

    pub(crate) fn is_passthrough(&self) -> bool {
        self.passthrough
    }

    pub(crate) fn up(&self) -> usize {
        self.up
    }

    pub(crate) fn down(&self) -> usize {
        self.down
    }

    /// Samples of history a streaming resampler keeps for each channel.
    pub(crate) fn history(&self) -> usize {
        self.width.saturating_sub(1)
    }

    /// Samples past the input that the filter may read.
    pub(crate) fn tail(&self) -> usize {
        8 + self.pad
    }

    /// A Kaiser-windowed sinc low-pass with `taps` coefficients, padded with
    /// zeros to `length`, to be split into one reversed filter per phase:
    /// phase p, tap j is h[(width - 1 - j) * up + p].
    fn design_taps(&self, length: usize, taps: usize) -> Vec<f64> {
        let up_rate = self.in_rate as f64 * self.up as f64;
        let nyquist = self.in_rate.min(self.out_rate) as f64 / 2.0;
        let transition = nyquist * (1.0 - PASSBAND);
        let cutoff = nyquist - transition / 2.0;
        let beta = 0.1102 * (ATTENUATION_DB - 8.7);
        let i0_beta = bessel_i0(beta);
        let alpha = (taps - 1) as f64 / 2.0;
        let mut h = vec![0.0f64; length];
        let mut sum = 0.0;
        for (k, tap) in h[..taps].iter_mut().enumerate() {
            let x = 2.0 * cutoff / up_rate * (k as f64 - alpha);
            let sinc = if x == 0.0 {
                1.0
            } else {
                (PI * x).sin() / (PI * x)
            };
            let ratio = if alpha > 0.0 {
                (k as f64 - alpha) / alpha
            } else {
                0.0
            };
            let window = bessel_i0(beta * (1.0 - ratio * ratio).max(0.0).sqrt()) / i0_beta;
            *tap = sinc * window;
            sum += *tap;
        }
        let scale = self.up as f64 / sum;
        for tap in &mut h[..taps] {
            *tap *= scale;
        }
        h
    }

    /// Stores one phase's taps in the arena at `start`.
    fn set_up_phase(&mut self, taps: &[f32], can_fold: bool, start: usize) -> Phase {
        let width = taps.len();
        let peak = taps.iter().fold(0.0f32, |peak, t| peak.max(t.abs()));
        let symmetric = can_fold
            && width >= 16
            && (0..width / 2).all(|j| (taps[j] - taps[width - 1 - j]).abs() <= 1e-6 * peak);

        let store = &mut self.arena_mut()[start..];
        if symmetric {
            let half = width.div_ceil(2);
            let hp = round8(half);
            store[..hp].fill(0.0);
            store[..half].copy_from_slice(&taps[..half]);
            // The middle tap of an odd filter pairs with itself.
            if width % 2 == 1 {
                store[half - 1] *= 0.5;
            }
            Phase {
                fold: true,
                len: width,
                hp,
                start,
            }
        } else {
            let len = round8(width);
            store[..len].fill(0.0);
            store[..width].copy_from_slice(taps);
            Phase {
                fold: false,
                len,
                hp: 0,
                start,
            }
        }
    }

    fn arena(&self) -> &[f32] {
        // SAFETY: a Block is eight f32s with no padding between blocks.
        unsafe { std::slice::from_raw_parts(self.arena.as_ptr().cast(), self.arena.len() * 8) }
    }

    fn arena_mut(&mut self) -> &mut [f32] {
        // SAFETY: as in arena.
        unsafe {
            std::slice::from_raw_parts_mut(self.arena.as_mut_ptr().cast(), self.arena.len() * 8)
        }
    }

    /// Filters one channel's buffer into every stride-th sample of out.
    /// Output n sits at n * down on the input upsampled by up; `offset` is
    /// where the first output sits relative to the first input there.
    pub(crate) fn filter_channel(
        &self,
        b: &[f32],
        offset: usize,
        count: usize,
        stride: usize,
        out: &mut [i16],
    ) {
        if self.dot4 {
            self.filter_channel4(b, offset, count, stride, out);
            return;
        }
        let arena = self.arena();
        let mut start = offset / self.up;
        let mut phase = offset % self.up;
        for n in 0..count {
            let ph = &self.phases[phase];
            let w = &b[start..];
            let v = if ph.fold {
                self.kernel
                    .fold(w, ph.len, &arena[ph.start..ph.start + ph.hp])
            } else {
                self.kernel.dot(w, &arena[ph.start..ph.start + ph.len])
            };
            out[n * stride] = to_i16(v);
            start += self.step_whole;
            phase += self.step_frac;
            if phase >= self.up {
                phase -= self.up;
                start += 1;
            }
        }
    }

    /// Like filter_channel, four outputs per pass. Outputs n, n + up, n + 2 up
    /// and n + 3 up use the same phase, with windows down samples apart, so
    /// each block of 4 up outputs starts 4 down samples after the last, on
    /// the same phase. Where fewer than four outputs on a phase are left, an
    /// exact kernel computes them one at a time; otherwise lanes past count
    /// read the padding, and their results are dropped.
    fn filter_channel4(
        &self,
        b: &[f32],
        offset: usize,
        count: usize,
        stride: usize,
        out: &mut [i16],
    ) {
        let arena = self.arena();
        let (up, down) = (self.up, self.down);
        let exact = self.kernel.exact4();
        let mut block_start = offset / up;
        let block_phase = offset % up;
        let mut first = 0;
        while first < count {
            let left = count - first;
            let mut start = block_start;
            let mut phase = block_phase;
            for k in 0..up.min(left) {
                let ph = &self.phases[phase];
                let taps = &arena[ph.start..ph.start + ph.len];
                let mut v = [0.0f32; 4];
                if k + 3 * up < left || !exact {
                    self.kernel.dot4(&b[start..], down, taps, &mut v);
                } else {
                    for (i, v) in v
                        .iter_mut()
                        .enumerate()
                        .take_while(|(i, _)| k + i * up < left)
                    {
                        *v = self.kernel.dot(&b[start + i * down..], taps);
                    }
                }
                for (i, v) in v.iter().enumerate().take_while(|(i, _)| k + i * up < left) {
                    out[(first + k + i * up) * stride] = to_i16(*v);
                }
                start += self.step_whole;
                phase += self.step_frac;
                if phase >= up {
                    phase -= up;
                    start += 1;
                }
            }
            first += 4 * up;
            block_start += 4 * down;
        }
    }
}

impl std::fmt::Debug for Filter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Filter")
            .field("in_rate", &self.in_rate)
            .field("out_rate", &self.out_rate)
            .field("phases", &self.up)
            .field("width", &self.width)
            .field("kernel", &self.kernel)
            .finish_non_exhaustive()
    }
}

/// Filters every resampler made with [`Filter::shared`] uses, by rates.
type SharedFilters = Vec<((u32, u32), Weak<Filter>)>;
static SHARED: Mutex<SharedFilters> = Mutex::new(Vec::new());

/// Number of filters [`Filter::shared`] is handing out.
///
/// For the Python package's tests. It's hidden from the docs because it isn't
/// part of the crate's API, and it can change or go in any release.
#[doc(hidden)]
pub fn shared_filter_count() -> usize {
    let shared = SHARED.lock().unwrap_or_else(PoisonError::into_inner);
    shared
        .iter()
        .filter(|(_, filter)| filter.strong_count() > 0)
        .count()
}

/// A buffer of `len` zeros, or OutOfMemory.
pub(crate) fn zeros(len: usize) -> Result<Vec<f32>, Error> {
    let mut b = Vec::new();
    b.try_reserve_exact(len).map_err(|_| Error::OutOfMemory)?;
    b.resize(len, 0.0);
    Ok(b)
}

/// Copies channel `c` of interleaved frames into `b` as floats.
pub(crate) fn load_channel(b: &mut [f32], input: &[i16], channels: usize, c: usize) {
    if channels == 1 {
        for (dst, &s) in b.iter_mut().zip(input) {
            *dst = s as f32;
        }
    } else {
        for (dst, &s) in b.iter_mut().zip(input.iter().skip(c).step_by(channels)) {
            *dst = s as f32;
        }
    }
}

/// Rounds to the nearest integer, ties to even, and clamps to 16 bits.
#[inline]
fn to_i16(v: f32) -> i16 {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{_mm_cvtss_si64, _mm_set_ss};
        // SAFETY: SSE is part of x86-64. The conversion rounds the way the
        // CPU is set to, which is to nearest, ties to even.
        let rounded = unsafe { _mm_cvtss_si64(_mm_set_ss(v)) };
        rounded.clamp(i16::MIN as i64, i16::MAX as i64) as i16
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        // `as` saturates to the i16 range.
        v.round_ties_even() as i16
    }
}

fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term) = (1.0f64, 1.0f64);
    let q = x * x / 4.0;
    for k in 1..500 {
        term *= q / (k as f64 * k as f64);
        sum += term;
        if term < sum * 1e-17 {
            break;
        }
    }
    sum
}

fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn round8(n: usize) -> usize {
    (n + 7) & !7
}
