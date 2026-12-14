//
// Copyright (c) 2026, Daily
//
// SPDX-License-Identifier: BSD 2-Clause License
//

//! Streaming and one-shot resamplers.

use std::sync::Arc;

use crate::Error;
use crate::filter::{Filter, load_channel};
use crate::kernel::Kernel;

fn check_channels(channels: usize) -> Result<(), Error> {
    if channels == 0 {
        Err(Error::InvalidChannels)
    } else {
        Ok(())
    }
}

fn whole_frames(samples: usize, channels: usize) -> Result<usize, Error> {
    if samples % channels == 0 {
        Ok(samples / channels)
    } else {
        Err(Error::PartialFrame)
    }
}

/// One-shot resampler for whole clips of 16-bit PCM.
///
/// Its output lines up with its input and holds the clip's length at the
/// output rate, rounded to the nearest sample: output frame n is the clip at
/// input frame n × in_rate / out_rate, with the clip taken to be silent
/// before and after. A call doesn't change the resampler, so threads can
/// share one. With more than one channel, audio is interleaved frames and
/// each channel is filtered on its own.
#[derive(Clone, Debug)]
pub struct Resampler {
    filter: Arc<Filter>,
    channels: usize,
}

impl Resampler {
    /// A resampler between two rates in Hz for `channels` interleaved
    /// channels, using the filter [`Filter::shared`] gives for the rates.
    pub fn new(in_rate: u32, out_rate: u32, channels: usize) -> Result<Resampler, Error> {
        check_channels(channels)?;
        Resampler::with_filter(Filter::shared(in_rate, out_rate)?, channels)
    }

    /// A resampler for `channels` interleaved channels that filters with
    /// `filter`.
    pub fn with_filter(filter: Arc<Filter>, channels: usize) -> Result<Resampler, Error> {
        check_channels(channels)?;
        Ok(Resampler { filter, channels })
    }

    /// The filter this resampler uses.
    pub fn filter(&self) -> &Arc<Filter> {
        &self.filter
    }

    /// Number of interleaved channels.
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// The dot-product kernel in use.
    pub fn kernel(&self) -> Kernel {
        self.filter.kernel()
    }

    /// Number of output frames `in_frames` input frames give.
    pub fn output_len(&self, in_frames: usize) -> usize {
        self.filter.resample_len(in_frames)
    }

    /// Resamples a whole clip of interleaved frames into `output` and returns
    /// the number of samples written.
    ///
    /// Fails if `input` holds a partial frame.
    ///
    /// # Panics
    ///
    /// If `output` holds fewer than [`output_len`](Self::output_len) frames.
    pub fn resample(&self, input: &[i16], output: &mut [i16]) -> Result<usize, Error> {
        whole_frames(input.len(), self.channels)?;
        self.filter.resample(self.channels, input, output)
    }

    /// Resamples a whole clip of interleaved frames into a new vector.
    pub fn resample_to_vec(&self, input: &[i16]) -> Result<Vec<i16>, Error> {
        let frames = whole_frames(input.len(), self.channels)?;
        let mut output = vec![0; self.output_len(frames) * self.channels];
        self.resample(input, &mut output)?;
        Ok(output)
    }
}

/// Streaming resampler for 16-bit PCM whose output keeps pace with its input.
///
/// Every [`process`](Self::process) call returns exactly the audio its input
/// amounts to at the output rate, carrying any fraction of a sample into the
/// next call, so equal chunks in give equal chunks out, the first one
/// included. The filter delays the audio by a few milliseconds instead of
/// holding output back; [`flush`](Self::flush) returns that delayed end. With
/// more than one channel, audio is interleaved frames and each channel is
/// filtered on its own.
#[derive(Clone, Debug)]
pub struct StreamResampler {
    filter: Arc<Filter>,
    channels: usize,
    /// One buffer per channel: history() samples of history, the input, then
    /// tail() samples of padding.
    bufs: Vec<Vec<f32>>,
    /// Audio has gone in since the last reset.
    pending: bool,
    /// Where the next output sits past the first new input, on the input
    /// upsampled by up. Always less than down.
    offset: u64,
}

impl StreamResampler {
    /// A streaming resampler between two rates in Hz for `channels`
    /// interleaved channels, using the filter [`Filter::shared`] gives for
    /// the rates.
    pub fn new(in_rate: u32, out_rate: u32, channels: usize) -> Result<StreamResampler, Error> {
        check_channels(channels)?;
        StreamResampler::with_filter(Filter::shared(in_rate, out_rate)?, channels)
    }

    /// A streaming resampler for `channels` interleaved channels that
    /// filters with `filter`.
    pub fn with_filter(filter: Arc<Filter>, channels: usize) -> Result<StreamResampler, Error> {
        check_channels(channels)?;
        Ok(StreamResampler {
            filter,
            channels,
            bufs: vec![Vec::new(); channels],
            pending: false,
            offset: 0,
        })
    }

    /// The filter this resampler uses.
    pub fn filter(&self) -> &Arc<Filter> {
        &self.filter
    }

    /// Number of interleaved channels.
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// The dot-product kernel in use.
    pub fn kernel(&self) -> Kernel {
        self.filter.kernel()
    }

    /// Input frames it takes for the last input to reach the output.
    pub fn delay(&self) -> usize {
        self.filter.delay()
    }

    /// Number of output frames the next [`process`](Self::process) call with
    /// `in_frames` input frames gives.
    pub fn output_len(&self, in_frames: usize) -> usize {
        let f = &self.filter;
        if f.is_passthrough() {
            return in_frames;
        }
        let total = in_frames as u128 * f.up() as u128;
        let offset = self.offset as u128;
        if total > offset {
            (total - offset).div_ceil(f.down() as u128) as usize
        } else {
            0
        }
    }

    /// Number of output frames [`flush`](Self::flush) gives now.
    pub fn flush_len(&self) -> usize {
        self.output_len(self.flush_frames())
    }

    /// Resamples a chunk of interleaved frames into `output` and returns the
    /// number of samples written.
    ///
    /// Fails if `input` holds a partial frame, or if the resampler's buffers
    /// can't grow to hold it.
    ///
    /// # Panics
    ///
    /// If `output` holds fewer than [`output_len`](Self::output_len) frames.
    pub fn process(&mut self, input: &[i16], output: &mut [i16]) -> Result<usize, Error> {
        let channels = self.channels;
        let in_frames = whole_frames(input.len(), channels)?;
        let count = self.output_len(in_frames);
        let samples = count * channels;
        assert!(
            output.len() >= samples,
            "output holds {} samples, needs {samples}",
            output.len()
        );
        let f = Arc::clone(&self.filter);
        if f.is_passthrough() {
            output[..samples].copy_from_slice(input);
            return Ok(samples);
        }
        if in_frames == 0 {
            return Ok(0);
        }

        let hist = f.history();
        let tail = f.tail();
        let need = hist + in_frames + tail;
        for buf in &mut self.bufs {
            if buf.len() < need {
                buf.try_reserve_exact(need - buf.len())
                    .map_err(|_| Error::OutOfMemory)?;
                buf.resize(need, 0.0);
            }
        }

        for (c, buf) in self.bufs.iter_mut().enumerate() {
            load_channel(&mut buf[hist..hist + in_frames], input, channels, c);
            buf[hist + in_frames..need].fill(0.0);
            // A short chunk can amount to less than one output frame.
            if count > 0 {
                let out = &mut output[c..samples];
                f.filter_channel(buf, self.offset as usize, count, channels, out);
            }
            buf.copy_within(in_frames..in_frames + hist, 0);
        }
        self.offset =
            self.offset + count as u64 * f.down() as u64 - in_frames as u64 * f.up() as u64;
        self.pending = true;
        Ok(samples)
    }

    /// Resamples a chunk of interleaved frames into a new vector.
    pub fn process_to_vec(&mut self, input: &[i16]) -> Result<Vec<i16>, Error> {
        let frames = whole_frames(input.len(), self.channels)?;
        let mut output = vec![0; self.output_len(frames) * self.channels];
        self.process(input, &mut output)?;
        Ok(output)
    }

    /// Writes the audio the filter is delaying into `output`, resets for the
    /// next stream, and returns the number of samples written.
    ///
    /// Writes nothing when no audio has gone in since the resampler was
    /// created, flushed or reset.
    ///
    /// # Panics
    ///
    /// If `output` holds fewer than [`flush_len`](Self::flush_len) frames.
    pub fn flush(&mut self, output: &mut [i16]) -> Result<usize, Error> {
        let silence = vec![0; self.flush_frames() * self.channels];
        let written = self.process(&silence, output);
        self.reset();
        written
    }

    /// Returns the audio the filter is delaying in a new vector and resets
    /// for the next stream.
    pub fn flush_to_vec(&mut self) -> Result<Vec<i16>, Error> {
        let mut output = vec![0; self.flush_len() * self.channels];
        self.flush(&mut output)?;
        Ok(output)
    }

    /// Discards the audio held in the filter.
    pub fn reset(&mut self) {
        let hist = self.filter.history();
        for buf in &mut self.bufs {
            if !buf.is_empty() {
                buf[..hist].fill(0.0);
            }
        }
        self.offset = 0;
        self.pending = false;
    }

    /// Input frames of silence that push the delayed audio out. With nothing
    /// gone in since the last reset, the filter holds only silence, so
    /// there's nothing to flush.
    fn flush_frames(&self) -> usize {
        if self.pending { self.filter.delay() } else { 0 }
    }
}
