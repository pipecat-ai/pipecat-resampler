//
// Copyright (c) 2026, Daily
//
// SPDX-License-Identifier: BSD 2-Clause License
//

//! Polyphase sinc resamplers for 16-bit PCM, mono or interleaved
//! multichannel, streaming or one clip at a time, made for real-time voice.
//!
//! ```
//! use pipecat_resampler::{Resampler, StreamResampler};
//!
//! // Streaming: equal chunks in give equal chunks out, the first one included.
//! let mut stream = StreamResampler::new(24000, 16000, 1)?;
//! let chunk_16k = stream.process_to_vec(&[0i16; 960])?;
//! assert_eq!(chunk_16k.len(), 640);
//! let tail = stream.flush_to_vec()?; // the audio the filter is still delaying
//!
//! // A whole clip in one call: the output lines up with the input.
//! let resampler = Resampler::new(48000, 16000, 2)?;
//! let clip_16k = resampler.resample_to_vec(&[0i16; 2 * 4800])?;
//! assert_eq!(clip_16k.len(), 2 * 1600);
//! # Ok::<(), pipecat_resampler::Error>(())
//! ```
//!
//! The filter is a polyphase Kaiser-windowed sinc low-pass. It keeps the
//! lower rate's band flat up to 90% of its Nyquist frequency and attenuates
//! aliasing and images by about 90 dB. Resamplers between the same two rates
//! share one [`Filter`], and the inner loop uses the fastest [`Kernel`] the
//! CPU supports.
//!
//! Lengths are in frames, one sample for every channel, except where a
//! method says samples.

mod filter;
mod kernel;
mod stream;

pub use filter::{Filter, shared_filter_count};
pub use kernel::Kernel;
pub use stream::{Resampler, StreamResampler};

use std::fmt;

/// Why a resampler couldn't be made or couldn't run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Error {
    /// A sample rate is zero.
    InvalidRate,
    /// The channel count is zero.
    InvalidChannels,
    /// The filter between the two rates would be too large to hold.
    FilterTooLarge,
    /// The input holds a partial frame.
    PartialFrame,
    /// The output buffer holds fewer frames than the call gives.
    OutputTooSmall,
    /// A buffer couldn't be allocated.
    OutOfMemory,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Error::InvalidRate => "sample rates must be positive",
            Error::InvalidChannels => "channels must be positive",
            Error::FilterTooLarge => "the filter between these rates would be too large",
            Error::PartialFrame => "audio must be whole frames",
            Error::OutputTooSmall => "the output buffer is too small",
            Error::OutOfMemory => "out of memory",
        })
    }
}

impl std::error::Error for Error {}
