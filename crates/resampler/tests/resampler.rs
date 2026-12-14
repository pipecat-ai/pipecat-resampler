//
// Copyright (c) 2026, Daily
//
// SPDX-License-Identifier: BSD 2-Clause License
//

//! The resamplers' contracts. The Python tests check the filter itself
//! against a reference design, its quality and every kernel against the
//! others.

use std::sync::Arc;

use pipecat_resampler::{Error, Filter, Resampler, StreamResampler};

const PAIRS: [(u32, u32); 10] = [
    (24000, 16000),
    (24000, 8000),
    (48000, 16000),
    (48000, 24000),
    (8000, 16000),
    (16000, 48000),
    (44100, 16000),
    (16000, 44100),
    (22050, 24000),
    (7, 3),
];

fn noise(len: usize, seed: u64) -> Vec<i16> {
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 49) as i16 - 16384
        })
        .collect()
}

fn interleave(signals: &[Vec<i16>]) -> Vec<i16> {
    (0..signals[0].len())
        .flat_map(|i| signals.iter().map(move |s| s[i]))
        .collect()
}

fn channel(frames: &[i16], channels: usize, c: usize) -> Vec<i16> {
    frames.iter().skip(c).step_by(channels).copied().collect()
}

/// Splits `len` into pseudo-random lengths of 1 to `max` frames.
fn random_parts(len: usize, max: usize, seed: u64) -> Vec<usize> {
    let sizes = noise(len, seed);
    let mut parts = Vec::new();
    let mut left = len;
    for s in sizes {
        if left == 0 {
            break;
        }
        let size = (s.unsigned_abs() as usize % max + 1).min(left);
        parts.push(size);
        left -= size;
    }
    parts
}

#[test]
fn equal_chunks_give_equal_chunks() {
    for (i, o) in PAIRS {
        if i % 50 != 0 || o % 50 != 0 {
            continue;
        }
        let (size, expected) = (i as usize / 50, o as usize / 50);
        let signal = noise(i as usize, 1);
        let mut r = StreamResampler::new(i, o, 1).unwrap();
        for chunk in signal.chunks_exact(size) {
            assert_eq!(
                r.process_to_vec(chunk).unwrap().len(),
                expected,
                "{i} -> {o}"
            );
        }
    }
}

#[test]
fn chunking_does_not_change_the_output() {
    for (i, o) in PAIRS {
        for channels in [1, 2] {
            let signal = noise(i as usize / 2 * channels + 7 * channels, 2);
            let whole = StreamResampler::new(i, o, channels)
                .unwrap()
                .process_to_vec(&signal);
            let mut r = StreamResampler::new(i, o, channels).unwrap();
            let mut pieces = Vec::new();
            let mut rest = &signal[..];
            for frames in random_parts(signal.len() / channels, i as usize / 30 + 2, 3) {
                let (part, next) = rest.split_at(frames * channels);
                pieces.extend(r.process_to_vec(part).unwrap());
                rest = next;
            }
            assert_eq!(whole.unwrap(), pieces, "{i} -> {o}, {channels} channel(s)");
        }
    }
}

#[test]
fn each_channel_matches_resampling_it_alone() {
    for (i, o) in [(48000, 16000), (24000, 16000), (16000, 44100)] {
        let signals: Vec<_> = (0..3).map(|c| noise(i as usize / 4, c)).collect();
        let frames = interleave(&signals);
        let clip = Resampler::new(i, o, 3)
            .unwrap()
            .resample_to_vec(&frames)
            .unwrap();
        let stream = StreamResampler::new(i, o, 3)
            .unwrap()
            .process_to_vec(&frames)
            .unwrap();
        for (c, signal) in signals.iter().enumerate() {
            let alone = Resampler::new(i, o, 1)
                .unwrap()
                .resample_to_vec(signal)
                .unwrap();
            assert_eq!(channel(&clip, 3, c), alone);
            let alone = StreamResampler::new(i, o, 1)
                .unwrap()
                .process_to_vec(signal)
                .unwrap();
            assert_eq!(channel(&stream, 3, c), alone);
        }
    }
}

#[test]
fn clips_keep_their_length_at_the_output_rate() {
    for (i, o) in PAIRS {
        let r = Resampler::new(i, o, 1).unwrap();
        for frames in [0usize, 1, 2, 3, 4801, 44101] {
            let expected = (frames as f64 * o as f64 / i as f64 + 0.5).floor() as usize;
            assert_eq!(
                r.output_len(frames),
                expected,
                "{i} -> {o}, {frames} frames"
            );
            let out = r.resample_to_vec(&noise(frames, 4)).unwrap();
            assert_eq!(out.len(), expected);
        }
    }
}

#[test]
fn an_impulse_comes_out_where_it_went_in() {
    for (i, o) in PAIRS {
        let mut clip = vec![0i16; i as usize / 10 + 10];
        let k = clip.len() / 2;
        clip[k] = 16000;
        let out = Resampler::new(i, o, 1)
            .unwrap()
            .resample_to_vec(&clip)
            .unwrap();
        let peak = (0..out.len())
            .max_by_key(|&n| out[n].unsigned_abs())
            .unwrap();
        assert!(
            (peak as f64 - k as f64 * o as f64 / i as f64).abs() <= 0.5,
            "{i} -> {o}"
        );
    }
}

#[test]
fn flush_returns_the_delayed_audio_and_resets() {
    let signal = noise(4800, 5);
    let fresh = StreamResampler::new(24000, 16000, 2)
        .unwrap()
        .process_to_vec(&signal)
        .unwrap();
    let mut r = StreamResampler::new(24000, 16000, 2).unwrap();
    assert!(r.flush_to_vec().unwrap().is_empty());
    r.process_to_vec(&noise(4800, 6)).unwrap();
    let tail = r.flush_to_vec().unwrap();
    assert_eq!(tail.len(), 2 * (r.delay() * 2).div_ceil(3));
    assert!(r.flush_to_vec().unwrap().is_empty());
    assert_eq!(r.process_to_vec(&signal).unwrap(), fresh);
    r.reset();
    assert_eq!(r.process_to_vec(&signal).unwrap(), fresh);
}

#[test]
fn chunks_too_short_for_an_output_frame() {
    let signal = noise(3 * 300, 7);
    let whole = StreamResampler::new(48000, 16000, 3)
        .unwrap()
        .process_to_vec(&signal)
        .unwrap();
    let mut r = StreamResampler::new(48000, 16000, 3).unwrap();
    let pieces: Vec<i16> = signal
        .chunks_exact(3)
        .flat_map(|frame| r.process_to_vec(frame).unwrap())
        .collect();
    assert_eq!(whole, pieces);
}

#[test]
fn same_rate_passes_audio_through() {
    let signal = noise(3200, 8);
    let mut r = StreamResampler::new(16000, 16000, 2).unwrap();
    assert_eq!(r.process_to_vec(&signal).unwrap(), signal);
    assert!(r.flush_to_vec().unwrap().is_empty());
    assert_eq!(r.delay(), 0);
    assert_eq!(
        Resampler::new(16000, 16000, 2)
            .unwrap()
            .resample_to_vec(&signal)
            .unwrap(),
        signal
    );
}

#[test]
fn clips_instead_of_wrapping() {
    // A full-scale square wave rings past full scale on each edge.
    let loud: Vec<i16> = (0..4800)
        .map(|n| if n % 240 < 120 { i16::MAX } else { i16::MIN })
        .collect();
    let out = Resampler::new(24000, 16000, 1)
        .unwrap()
        .resample_to_vec(&loud)
        .unwrap();
    assert!(out.contains(&i16::MAX) && out.contains(&i16::MIN));
}

#[test]
fn bad_arguments_are_refused() {
    assert_eq!(Filter::new(0, 16000).unwrap_err(), Error::InvalidRate);
    assert_eq!(Resampler::new(16000, 0, 1).unwrap_err(), Error::InvalidRate);
    assert_eq!(
        StreamResampler::new(16000, 8000, 0).unwrap_err(),
        Error::InvalidChannels
    );
    assert_eq!(
        Filter::new(1, 2_000_000_000).unwrap_err(),
        Error::FilterTooLarge
    );
    let mut r = StreamResampler::new(48000, 16000, 2).unwrap();
    assert_eq!(r.process_to_vec(&[0; 3]).unwrap_err(), Error::PartialFrame);
    let r = Resampler::new(48000, 16000, 2).unwrap();
    assert_eq!(r.resample_to_vec(&[0; 3]).unwrap_err(), Error::PartialFrame);
}

#[test]
fn resamplers_between_the_same_rates_share_a_filter() {
    let a = StreamResampler::new(32000, 12000, 1).unwrap();
    let b = Resampler::new(32000, 12000, 2).unwrap();
    let c = StreamResampler::new(12000, 32000, 1).unwrap();
    assert!(Arc::ptr_eq(a.filter(), b.filter()));
    assert!(!Arc::ptr_eq(a.filter(), c.filter()));
}

#[test]
fn calls_return_the_frames_they_write() {
    let mut r = StreamResampler::new(48000, 16000, 2).unwrap();
    let mut out = vec![0; 2 * 640];
    assert_eq!(r.process(&noise(2 * 1920, 9), &mut out), Ok(640));
    let tail = r.flush_len();
    assert!(tail > 0);
    assert_eq!(r.flush(&mut out), Ok(tail));
    let clip = Resampler::new(48000, 16000, 2).unwrap();
    assert_eq!(clip.resample(&noise(2 * 1920, 9), &mut out), Ok(640));
    let mut same = StreamResampler::new(16000, 16000, 2).unwrap();
    assert_eq!(same.process(&noise(2 * 100, 9), &mut out), Ok(100));
}

#[test]
fn a_short_output_is_refused_without_changing_the_resampler() {
    let signal = noise(2 * 1920, 10);
    let mut fresh = StreamResampler::new(48000, 16000, 2).unwrap();
    let expected = fresh.process_to_vec(&signal).unwrap();
    let expected_tail = fresh.flush_to_vec().unwrap();

    let mut r = StreamResampler::new(48000, 16000, 2).unwrap();
    let mut short = vec![0; 2 * 640 - 1];
    assert_eq!(r.process(&signal, &mut short), Err(Error::OutputTooSmall));
    assert_eq!(r.process_to_vec(&signal).unwrap(), expected);
    let mut short = vec![0; 2 * r.flush_len() - 1];
    assert_eq!(r.flush(&mut short), Err(Error::OutputTooSmall));
    assert_eq!(r.flush_to_vec().unwrap(), expected_tail);

    let clip = Resampler::new(48000, 16000, 2).unwrap();
    let mut short = vec![0; 2 * 640 - 1];
    assert_eq!(
        clip.resample(&signal, &mut short),
        Err(Error::OutputTooSmall)
    );
}

#[test]
fn resamplers_report_their_rates() {
    let r = Resampler::new(44100, 16000, 2).unwrap();
    assert_eq!((r.in_rate(), r.out_rate(), r.channels()), (44100, 16000, 2));
    let s = StreamResampler::new(16000, 44100, 1).unwrap();
    assert_eq!((s.in_rate(), s.out_rate(), s.channels()), (16000, 44100, 1));
}
