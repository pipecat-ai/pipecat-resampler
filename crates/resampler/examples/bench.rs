//! Times streaming and one-shot resampling: `cargo run --release --example bench`.

use std::time::Instant;

use pipecat_resampler::{Resampler, StreamResampler};

fn noise(len: usize) -> Vec<i16> {
    let mut x = 0x2545_f491_4f6c_dd1du64;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 52) as i16 - 2048
        })
        .collect()
}

fn best(runs: usize, mut f: impl FnMut()) -> f64 {
    (0..5)
        .map(|_| {
            let start = Instant::now();
            for _ in 0..runs {
                f();
            }
            start.elapsed().as_secs_f64() / runs as f64
        })
        .fold(f64::INFINITY, f64::min)
}

fn main() {
    let pairs = [
        (24000, 16000),
        (48000, 16000),
        (44100, 16000),
        (8000, 16000),
    ];
    for (i, o) in pairs {
        let chunk = noise(i as usize * 40 / 1000);
        let mut stream = StreamResampler::new(i, o, 1).unwrap();
        let mut out = vec![0; stream.output_len(chunk.len()) + 1];
        let per_chunk = best(3000, || {
            stream.process(&chunk, &mut out).unwrap();
        });
        let clip = noise(2 * i as usize);
        let resampler = Resampler::new(i, o, 1).unwrap();
        let mut out = vec![0; resampler.output_len(clip.len())];
        let per_clip = best(100, || {
            resampler.resample(&clip, &mut out).unwrap();
        });
        println!(
            "{:>5} -> {:>5} Hz ({}): {:6.2} us per 40 ms chunk, {:5.3} ms per 2 s clip",
            i,
            o,
            stream.kernel(),
            per_chunk * 1e6,
            per_clip * 1e3
        );
    }
}
