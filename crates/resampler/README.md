# pipecat-resampler

A polyphase sinc resampler for 16-bit PCM audio, mono or with interleaved channels, as a stream of chunks or a whole clip at once. It's made for real-time voice pipelines, such as the ones built with [Pipecat](https://github.com/pipecat-ai/pipecat), and it's the core of the [`pipecat-resampler`](https://pypi.org/project/pipecat-resampler) Python package.

```rust
use pipecat_resampler::{Resampler, StreamResampler};

// Streaming: equal chunks in give equal chunks out, the first one included.
let mut stream = StreamResampler::new(24000, 16000, 1)?;
let chunk_16k = stream.process_to_vec(&chunk_24k)?;
let tail = stream.flush_to_vec()?; // the audio the filter is still delaying

// A whole clip in one call: the output lines up with the input.
let resampler = Resampler::new(48000, 16000, 1)?;
let clip_16k = resampler.resample_to_vec(&clip_48k)?;
```

See the [repository](https://github.com/pipecat-ai/pipecat-resampler) for how it works and how it compares with other resamplers.

## License

BSD 2-Clause License.
