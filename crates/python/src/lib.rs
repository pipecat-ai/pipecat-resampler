//
// Copyright (c) 2026, Daily
//
// SPDX-License-Identifier: BSD 2-Clause License
//

//! Python bindings for the resamplers, on the stable ABI.

use std::borrow::Cow;
use std::mem::MaybeUninit;

use pipecat_resampler as rs;
use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use pyo3::{ffi, intern};

/// The rates and channel count a resampler was made with, as Python gave
/// them, for its properties and error messages.
#[derive(Clone, Copy)]
struct Args {
    in_rate: i32,
    out_rate: i32,
    channels: i32,
}

impl Args {
    /// Checks the arguments the way the resamplers do, channels first, and
    /// converts them.
    fn check(self) -> PyResult<(u32, u32, usize)> {
        let channels = usize::try_from(self.channels)
            .ok()
            .filter(|&c| c > 0)
            .ok_or_else(|| self.error(rs::Error::InvalidChannels))?;
        match (u32::try_from(self.in_rate), u32::try_from(self.out_rate)) {
            (Ok(i), Ok(o)) if i > 0 && o > 0 => Ok((i, o, channels)),
            _ => Err(self.error(rs::Error::InvalidRate)),
        }
    }

    fn error(self, error: rs::Error) -> PyErr {
        let Args {
            in_rate,
            out_rate,
            channels,
        } = self;
        match error {
            rs::Error::InvalidRate => PyValueError::new_err(format!(
                "sample rates must be positive, got {in_rate} and {out_rate}"
            )),
            rs::Error::InvalidChannels => {
                PyValueError::new_err(format!("channels must be positive, got {channels}"))
            }
            rs::Error::FilterTooLarge => PyValueError::new_err(format!(
                "cannot resample from {in_rate} Hz to {out_rate} Hz: the filter would be too large"
            )),
            rs::Error::OutOfMemory => PyMemoryError::new_err(()),
            error => PyValueError::new_err(error.to_string()),
        }
    }
}

/// A contiguous buffer an object exports, held until dropped.
struct Buffer {
    view: Box<ffi::Py_buffer>,
}

impl Buffer {
    fn get(obj: &Bound<'_, PyAny>) -> PyResult<Buffer> {
        let mut view = Box::new(MaybeUninit::<ffi::Py_buffer>::uninit());
        // SAFETY: view is valid for writes, and PyBUF_SIMPLE asks for a
        // contiguous run of bytes.
        if unsafe { ffi::PyObject_GetBuffer(obj.as_ptr(), view.as_mut_ptr(), ffi::PyBUF_SIMPLE) }
            == -1
        {
            return Err(PyErr::fetch(obj.py()));
        }
        // SAFETY: PyObject_GetBuffer filled the view in.
        Ok(Buffer {
            view: unsafe { Box::from_raw(Box::into_raw(view).cast()) },
        })
    }

    fn bytes(&self) -> &[u8] {
        let len = self.view.len as usize;
        if len == 0 {
            return &[];
        }
        // SAFETY: the exporter keeps len bytes at buf until the view is
        // released, which happens when self is dropped.
        unsafe { std::slice::from_raw_parts(self.view.buf as *const u8, len) }
    }

    /// The buffer's native-endian 16-bit samples, copied only where they
    /// don't start on a 2-byte boundary.
    fn samples(&self) -> Cow<'_, [i16]> {
        let bytes = self.bytes();
        // SAFETY: any two bytes make a valid i16.
        match unsafe { bytes.align_to::<i16>() } {
            ([], samples, []) => Cow::Borrowed(samples),
            _ => Cow::Owned(
                bytes
                    .chunks_exact(2)
                    .map(|b| i16::from_ne_bytes([b[0], b[1]]))
                    .collect(),
            ),
        }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        // SAFETY: the view was filled in by PyObject_GetBuffer and is
        // released once. A Buffer isn't Send, so it's dropped by the thread
        // that holds the GIL.
        unsafe { ffi::PyBuffer_Release(&mut *self.view) }
    }
}

/// Reads `audio` as whole frames of 16-bit samples for `channels` channels.
fn frames<'a>(buffer: &'a Buffer, channels: i32) -> PyResult<Cow<'a, [i16]>> {
    let len = buffer.bytes().len();
    if len % (2 * channels as usize) != 0 {
        return Err(PyValueError::new_err(format!(
            "audio must be whole frames of 16-bit samples for {channels} channel(s), got {len} \
             bytes"
        )));
    }
    Ok(buffer.samples())
}

/// A new bytes object of `samples` 16-bit samples, which `fill` writes.
fn samples_bytes<'py>(
    py: Python<'py>,
    samples: usize,
    fill: impl FnOnce(&mut [i16]) -> Result<usize, rs::Error>,
    args: Args,
) -> PyResult<Bound<'py, PyBytes>> {
    PyBytes::new_with(py, 2 * samples, |bytes| {
        // SAFETY: any two bytes make a valid i16. CPython's bytes data is
        // aligned, so the fallback copy is only a precaution.
        match unsafe { bytes.align_to_mut::<i16>() } {
            ([], out, []) => fill(out).map(drop).map_err(|e| args.error(e)),
            _ => {
                let mut out = vec![0i16; samples];
                fill(&mut out).map_err(|e| args.error(e))?;
                for (dst, s) in bytes.chunks_exact_mut(2).zip(out) {
                    dst.copy_from_slice(&s.to_ne_bytes());
                }
                Ok(())
            }
        }
    })
}

/// One-shot resampler for whole clips of 16-bit PCM.
///
/// It filters like StreamResampler. Its output lines up with its input and holds
/// the clip's length at the output rate, rounded to the nearest sample. It releases
/// the GIL while it works, and threads can share one. With more than one channel,
/// audio is interleaved frames and each channel is filtered on its own.
#[pyclass(module = "pipecat_resampler._resampler", name = "Resampler", frozen)]
struct PyResampler {
    inner: rs::Resampler,
    args: Args,
}

#[pymethods]
impl PyResampler {
    #[new]
    #[pyo3(signature = (in_rate, out_rate, channels = 1))]
    fn new(in_rate: i32, out_rate: i32, channels: i32) -> PyResult<Self> {
        let args = Args {
            in_rate,
            out_rate,
            channels,
        };
        let (i, o, c) = args.check()?;
        let inner = rs::Resampler::new(i, o, c).map_err(|e| args.error(e))?;
        Ok(PyResampler { inner, args })
    }

    /// Resample a whole clip of 16-bit PCM and return the resampled bytes.
    ///
    /// With more than one channel, the audio is interleaved frames. The clip is taken
    /// to be silent before and after, so nothing is held back for a later call.
    #[pyo3(signature = (audio, /), text_signature = "(audio)")]
    fn resample<'py>(&self, audio: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyBytes>> {
        let py = audio.py();
        let buffer = Buffer::get(audio)?;
        let input = frames(&buffer, self.args.channels)?;
        let inner = &self.inner;
        let samples = inner.output_len(input.len() / inner.channels()) * inner.channels();
        let input: &[i16] = &input;
        samples_bytes(
            py,
            samples,
            |out| py.detach(|| inner.resample(input, out)),
            self.args,
        )
    }

    /// Input sample rate in Hz.
    #[getter]
    fn in_rate(&self) -> i32 {
        self.args.in_rate
    }

    /// Output sample rate in Hz.
    #[getter]
    fn out_rate(&self) -> i32 {
        self.args.out_rate
    }

    /// Number of interleaved channels.
    #[getter]
    fn channels(&self) -> i32 {
        self.args.channels
    }

    /// Name of the dot-product kernel in use: avx2, sse2, neon or generic.
    #[getter]
    fn kernel<'py>(&self, py: Python<'py>) -> &Bound<'py, pyo3::types::PyString> {
        kernel_name(py, self.inner.kernel())
    }
}

/// Streaming resampler for 16-bit PCM whose output keeps pace with its input.
///
/// A polyphase Kaiser-windowed sinc filter keeps the lower rate's band flat up to 90%
/// of its Nyquist frequency and attenuates aliasing and images by about 90 dB. It
/// delays the audio by a few milliseconds instead of holding output back. With more
/// than one channel, audio is interleaved frames and each channel is filtered on its own.
#[pyclass(module = "pipecat_resampler._resampler", name = "StreamResampler")]
struct PyStreamResampler {
    inner: rs::StreamResampler,
    args: Args,
}

#[pymethods]
impl PyStreamResampler {
    #[new]
    #[pyo3(signature = (in_rate, out_rate, channels = 1))]
    fn new(in_rate: i32, out_rate: i32, channels: i32) -> PyResult<Self> {
        let args = Args {
            in_rate,
            out_rate,
            channels,
        };
        let (i, o, c) = args.check()?;
        let inner = rs::StreamResampler::new(i, o, c).map_err(|e| args.error(e))?;
        Ok(PyStreamResampler { inner, args })
    }

    /// Resample a chunk of 16-bit PCM and return the resampled bytes.
    ///
    /// With more than one channel, the audio is interleaved frames. The result holds
    /// exactly the audio the input amounts to at the output rate, so equal chunks in
    /// give equal chunks out.
    #[pyo3(signature = (audio, /), text_signature = "(audio)")]
    fn process<'py>(&mut self, audio: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyBytes>> {
        let buffer = Buffer::get(audio)?;
        let input = frames(&buffer, self.args.channels)?;
        let inner = &mut self.inner;
        let samples = inner.output_len(input.len() / inner.channels()) * inner.channels();
        samples_bytes(
            audio.py(),
            samples,
            |out| inner.process(&input, out),
            self.args,
        )
    }

    /// Return the audio the filter is delaying and reset for the next stream.
    ///
    /// Empty when no audio has gone in since the resampler was created, flushed or reset.
    #[pyo3(text_signature = "()")]
    fn flush<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let samples = self.inner.flush_len() * self.inner.channels();
        let result = samples_bytes(py, samples, |out| self.inner.flush(out), self.args);
        self.inner.reset();
        result
    }

    /// Discard the audio held in the filter.
    #[pyo3(text_signature = "()")]
    fn reset(&mut self) {
        self.inner.reset();
    }

    /// Input sample rate in Hz.
    #[getter]
    fn in_rate(&self) -> i32 {
        self.args.in_rate
    }

    /// Output sample rate in Hz.
    #[getter]
    fn out_rate(&self) -> i32 {
        self.args.out_rate
    }

    /// Number of interleaved channels.
    #[getter]
    fn channels(&self) -> i32 {
        self.args.channels
    }

    /// Input frames it takes for the last input to reach the output.
    #[getter]
    fn delay(&self) -> usize {
        self.inner.delay()
    }

    /// Name of the dot-product kernel in use: avx2, sse2, neon or generic.
    #[getter]
    fn kernel<'py>(&self, py: Python<'py>) -> &Bound<'py, pyo3::types::PyString> {
        kernel_name(py, self.inner.kernel())
    }
}

fn kernel_name(py: Python<'_>, kernel: rs::Kernel) -> &Bound<'_, pyo3::types::PyString> {
    match kernel {
        rs::Kernel::Generic => intern!(py, "generic"),
        rs::Kernel::Sse2 => intern!(py, "sse2"),
        rs::Kernel::Avx2 => intern!(py, "avx2"),
        rs::Kernel::Neon => intern!(py, "neon"),
    }
}

/// Number of filters the resamplers are sharing.
#[pyfunction]
fn _filter_count() -> usize {
    rs::shared_filter_count()
}

/// Polyphase sinc resamplers for 16-bit PCM, one-shot and streaming.
#[pymodule]
fn _resampler(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyResampler>()?;
    m.add_class::<PyStreamResampler>()?;
    m.add_function(wrap_pyfunction!(_filter_count, m)?)?;
    // add_class lists the classes in __all__, which the module never had.
    m.delattr("__all__")?;
    Ok(())
}
