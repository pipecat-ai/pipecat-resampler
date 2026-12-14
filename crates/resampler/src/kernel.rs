//
// Copyright (c) 2026, Daily
//
// SPDX-License-Identifier: BSD 2-Clause License
//

//! Dot-product kernels and the choice between them.
//!
//! Every kernel takes tap counts that are multiples of 8. The safe methods on
//! [`Kernel`] check that the windows they're given hold every sample a kernel
//! reads, so the SIMD code below can read through raw pointers.

use std::fmt;

/// The dot-product kernel a filter computes its outputs with.
///
/// The fastest one the CPU supports is used: AVX2 with FMA or SSE2 on x86-64,
/// NEON on ARM64, and plain Rust elsewhere. Set `PIPECAT_RESAMPLER_KERNEL` to
/// `generic`, `sse2`, `avx2` or `neon` to force one where the CPU supports it.
///
/// Later releases may add kernels for other instruction sets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Kernel {
    /// Plain Rust, on any CPU.
    Generic,
    /// SSE2, on x86-64.
    Sse2,
    /// AVX2 with FMA, on x86-64.
    Avx2,
    /// NEON, on ARM64.
    Neon,
}

impl Kernel {
    /// The kernel's name: `generic`, `sse2`, `avx2` or `neon`.
    pub fn name(self) -> &'static str {
        match self {
            Kernel::Generic => "generic",
            Kernel::Sse2 => "sse2",
            Kernel::Avx2 => "avx2",
            Kernel::Neon => "neon",
        }
    }

    /// The fastest kernel the CPU supports, or the one
    /// `PIPECAT_RESAMPLER_KERNEL` names.
    pub(crate) fn choose() -> Kernel {
        let wanted = std::env::var("PIPECAT_RESAMPLER_KERNEL").ok();
        let wanted = wanted.as_deref();
        if wanted == Some("generic") {
            return Kernel::Generic;
        }
        #[cfg(target_arch = "x86_64")]
        {
            if wanted != Some("sse2")
                && std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("fma")
            {
                return Kernel::Avx2;
            }
            Kernel::Sse2
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            Kernel::Neon
        }
        #[cfg(not(any(
            target_arch = "x86_64",
            all(target_arch = "aarch64", target_feature = "neon")
        )))]
        {
            Kernel::Generic
        }
    }

    /// Whether symmetric phases are faster computed on mirrored pairs.
    pub(crate) fn folds(self) -> bool {
        matches!(self, Kernel::Generic | Kernel::Sse2)
    }

    /// Whether the kernel computes four outputs per pass.
    pub(crate) fn has_dot4(self) -> bool {
        !matches!(self, Kernel::Generic)
    }

    /// Whether the four-wide pass gives each output exactly what the one-wide
    /// pass does.
    pub(crate) fn exact4(self) -> bool {
        matches!(self, Kernel::Neon)
    }

    /// The dot product of the first `t.len()` samples of `a` with `t`.
    #[inline]
    pub(crate) fn dot(self, a: &[f32], t: &[f32]) -> f32 {
        let n = t.len();
        assert!(n % 8 == 0 && a.len() >= n);
        match self {
            Kernel::Generic => dot_generic(&a[..n], t),
            // SAFETY: a and t hold n samples, a multiple of 8, and the kernel
            // was chosen only where the CPU has its features.
            #[cfg(target_arch = "x86_64")]
            Kernel::Sse2 => unsafe { x86::dot_sse2(a.as_ptr(), t.as_ptr(), n) },
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx2 => unsafe { x86::dot_avx2(a.as_ptr(), t.as_ptr(), n) },
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            Kernel::Neon => unsafe { neon::dot(a.as_ptr(), t.as_ptr(), n) },
            #[allow(unreachable_patterns)]
            _ => unreachable!("{} kernel on the wrong CPU", self.name()),
        }
    }

    /// The dot product of a symmetric phase's `span` taps with the window `w`,
    /// computed on mirrored pairs from the first `t.len()` taps.
    #[inline]
    pub(crate) fn fold(self, w: &[f32], span: usize, t: &[f32]) -> f32 {
        let hp = t.len();
        assert!(hp % 8 == 0 && hp <= span && span <= w.len());
        match self {
            Kernel::Generic => fold_generic(&w[..hp], &w[span - hp..span], t),
            // SAFETY: w holds span samples and the kernel reads w[..hp] and
            // w[span - hp..span], with hp a multiple of 8.
            #[cfg(target_arch = "x86_64")]
            Kernel::Sse2 => unsafe { x86::fold_sse2(w.as_ptr(), span, t.as_ptr(), hp) },
            _ => unreachable!("{} kernel doesn't fold", self.name()),
        }
    }

    /// Four dot products with the same taps, over windows `stride` samples
    /// apart, starting at the beginning of `a`.
    #[inline]
    pub(crate) fn dot4(self, a: &[f32], stride: usize, t: &[f32], out: &mut [f32; 4]) {
        let n = t.len();
        assert!(n % 8 == 0 && a.len() >= 3 * stride + n);
        match self {
            // SAFETY: a holds four windows of n samples, stride apart, n a
            // multiple of 8, and the kernel was chosen only where the CPU has
            // its features.
            #[cfg(target_arch = "x86_64")]
            Kernel::Sse2 => unsafe { x86::dot4_sse2(a.as_ptr(), stride, t.as_ptr(), n, out) },
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx2 => unsafe { x86::dot4_avx2(a.as_ptr(), stride, t.as_ptr(), n, out) },
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            Kernel::Neon => unsafe { neon::dot4(a.as_ptr(), stride, t.as_ptr(), n, out) },
            _ => unreachable!("{} kernel has no four-wide pass", self.name()),
        }
    }
}

impl fmt::Display for Kernel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

fn dot_generic(a: &[f32], t: &[f32]) -> f32 {
    let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for (x, y) in a.chunks_exact(4).zip(t.chunks_exact(4)) {
        s0 += x[0] * y[0];
        s1 += x[1] * y[1];
        s2 += x[2] * y[2];
        s3 += x[3] * y[3];
    }
    (s0 + s1) + (s2 + s3)
}

/// `front` is the window's first hp samples and `back` its last hp, which
/// pair with them back to front.
fn fold_generic(front: &[f32], back: &[f32], t: &[f32]) -> f32 {
    let (mut s0, mut s1) = (0.0f32, 0.0f32);
    for ((y, x), m) in t
        .chunks_exact(2)
        .zip(front.chunks_exact(2))
        .zip(back.rchunks_exact(2))
    {
        s0 += y[0] * (x[0] + m[1]);
        s1 += y[1] * (x[1] + m[0]);
    }
    s0 + s1
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn hsum_sse(v: __m128) -> f32 {
        unsafe {
            let v = _mm_add_ps(v, _mm_movehl_ps(v, v));
            let v = _mm_add_ss(v, _mm_shuffle_ps::<1>(v, v));
            _mm_cvtss_f32(v)
        }
    }

    pub(super) unsafe fn dot_sse2(a: *const f32, t: *const f32, n: usize) -> f32 {
        unsafe {
            let (mut a0, mut a1) = (_mm_setzero_ps(), _mm_setzero_ps());
            let (mut a2, mut a3) = (_mm_setzero_ps(), _mm_setzero_ps());
            let mut j = 0;
            while j + 16 <= n {
                let p = |k| _mm_mul_ps(_mm_loadu_ps(a.add(j + k)), _mm_loadu_ps(t.add(j + k)));
                a0 = _mm_add_ps(a0, p(0));
                a1 = _mm_add_ps(a1, p(4));
                a2 = _mm_add_ps(a2, p(8));
                a3 = _mm_add_ps(a3, p(12));
                j += 16;
            }
            while j < n {
                let p = |k| _mm_mul_ps(_mm_loadu_ps(a.add(j + k)), _mm_loadu_ps(t.add(j + k)));
                a0 = _mm_add_ps(a0, p(0));
                a1 = _mm_add_ps(a1, p(4));
                j += 8;
            }
            hsum_sse(_mm_add_ps(_mm_add_ps(a0, a1), _mm_add_ps(a2, a3)))
        }
    }

    pub(super) unsafe fn fold_sse2(w: *const f32, span: usize, t: *const f32, hp: usize) -> f32 {
        // _MM_SHUFFLE(0, 1, 2, 3): the four lanes back to front.
        const REVERSE: i32 = 0b00_01_10_11;
        unsafe {
            let (mut a0, mut a1) = (_mm_setzero_ps(), _mm_setzero_ps());
            let mut j = 0;
            while j < hp {
                let r0 = _mm_loadu_ps(w.add(span - 4 - j));
                let r1 = _mm_loadu_ps(w.add(span - 8 - j));
                let r0 = _mm_shuffle_ps::<REVERSE>(r0, r0);
                let r1 = _mm_shuffle_ps::<REVERSE>(r1, r1);
                let s0 = _mm_add_ps(_mm_loadu_ps(w.add(j)), r0);
                let s1 = _mm_add_ps(_mm_loadu_ps(w.add(j + 4)), r1);
                a0 = _mm_add_ps(a0, _mm_mul_ps(s0, _mm_loadu_ps(t.add(j))));
                a1 = _mm_add_ps(a1, _mm_mul_ps(s1, _mm_loadu_ps(t.add(j + 4))));
                j += 8;
            }
            hsum_sse(_mm_add_ps(a0, a1))
        }
    }

    /// Loads each tap once for all four windows. Each window keeps its own
    /// two sums, so its result doesn't depend on the other three.
    pub(super) unsafe fn dot4_sse2(
        a: *const f32,
        stride: usize,
        t: *const f32,
        n: usize,
        out: &mut [f32; 4],
    ) {
        unsafe {
            let w = [a, a.add(stride), a.add(2 * stride), a.add(3 * stride)];
            let mut s = [_mm_setzero_ps(); 4];
            let mut u = [_mm_setzero_ps(); 4];
            let mut j = 0;
            while j < n {
                let t0 = _mm_loadu_ps(t.add(j));
                let t1 = _mm_loadu_ps(t.add(j + 4));
                for i in 0..4 {
                    s[i] = _mm_add_ps(s[i], _mm_mul_ps(_mm_loadu_ps(w[i].add(j)), t0));
                }
                for i in 0..4 {
                    u[i] = _mm_add_ps(u[i], _mm_mul_ps(_mm_loadu_ps(w[i].add(j + 4)), t1));
                }
                j += 8;
            }
            for i in 0..4 {
                out[i] = hsum_sse(_mm_add_ps(s[i], u[i]));
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn hsum_avx(v: __m256) -> f32 {
        unsafe {
            let lo = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
            hsum_sse(lo)
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot_avx2(a: *const f32, t: *const f32, n: usize) -> f32 {
        unsafe {
            let (mut a0, mut a1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
            let (mut a2, mut a3) = (_mm256_setzero_ps(), _mm256_setzero_ps());
            let mut j = 0;
            while j + 32 <= n {
                let (x, y) = (a.add(j), t.add(j));
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x), _mm256_loadu_ps(y), a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(x.add(8)), _mm256_loadu_ps(y.add(8)), a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(x.add(16)), _mm256_loadu_ps(y.add(16)), a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(x.add(24)), _mm256_loadu_ps(y.add(24)), a3);
                j += 32;
            }
            while j < n {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(j)), _mm256_loadu_ps(t.add(j)), a0);
                j += 8;
            }
            hsum_avx(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)))
        }
    }

    /// Loads each tap once for all four windows. Each window keeps its own
    /// two sums, so its result doesn't depend on the other three.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot4_avx2(
        a: *const f32,
        stride: usize,
        t: *const f32,
        n: usize,
        out: &mut [f32; 4],
    ) {
        unsafe {
            let w = [a, a.add(stride), a.add(2 * stride), a.add(3 * stride)];
            let mut s = [_mm256_setzero_ps(); 4];
            let mut u = [_mm256_setzero_ps(); 4];
            let mut j = 0;
            while j + 16 <= n {
                let t0 = _mm256_loadu_ps(t.add(j));
                let t1 = _mm256_loadu_ps(t.add(j + 8));
                for i in 0..4 {
                    s[i] = _mm256_fmadd_ps(_mm256_loadu_ps(w[i].add(j)), t0, s[i]);
                }
                for i in 0..4 {
                    u[i] = _mm256_fmadd_ps(_mm256_loadu_ps(w[i].add(j + 8)), t1, u[i]);
                }
                j += 16;
            }
            while j < n {
                let t0 = _mm256_loadu_ps(t.add(j));
                for i in 0..4 {
                    s[i] = _mm256_fmadd_ps(_mm256_loadu_ps(w[i].add(j)), t0, s[i]);
                }
                j += 8;
            }
            for i in 0..4 {
                out[i] = hsum_avx(_mm256_add_ps(s[i], u[i]));
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon {
    use std::arch::aarch64::*;

    pub(super) unsafe fn dot(a: *const f32, t: *const f32, n: usize) -> f32 {
        unsafe {
            let (mut a0, mut a1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            let (mut a2, mut a3) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            let mut j = 0;
            while j + 16 <= n {
                let x = |k| vld1q_f32(a.add(j + k));
                let y = |k| vld1q_f32(t.add(j + k));
                a0 = vfmaq_f32(a0, x(0), y(0));
                a1 = vfmaq_f32(a1, x(4), y(4));
                a2 = vfmaq_f32(a2, x(8), y(8));
                a3 = vfmaq_f32(a3, x(12), y(12));
                j += 16;
            }
            while j < n {
                a0 = vfmaq_f32(a0, vld1q_f32(a.add(j)), vld1q_f32(t.add(j)));
                a1 = vfmaq_f32(a1, vld1q_f32(a.add(j + 4)), vld1q_f32(t.add(j + 4)));
                j += 8;
            }
            vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)))
        }
    }

    /// Loads each tap once for all four windows. Each window keeps four sums
    /// and adds them up the way `dot` does, so its result is exactly `dot`'s.
    pub(super) unsafe fn dot4(
        a: *const f32,
        stride: usize,
        t: *const f32,
        n: usize,
        out: &mut [f32; 4],
    ) {
        unsafe {
            let w = [a, a.add(stride), a.add(2 * stride), a.add(3 * stride)];
            let zero = vdupq_n_f32(0.0);
            let (mut s, mut u, mut v, mut x) = ([zero; 4], [zero; 4], [zero; 4], [zero; 4]);
            let mut j = 0;
            while j + 16 <= n {
                let t0 = vld1q_f32(t.add(j));
                let t1 = vld1q_f32(t.add(j + 4));
                let t2 = vld1q_f32(t.add(j + 8));
                let t3 = vld1q_f32(t.add(j + 12));
                for i in 0..4 {
                    s[i] = vfmaq_f32(s[i], vld1q_f32(w[i].add(j)), t0);
                    u[i] = vfmaq_f32(u[i], vld1q_f32(w[i].add(j + 4)), t1);
                    v[i] = vfmaq_f32(v[i], vld1q_f32(w[i].add(j + 8)), t2);
                    x[i] = vfmaq_f32(x[i], vld1q_f32(w[i].add(j + 12)), t3);
                }
                j += 16;
            }
            while j < n {
                let t0 = vld1q_f32(t.add(j));
                let t1 = vld1q_f32(t.add(j + 4));
                for i in 0..4 {
                    s[i] = vfmaq_f32(s[i], vld1q_f32(w[i].add(j)), t0);
                    u[i] = vfmaq_f32(u[i], vld1q_f32(w[i].add(j + 4)), t1);
                }
                j += 8;
            }
            for i in 0..4 {
                out[i] = vaddvq_f32(vaddq_f32(vaddq_f32(s[i], u[i]), vaddq_f32(v[i], x[i])));
            }
        }
    }
}
