//! Eight `f32` values worked on together: AVX2 registers, or arrays elsewhere.
//! Each operation is the plain one on every value, so both give the same bits.

pub const WIDTH: usize = 8;

/// The bits of the first `n` lanes.
#[inline(always)]
pub fn first(n: usize) -> u32 {
    if n >= WIDTH {
        0xff
    } else {
        (1 << n) - 1
    }
}

/// Comparisons give masks: lanes with all bits set or none.
///
/// # Safety
/// The AVX2 version may only run where the CPU has AVX2, inlined into a
/// function that enables it. `load` reads eight values from `at` on.
pub unsafe trait Lanes: Copy {
    unsafe fn splat(v: f32) -> Self;
    unsafe fn load(v: &[f32], at: usize) -> Self;
    unsafe fn store(self, to: &mut [f32; WIDTH]);
    unsafe fn add(self, b: Self) -> Self;
    unsafe fn sub(self, b: Self) -> Self;
    unsafe fn mul(self, b: Self) -> Self;
    unsafe fn div(self, b: Self) -> Self;
    unsafe fn sqrt(self) -> Self;
    unsafe fn abs(self) -> Self;
    /// For values that are not NaN.
    unsafe fn min(self, b: Self) -> Self;
    unsafe fn max(self, b: Self) -> Self;
    unsafe fn lt(self, b: Self) -> Self;
    unsafe fn le(self, b: Self) -> Self;
    unsafe fn eq(self, b: Self) -> Self;
    unsafe fn and(self, b: Self) -> Self;
    /// `self` where `b` is not set.
    unsafe fn except(self, b: Self) -> Self;
    /// `a` where the mask is set, else `b`.
    unsafe fn pick(self, a: Self, b: Self) -> Self;
    /// One bit per lane of a mask.
    unsafe fn bits(self) -> u32;
}

#[derive(Clone, Copy)]
pub struct Plain([f32; WIDTH]);

#[inline(always)]
fn each(a: Plain, b: Plain, f: impl Fn(f32, f32) -> f32) -> Plain {
    Plain(std::array::from_fn(|i| f(a.0[i], b.0[i])))
}

#[inline(always)]
fn mask(set: bool) -> f32 {
    f32::from_bits(if set { u32::MAX } else { 0 })
}

// SAFETY: plain code.
unsafe impl Lanes for Plain {
    #[inline(always)]
    unsafe fn splat(v: f32) -> Self {
        Plain([v; WIDTH])
    }
    #[inline(always)]
    unsafe fn load(v: &[f32], at: usize) -> Self {
        Plain(std::array::from_fn(|i| v[at + i]))
    }
    #[inline(always)]
    unsafe fn store(self, to: &mut [f32; WIDTH]) {
        *to = self.0;
    }
    #[inline(always)]
    unsafe fn add(self, b: Self) -> Self {
        each(self, b, |a, b| a + b)
    }
    #[inline(always)]
    unsafe fn sub(self, b: Self) -> Self {
        each(self, b, |a, b| a - b)
    }
    #[inline(always)]
    unsafe fn mul(self, b: Self) -> Self {
        each(self, b, |a, b| a * b)
    }
    #[inline(always)]
    unsafe fn div(self, b: Self) -> Self {
        each(self, b, |a, b| a / b)
    }
    #[inline(always)]
    unsafe fn sqrt(self) -> Self {
        Plain(self.0.map(f32::sqrt))
    }
    #[inline(always)]
    unsafe fn abs(self) -> Self {
        Plain(self.0.map(f32::abs))
    }
    #[inline(always)]
    unsafe fn min(self, b: Self) -> Self {
        each(self, b, f32::min)
    }
    #[inline(always)]
    unsafe fn max(self, b: Self) -> Self {
        each(self, b, f32::max)
    }
    #[inline(always)]
    unsafe fn lt(self, b: Self) -> Self {
        each(self, b, |a, b| mask(a < b))
    }
    #[inline(always)]
    unsafe fn le(self, b: Self) -> Self {
        each(self, b, |a, b| mask(a <= b))
    }
    #[inline(always)]
    unsafe fn eq(self, b: Self) -> Self {
        each(self, b, |a, b| mask(a == b))
    }
    #[inline(always)]
    unsafe fn and(self, b: Self) -> Self {
        each(self, b, |a, b| f32::from_bits(a.to_bits() & b.to_bits()))
    }
    #[inline(always)]
    unsafe fn except(self, b: Self) -> Self {
        each(self, b, |a, b| f32::from_bits(a.to_bits() & !b.to_bits()))
    }
    #[inline(always)]
    unsafe fn pick(self, a: Self, b: Self) -> Self {
        Plain(std::array::from_fn(|i| {
            if self.0[i].to_bits() != 0 {
                a.0[i]
            } else {
                b.0[i]
            }
        }))
    }
    #[inline(always)]
    unsafe fn bits(self) -> u32 {
        (0..WIDTH).fold(0, |m, i| m | (self.0[i].to_bits() >> 31) << i)
    }
}

#[cfg(target_arch = "x86_64")]
pub use wide::Wide;

#[cfg(target_arch = "x86_64")]
mod wide {
    use super::{Lanes, WIDTH};
    use std::arch::x86_64::*;

    #[derive(Clone, Copy)]
    pub struct Wide(__m256);

    // SAFETY: AVX2 only, as the trait asks for.
    unsafe impl Lanes for Wide {
        #[inline(always)]
        unsafe fn splat(v: f32) -> Self {
            Wide(_mm256_set1_ps(v))
        }
        #[inline(always)]
        unsafe fn load(v: &[f32], at: usize) -> Self {
            debug_assert!(at + WIDTH <= v.len());
            Wide(_mm256_loadu_ps(v.as_ptr().add(at)))
        }
        #[inline(always)]
        unsafe fn store(self, to: &mut [f32; WIDTH]) {
            _mm256_storeu_ps(to.as_mut_ptr(), self.0)
        }
        #[inline(always)]
        unsafe fn add(self, b: Self) -> Self {
            Wide(_mm256_add_ps(self.0, b.0))
        }
        #[inline(always)]
        unsafe fn sub(self, b: Self) -> Self {
            Wide(_mm256_sub_ps(self.0, b.0))
        }
        #[inline(always)]
        unsafe fn mul(self, b: Self) -> Self {
            Wide(_mm256_mul_ps(self.0, b.0))
        }
        #[inline(always)]
        unsafe fn div(self, b: Self) -> Self {
            Wide(_mm256_div_ps(self.0, b.0))
        }
        #[inline(always)]
        unsafe fn sqrt(self) -> Self {
            Wide(_mm256_sqrt_ps(self.0))
        }
        #[inline(always)]
        unsafe fn abs(self) -> Self {
            Wide(_mm256_andnot_ps(_mm256_set1_ps(-0.0), self.0))
        }
        #[inline(always)]
        unsafe fn min(self, b: Self) -> Self {
            Wide(_mm256_min_ps(self.0, b.0))
        }
        #[inline(always)]
        unsafe fn max(self, b: Self) -> Self {
            Wide(_mm256_max_ps(self.0, b.0))
        }
        #[inline(always)]
        unsafe fn lt(self, b: Self) -> Self {
            Wide(_mm256_cmp_ps::<_CMP_LT_OQ>(self.0, b.0))
        }
        #[inline(always)]
        unsafe fn le(self, b: Self) -> Self {
            Wide(_mm256_cmp_ps::<_CMP_LE_OQ>(self.0, b.0))
        }
        #[inline(always)]
        unsafe fn eq(self, b: Self) -> Self {
            Wide(_mm256_cmp_ps::<_CMP_EQ_OQ>(self.0, b.0))
        }
        #[inline(always)]
        unsafe fn and(self, b: Self) -> Self {
            Wide(_mm256_and_ps(self.0, b.0))
        }
        #[inline(always)]
        unsafe fn except(self, b: Self) -> Self {
            Wide(_mm256_andnot_ps(b.0, self.0))
        }
        #[inline(always)]
        unsafe fn pick(self, a: Self, b: Self) -> Self {
            Wide(_mm256_blendv_ps(b.0, a.0, self.0))
        }
        #[inline(always)]
        unsafe fn bits(self) -> u32 {
            _mm256_movemask_ps(self.0) as u32
        }
    }
}
