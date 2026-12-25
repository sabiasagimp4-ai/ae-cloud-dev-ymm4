//! Midpoint integration of the divergence-free turbulence field.

use super::trace::Pt;
use ae_detmath::{hash3, smoothstep, value3_grad};

pub const MAX_TURB_COMPLEXITY: i32 = 6;

pub struct Flow {
    pub amount: f64,
    pub size: f64,
    pub octaves: usize,
    pub evolution: f64,
    pub width: f64,
    pub height: f64,
}

/// The two time planes of one cell, with the x differences precomputed.
#[derive(Clone, Copy)]
struct Cell {
    left: [f64; 4],
    dx: [f64; 4],
}

const SPARSE_SLOTS: usize = 8;

struct CachedCell {
    index: (i64, i64),
    cell: Cell,
}

type SparseCells = [Option<CachedCell>; SPARSE_SLOTS];

/// Scratch owned by the path being mapped. Cache hits do not affect the
/// arithmetic, so thread scheduling and eviction cannot affect the result.
#[derive(Default)]
pub struct FlowScratch([SparseCells; MAX_TURB_COMPLEXITY as usize]);

struct Octave {
    seed: u64,
    z: f64,
    iz: i64,
    phase: f64,
    width: usize,
    height: usize,
    cells: Vec<Cell>,
}

impl Octave {
    fn new(seed: u64, z: f64, width: f64, height: f64, budget: &mut usize) -> Self {
        let fz = z.floor();
        let mut octave = Self {
            seed,
            z,
            iz: fz as i64,
            phase: smoothstep(z - fz),
            width: (width.floor() as usize).saturating_add(1),
            height: (height.floor() as usize).saturating_add(1),
            cells: Vec::new(),
        };
        let count = octave.width.checked_mul(octave.height);
        if let Some(count) = count.filter(|n| *n <= *budget) {
            octave.cells.reserve_exact(count);
            *budget -= count;
            for y in 0..octave.height as i64 {
                for x in 0..octave.width as i64 {
                    octave.cells.push(octave.make_cell(x, y));
                }
            }
        }
        octave
    }

    #[cold]
    fn make_cell(&self, x: i64, y: i64) -> Cell {
        let values = |x| {
            let c = |dy, dz| hash3(self.seed, x, y + dy, self.iz.wrapping_add(dz), 7);
            [c(0, 0), c(1, 0), c(0, 1), c(1, 1)]
        };
        let left = values(x);
        let right = values(x + 1);
        Cell {
            left,
            dx: [0, 1, 2, 3].map(|i| right[i] - left[i]),
        }
    }

    #[inline]
    fn sparse_cell<'a>(&self, ix: i64, iy: i64, scratch: &'a mut SparseCells) -> &'a Cell {
        let slot = (ix as usize ^ (iy as usize).wrapping_mul(5)) % SPARSE_SLOTS;
        let entry = &mut scratch[slot];
        let index = (ix, iy);
        if entry.as_ref().is_none_or(|v| v.index != index) {
            *entry = Some(CachedCell {
                index,
                cell: self.make_cell(ix, iy),
            });
        }
        &entry.as_ref().expect("cell cached").cell
    }

    #[inline]
    fn sample<const VALUE: bool>(&self, [x, y]: Pt, scratch: &mut SparseCells) -> (f64, f64, f64) {
        if !(x > 0.0 && y > 0.0 && x < self.width as f64 && y < self.height as f64) {
            return value3_grad(self.seed, x, y, self.z, 7);
        }
        let (ix, iy) = (x as usize, y as usize);
        let cell = if self.cells.is_empty() {
            self.sparse_cell(ix as i64, iy as i64, scratch)
        } else {
            &self.cells[iy * self.width + ix]
        };
        let (ux, uy) = (x - ix as f64, y - iy as f64);
        let (sx, sy) = (smoothstep(ux), smoothstep(uy));
        let (dsx, dsy) = (6.0 * ux * (1.0 - ux), 6.0 * uy * (1.0 - uy));
        // Keep the interpolation order of value3_grad. Blending the time
        // planes earlier changes rounding, which can change downstream paths.
        let [x00, x10, x01, x11] = [0, 1, 2, 3].map(|i| cell.left[i] + cell.dx[i] * sx);
        let [e00, e10, e01, e11] = cell.dx;
        let lerp = |a: f64, b: f64, t: f64| a + (b - a) * t;
        let v = if VALUE {
            lerp(lerp(x00, x10, sy), lerp(x01, x11, sy), self.phase)
        } else {
            0.0
        };
        let gx = dsx * lerp(lerp(e00, e10, sy), lerp(e01, e11, sy), self.phase);
        let gy = dsy * lerp(x10 - x00, x11 - x01, self.phase);
        (v, gx, gy)
    }
}

pub struct PreparedFlow {
    size: f64,
    width: f64,
    height: f64,
    margin: f64,
    norm: f64,
    steps: usize,
    dt: f64,
    octaves: Vec<Octave>,
}

impl Flow {
    pub fn prepare(self) -> PreparedFlow {
        const FLOW_MEAN_SPEED: f64 = 0.9;
        // The first three octaves determine the integration step. Keep the
        // reference integrator's exact step count and midpoint arithmetic.
        let resolve = self.size * 0.5f64.powi(self.octaves.min(3) as i32 - 1);
        let steps = ((self.amount.abs() / (0.25 * resolve)).ceil() as usize).clamp(1, 64);
        // One bounded, immutable lattice per render, shared across all paths.
        // Tiny cells can make dense storage impractical. Those octaves use
        // a small local cache of cells visited along the current path.
        // With one or two steps, spend less on cells the paths may never visit.
        let mut budget = if steps <= 2 { 8 * 1024 } else { 256 * 1024 };
        let z = self.evolution / 360.0;
        let mut octave_size = self.size;
        let octaves = (0..self.octaves)
            .map(|o| {
                let grid = Octave::new(
                    o as u64,
                    z + o as f64 * 0.37,
                    self.width / octave_size,
                    self.height / octave_size,
                    &mut budget,
                );
                octave_size *= 0.5;
                grid
            })
            .collect();
        let norm = FLOW_MEAN_SPEED
            * (0..self.octaves)
                .map(|o| 0.25f64.powi(o as i32))
                .sum::<f64>()
                .sqrt();
        let margin = (0.5 * self.size)
            .min(self.width.min(self.height) / 8.0)
            .max(1.0);
        PreparedFlow {
            size: self.size,
            width: self.width,
            height: self.height,
            margin,
            norm,
            steps,
            dt: self.amount / steps as f64,
            octaves,
        }
    }
}

impl PreparedFlow {
    #[inline]
    fn noise<const VALUE: bool>(&self, p: Pt, scratch: &mut FlowScratch) -> (f64, f64, f64) {
        let (mut psi, mut px, mut py) = (0.0, 0.0, 0.0);
        let (mut cell, mut a) = (self.size, 1.0);
        let mut q = [p[0] / cell, p[1] / cell];
        for (grid, cache) in self.octaves.iter().zip(&mut scratch.0) {
            let (v, gx, gy) = grid.sample::<VALUE>(q, cache);
            if VALUE {
                psi += a * cell * v;
            }
            px += a * gx;
            py += a * gy;
            // Halving the cell size doubles the quotient without another
            // division. The effect's supported sizes are well within f64's
            // normal range.
            q = [2.0 * q[0], 2.0 * q[1]];
            cell *= 0.5;
            a *= 0.5;
        }
        (psi, px, py)
    }

    #[inline]
    fn velocity(&self, p: Pt, scratch: &mut FlowScratch) -> Pt {
        let m = self.margin;
        let (right, bottom) = (self.width - p[0], self.height - p[1]);
        if p[0] >= m && p[1] >= m && right >= m && bottom >= m {
            // In the interior g = 1 and its derivatives are zero; only the
            // noise gradients enter the curl.
            let (_, px, py) = self.noise::<false>(p, scratch);
            return [py / self.norm, -px / self.norm];
        }
        let (psi, px, py) = self.noise::<true>(p, scratch);
        let ramp = |t: f64| {
            let t = t.clamp(0.0, 1.0);
            (smoothstep(t), 6.0 * t * (1.0 - t) / m)
        };
        let (rx0, dx0) = ramp(p[0] / m);
        let (rx1, dx1) = ramp(right / m);
        let (ry0, dy0) = ramp(p[1] / m);
        let (ry1, dy1) = ramp(bottom / m);
        let g = rx0 * rx1 * ry0 * ry1;
        let gdx = (dx0 * rx1 - rx0 * dx1) * ry0 * ry1;
        let gdy = (dy0 * ry1 - ry0 * dy1) * rx0 * rx1;
        let sx = g * px + psi * gdx;
        let sy = g * py + psi * gdy;
        [sy / self.norm, -sx / self.norm]
    }

    /// Advect a point. Both the ramp and its derivatives are zero at and
    /// beyond the layer edge, so points there go straight to the final clamp.
    pub fn map(&self, p: Pt, scratch: &mut FlowScratch) -> Pt {
        let clamp = |q: Pt| [q[0].clamp(0.0, self.width), q[1].clamp(0.0, self.height)];
        if (p[0] <= 0.0 || p[0] >= self.width || p[1] <= 0.0 || p[1] >= self.height)
            && (p[0].to_bits() != (-0.0f64).to_bits() && p[1].to_bits() != (-0.0f64).to_bits())
        {
            return clamp(p);
        }
        let mut q = p;
        for _ in 0..self.steps {
            let v = self.velocity(q, scratch);
            let mid = [q[0] + 0.5 * self.dt * v[0], q[1] + 0.5 * self.dt * v[1]];
            let v = self.velocity(mid, scratch);
            q = [q[0] + self.dt * v[0], q[1] + self.dt * v[1]];
        }
        clamp(q)
    }

    /// `map` for every point. Four at a time where the CPU has AVX2; each
    /// point goes through the same operations.
    pub fn map_all(&self, pts: &mut [Pt], scratch: &mut FlowScratch) {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            let (w, h) = (self.width, self.height);
            let inside = |p: &Pt| p[0] > 0.0 && p[0] < w && p[1] > 0.0 && p[1] < h;
            let mut group = [0usize; 4];
            let mut n = 0;
            for i in 0..pts.len() {
                if !inside(&pts[i]) {
                    pts[i] = self.map(pts[i], scratch);
                    continue;
                }
                group[n] = i;
                n += 1;
                if n == 4 {
                    // SAFETY: the CPU has AVX2.
                    let to = unsafe { self.map4(group.map(|i| pts[i]), scratch) };
                    for (i, p) in group.into_iter().zip(to) {
                        pts[i] = p;
                    }
                    n = 0;
                }
            }
            for &i in &group[..n] {
                pts[i] = self.map(pts[i], scratch);
            }
            return;
        }
        for p in pts {
            *p = self.map(*p, scratch);
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn all(m: __m256d) -> bool {
        _mm256_movemask_pd(m) == 15
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn lerp(a: __m256d, b: __m256d, t: __m256d) -> __m256d {
        _mm256_add_pd(a, _mm256_mul_pd(_mm256_sub_pd(b, a), t))
    }

    /// `smoothstep` and its slope `6 u (1 - u)`.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn ease(u: __m256d) -> (__m256d, __m256d) {
        let k = |v: f64| _mm256_set1_pd(v);
        let s = _mm256_mul_pd(
            _mm256_mul_pd(u, u),
            _mm256_sub_pd(k(3.0), _mm256_mul_pd(k(2.0), u)),
        );
        let d = _mm256_mul_pd(_mm256_mul_pd(k(6.0), u), _mm256_sub_pd(k(1.0), u));
        (s, d)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn transpose(r: [__m256d; 4]) -> [__m256d; 4] {
        let (a, b) = (
            _mm256_unpacklo_pd(r[0], r[1]),
            _mm256_unpackhi_pd(r[0], r[1]),
        );
        let (c, d) = (
            _mm256_unpacklo_pd(r[2], r[3]),
            _mm256_unpackhi_pd(r[2], r[3]),
        );
        [
            _mm256_permute2f128_pd::<0x20>(a, c),
            _mm256_permute2f128_pd::<0x20>(b, d),
            _mm256_permute2f128_pd::<0x31>(a, c),
            _mm256_permute2f128_pd::<0x31>(b, d),
        ]
    }

    impl Octave {
        /// `sample` at four places (the value only if `VALUE`); `None` if one
        /// is not inside the lattice.
        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn sample4<const VALUE: bool>(
            &self,
            x: __m256d,
            y: __m256d,
            scratch: &mut SparseCells,
        ) -> Option<[__m256d; 3]> {
            let zero = _mm256_setzero_pd();
            let (w, h) = (
                _mm256_set1_pd(self.width as f64),
                _mm256_set1_pd(self.height as f64),
            );
            let inside = _mm256_and_pd(
                _mm256_and_pd(
                    _mm256_cmp_pd::<_CMP_GT_OQ>(x, zero),
                    _mm256_cmp_pd::<_CMP_GT_OQ>(y, zero),
                ),
                _mm256_and_pd(
                    _mm256_cmp_pd::<_CMP_LT_OQ>(x, w),
                    _mm256_cmp_pd::<_CMP_LT_OQ>(y, h),
                ),
            );
            if !all(inside) || self.width.max(self.height) > i32::MAX as usize {
                return None;
            }
            let (ix, iy) = (_mm256_cvttpd_epi32(x), _mm256_cvttpd_epi32(y));
            let (mut cx, mut cy) = ([0i32; 4], [0i32; 4]);
            _mm_storeu_si128(cx.as_mut_ptr().cast(), ix);
            _mm_storeu_si128(cy.as_mut_ptr().cast(), iy);
            let mut left = [zero; 4];
            let mut dx = [zero; 4];
            for i in 0..4 {
                let cell = if self.cells.is_empty() {
                    self.sparse_cell(cx[i] as i64, cy[i] as i64, scratch)
                } else {
                    &self.cells[cy[i] as usize * self.width + cx[i] as usize]
                };
                left[i] = _mm256_loadu_pd(cell.left.as_ptr());
                dx[i] = _mm256_loadu_pd(cell.dx.as_ptr());
            }
            let (left, dx) = (transpose(left), transpose(dx));
            let (sx, dsx) = ease(_mm256_sub_pd(x, _mm256_cvtepi32_pd(ix)));
            let (sy, dsy) = ease(_mm256_sub_pd(y, _mm256_cvtepi32_pd(iy)));
            let phase = _mm256_set1_pd(self.phase);
            let at = |i: usize| _mm256_add_pd(left[i], _mm256_mul_pd(dx[i], sx));
            let (x00, x10, x01, x11) = (at(0), at(1), at(2), at(3));
            let along = lerp(lerp(dx[0], dx[1], sy), lerp(dx[2], dx[3], sy), phase);
            let down = lerp(_mm256_sub_pd(x10, x00), _mm256_sub_pd(x11, x01), phase);
            let v = if VALUE {
                lerp(lerp(x00, x10, sy), lerp(x01, x11, sy), phase)
            } else {
                zero
            };
            Some([v, _mm256_mul_pd(dsx, along), _mm256_mul_pd(dsy, down)])
        }
    }

    impl PreparedFlow {
        /// `noise` at four places.
        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn noise4<const VALUE: bool>(
            &self,
            [x, y]: [__m256d; 2],
            scratch: &mut FlowScratch,
        ) -> Option<[__m256d; 3]> {
            let k = |v: f64| _mm256_set1_pd(v);
            let [mut psi, mut px, mut py] = [_mm256_setzero_pd(); 3];
            let (mut cell, mut a) = (self.size, 1.0);
            let (mut qx, mut qy) = (_mm256_div_pd(x, k(cell)), _mm256_div_pd(y, k(cell)));
            for (grid, cache) in self.octaves.iter().zip(&mut scratch.0) {
                let [v, gx, gy] = grid.sample4::<VALUE>(qx, qy, cache)?;
                if VALUE {
                    psi = _mm256_add_pd(psi, _mm256_mul_pd(k(a * cell), v));
                }
                px = _mm256_add_pd(px, _mm256_mul_pd(k(a), gx));
                py = _mm256_add_pd(py, _mm256_mul_pd(k(a), gy));
                qx = _mm256_mul_pd(k(2.0), qx);
                qy = _mm256_mul_pd(k(2.0), qy);
                cell *= 0.5;
                a *= 0.5;
            }
            Some([psi, px, py])
        }

        /// `velocity` at four places.
        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn velocity4(
            &self,
            [x, y]: [__m256d; 2],
            scratch: &mut FlowScratch,
        ) -> [__m256d; 2] {
            let k = |v: f64| _mm256_set1_pd(v);
            let m = k(self.margin);
            let (right, bottom) = (
                _mm256_sub_pd(k(self.width), x),
                _mm256_sub_pd(k(self.height), y),
            );
            let ge = |v| _mm256_cmp_pd::<_CMP_GE_OQ>(v, m);
            let interior = _mm256_and_pd(
                _mm256_and_pd(ge(x), ge(right)),
                _mm256_and_pd(ge(y), ge(bottom)),
            );
            let curl = |sx, sy| {
                [
                    _mm256_div_pd(sy, k(self.norm)),
                    _mm256_div_pd(_mm256_xor_pd(sx, k(-0.0)), k(self.norm)),
                ]
            };
            if all(interior) {
                if let Some([_, px, py]) = self.noise4::<false>([x, y], scratch) {
                    return curl(px, py);
                }
            } else if let Some([psi, px, py]) = self.noise4::<true>([x, y], scratch) {
                let ramp = |v: __m256d| {
                    let t = _mm256_div_pd(v, m);
                    let t = _mm256_min_pd(k(1.0), _mm256_max_pd(_mm256_setzero_pd(), t));
                    let (s, d) = ease(t);
                    (s, _mm256_div_pd(d, m))
                };
                let mul = |a, b| _mm256_mul_pd(a, b);
                let (rx0, dx0) = ramp(x);
                let (rx1, dx1) = ramp(right);
                let (ry0, dy0) = ramp(y);
                let (ry1, dy1) = ramp(bottom);
                let g = mul(mul(mul(rx0, rx1), ry0), ry1);
                let gdx = mul(mul(_mm256_sub_pd(mul(dx0, rx1), mul(rx0, dx1)), ry0), ry1);
                let gdy = mul(mul(_mm256_sub_pd(mul(dy0, ry1), mul(ry0, dy1)), rx0), rx1);
                let sx = _mm256_add_pd(mul(g, px), mul(psi, gdx));
                let sy = _mm256_add_pd(mul(g, py), mul(psi, gdy));
                // Interior points take the plain noise slopes.
                return curl(
                    _mm256_blendv_pd(sx, px, interior),
                    _mm256_blendv_pd(sy, py, interior),
                );
            }
            // Beyond the lattice: one by one.
            let (mut ax, mut ay) = ([0.0; 4], [0.0; 4]);
            _mm256_storeu_pd(ax.as_mut_ptr(), x);
            _mm256_storeu_pd(ay.as_mut_ptr(), y);
            for i in 0..4 {
                [ax[i], ay[i]] = self.velocity([ax[i], ay[i]], scratch);
            }
            [_mm256_loadu_pd(ax.as_ptr()), _mm256_loadu_pd(ay.as_ptr())]
        }

        /// `map` for four points inside the layer.
        #[target_feature(enable = "avx2")]
        pub(super) unsafe fn map4(&self, p: [Pt; 4], scratch: &mut FlowScratch) -> [Pt; 4] {
            let mut q = [0, 1].map(|k| _mm256_setr_pd(p[0][k], p[1][k], p[2][k], p[3][k]));
            let half = _mm256_set1_pd(0.5 * self.dt);
            let dt = _mm256_set1_pd(self.dt);
            for _ in 0..self.steps {
                let v = self.velocity4(q, scratch);
                let mid = [
                    _mm256_add_pd(q[0], _mm256_mul_pd(half, v[0])),
                    _mm256_add_pd(q[1], _mm256_mul_pd(half, v[1])),
                ];
                let v = self.velocity4(mid, scratch);
                q = [
                    _mm256_add_pd(q[0], _mm256_mul_pd(dt, v[0])),
                    _mm256_add_pd(q[1], _mm256_mul_pd(dt, v[1])),
                ];
            }
            let mut out = [[0.0; 4]; 2];
            for (o, q) in out.iter_mut().zip(q) {
                _mm256_storeu_pd(o.as_mut_ptr(), q);
            }
            std::array::from_fn(|i| {
                [
                    out[0][i].clamp(0.0, self.width),
                    out[1][i].clamp(0.0, self.height),
                ]
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn many_points_move_like_single_ones() {
        for (size, evolution) in [(40.0, 0.0), (7.0, 200.0), (300.0, -90.0)] {
            let flow = Flow {
                amount: 60.0,
                size,
                octaves: 4,
                evolution,
                width: 200.0,
                height: 120.0,
            }
            .prepare();
            let pts: Vec<Pt> = (0..997)
                .map(|i| [i as f64 * 0.21 - 3.0, (i * 37 % 1250) as f64 * 0.1 - 2.0])
                .collect();
            let mut scratch = FlowScratch::default();
            let mut many = pts.clone();
            flow.map_all(&mut many, &mut scratch);
            for (p, q) in pts.iter().zip(&many) {
                let one = flow.map(*p, &mut scratch);
                assert_eq!(one.map(f64::to_bits), q.map(f64::to_bits), "{p:?}");
            }
        }
    }

    #[test]
    fn sparse_and_dense_cells_evaluate_the_same_noise() {
        for z in [-2.75, 0.0, 0.37, 90.0] {
            let dense = Octave::new(6, z, 19.0, 23.0, &mut 500);
            let sparse = Octave::new(6, z, 19.0, 23.0, &mut 0);
            let mut dense_scratch = Default::default();
            let mut sparse_scratch = Default::default();
            for y in [0.01, 0.125, 0.5, 7.0, 11.25, 20.0, 22.999] {
                for x in [0.0, 0.125, 0.95, 2.0, 7.75, 13.5, 19.0] {
                    let (v, gx, gy) = dense.sample::<true>([x, y], &mut dense_scratch);
                    let (sv, sx, sy) = sparse.sample::<true>([x, y], &mut sparse_scratch);
                    assert_eq!(
                        [v, gx, gy].map(f64::to_bits),
                        [sv, sx, sy].map(f64::to_bits)
                    );
                    let (rv, rx, ry) = value3_grad(6, x, y, z, 7);
                    assert_eq!(
                        [v, gx, gy].map(f64::to_bits),
                        [rv, rx, ry].map(f64::to_bits)
                    );
                }
            }
        }
    }
}
