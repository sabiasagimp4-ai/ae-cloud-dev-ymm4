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
}

#[cfg(test)]
mod tests {
    use super::*;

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
