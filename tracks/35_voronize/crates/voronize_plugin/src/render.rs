//! The frame: sites and their colours, the pixels by boxes, Corner Smooth.

use ae_plugin_kit::parallel::{new_rows, par_map};
use ae_plugin_kit::pool::pieces;

use super::field::{stride, Axis, Field, Listed, Lists, Patch, PATCH_ROWS};
use super::lanes::{Lanes, Plain, WIDTH};
use super::*;

/// A site's colour, premultiplied, and as it leaves the effect.
#[derive(Clone, Copy)]
struct Colour {
    own: [f32; 4],
    out: [f32; 4],
}

/// Everything the pixels are drawn from.
struct Scene<'a> {
    ctx: &'a Ctx<'a>,
    field: Field,
    colours: Vec<Colour>,
    cols: Axis,
    rows: Axis,
    /// Up to which distance from an edge the output depends on it.
    limit: f32,
    feat_size: f32,
}

/// The sites of one row of bins: positions in search units (infinite: none)
/// and in pixels.
type SiteRow = Vec<Option<([f32; 2], [f32; 2])>>;

impl<'a> Scene<'a> {
    fn new(ctx: &'a Ctx<'a>, width: usize, height: usize, workers: usize) -> Self {
        let metric = use_metric_path(ctx.s.independent_size);
        let (cell_x, cell_y) = (
            ctx.r.cell_x,
            if metric { ctx.r.cell_y } else { ctx.r.cell_x },
        );
        let uniform = ctx.s.density_mode == DensityMode::Uniform;
        let block = if uniform { 1 } else { SCATTER_SUBDIV };
        let cols = Axis::new(width, ctx.cx, cell_x, metric, block);
        let rows = Axis::new(height, ctx.cy, cell_y, metric, block);
        // Two blocks more on every side than the pixels lie in.
        let span = |a: &Axis| {
            let first = a.bin[0].div_euclid(block) - 2;
            let last = a.bin[a.bin.len() - 1].div_euclid(block) + 2;
            (first * block, ((last - first + 1) * block) as usize)
        };
        let ((x0, nx), (y0, ny)) = (span(&cols), span(&rows));
        let jitter = clampf(ctx.s.jitter * JITTER_MAX, 0.0, JITTER_MAX);
        let feat_size = if metric {
            feature_scale(cell_x, cell_y)
        } else {
            cell_x
        };
        let sites: Vec<SiteRow> = if uniform {
            let v = Voronize::new(cell_x, jitter, ctx.s.seed);
            let mv = Metric::new(cell_x, cell_y, jitter, ctx.s.seed);
            by_blocks(ny, workers, |r| {
                let iy = y0 + r as i32;
                let site = |c: usize| {
                    let ix = x0 + c as i32;
                    Some(if metric {
                        mv.site(ix, iy)
                    } else {
                        let (x, y) = v.site(ix, iy);
                        ([x, y], [x, y])
                    })
                };
                (0..nx).map(site).collect()
            })
        } else {
            ctx.scatter(
                (x0, nx),
                (y0, ny),
                (cell_x, cell_y),
                jitter,
                metric,
                workers,
            )
        };
        let step = stride(nx);
        let colours = par_map(ny, workers, |r| {
            let colour = |site: &Option<([f32; 2], [f32; 2])>| {
                let own = site.map_or([0.0; 4], |(_, [x, y])| {
                    if metric {
                        ctx.sample_at_metric(x, y, cell_x, cell_y)
                    } else {
                        ctx.sample_at(x, y, cell_x)
                    }
                });
                let mut out = own;
                unpremul(&mut out);
                Colour { own, out }
            };
            let mut row: Vec<Colour> = sites[r].iter().map(colour).collect();
            let none = Colour {
                own: [0.0; 4],
                out: [0.0; 4],
            };
            row.resize(step, none);
            row
        })
        .concat();
        let mut field = Field {
            first: (x0, y0),
            cols: nx,
            rows: ny,
            block,
            x: vec![f32::INFINITY; step * ny],
            y: vec![f32::INFINITY; step * ny],
            stride: step,
            close: vec![false; step * ny],
            bin: if metric { 1.0 } else { cell_x },
            metric: metric.then_some((cell_x, cell_y)),
        };
        for (r, row) in sites.iter().enumerate() {
            for (c, site) in row.iter().enumerate() {
                if let Some((at, _)) = site {
                    field.x[r * step + c] = at[0];
                    field.y[r * step + c] = at[1];
                }
            }
        }
        if jitter > 0.0 {
            field.mark_close();
        }
        let limit = match ctx.s.output_mode {
            OutputMode::Seeds => 0.0,
            OutputMode::Distance => ctx.distance_scale(feat_size),
            OutputMode::Borders => ctx.border_width(),
            OutputMode::Image if ctx.s.edge_on && ctx.r.edge_width > 0.0 => ctx.r.edge_width,
            OutputMode::Image => 0.0,
        };
        Self {
            ctx,
            field,
            colours,
            cols,
            rows,
            limit,
            feat_size,
        }
    }

    /// Draws whole rows from row `first` on, straight colours.
    fn draw(&self, first: usize, out: &mut [[f32; 4]], width: usize) {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: the CPU has AVX2.
            return unsafe { self.draw_avx2(first, out, width) };
        }
        // SAFETY: plain lanes run anywhere.
        unsafe { self.draw_with::<Plain>(first, out, width) }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn draw_avx2(&self, first: usize, out: &mut [[f32; 4]], width: usize) {
        self.draw_with::<super::lanes::Wide>(first, out, width)
    }

    #[inline(always)]
    unsafe fn draw_with<L: Lanes>(&self, first: usize, out: &mut [[f32; 4]], width: usize) {
        let mut lists = Lists::EMPTY;
        // Lower boxes for small cells: fewer sites to go through.
        let cell_y = self.field.metric.map_or(self.field.bin, |m| m.1);
        let tall = (cell_y as usize).clamp(1, PATCH_ROWS);
        let plain = self.ctx.s.output_mode == OutputMode::Image && self.ctx.r.amount >= 1.0;
        for (b, rows) in out.chunks_mut(tall * width).enumerate() {
            let y0 = first + b * tall;
            for x in (0..width).step_by(WIDTH) {
                let patch = Patch {
                    cols: &self.cols,
                    rows: &self.rows,
                    x,
                    y: y0..y0 + rows.len() / width,
                };
                let to = x..(x + WIDTH).min(width);
                let listed = self.field.list::<L>(&patch, self.limit, &mut lists);
                match listed {
                    Listed::One(site) if plain => {
                        let colour = self.colours[site as usize].out;
                        for line in rows.chunks_mut(width) {
                            line[to.clone()].fill(colour);
                        }
                        continue;
                    }
                    Listed::Unsafe => {
                        for (y, line) in patch.y.zip(rows.chunks_mut(width)) {
                            for x in to.clone() {
                                line[x] = self.ctx.pixel(x, y, self.feat_size);
                            }
                        }
                        continue;
                    }
                    _ => {}
                }
                for (y, line) in patch.y.clone().zip(rows.chunks_mut(width)) {
                    let found = self.field.search::<L>(&patch, y, self.limit, &lists);
                    self.shade::<L>(&found, x, y, &mut line[to.clone()]);
                }
            }
        }
    }

    /// `finish_pixel` and `unpremul` for the pixels from `x` on.
    #[inline(always)]
    unsafe fn shade<L: Lanes>(
        &self,
        found: &super::field::Found,
        x: usize,
        y: usize,
        out: &mut [[f32; 4]],
    ) {
        let (s, r) = (&self.ctx.s, &self.ctx.r);
        let colours = &self.colours;
        let mut v = [0.0f32; WIDTH];
        let border = L::load(&found.border, 0);
        match s.output_mode {
            OutputMode::Image => {
                if found.edge == 0 && r.amount >= 1.0 {
                    for (out, &site) in out.iter_mut().zip(&found.site) {
                        *out = colours[site as usize].out;
                    }
                    return;
                }
                if found.edge != 0 {
                    let e = band(border, r.edge_width, s.hard_edge)
                        .mul(L::splat(clamp01(s.edge_opacity)));
                    e.store(&mut v);
                }
                for (i, out) in out.iter_mut().enumerate() {
                    let colour = &colours[found.site[i] as usize];
                    let edge = found.edge >> i & 1 == 1 && v[i] > 0.0;
                    if !edge && r.amount >= 1.0 {
                        *out = colour.out;
                        continue;
                    }
                    let mut px = colour.own;
                    if edge {
                        // Outline islands: a cell whose site is outside the
                        // frame, or fully transparent, must not draw an
                        // outline that floats over nothing.
                        let nbr = colours[found.other[i] as usize].own[3];
                        let k = v[i] * px[3].max(nbr);
                        if k > 0.0 {
                            let c = s.edge_color;
                            let to = [c[0], c[1], c[2], 1.0];
                            px = std::array::from_fn(|c| lerpf(px[c], to[c], k));
                        }
                    }
                    *out = self.ctx.leave(px, x + i, y);
                }
                return;
            }
            OutputMode::Borders => band(border, self.ctx.border_width(), s.hard_edge).store(&mut v),
            OutputMode::Distance => {
                clamp01_all(border.div(L::splat(self.limit))).store(&mut v);
            }
            OutputMode::Seeds => {
                for (i, v) in v.iter_mut().enumerate().take(out.len()) {
                    let d1 = match self.field.metric {
                        Some((cell_x, cell_y)) => {
                            let site = found.site[i] as usize;
                            let dx = self.field.x[site] * cell_x - self.cols.pixel[x + i];
                            let dy = self.field.y[site] * cell_y - self.rows.pixel[y];
                            (dx * dx + dy * dy).sqrt()
                        }
                        None => found.near2[i].sqrt(),
                    };
                    *v = 1.0 - smoothstep(1.5, 3.5, d1);
                }
            }
        }
        // What pixels away from the edges get.
        let away = match s.output_mode {
            OutputMode::Borders => 0.0,
            _ => 1.0,
        };
        for (i, out) in out.iter_mut().enumerate() {
            let near = found.edge >> i & 1 == 1 || s.output_mode == OutputMode::Seeds;
            let v = if near { v[i] } else { away };
            *out = self.ctx.leave([v, v, v, 1.0], x + i, y);
        }
    }
}

/// `clamp01`.
#[inline(always)]
unsafe fn clamp01_all<L: Lanes>(t: L) -> L {
    let (zero, one) = (L::splat(0.0), L::splat(1.0));
    t.lt(zero).pick(zero, one.lt(t).pick(one, t))
}

/// `super::band` for distances below `width`.
#[inline(always)]
unsafe fn band<L: Lanes>(dist: L, width: f32, hard: bool) -> L {
    let one = L::splat(1.0);
    if hard {
        return one;
    }
    let t = clamp01_all(dist.sub(L::splat(0.0)).div(L::splat(width)));
    let slope = L::splat(3.0).sub(L::splat(2.0).mul(t));
    one.sub(t.mul(t).mul(slope))
}

/// `f(0) .. f(n - 1)` in order.
pub fn by_blocks<T: Send>(n: usize, workers: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let per = n.div_ceil(4 * pieces(workers)).max(1);
    let parts = par_map(n.div_ceil(per), workers, |b| {
        (b * per..((b + 1) * per).min(n))
            .map(&f)
            .collect::<Vec<T>>()
    });
    parts.into_iter().flatten().collect()
}

pub fn render_frame(
    s: &Settings,
    input: &Image,
    map: Option<&Image>,
    setup: FrameSetup,
    workers: usize,
) -> Image {
    let (width, height) = (input.width, input.height);
    if width == 0 || height == 0 {
        return Image::new(width, height, Vec::new());
    }
    let ctx = Ctx::new(*s, input, map, setup);
    let scene = Scene::new(&ctx, width, height, workers);
    // SAFETY: `draw` writes every pixel and reads none.
    let mut pixels = unsafe {
        new_rows(width * height, width, 32, workers, |first, rows| {
            scene.draw(first, rows, width)
        })
    };
    // Corner Smooth runs on the completed frame, in straight
    // space, exactly like the original's post pass.
    if ctx.r.corner_smooth > 0.0 && width >= 5 && height >= 5 {
        let strength = ctx.r.corner_smooth;
        corner_smooth(&mut pixels, width, height, strength, workers, |rows| {
            // To premultiplied and back, which leaves opaque pixels alone.
            for p in rows.iter_mut().filter(|p| p[3] != 1.0) {
                let a = p[3];
                *p = [p[0] * a, p[1] * a, p[2] * a, a];
                unpremul(p);
            }
        });
    }
    Image::new(width, height, pixels)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Without AVX2 the frame is the same.
    #[test]
    fn plain_lanes_draw_the_same() {
        let (w, h) = (75, 41);
        let pixel = |i: usize| [0.01 * (i % w) as f32, 0.02 * (i / w) as f32, 0.4, 1.0];
        let img = Image::new(w, h, (0..w * h).map(pixel).collect());
        for n in 0..32 {
            let s = Settings {
                density_mode: [DensityMode::Uniform, DensityMode::Hue][n % 2],
                cell_size: 9.0,
                independent_size: n & 2 != 0,
                output_mode: OutputMode::from_popup(1 + (n as i32 >> 2 & 3)),
                edge_on: true,
                edge_width: if n < 16 { 1.0 } else { 6.0 },
                ..Settings::default()
            };
            let ctx = Ctx::new(s, &img, None, FrameSetup::new((w, h)));
            let scene = Scene::new(&ctx, w, h, 1);
            let mut wide = vec![[0.0f32; 4]; w * h];
            let mut plain = wide.clone();
            scene.draw(0, &mut wide, w);
            // SAFETY: plain lanes run anywhere.
            unsafe { scene.draw_with::<Plain>(0, &mut plain, w) };
            let bits = |v: &[[f32; 4]]| v.iter().map(|p| p.map(f32::to_bits)).collect::<Vec<_>>();
            assert_eq!(bits(&wide), bits(&plain), "{n}");
        }
    }
}
