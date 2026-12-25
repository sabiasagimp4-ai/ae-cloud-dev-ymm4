//! Path operators of a shape layer (Merge Paths, Trim Paths, Offset Paths,
//! Repeater, Round Corners, Twist, Wiggle Paths, Zig Zag), applied to the
//! region paths. Pucker & Bloat is `warp.rs`.
//!
//! These follow the behaviour AE's documentation and the public Lottie
//! specification describe, written from scratch; they were not measured
//! against After Effects, so numbers need not match it exactly.
//!
//! Every operator is the identity at its default value. Operators work on a
//! closed path (`Vec<Anchor>`). Anything that needs a line (offset, trim,
//! twist, round corners) walks the flattened polyline; the result has no
//! handles unless it is documented to.
//!
//! Wiggle and Zig Zag depend only on a point's position (and the fixed way a
//! shared chain is cut), so two regions that share an edge move it the same
//! way and no seam opens.

use super::raster::flatten;
use super::trace::{seg_dist, Anchor, Pt};
pub use super::turbulence::MAX_TURB_COMPLEXITY;
use super::turbulence::{Flow, FlowScratch, PreparedFlow};
use ae_detmath::{hash3, value3};
use std::collections::HashMap;
use std::f64::consts::PI;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::{Arc, Mutex, OnceLock};

/// Popup values are 1-based. Append only.
macro_rules! popup_enum {
    ($(#[$m:meta])* $name:ident { $($var:ident = $val:expr),+ } default $def:ident, $($label:expr),+) => {
        $(#[$m])*
        #[derive(Clone, Copy, Debug, Eq, PartialEq)]
        pub enum $name { $($var = $val),+ }
        impl $name {
            pub const LABELS: &'static [&'static str] = &[$($label),+];
            pub const DEFAULT: $name = $name::$def;
            pub fn from_popup(value: i32) -> Self {
                match value { $($val => Self::$var,)+ _ => Self::DEFAULT }
            }
        }
    };
}

popup_enum!(
    /// What fills a gap an operator opens between regions.
    Gap { Backing = 1, Transparent = 2 } default Backing,
    "Pre-warp Colour", "Transparent"
);
popup_enum!(
    /// Merge Paths mode, per group of regions of one colour.
    MergeMode { Off = 1, Add = 2, Subtract = 3, Intersect = 4, Exclude = 5 } default Off,
    "Off", "Add", "Subtract", "Intersect", "Exclude Intersections"
);
popup_enum!(
    TrimMode { Simultaneously = 1, Individually = 2 } default Simultaneously,
    "Simultaneously", "Individually"
);
popup_enum!(
    Join { Miter = 1, Round = 2, Bevel = 3 } default Miter,
    "Miter", "Round", "Bevel"
);
popup_enum!(
    Composite { Below = 1, Above = 2 } default Above,
    "Below", "Above"
);
popup_enum!(
    Points { Corner = 1, Smooth = 2 } default Corner,
    "Corner", "Smooth"
);

pub const MAX_COPIES: i32 = 50;
pub const MAX_WIGGLE_DETAIL: i32 = 20;
pub const MAX_RIDGES: i32 = 50;

/// Settings of the shape operators. Lengths are in full-resolution pixels,
/// angles in degrees, `*_center` in percent of the layer size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShapeOps {
    pub gap: Gap,
    pub merge: MergeMode,
    pub trim_start: f32,
    pub trim_end: f32,
    pub trim_offset: f32,
    pub trim_mode: TrimMode,
    pub offset_amount: f32,
    pub offset_join: Join,
    pub miter_limit: f32,
    pub copies: i32,
    pub copy_offset: i32,
    pub rep_center: [f32; 2],
    pub rep_position: [f32; 2],
    pub rep_scale: f32,
    pub rep_rotation: f32,
    pub rep_start_opacity: f32,
    pub rep_end_opacity: f32,
    pub rep_composite: Composite,
    pub round_radius: f32,
    pub twist_angle: f32,
    pub twist_center: [f32; 2],
    pub wiggle_size: f32,
    pub wiggle_detail: i32,
    pub wiggle_points: Points,
    pub wiggle_correlation: f32,
    pub wiggle_temporal: f32,
    pub wiggle_spatial: f32,
    pub wiggle_seed: i32,
    pub zigzag_size: f32,
    pub zigzag_ridges: i32,
    pub zigzag_points: Points,
    /// Turbulence: mean travel (pixels, 0 = off), largest swirl size
    /// (pixels), octaves and phase (degrees).
    pub turb_amount: f32,
    pub turb_size: f32,
    pub turb_complexity: i32,
    pub turb_evolution: f32,
    /// Polar Coordinates per region: blend (0..100 %, 0 = off), angle the
    /// long side covers (degrees), share of the regions (%) and seed.
    pub polar_amount: f32,
    pub polar_angle: f32,
    pub polar_share: f32,
    pub polar_seed: i32,
    /// How far from each region the pole may sit, % of the region's long
    /// side (0 = its own centre).
    pub polar_spread: f32,
}

impl Default for ShapeOps {
    /// The plug-in's parameter defaults: every operator off.
    fn default() -> Self {
        Self {
            gap: Gap::DEFAULT,
            merge: MergeMode::DEFAULT,
            trim_start: 0.0,
            trim_end: 100.0,
            trim_offset: 0.0,
            trim_mode: TrimMode::DEFAULT,
            offset_amount: 0.0,
            offset_join: Join::DEFAULT,
            miter_limit: 4.0,
            copies: 1,
            copy_offset: 0,
            rep_center: [50.0, 50.0],
            rep_position: [0.0, 0.0],
            rep_scale: 100.0,
            rep_rotation: 0.0,
            rep_start_opacity: 100.0,
            rep_end_opacity: 100.0,
            rep_composite: Composite::DEFAULT,
            round_radius: 0.0,
            twist_angle: 0.0,
            twist_center: [50.0, 50.0],
            wiggle_size: 0.0,
            wiggle_detail: 2,
            wiggle_points: Points::Smooth,
            wiggle_correlation: 50.0,
            wiggle_temporal: 0.0,
            wiggle_spatial: 0.0,
            wiggle_seed: 0,
            zigzag_size: 0.0,
            zigzag_ridges: 4,
            zigzag_points: Points::DEFAULT,
            turb_amount: 0.0,
            turb_size: 250.0,
            turb_complexity: 3,
            turb_evolution: 0.0,
            polar_amount: 0.0,
            polar_angle: 360.0,
            polar_share: 100.0,
            polar_seed: 0,
            polar_spread: 0.0,
        }
    }
}

fn fin(v: f32, d: f64) -> f64 {
    if v.is_finite() {
        v as f64
    } else {
        d
    }
}

fn sub(a: Pt, b: Pt) -> Pt {
    [a[0] - b[0], a[1] - b[1]]
}
fn add(a: Pt, b: Pt) -> Pt {
    [a[0] + b[0], a[1] + b[1]]
}
fn mul(a: Pt, k: f64) -> Pt {
    [a[0] * k, a[1] * k]
}
fn len(a: Pt) -> f64 {
    (a[0] * a[0] + a[1] * a[1]).sqrt()
}
fn dot(a: Pt, b: Pt) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}
fn cross(a: Pt, b: Pt) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}
fn unit(a: Pt) -> Pt {
    let l = len(a);
    if l > 1e-12 {
        mul(a, 1.0 / l)
    } else {
        [0.0, 0.0]
    }
}

fn corner(p: Pt) -> Anchor {
    Anchor {
        p,
        hin: [0.0; 2],
        hout: [0.0; 2],
    }
}

fn corners(pts: &[Pt]) -> Vec<Anchor> {
    pts.iter().map(|&p| corner(p)).collect()
}

/// Closed polyline of a path, without repeated points.
fn polyline(path: &[Anchor]) -> Vec<Pt> {
    let mut pts = flatten(path);
    pts.dedup();
    while pts.len() > 1 && pts[0] == pts[pts.len() - 1] {
        pts.pop();
    }
    pts
}

/// Closed Catmull-Rom curve through `pts`, as anchors with handles.
fn smooth(pts: &[Pt]) -> Vec<Anchor> {
    let n = pts.len();
    (0..n)
        .map(|i| {
            let d = mul(sub(pts[(i + 1) % n], pts[(i + n - 1) % n]), 1.0 / 6.0);
            Anchor {
                p: pts[i],
                hin: mul(d, -1.0),
                hout: d,
            }
        })
        .collect()
}

fn finish(pts: Vec<Pt>, smooth_points: bool) -> Vec<Anchor> {
    if smooth_points && pts.len() >= 3 {
        smooth(&pts)
    } else {
        corners(&pts)
    }
}

/// The cubic of segment `a -> b` oriented from its lexicographically smaller
/// end, and whether that is the reverse of walking `a -> b`. A chain shared by
/// two regions is walked in opposite directions by them; evaluating from the
/// same end gives both the same points.
fn canonical(a: &Anchor, b: &Anchor) -> ([Pt; 4], bool) {
    let q = [a.p, add(a.p, a.hout), add(b.p, b.hin), b.p];
    if (q[3][0], q[3][1]) < (q[0][0], q[0][1]) {
        ([q[3], q[2], q[1], q[0]], true)
    } else {
        (q, false)
    }
}

fn bezier(q: &[Pt; 4], t: f64) -> Pt {
    let u = 1.0 - t;
    let (w0, w1, w2, w3) = (u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t);
    [
        w0 * q[0][0] + w1 * q[1][0] + w2 * q[2][0] + w3 * q[3][0],
        w0 * q[0][1] + w1 * q[1][1] + w2 * q[2][1] + w3 * q[3][1],
    ]
}

fn bezier_tangent(q: &[Pt; 4], t: f64) -> Pt {
    let u = 1.0 - t;
    let d0 = sub(q[1], q[0]);
    let d1 = sub(q[2], q[1]);
    let d2 = sub(q[3], q[2]);
    let v = add(add(mul(d0, u * u), mul(d1, 2.0 * u * t)), mul(d2, t * t));
    if len(v) > 1e-12 {
        unit(v)
    } else {
        unit(sub(q[3], q[0]))
    }
}

/// `steps` points of segment `a -> b`, from `a` (included) to `b` (excluded),
/// identical whichever way the segment is walked.
fn segment_points(a: &Anchor, b: &Anchor, steps: usize) -> Vec<Pt> {
    let (q, rev) = canonical(a, b);
    let mut v: Vec<Pt> = (0..=steps)
        .map(|j| match j {
            0 => q[0],
            j if j == steps => q[3],
            j => bezier(&q, j as f64 / steps as f64),
        })
        .collect();
    if rev {
        v.reverse();
    }
    v.pop();
    v
}

// ---------------------------------------------------------------- Zig Zag

/// Zig Zag: `ridges` points per segment, alternately `size` to either side of
/// the segment. The anchors stay. `Smooth` turns the points into a curve.
pub fn zigzag(path: &[Anchor], size: f64, ridges: usize, points: Points) -> Vec<Anchor> {
    if size == 0.0 || ridges == 0 || path.len() < 2 {
        return path.to_vec();
    }
    let n = path.len();
    let mut out: Vec<Pt> = Vec::new();
    for i in 0..n {
        let (a, b) = (&path[i], &path[(i + 1) % n]);
        out.push(a.p);
        let (q, rev) = canonical(a, b);
        let mut mid: Vec<Pt> = (0..ridges)
            .map(|k| {
                let t = (k + 1) as f64 / (ridges + 1) as f64;
                let tan = bezier_tangent(&q, t);
                let side = if k % 2 == 0 { size } else { -size };
                add(bezier(&q, t), mul([-tan[1], tan[0]], side))
            })
            .collect();
        if rev {
            mid.reverse();
        }
        out.extend(mid);
    }
    finish(out, points == Points::Smooth)
}

// ----------------------------------------------------------------- Wiggle

/// Wiggle Paths. `detail` extra points are added to every segment, then every
/// point moves by up to `size` along a smooth noise field. A high
/// `correlation` makes the field vary slowly, so neighbouring points move
/// together; the two phases and the seed pick the field.
pub struct Wiggle {
    pub size: f64,
    pub detail: usize,
    pub points: Points,
    pub correlation: f64,
    pub temporal: f64,
    pub spatial: f64,
    pub seed: u64,
    /// One pixel at the current preview resolution (scales the noise cells).
    pub px: f64,
}

pub fn wiggle(path: &[Anchor], w: &Wiggle) -> Vec<Anchor> {
    if w.size == 0.0 || path.len() < 2 {
        return path.to_vec();
    }
    let n = path.len();
    let mut pts: Vec<Pt> = Vec::new();
    for i in 0..n {
        pts.extend(segment_points(&path[i], &path[(i + 1) % n], w.detail + 1));
    }
    // Cells from 4 px (correlation 0) to 400 px (100), geometrically.
    let cell = 4.0 * w.px * 100f64.powf(w.correlation.clamp(0.0, 100.0) / 100.0);
    let z = w.temporal / 360.0;
    let s = w.spatial / 360.0;
    for p in &mut pts {
        let (x, y) = (p[0] / cell + s, p[1] / cell + s * 0.618);
        let d = [
            value3(w.seed, x, y, z, 0) * w.size,
            value3(w.seed, x, y, z, 1) * w.size,
        ];
        *p = add(*p, d);
    }
    finish(pts, w.points == Points::Smooth)
}

// ------------------------------------------------------------------ Twist

/// Twist: rotates points about `center` by `angle` degrees at the centre,
/// fading to nothing at distance `radius`. Paths are cut into pieces of at
/// most `step` first so straight edges bend. Positive turns clockwise on
/// screen.
pub fn twist(path: &[Anchor], angle: f64, center: Pt, radius: f64, step: f64) -> Vec<Anchor> {
    if angle == 0.0 || radius <= 0.0 || path.len() < 2 {
        return path.to_vec();
    }
    let step = step.max(0.5);
    let n = path.len();
    let mut pts: Vec<Pt> = Vec::new();
    for i in 0..n {
        let (a, b) = (&path[i], &path[(i + 1) % n]);
        let l = len(sub(b.p, a.p)) + len(a.hout) + len(b.hin);
        let steps = ((l / step).ceil() as usize).clamp(1, 4096);
        pts.extend(segment_points(a, b, steps));
    }
    let rad = angle.to_radians();
    for p in &mut pts {
        let d = sub(*p, center);
        let r = len(d);
        let k = (1.0 - r / radius).max(0.0);
        let (s, c) = (rad * k).sin_cos();
        *p = add(center, [d[0] * c - d[1] * s, d[0] * s + d[1] * c]);
    }
    corners(&pts)
}

// ------------------------------------------------------------- Turbulence

const FLOW_CACHE_SHARDS: usize = 64;
type CubicKey = [[u64; 2]; 4];
/// A mapped cubic, set once by the path that met it first.
type Mapped = Arc<OnceLock<Box<[Pt]>>>;

#[derive(Default)]
struct FlowCache {
    points: usize,
    segments: HashMap<CubicKey, Mapped>,
}

/// A render's flow and its canonical, shared edge trajectories. The cache
/// holds at most 32 MiB of points plus its keys. When full, new trajectories
/// are evaluated on demand. A path first claims its cubics that nobody has
/// mapped yet, maps them together, and only then waits for those that others
/// have claimed: no double integration when both sides arrive together, and
/// nobody waits for a path that waits.
pub struct Turbulence {
    flow: PreparedFlow,
    step: f64,
    cache: [Mutex<FlowCache>; FLOW_CACHE_SHARDS],
}

impl Turbulence {
    pub fn new(o: &ShapeOps, px: f64, (w, h): (usize, usize)) -> Option<Self> {
        let amount = fin(o.turb_amount, 0.0) * px;
        if amount == 0.0 {
            return None;
        }
        let size = fin(o.turb_size, 250.0).max(1.0) * px;
        let flow = Flow {
            amount: amount.clamp(-4.0 * size, 4.0 * size),
            size,
            octaves: o.turb_complexity.clamp(1, MAX_TURB_COMPLEXITY) as usize,
            evolution: fin(o.turb_evolution, 0.0),
            width: w as f64,
            height: h as f64,
        };
        Some(Self {
            flow: flow.prepare(),
            step: (3.0 * px).max(0.5),
            cache: std::array::from_fn(|_| Mutex::default()),
        })
    }

    fn path(&self, path: &[Anchor]) -> Vec<Anchor> {
        if path.len() < 2 {
            return path.to_vec();
        }
        let mut scratch = FlowScratch::default();
        const POINTS_PER_SHARD: usize = (2 * 1024 * 1024) / FLOW_CACHE_SHARDS;
        let mut mine: Vec<([Pt; 4], Mapped)> = Vec::new();
        let mut parts: Vec<([Pt; 4], bool, Mapped)> = Vec::with_capacity(path.len());
        for (a, b) in path.iter().zip(path.iter().cycle().skip(1)) {
            let (q, rev) = canonical(a, b);
            let key = q.map(|p| p.map(f64::to_bits));
            let mut hash = DefaultHasher::new();
            key.hash(&mut hash);
            let shard = hash.finish() as usize % FLOW_CACHE_SHARDS;
            let mut cache = self.cache[shard].lock().expect("flow cache");
            let mapped = match cache.segments.get(&key) {
                Some(mapped) => Arc::clone(mapped),
                None => {
                    let new = Mapped::default();
                    mine.push((q, Arc::clone(&new)));
                    // A cubic can spend up to the refinement cap plus its
                    // initial points.
                    if cache.points <= POINTS_PER_SHARD - 2 * MAX_SEGMENT_POINTS {
                        cache.points += segment_steps(&q, self.step) + 1;
                        cache.segments.insert(key, Arc::clone(&new));
                    }
                    new
                }
            };
            parts.push((q, rev, mapped));
        }
        let cubics: Vec<[Pt; 4]> = mine.iter().map(|m| m.0).collect();
        let mut map = |pts: &mut [Pt]| self.flow.map_all(pts, &mut scratch);
        for ((_, slot), pts) in mine
            .iter()
            .zip(mapped_segments(&cubics, &mut map, self.step))
        {
            // Nobody else sets a claimed cubic.
            let _ = slot.set(pts.into_boxed_slice());
        }
        let mut pts = Vec::new();
        for (q, rev, mapped) in &parts {
            let mut tries = 0;
            while mapped.get().is_none() && tries < 100_000 {
                std::thread::yield_now();
                tries += 1;
            }
            match mapped.get() {
                Some(m) => append_mapped(&mut pts, m, *rev),
                // Never wait for good (the other path may have failed).
                None => append_mapped(
                    &mut pts,
                    &mapped_segments(&[*q], &mut map, self.step)[0],
                    *rev,
                ),
            }
        }
        pts.dedup();
        corners(&pts)
    }
}

/// Most points one mapped segment may grow to (the budget depends only on
/// the segment, so shared edges still match).
const MAX_SEGMENT_POINTS: usize = 512;

fn refine_mapped(
    q: &[Pt; 4],
    t: (f64, f64),
    m: (Pt, Pt),
    map: &mut impl FnMut(Pt) -> Pt,
    step: f64,
    depth: u32,
    out: &mut Vec<Pt>,
) {
    if depth == 0 || out.len() >= MAX_SEGMENT_POINTS || len(sub(m.1, m.0)) <= step {
        return;
    }
    let tm = 0.5 * (t.0 + t.1);
    let mm = map(bezier(q, tm));
    refine_mapped(q, (t.0, tm), (m.0, mm), map, step, depth - 1, out);
    out.push(mm);
    refine_mapped(q, (tm, t.1), (mm, m.1), map, step, depth - 1, out);
}

/// Into how many pieces a cubic is cut before it is mapped.
fn segment_steps(q: &[Pt; 4], step: f64) -> usize {
    let l = len(sub(q[1], q[0])) + len(sub(q[2], q[1])) + len(sub(q[3], q[2]));
    ((l / step).ceil() as usize).clamp(1, MAX_SEGMENT_POINTS / 2)
}

/// How often a piece is halved at most.
const REFINE_DEPTH: u32 = 8;

/// Mapped points of canonical cubics, including both ends. Split before
/// advection, then refine any pieces that stretched past the same step. `map`
/// gets the points of all cubics together, one round of halving after the
/// other; the result is that of going along each cubic (`refine_mapped`).
fn mapped_segments(cubics: &[[Pt; 4]], map: &mut impl FnMut(&mut [Pt]), step: f64) -> Vec<Vec<Pt>> {
    // The points of cubic `c`, by their parameter, in the order they are found.
    let mut found: Vec<Vec<(f64, Pt)>> = Vec::with_capacity(cubics.len());
    let mut pts: Vec<Pt> = Vec::new();
    for q in cubics {
        let n = segment_steps(q, step);
        let mut list = Vec::with_capacity(2 * n + 2);
        for j in 0..=n {
            let t = j as f64 / n as f64;
            list.push((t, [0.0; 2]));
            pts.push(match j {
                0 => q[0],
                j if j == n => q[3],
                _ => bezier(q, t),
            });
        }
        found.push(list);
    }
    map(&mut pts);
    // The pieces that are still too long.
    let mut open: Vec<(usize, (f64, Pt), (f64, Pt))> = Vec::new();
    let long = |a: Pt, b: Pt| !(len(sub(b, a)) <= step);
    let mut mapped = pts.iter();
    for (c, list) in found.iter_mut().enumerate() {
        for (e, &m) in list.iter_mut().zip(&mut mapped) {
            e.1 = m;
        }
        for w in list.windows(2).filter(|w| long(w[0].1, w[1].1)) {
            open.push((c, w[0], w[1]));
        }
    }
    for _ in 0..REFINE_DEPTH {
        if open.is_empty() {
            break;
        }
        let middle = |a: &(f64, Pt), b: &(f64, Pt)| 0.5 * (a.0 + b.0);
        pts.clear();
        pts.extend(
            open.iter()
                .map(|(c, a, b)| bezier(&cubics[*c], middle(a, b))),
        );
        map(&mut pts);
        let mut next = Vec::with_capacity(2 * open.len());
        for ((c, a, b), &m) in open.iter().zip(&pts) {
            // A cubic that reaches the cap is done again below.
            if found[*c].len() >= MAX_SEGMENT_POINTS {
                continue;
            }
            let mid = (middle(a, b), m);
            found[*c].push(mid);
            if long(a.1, m) {
                next.push((*c, *a, mid));
            }
            if long(m, b.1) {
                next.push((*c, mid, *b));
            }
        }
        open = next;
    }
    let mut out = Vec::with_capacity(cubics.len());
    for (q, mut list) in cubics.iter().zip(found) {
        if list.len() >= MAX_SEGMENT_POINTS {
            let mut one = |p: Pt| {
                let mut p = [p];
                map(&mut p);
                p[0]
            };
            out.push(mapped_segment(q, &mut one, step, REFINE_DEPTH));
        } else {
            list.sort_by(|a, b| a.0.total_cmp(&b.0));
            out.push(list.into_iter().map(|e| e.1).collect());
        }
    }
    out
}

/// Mapped points of one canonical cubic, found along the way.
fn mapped_segment(q: &[Pt; 4], map: &mut impl FnMut(Pt) -> Pt, step: f64, depth: u32) -> Vec<Pt> {
    let n = segment_steps(q, step);
    let mut prev = (0.0, map(q[0]));
    let mut out = Vec::with_capacity(n + 1);
    out.push(prev.1);
    for j in 1..=n {
        let t = j as f64 / n as f64;
        let m = map(if j == n { q[3] } else { bezier(q, t) });
        refine_mapped(q, (prev.0, t), (prev.1, m), map, step, depth, &mut out);
        out.push(m);
        prev = (t, m);
    }
    out
}

fn append_mapped(out: &mut Vec<Pt>, pts: &[Pt], rev: bool) {
    // Keep the start in walking order. The next cubic supplies the end.
    if rev {
        out.extend(pts[1..].iter().rev().copied());
    } else {
        out.extend_from_slice(&pts[..pts.len() - 1]);
    }
}

/// The closed path with every point moved by `map`, as corner points.
fn map_path(path: &[Anchor], map: &mut impl FnMut(Pt) -> Pt, step: f64) -> Vec<Anchor> {
    let step = step.max(0.5);
    let mut pts = Vec::new();
    for (a, b) in path.iter().zip(path.iter().cycle().skip(1)) {
        let (q, rev) = canonical(a, b);
        append_mapped(&mut pts, &mapped_segment(&q, map, step, REFINE_DEPTH), rev);
    }
    pts.dedup();
    corners(&pts)
}

// ------------------------------------------------------ Polar Coordinates

/// Polar Coordinates, per region: each region is rolled up around the centre
/// of its own bounding box. The long side of the box becomes the angle and
/// the short side the radius (its top or left edge inside), so a thin band
/// curls into an arc or a ring and keeps its thickness; a shape too big for
/// its box is shrunk to fit. Neighbours roll around different centres, so
/// gaps open between them (filled as Gap says). With `spread` the pole moves
/// away from the region (a random distance per region): the region then
/// bends around the far pole along a bigger circle, keeping its inner
/// length, so the bend gets gentler the farther the pole is.
pub struct Polar {
    /// Blend from the region as it is (0) to rolled up (1).
    pub amount: f64,
    /// Angle the long side covers, radians.
    pub span: f64,
    /// Share of the regions that roll (0..1), picked by `seed`.
    pub share: f64,
    pub seed: u64,
    /// Largest distance of the pole from the region, in long sides.
    pub spread: f64,
}

pub const MAX_POLAR_SPREAD: f64 = 1000.0;
pub const MAX_POLAR_ANGLE: f64 = 1440.0;

pub fn polar(path: &[Anchor], o: &Polar, step: f64) -> Vec<Anchor> {
    if o.amount <= 0.0 || o.share <= 0.0 || o.span <= 0.0 || path.len() < 2 {
        return path.to_vec();
    }
    let pts = flatten(path);
    let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    for p in &pts {
        x0 = x0.min(p[0]);
        y0 = y0.min(p[1]);
        x1 = x1.max(p[0]);
        y1 = y1.max(p[1]);
    }
    let (w, h) = (x1 - x0, y1 - y0);
    if !(w.is_finite() && h.is_finite()) || w.max(h) < 1.0 {
        return path.to_vec();
    }
    let c = [0.5 * (x0 + x1), 0.5 * (y0 + y1)];
    // The region's own dice, from where it is (stable while it stays put).
    let (ix, iy) = (c[0].round() as i64, c[1].round() as i64);
    if 0.5 * (hash3(o.seed, ix, iy, 0, 11) + 1.0) >= o.share {
        return path.to_vec();
    }
    let rot = PI * hash3(o.seed, ix, iy, 0, 12);
    let horizontal = w >= h;
    let (long, short) = if horizontal { (w, h) } else { (h, w) };
    let r0 = long / o.span;
    let scale = (0.5 * long / (r0 + short)).min(1.0);
    // The pole's distance (inner radius grows by it; the angle shrinks so the
    // inner length stays) and where it sits: behind the region, so the
    // middle of the rolled shape stays where it was at spread 0.
    let d = o.spread * 0.5 * (hash3(o.seed, ix, iy, 0, 13) + 1.0) * long;
    let (r_in, span) = if d > 0.0 {
        (r0 + d, long / (r0 + d))
    } else {
        (r0, o.span)
    };
    let pole = [c[0] - scale * d * rot.sin(), c[1] + scale * d * rot.cos()];
    let k = o.amount.min(1.0);
    let mut map = |p: Pt| -> Pt {
        let (along, across) = if horizontal {
            (p[0] - x0, p[1] - y0)
        } else {
            (p[1] - y0, x1 - p[0])
        };
        let theta = rot + span * (along / long - 0.5);
        let r = scale * (r_in + across);
        let q = [pole[0] + r * theta.sin(), pole[1] - r * theta.cos()];
        [p[0] + (q[0] - p[0]) * k, p[1] + (q[1] - p[1]) * k]
    };
    map_path(path, &mut map, step)
}

// --------------------------------------------------------- Round Corners

/// Round Corners: every corner of the polyline (a turn of more than 20
/// degrees) becomes an arc of `radius`, or the largest one that fits between
/// its neighbouring corners.
pub fn round_corners(path: &[Anchor], radius: f64) -> Vec<Anchor> {
    if radius <= 0.0 || path.len() < 3 {
        return path.to_vec();
    }
    let pts = polyline(path);
    let n = pts.len();
    if n < 3 {
        return path.to_vec();
    }
    // Arc position of every vertex, and the closed length.
    let mut pos = vec![0.0; n + 1];
    for i in 0..n {
        pos[i + 1] = pos[i] + len(sub(pts[(i + 1) % n], pts[i]));
    }
    let total = pos[n];
    if total <= 0.0 {
        return path.to_vec();
    }
    let turn = |i: usize| -> f64 {
        let a = unit(sub(pts[i], pts[(i + n - 1) % n]));
        let b = unit(sub(pts[(i + 1) % n], pts[i]));
        cross(a, b).atan2(dot(a, b)).abs()
    };
    let is_corner: Vec<bool> = (0..n).map(|i| turn(i) > 0.35).collect();
    let idx: Vec<usize> = (0..n).filter(|&i| is_corner[i]).collect();
    if idx.is_empty() {
        return path.to_vec();
    }
    let wrap = |s: f64| s.rem_euclid(total);
    // Cut length of each corner: the arc's tangent length, capped at half the
    // distance to the neighbouring corners.
    let mut cut = vec![0.0; n];
    for (k, &i) in idx.iter().enumerate() {
        let prev = idx[(k + idx.len() - 1) % idx.len()];
        let next = idx[(k + 1) % idx.len()];
        let gap = |from: usize, to: usize| {
            let g = wrap(pos[to] - pos[from]);
            if g == 0.0 {
                total
            } else {
                g
            }
        };
        let cap = 0.5 * gap(prev, i).min(gap(i, next));
        cut[i] = (radius * (turn(i) / 2.0).tan()).min(cap);
    }
    // The point at arc position `s` and the direction of the edge there.
    let at = |s: f64| -> (Pt, Pt) {
        let s = wrap(s);
        let j = match pos.partition_point(|&q| q <= s) {
            0 => 0,
            m => (m - 1).min(n - 1),
        };
        let (p, q) = (pts[j], pts[(j + 1) % n]);
        let l = pos[j + 1] - pos[j];
        let t = if l > 0.0 { (s - pos[j]) / l } else { 0.0 };
        (add(p, mul(sub(q, p), t)), unit(sub(q, p)))
    };
    let inside_cut = |i: usize| -> bool {
        idx.iter().any(|&c| {
            c != i && cut[c] > 0.0 && {
                let d = wrap(pos[i] - pos[c] + cut[c]);
                d < 2.0 * cut[c]
            }
        })
    };
    let mut out: Vec<Anchor> = Vec::new();
    for i in 0..n {
        if !is_corner[i] {
            if !inside_cut(i) {
                out.push(corner(pts[i]));
            }
            continue;
        }
        let d = cut[i];
        if d <= 1e-9 {
            out.push(corner(pts[i]));
            continue;
        }
        let phi = turn(i);
        let r = d / (phi / 2.0).tan();
        let k = 4.0 / 3.0 * (phi / 4.0).tan() * r;
        let (pa, ua) = at(pos[i] - d);
        let (pb, ub) = at(pos[i] + d);
        out.push(Anchor {
            p: pa,
            hin: [0.0; 2],
            hout: mul(ua, k),
        });
        out.push(Anchor {
            p: pb,
            hin: mul(ub, -k),
            hout: [0.0; 2],
        });
    }
    out
}

// ----------------------------------------------------------------- Offset

fn signed_area(pts: &[Pt]) -> f64 {
    let n = pts.len();
    (0..n).map(|i| cross(pts[i], pts[(i + 1) % n])).sum::<f64>() * 0.5
}

/// Offset Paths: grows (`amount` > 0) or shrinks the closed path, joining the
/// offset edges like a stroke: miter (with a limit), round, or bevel. A path
/// that shrinks away, or turns inside out, is dropped (`None`). Loops left
/// where the offset edges cross are removed by the rasterizer's winding rule.
pub fn offset(path: &[Anchor], amount: f64, join: Join, miter_limit: f64) -> Option<Vec<Anchor>> {
    if amount == 0.0 || path.len() < 3 {
        return Some(path.to_vec());
    }
    let pts = polyline(path);
    let n = pts.len();
    let area = signed_area(&pts);
    if n < 3 || area == 0.0 {
        return Some(path.to_vec());
    }
    let sgn = area.signum();
    let normal = |d: Pt| -> Pt {
        let u = unit(d);
        if sgn > 0.0 {
            [u[1], -u[0]]
        } else {
            [-u[1], u[0]]
        }
    };
    let limit = miter_limit.max(1.0);
    let mut out: Vec<Pt> = Vec::with_capacity(n * 2);
    for i in 0..n {
        let (p, d1, d2) = (
            pts[i],
            sub(pts[i], pts[(i + n - 1) % n]),
            sub(pts[(i + 1) % n], pts[i]),
        );
        let (n1, n2) = (normal(d1), normal(d2));
        let c = dot(n1, n2);
        let outer = cross(unit(d1), unit(d2)) * sgn * amount > 1e-9;
        let miter = if 1.0 + c > 1e-9 {
            Some(mul(add(n1, n2), 1.0 / (1.0 + c)))
        } else {
            None
        };
        if !outer {
            // The offset edges overlap: they meet at the miter point.
            let m = miter.map_or(n1, |m| if len(m) > 4.0 { mul(unit(m), 4.0) } else { m });
            out.push(add(p, mul(m, amount)));
            continue;
        }
        match (join, miter) {
            (Join::Miter, Some(m)) if len(m) <= limit => out.push(add(p, mul(m, amount))),
            (Join::Round, _) => {
                let a1 = n1[1].atan2(n1[0]);
                let delta = cross(n1, n2).atan2(c);
                let steps = ((delta.abs() / (PI / 12.0)).ceil() as usize).max(1);
                for k in 0..=steps {
                    let a = a1 + delta * k as f64 / steps as f64;
                    out.push(add(p, mul([a.cos(), a.sin()], amount)));
                }
            }
            _ => {
                out.push(add(p, mul(n1, amount)));
                out.push(add(p, mul(n2, amount)));
            }
        }
    }
    out.dedup();
    if out.len() < 3 {
        return None;
    }
    if amount < 0.0 {
        // A shrunk path whose points are mostly nearer to the old outline
        // than the amount has collapsed (it turned inside out).
        let want = -amount - 0.5;
        let step = (out.len() / 64).max(1);
        let sample: Vec<&Pt> = out.iter().step_by(step).collect();
        let near = |q: &Pt| (0..n).any(|i| seg_dist(*q, pts[i], pts[(i + 1) % n]) < want);
        if sample.iter().filter(|q| near(q)).count() * 2 > sample.len() {
            return None;
        }
    }
    Some(corners(&out))
}

// ------------------------------------------------------------------- Trim

/// The part of the closed polyline that starts `from` along it and is `span`
/// long (both in length units, wrapping around the start), as an open
/// polyline.
fn arc(pts: &[Pt], total: f64, from: f64, span: f64) -> Vec<Pt> {
    let n = pts.len();
    let mut pos = vec![0.0; n + 1];
    for i in 0..n {
        pos[i + 1] = pos[i] + len(sub(pts[(i + 1) % n], pts[i]));
    }
    let at = |s: f64| -> Pt {
        let s = s.rem_euclid(total);
        let j = match pos.partition_point(|&q| q <= s) {
            0 => 0,
            m => (m - 1).min(n - 1),
        };
        let (p, q) = (pts[j], pts[(j + 1) % n]);
        let l = pos[j + 1] - pos[j];
        let t = if l > 0.0 { (s - pos[j]) / l } else { 0.0 };
        add(p, mul(sub(q, p), t))
    };
    let s0 = from.rem_euclid(total);
    let s1 = s0 + span;
    let mut out = vec![at(s0)];
    for j in 0..2 * n {
        let s = pos[j % n] + (j / n) as f64 * total;
        if s > s0 && s < s1 {
            out.push(pts[j % n]);
        }
    }
    out.push(at(s1));
    out.dedup();
    out
}

/// Trim Paths on `paths` (closed region paths, bottom first). The kept part of
/// each is an open polyline; drawing it as a fill joins its ends with a
/// straight line, as AE does. `start` / `end` are fractions of the length,
/// `offset` in turns. Returns, per input path, the pieces that remain.
pub fn trim(
    paths: &[Vec<Anchor>],
    start: f64,
    end: f64,
    offset: f64,
    mode: TrimMode,
) -> Vec<Vec<Vec<Anchor>>> {
    let (s, e) = (start.clamp(0.0, 1.0), end.clamp(0.0, 1.0));
    let (s, e) = (s.min(e), s.max(e));
    if s <= 0.0 && e >= 1.0 {
        return paths.iter().map(|p| vec![p.clone()]).collect();
    }
    let span = e - s;
    let lines: Vec<Vec<Pt>> = paths.iter().map(|p| polyline(p)).collect();
    let lens: Vec<f64> = lines
        .iter()
        .map(|l| {
            let n = l.len();
            (0..n).map(|i| len(sub(l[(i + 1) % n], l[i]))).sum()
        })
        .collect();
    let mut result: Vec<Vec<Vec<Anchor>>> = vec![Vec::new(); paths.len()];
    match mode {
        TrimMode::Simultaneously => {
            for (k, line) in lines.iter().enumerate() {
                if lens[k] > 0.0 && line.len() >= 2 && span > 0.0 {
                    let piece = arc(line, lens[k], (s + offset) * lens[k], span * lens[k]);
                    if piece.len() >= 2 {
                        result[k].push(corners(&piece));
                    }
                }
            }
        }
        TrimMode::Individually => {
            // All paths end to end as one: the window is a share of the total.
            let total: f64 = lens.iter().sum();
            if total <= 0.0 || span <= 0.0 {
                return result;
            }
            let lo = (s + offset).rem_euclid(1.0) * total;
            let hi = lo + span * total;
            let mut windows = vec![(lo, hi.min(total))];
            if hi > total {
                windows.push((0.0, hi - total));
            }
            let mut base = 0.0;
            for (k, line) in lines.iter().enumerate() {
                for &(a, b) in &windows {
                    let (a, b) = ((a - base).max(0.0), (b - base).min(lens[k]));
                    if b - a > 1e-9 && line.len() >= 2 {
                        let piece = arc(line, lens[k], a, b - a);
                        if piece.len() >= 2 {
                            result[k].push(corners(&piece));
                        }
                    }
                }
                base += lens[k];
            }
        }
    }
    result
}

// --------------------------------------------------------------- Repeater

/// Affine map of repeater copy `m` (the copy index plus the Offset): scale and
/// rotate about `center`, then move by `position`, each `m` times over.
#[derive(Clone, Copy, Debug)]
pub struct CopyMap {
    center: Pt,
    shift: Pt,
    scale: f64,
    sin: f64,
    cos: f64,
    identity: bool,
}

impl Default for CopyMap {
    /// Everything stays where it is.
    fn default() -> Self {
        Self {
            center: [0.0; 2],
            shift: [0.0; 2],
            scale: 1.0,
            sin: 0.0,
            cos: 1.0,
            identity: true,
        }
    }
}

impl CopyMap {
    pub fn new(o: &ShapeOps, center: Pt, px: f64, index: i32) -> Self {
        let position = [
            fin(o.rep_position[0], 0.0) * px,
            fin(o.rep_position[1], 0.0) * px,
        ];
        let scale = (fin(o.rep_scale, 100.0) / 100.0).clamp(0.001, 100.0);
        let rotation = fin(o.rep_rotation, 0.0).to_radians();
        let m = (index + o.copy_offset) as f64;
        let (sin, cos) = (rotation * m).sin_cos();
        Self {
            center,
            shift: mul(position, m),
            scale: scale.powf(m),
            sin,
            cos,
            identity: m == 0.0 || (position == [0.0, 0.0] && scale == 1.0 && rotation == 0.0),
        }
    }

    pub fn apply(&self, p: Pt) -> Pt {
        let d = sub(p, self.center);
        let d = [
            (d[0] * self.cos - d[1] * self.sin) * self.scale,
            (d[0] * self.sin + d[1] * self.cos) * self.scale,
        ];
        add(add(self.center, d), self.shift)
    }

    /// The point that `apply` sends to `p`.
    #[cfg(test)]
    pub fn invert(&self, p: Pt) -> Pt {
        let d = sub(sub(p, self.center), self.shift);
        let d = [d[0] / self.scale, d[1] / self.scale];
        add(
            self.center,
            [
                d[0] * self.cos + d[1] * self.sin,
                -d[0] * self.sin + d[1] * self.cos,
            ],
        )
    }

    /// `invert` split into what depends on the column and what on the row:
    /// `invert([x, y])` is `centre + (column(x) + row(y))`, with the same
    /// operations.
    pub fn column(&self, x: f64) -> Pt {
        let d = (x - self.center[0] - self.shift[0]) / self.scale;
        [d * self.cos, -d * self.sin]
    }

    pub fn row(&self, y: f64) -> Pt {
        let d = (y - self.center[1] - self.shift[1]) / self.scale;
        [d * self.sin, d * self.cos]
    }

    pub fn centre(&self) -> Pt {
        self.center
    }

    pub fn is_identity(&self) -> bool {
        self.identity
    }
}

/// Opacity (0..1) of copy `i` of `n`: from the start to the end opacity.
pub fn copy_opacity(o: &ShapeOps, i: i32, n: i32) -> f32 {
    let (a, b) = (
        fin(o.rep_start_opacity, 100.0).clamp(0.0, 100.0),
        fin(o.rep_end_opacity, 100.0).clamp(0.0, 100.0),
    );
    let t = if n > 1 {
        i as f64 / (n - 1) as f64
    } else {
        0.0
    };
    ((a + (b - a) * t) / 100.0) as f32
}

// ----------------------------------------------------- applying to a path

/// The operators that run before Pucker & Bloat, in the order Zig Zag,
/// Wiggle, Twist, Polar Coordinates, Turbulence, Round Corners.
pub fn before_pucker(
    mut path: Vec<Anchor>,
    o: &ShapeOps,
    px: f64,
    size: (usize, usize),
    turbulence: Option<&Turbulence>,
) -> Vec<Anchor> {
    let zz = fin(o.zigzag_size, 0.0) * px;
    if zz != 0.0 {
        path = zigzag(
            &path,
            zz,
            o.zigzag_ridges.clamp(1, MAX_RIDGES) as usize,
            o.zigzag_points,
        );
    }
    let wz = fin(o.wiggle_size, 0.0) * px;
    if wz != 0.0 {
        path = wiggle(
            &path,
            &Wiggle {
                size: wz,
                detail: o.wiggle_detail.clamp(0, MAX_WIGGLE_DETAIL) as usize,
                points: o.wiggle_points,
                correlation: fin(o.wiggle_correlation, 50.0),
                temporal: fin(o.wiggle_temporal, 0.0),
                spatial: fin(o.wiggle_spatial, 0.0),
                seed: o.wiggle_seed.max(0) as u64,
                px,
            },
        );
    }
    let angle = fin(o.twist_angle, 0.0);
    if angle != 0.0 {
        let (w, h) = (size.0 as f64, size.1 as f64);
        let c = [
            w * fin(o.twist_center[0], 50.0) / 100.0,
            h * fin(o.twist_center[1], 50.0) / 100.0,
        ];
        let radius = [[0.0, 0.0], [w, 0.0], [0.0, h], [w, h]]
            .iter()
            .map(|&q| len(sub(q, c)))
            .fold(0.0, f64::max);
        path = twist(&path, angle, c, radius, 4.0 * px);
    }
    let pa = fin(o.polar_amount, 0.0).clamp(0.0, 100.0) / 100.0;
    if pa > 0.0 {
        let p = Polar {
            amount: pa,
            span: fin(o.polar_angle, 360.0)
                .clamp(0.0, MAX_POLAR_ANGLE)
                .to_radians(),
            share: fin(o.polar_share, 100.0).clamp(0.0, 100.0) / 100.0,
            seed: o.polar_seed.max(0) as u64,
            spread: fin(o.polar_spread, 0.0).clamp(0.0, MAX_POLAR_SPREAD) / 100.0,
        };
        path = polar(&path, &p, 3.0 * px);
    }
    if let Some(turbulence) = turbulence {
        path = turbulence.path(&path);
    }
    let r = fin(o.round_radius, 0.0) * px;
    if r > 0.0 {
        path = round_corners(&path, r);
    }
    path
}

/// Offset Paths (after Pucker & Bloat); `None` if the path vanished.
pub fn after_pucker(path: Vec<Anchor>, o: &ShapeOps, px: f64) -> Option<Vec<Anchor>> {
    let amount = fin(o.offset_amount, 0.0) * px;
    if amount == 0.0 {
        return Some(path);
    }
    offset(&path, amount, o.offset_join, fin(o.miter_limit, 4.0))
}
