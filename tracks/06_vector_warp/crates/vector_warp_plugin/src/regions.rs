//! Connected regions (4-connectivity) of a label image, and the removal of
//! regions smaller than a minimum area by merging them into the neighbour
//! they share the longest border with. Every tie-break is explicit.

use std::sync::Mutex;

use ae_plugin_kit::parallel::{new_rows, par_map, par_rows};
use ae_plugin_kit::pool::pieces;

use super::kernels as k;

pub const NONE: u32 = u32::MAX;

/// A horizontal run: first pixel and length.
pub type Run = (u32, u32);

pub struct Components {
    /// Component id per pixel; ids follow the raster order of the first
    /// pixel. Empty until [`Components::fill_ids`].
    pub id: Vec<u32>,
    pub count: usize,
    /// Palette label of each component.
    pub label: Vec<u16>,
    /// Horizontal runs of all components, grouped by component (raster order
    /// inside a component); component `c` owns
    /// `runs[run_start[c]..run_start[c + 1]]`.
    runs: Vec<Run>,
    run_start: Vec<u32>,
    areas: Vec<u32>,
    /// All runs in raster order, where each row starts among them, and the
    /// component of each.
    raster: Vec<Run>,
    row_first: Vec<u32>,
    comp_of: Vec<u32>,
}

impl Components {
    pub fn area(&self, c: usize) -> usize {
        self.areas[c] as usize
    }

    /// The runs of component `c`, in raster order.
    pub fn runs(&self, c: usize) -> &[Run] {
        &self.runs[self.run_start[c] as usize..self.run_start[c + 1] as usize]
    }

    /// The pixels of component `c`, in raster order.
    pub fn pixels(&self, c: usize) -> impl Iterator<Item = u32> + Clone + '_ {
        self.runs(c).iter().flat_map(|&(s, l)| s..s + l)
    }

    /// All runs in raster order with their component.
    pub fn in_raster_order(&self) -> impl Iterator<Item = (Run, usize)> + '_ {
        let comps = self.comp_of.iter().map(|&c| c as usize);
        self.raster.iter().copied().zip(comps)
    }

    fn fill_ids(&mut self, w: usize, h: usize, workers: usize) {
        if w == 0 {
            return;
        }
        // SAFETY: the runs of a row cover all of it.
        self.id = unsafe {
            new_rows(
                w * h,
                w,
                h.div_ceil(pieces(workers)),
                workers,
                |first_row, chunk| {
                    let first = first_row * w;
                    let rows = chunk.len() / w;
                    let of = self.row_first[first_row] as usize
                        ..self.row_first[first_row + rows] as usize;
                    for (&(s, l), &c) in self.raster[of.clone()].iter().zip(&self.comp_of[of]) {
                        chunk[s as usize - first..][..l as usize].fill(c);
                    }
                },
            )
        };
    }
}

/// Union-find with path halving; the smaller index stays the root.
fn find(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        let up = parent[parent[x as usize] as usize];
        parent[x as usize] = up;
        x = up;
    }
    x
}

/// Joins the runs `upper` of one row with the runs `lower` of the row below it
/// (`w` pixels on) where they overlap and carry the same label; the smaller
/// root stays the root. `parent` starts with run `base`.
fn join_rows(
    runs: &[Run],
    tone: &[u16],
    parent: &mut [u32],
    base: usize,
    upper: std::ops::Range<usize>,
    lower: std::ops::Range<usize>,
    w: usize,
) {
    let (mut q, mut r) = (upper.start, lower.start);
    while q < upper.end && r < lower.end {
        // Both as places in the lower row.
        let (qs, ql) = (runs[q].0 + w as u32, runs[q].1);
        let (rs, rl) = runs[r];
        let (qe, re) = (qs + ql, rs + rl);
        if tone[q] == tone[r] && qs < re && rs < qe {
            let a = find(parent, (q - base) as u32);
            let b = find(parent, (r - base) as u32);
            parent[a.max(b) as usize] = a.min(b);
        }
        q += usize::from(qe <= re);
        r += usize::from(re <= qe);
    }
}

/// One part per block of rows, side by side, and the runs of every row
/// counted: `scan(rows, runs, tones, row_ends)` appends the runs of the rows.
fn collect_runs(
    h: usize,
    workers: usize,
    scan: impl Fn(std::ops::Range<usize>, &mut Vec<Run>, &mut Vec<u16>, &mut Vec<u32>) + Sync,
) -> (Vec<Run>, Vec<u16>, Vec<u32>) {
    let per = h.div_ceil(pieces(workers)).max(1);
    let mut parts = par_map(h.div_ceil(per), workers, |b| {
        let (mut runs, mut tone, mut ends) = (Vec::new(), Vec::new(), Vec::with_capacity(per));
        scan(
            b * per..((b + 1) * per).min(h),
            &mut runs,
            &mut tone,
            &mut ends,
        );
        (runs, tone, ends)
    });
    if parts.len() == 1 {
        let (runs, tone, ends) = parts.pop().expect("one part");
        return (runs, tone, std::iter::once(0).chain(ends).collect());
    }
    let total = parts.iter().map(|p| p.0.len()).sum();
    let (mut runs, mut tone) = (Vec::with_capacity(total), Vec::with_capacity(total));
    let mut row_first = Vec::with_capacity(h + 1);
    row_first.push(0);
    for (r, t, e) in &parts {
        let base = runs.len() as u32;
        runs.extend_from_slice(r);
        tone.extend_from_slice(t);
        row_first.extend(e.iter().map(|&e| e + base));
    }
    (runs, tone, row_first)
}

/// Joins runs of one label that touch into components (4-connectivity). Bands
/// of rows are joined side by side and then across their borders; the sets,
/// and so the result, do not depend on the number of bands.
fn join(
    (runs, tone, row_first): (Vec<Run>, Vec<u16>, Vec<u32>),
    w: usize,
    h: usize,
    workers: usize,
) -> Components {
    let n = runs.len();
    let mut parent: Vec<u32> = vec![0; n];
    let row = |y: usize| row_first[y] as usize..row_first[y + 1] as usize;
    let per = h.div_ceil(pieces(workers)).max(1);
    {
        let mut rest = &mut parent[..];
        let mut bands = Vec::new();
        for y0 in (0..h).step_by(per) {
            let y1 = (y0 + per).min(h);
            let (own, tail) = rest.split_at_mut(row(y1 - 1).end - row(y0).start);
            rest = tail;
            bands.push(Mutex::new((y0, y1, own)));
        }
        par_map(bands.len(), workers, |b| {
            let mut band = bands[b].lock().expect("each band is taken once");
            let (y0, y1, own) = &mut *band;
            let base = row(*y0).start;
            for (i, p) in own.iter_mut().enumerate() {
                *p = i as u32;
            }
            for y in *y0 + 1..*y1 {
                join_rows(&runs, &tone, own, base, row(y - 1), row(y), w);
            }
            for p in own.iter_mut() {
                *p += base as u32;
            }
        });
    }
    for y in (per..h).step_by(per) {
        join_rows(&runs, &tone, &mut parent, 0, row(y - 1), row(y), w);
    }
    // Number the sets in order of their first run (= first pixel). A parent
    // is smaller than its run, so it has its number already.
    let mut comp_of = parent;
    let (mut label, mut areas, mut nruns) = (Vec::new(), Vec::<u32>::new(), Vec::<u32>::new());
    for r in 0..n {
        let p = comp_of[r] as usize;
        let c = if p == r {
            label.push(tone[r]);
            areas.push(0);
            nruns.push(0);
            label.len() as u32 - 1
        } else {
            comp_of[p]
        };
        comp_of[r] = c;
        areas[c as usize] += runs[r].1;
        nruns[c as usize] += 1;
    }
    let mut run_start = Vec::with_capacity(label.len() + 1);
    let mut acc = 0u32;
    for k in &mut nruns {
        run_start.push(acc);
        acc += std::mem::replace(k, acc);
    }
    run_start.push(acc);
    let mut fill = nruns;
    let mut sorted = vec![(0u32, 0u32); n];
    for (&run, &c) in runs.iter().zip(&comp_of) {
        sorted[fill[c as usize] as usize] = run;
        fill[c as usize] += 1;
    }
    Components {
        id: Vec::new(),
        count: label.len(),
        label,
        runs: sorted,
        run_start,
        areas,
        raster: runs,
        row_first,
        comp_of,
    }
}

/// Connected-component labelling on runs of equal labels, so the work scales
/// with the number of runs, not the number of pixels. The ids per pixel are
/// not filled in.
pub fn components(labels: &[u16], w: usize, h: usize, workers: usize) -> Components {
    let words = w.saturating_sub(1).div_ceil(64);
    let runs = collect_runs(
        if w == 0 { 0 } else { h },
        workers,
        |rows, runs, tone, ends| {
            let mut same = vec![0u64; words];
            for y in rows {
                let row = &labels[y * w..][..w];
                k::equal_bits(&row[..w - 1], &row[1..], &mut same);
                let mut start = 0;
                for (i, &bits) in same.iter().enumerate() {
                    let mut ends = !bits;
                    while ends != 0 {
                        let end = i * 64 + ends.trailing_zeros() as usize + 1;
                        ends &= ends - 1;
                        runs.push(((y * w + start) as u32, (end - start) as u32));
                        tone.push(row[start]);
                        start = end;
                    }
                }
                runs.push(((y * w + start) as u32, (w - start) as u32));
                tone.push(row[start]);
                ends.push(runs.len() as u32);
            }
        },
    );
    join(runs, w, if w == 0 { 0 } else { h }, workers)
}

/// The components of two disjoint sets of pixels, given as bitmaps of
/// `words` words per row: label `one` for those in `a`, `two` for those in `b`.
/// Pixels in neither belong to no component.
pub fn mask_components(
    (a, one): (&[u64], u16),
    (b, two): (&[u64], u16),
    words: usize,
    w: usize,
    h: usize,
    workers: usize,
) -> Components {
    let runs = collect_runs(h, workers, |rows, runs, tone, ends| {
        for y in rows {
            let (ra, rb) = (&a[y * words..][..words], &b[y * words..][..words]);
            for (i, (&wa, &wb)) in ra.iter().zip(rb).enumerate() {
                let mut left = wa | wb;
                while left != 0 {
                    let at = left.trailing_zeros();
                    let (bits, label) = if wa >> at & 1 == 1 {
                        (wa, one)
                    } else {
                        (wb, two)
                    };
                    let len = (!(bits >> at)).trailing_zeros().min(64 - at);
                    left &= !(u64::MAX >> (64 - len) << at);
                    let start = (y * w + i * 64) as u32 + at;
                    match (runs.last_mut(), tone.last()) {
                        // Goes on from the word before.
                        (Some(run), Some(&t))
                            if at == 0 && i > 0 && t == label && run.0 + run.1 == start =>
                        {
                            run.1 += len;
                        }
                        _ => {
                            runs.push((start, len));
                            tone.push(label);
                        }
                    }
                }
            }
            ends.push(runs.len() as u32);
        }
    });
    join(runs, w, h, workers)
}

/// Whether a `k` x `k` square of pixels fits inside a region (its runs in
/// raster order, none touching another in its row): `k` rows on
/// top of each other, each with `k` pixels of the region from the same
/// column on. Otherwise it is a line thinner than `k` pixels (or a short
/// stub). `seen` holds a pair per column, both 0 at first: the row (+ 1) where
/// such a stack of rows ends for now, and its height; `mark` keeps the rows of
/// different components apart.
fn has_square(runs: &[Run], w: usize, k: usize, seen: &mut Seen) -> bool {
    let (w, k) = (w as u32, k as u32);
    // Rows are counted from `mark` on, so what earlier components left
    // behind never lies just above a row of this one.
    let (y0, y1) = (runs[0].0 / w, runs[runs.len() - 1].0 / w);
    if seen.mark > u32::MAX - (y1 - y0) - 3 {
        seen.stacks.fill((0, 0));
        seen.mark = 0;
    }
    let shift = seen.mark + 2;
    seen.mark = shift + (y1 - y0);
    for &(s, l) in runs {
        if l < k {
            continue;
        }
        let row = s / w - y0 + shift;
        let x = (s % w) as usize;
        for stack in &mut seen.stacks[x..=x + (l - k) as usize] {
            let n = if stack.0 + 1 == row { stack.1 + 1 } else { 1 };
            if n >= k {
                return true;
            }
            *stack = (row, n);
        }
    }
    false
}

/// See [`has_square`].
struct Seen {
    stacks: Vec<(u32, u32)>,
    mark: u32,
}

impl Seen {
    fn new(w: usize) -> Self {
        Self {
            stacks: vec![(0, 0); w],
            mark: 0,
        }
    }
}

/// For every component: `true` if it is thinner than `k` pixels.
fn thin_flags(comps: &Components, w: usize, k: usize, workers: usize) -> Vec<bool> {
    let spare: Mutex<Vec<Seen>> = Mutex::new(Vec::new());
    let mut thin = vec![false; comps.count];
    par_rows(&mut thin, 1, 256, workers, |first, chunk| {
        let mut seen = None;
        for (c, t) in (first..).zip(chunk) {
            if comps.area(c) < k * k {
                *t = true;
                continue;
            }
            let seen = seen.get_or_insert_with(|| {
                let kept = spare.lock().expect("no panic while held").pop();
                kept.unwrap_or_else(|| Seen::new(w))
            });
            *t = !has_square(comps.runs(c), w, k, seen);
        }
        if let Some(seen) = seen {
            spare.lock().expect("no panic while held").push(seen);
        }
    });
    thin
}

/// Merge every region of fewer than `min_area` pixels, or thinner than
/// `min_width` pixels (no square of that side fits in it), into its best
/// neighbour. Returns the components of the result, ids filled in.
pub fn merge_small(
    labels: &mut [u16],
    w: usize,
    h: usize,
    min_area: usize,
    min_width: usize,
    workers: usize,
) -> Components {
    merge_labels(labels, w, h, min_area, min_width, workers);
    let mut comps = components(labels, w, h, workers);
    comps.fill_ids(w, h, workers);
    comps
}

/// `merge_small` as it is defined: look at the whole picture again in every
/// pass.
#[cfg(test)]
pub fn merge_small_by_passes(
    labels: &mut [u16],
    w: usize,
    h: usize,
    min_area: usize,
    min_width: usize,
) {
    if (min_area <= 1 && min_width <= 1) || w == 0 {
        return;
    }
    for _pass in 0..8 {
        let comps = components(labels, w, h, 1);
        let thin = if min_width > 1 {
            thin_flags(&comps, w, min_width, 1)
        } else {
            vec![false; comps.count]
        };
        let mut small: Vec<u32> = (0..comps.count as u32)
            .filter(|&c| comps.area(c as usize) < min_area || thin[c as usize])
            .collect();
        if small.is_empty() {
            return;
        }
        small.sort_unstable_by_key(|&c| (comps.areas[c as usize], c));
        let mut changed = false;
        let mut counts: Vec<(u16, u32)> = Vec::new();
        for c in small {
            let c = c as usize;
            let own = comps.label[c];
            counts.clear();
            // Neighbouring pixels with another label, by label.
            let mut look = |ls: &[u16]| {
                let mut i = 0;
                while i < ls.len() {
                    let l = ls[i];
                    let from = i;
                    while i < ls.len() && ls[i] == l {
                        i += 1;
                    }
                    if l != own {
                        let n = (i - from) as u32;
                        match counts.iter_mut().find(|e| e.0 == l) {
                            Some(e) => e.1 += n,
                            None => counts.push((l, n)),
                        }
                    }
                }
            };
            for &(s, l) in comps.runs(c) {
                let (s, l) = (s as usize, l as usize);
                let (x, y) = (s % w, s / w);
                if x > 0 {
                    look(&labels[s - 1..s]);
                }
                if x + l < w {
                    look(&labels[s + l..s + l + 1]);
                }
                if y > 0 {
                    look(&labels[s - w..][..l]);
                }
                if y + 1 < h {
                    look(&labels[s + w..][..l]);
                }
            }
            let best = counts
                .iter()
                .max_by(|a, b| a.1.cmp(&b.1).then(b.0.cmp(&a.0)))
                .map(|e| e.0);
            if let Some(best) = best {
                for &(s, l) in comps.runs(c) {
                    labels[s as usize..][..l as usize].fill(best);
                }
                changed = true;
            }
        }
        if !changed {
            return;
        }
    }
}

/// What some of the components touch, and along how many pixels.
struct Borders {
    /// Per component its place in `ends` (only of those asked for).
    place: Vec<u32>,
    /// Neighbour and number of pixels; a neighbour can come more than once.
    list: Vec<(u32, u32)>,
    ends: Vec<u32>,
}

impl Borders {
    fn new(comps: &Components, of: &[u32], w: usize, h: usize, workers: usize) -> Self {
        let runs = &comps.raster;
        let row = |y: usize| comps.row_first[y] as usize..comps.row_first[y + 1] as usize;
        // Per run the first run above and the first one below that ends past
        // its start.
        let mut beside: Vec<[u32; 2]> = vec![[0; 2]; runs.len()];
        {
            let per = h.div_ceil(pieces(workers)).max(1);
            let mut rest = &mut beside[..];
            let mut bands = Vec::new();
            for y0 in (0..h).step_by(per) {
                let y1 = (y0 + per).min(h);
                let (own, tail) = rest.split_at_mut(row(y1 - 1).end - row(y0).start);
                rest = tail;
                bands.push(Mutex::new((y0, y1, own)));
            }
            par_map(bands.len(), workers, |b| {
                let mut band = bands[b].lock().expect("each band is taken once");
                let (y0, y1, own) = &mut *band;
                let base = row(*y0).start;
                for y in *y0..*y1 {
                    for (side, other) in [y.wrapping_sub(1), y + 1].into_iter().enumerate() {
                        if other >= h {
                            continue;
                        }
                        let (to_own, to_other) = ((y * w) as u32, (other * w) as u32);
                        let mut j = row(other).start;
                        for i in row(y) {
                            let start = runs[i].0 - to_own;
                            while runs[j].0 - to_other + runs[j].1 <= start {
                                j += 1;
                            }
                            own[i - base][side] = j as u32;
                        }
                    }
                }
            });
        }
        // The components' runs as places in raster order.
        let mut fill = comps.run_start.clone();
        let mut places = vec![0u32; runs.len()];
        for (i, &c) in comps.comp_of.iter().enumerate() {
            places[fill[c as usize] as usize] = i as u32;
            fill[c as usize] += 1;
        }
        let touch = |i: usize, found: &mut dyn FnMut(u32, u32)| {
            let (s, l) = runs[i];
            let y = s as usize / w;
            let own = row(y);
            if i > own.start {
                found(comps.comp_of[i - 1], 1);
            }
            if i + 1 < own.end {
                found(comps.comp_of[i + 1], 1);
            }
            for (side, other) in [y.wrapping_sub(1), y + 1].into_iter().enumerate() {
                if other >= h {
                    continue;
                }
                let from = s - (y * w) as u32 + (other * w) as u32;
                for j in beside[i][side] as usize..row(other).end {
                    let (os, ol) = runs[j];
                    if os >= from + l {
                        break;
                    }
                    found(comps.comp_of[j], (os + ol).min(from + l) - os.max(from));
                }
            }
        };
        let per = of.len().div_ceil(8 * pieces(workers)).max(1);
        let parts = par_map(of.len().div_ceil(per), workers, |b| {
            let (mut list, mut ends) = (Vec::with_capacity(8 * per), Vec::with_capacity(per));
            for &c in &of[b * per..((b + 1) * per).min(of.len())] {
                let from = list.len();
                let own = comps.run_start[c as usize]..comps.run_start[c as usize + 1];
                for &i in &places[own.start as usize..own.end as usize] {
                    touch(i as usize, &mut |d, n| match list[from..].last_mut() {
                        Some((e, m)) if *e == d => *m += n,
                        _ => list.push((d, n)),
                    });
                }
                ends.push(list.len() as u32);
            }
            (list, ends)
        });
        let mut all = Self {
            place: vec![0; comps.count],
            list: Vec::with_capacity(parts.iter().map(|p| p.0.len()).sum()),
            ends: Vec::with_capacity(of.len() + 1),
        };
        all.ends.push(0);
        for (list, ends) in parts {
            let base = all.list.len() as u32;
            all.list.extend(list);
            all.ends.extend(ends.iter().map(|e| e + base));
        }
        for (i, &c) in of.iter().enumerate() {
            all.place[c as usize] = i as u32;
        }
        all
    }

    fn of(&self, c: u32) -> &[(u32, u32)] {
        let i = self.place[c as usize] as usize;
        &self.list[self.ends[i] as usize..self.ends[i + 1] as usize]
    }
}

/// Regions while small ones are merged: sets of components, named by the
/// smallest one (the one with the first pixel).
struct Regions {
    parent: Vec<u32>,
    /// The components of a set, one after the other in a ring.
    next: Vec<u32>,
    area: Vec<u32>,
    /// It holds a square of the smallest width.
    thick: Vec<bool>,
    /// It holds a component that was large enough from the start.
    large: Vec<bool>,
}

impl Regions {
    fn join(&mut self, a: u32, b: u32) {
        let (a, b) = (find(&mut self.parent, a), find(&mut self.parent, b));
        if a != b {
            let (to, from) = (a.min(b) as usize, a.max(b) as usize);
            self.parent[from] = to as u32;
            self.next.swap(from, to);
            self.area[to] += self.area[from];
            self.thick[to] |= self.thick[from];
            self.large[to] |= self.large[from];
        }
    }

    fn parts(&self, r: u32) -> impl Iterator<Item = u32> + '_ {
        let after = move |c: &u32| Some(self.next[*c as usize]).filter(|&n| n != r);
        std::iter::successors(Some(r), after)
    }
}

/// The passes of `merge_small`, on the components of the first one: later
/// regions are made up of those. A region that is large enough stays so, so
/// only components that are small from the start ever move.
fn merge_labels(
    labels: &mut [u16],
    w: usize,
    h: usize,
    min_area: usize,
    min_width: usize,
    workers: usize,
) {
    if (min_area <= 1 && min_width <= 1) || w == 0 {
        return;
    }
    let comps = components(labels, w, h, workers);
    let thin = if min_width > 1 {
        thin_flags(&comps, w, min_width, workers)
    } else {
        vec![false; comps.count]
    };
    let is_small = |area: u32, thick: bool| (area as usize) < min_area || !thick;
    let list: Vec<u32> = (0..comps.count as u32)
        .filter(|&c| is_small(comps.areas[c as usize], !thin[c as usize]))
        .collect();
    if list.is_empty() {
        return;
    }
    let borders = Borders::new(&comps, &list, w, h, workers);
    let mut label = comps.label.clone();
    let mut regions = Regions {
        parent: (0..comps.count as u32).collect(),
        next: (0..comps.count as u32).collect(),
        area: comps.areas.clone(),
        thick: thin.iter().map(|&t| !t).collect(),
        large: vec![true; comps.count],
    };
    for &c in &list {
        regions.large[c as usize] = false;
    }
    let mut small = list.clone();
    let mut counts: Vec<(u16, u32)> = Vec::new();
    let mut seen = Seen::new(w);
    let mut runs: Vec<Run> = Vec::new();
    for _pass in 0..8 {
        // Smallest first, equal ones by their first pixel.
        small.sort_unstable_by_key(|&r| (regions.area[r as usize] as u64) << 32 | r as u64);
        // The components that take another label.
        let mut moved: Vec<u32> = Vec::new();
        for &r in &small {
            let own = label[r as usize];
            counts.clear();
            // Neighbouring pixels with another label, by label.
            for &(d, n) in regions.parts(r).flat_map(|c| borders.of(c)) {
                let l = label[d as usize];
                if l != own {
                    match counts.iter_mut().find(|e| e.0 == l) {
                        Some(e) => e.1 += n,
                        None => counts.push((l, n)),
                    }
                }
            }
            let best = counts
                .iter()
                .max_by(|a, b| a.1.cmp(&b.1).then(b.0.cmp(&a.0)));
            if let Some(&(best, _)) = best {
                for c in regions.parts(r) {
                    label[c as usize] = best;
                    moved.push(c);
                }
            }
        }
        if moved.is_empty() {
            break;
        }
        for &c in &moved {
            for &(d, _) in borders.of(c) {
                if label[d as usize] == label[c as usize] {
                    regions.join(c, d);
                }
            }
        }
        for r in &mut small {
            *r = find(&mut regions.parent, *r);
        }
        small.sort_unstable();
        small.dedup();
        small.retain(|&r| {
            let i = r as usize;
            if regions.large[i] {
                return false;
            }
            if !regions.thick[i] && regions.area[i] as usize >= min_width * min_width {
                runs.clear();
                for c in regions.parts(r) {
                    runs.extend_from_slice(comps.runs(c as usize));
                }
                runs.sort_unstable();
                let mut n = 0;
                for i in 1..runs.len() {
                    let (s, l) = runs[i];
                    let last = runs[n];
                    if last.0 + last.1 == s && s as usize % w != 0 {
                        runs[n].1 += l;
                    } else {
                        n += 1;
                        runs[n] = (s, l);
                    }
                }
                runs.truncate(n + 1);
                regions.thick[i] = has_square(&runs, w, min_width, &mut seen);
            }
            let small = is_small(regions.area[i], regions.thick[i]);
            regions.large[i] = !small;
            small
        });
        if small.is_empty() {
            break;
        }
    }
    for &c in &list {
        let c = c as usize;
        if label[c] != comps.label[c] {
            for &(s, l) in comps.runs(c) {
                labels[s as usize..][..l as usize].fill(label[c]);
            }
        }
    }
}

/// Give every pixel with `mask[p]` the label of the nearest unmasked pixel.
#[cfg(test)]
pub fn fill_masked(labels: &mut [u16], mask: &[bool], w: usize, h: usize, _workers: usize) {
    let runs: Vec<Run> = (0..w * h)
        .filter(|&p| mask[p])
        .map(|p| (p as u32, 1))
        .collect();
    fill_runs(labels, &runs, w, h);
}

/// Give every pixel of `runs` (in raster order) the label of the nearest pixel
/// outside them (two chamfer sweeps; ties go to the earlier neighbour in sweep
/// order).
pub fn fill_runs(labels: &mut [u16], runs: &[Run], w: usize, h: usize) {
    const FAR: u32 = u32::MAX;
    // Only these pixels ever change (the others are at distance 0): the
    // sweeps go over just them, in raster order and back.
    let mut dist = vec![0u32; w * h];
    for &(s, l) in runs {
        dist[s as usize..][..l as usize].fill(FAR);
    }
    let relax = |labels: &mut [u16], dist: &mut [u32], p: usize, q: usize, cost: u32| {
        if dist[q] != FAR && dist[q] + cost < dist[p] {
            dist[p] = dist[q] + cost;
            labels[p] = labels[q];
        }
    };
    for p in runs.iter().flat_map(|&(s, l)| s as usize..(s + l) as usize) {
        let (x, y) = (p % w, p / w);
        if x > 0 {
            relax(labels, &mut dist, p, p - 1, 2);
        }
        if y > 0 {
            relax(labels, &mut dist, p, p - w, 2);
            if x > 0 {
                relax(labels, &mut dist, p, p - w - 1, 3);
            }
            if x + 1 < w {
                relax(labels, &mut dist, p, p - w + 1, 3);
            }
        }
    }
    let back = runs.iter().rev();
    for p in back.flat_map(|&(s, l)| (s as usize..(s + l) as usize).rev()) {
        let (x, y) = (p % w, p / w);
        if x + 1 < w {
            relax(labels, &mut dist, p, p + 1, 2);
        }
        if y + 1 < h {
            relax(labels, &mut dist, p, p + w, 2);
            if x + 1 < w {
                relax(labels, &mut dist, p, p + w + 1, 3);
            }
            if x > 0 {
                relax(labels, &mut dist, p, p + w - 1, 3);
            }
        }
    }
}

/// Bit `x` of `out`: all of the bits `x - r .. x + r` of the row `same` are
/// set (those outside the row count as set).
fn erode(same: &[u64], r: usize, out: &mut [u64]) {
    for (i, o) in out.iter_mut().enumerate() {
        let get = |j: usize| same.get(j).copied().unwrap_or(u64::MAX);
        let (mid, next) = (get(i), get(i + 1));
        let prev = if i > 0 { same[i - 1] } else { u64::MAX };
        let mut v = mid;
        for j in 1..r {
            v &= mid >> j | next << (64 - j);
        }
        for j in 1..=r {
            v &= mid << j | prev >> (64 - j);
        }
        *o = v;
    }
}

/// Smooth the borders between labels: every pixel takes the label with the
/// largest Gaussian-weighted vote in its neighbourhood (sigma in pixels).
/// Single-pixel noise, hatching and stair steps vanish while straight and
/// gently curved borders stay where they are. Transparent pixels neither vote
/// nor change. Ties go to the lowest label; each pixel is computed on its own,
/// so the result does not depend on the number of threads.
///
/// Few pixels need the full vote: one whose window is all its own label keeps
/// it, and so does one whose own label surely has more than half of all votes
/// (counted in whole numbers, with room for the rounding of the real weights).
pub fn smooth_labels(
    labels: &mut [u16],
    w: usize,
    h: usize,
    sigma: f64,
    clear: u16,
    workers: usize,
) {
    if sigma <= 0.0 || w == 0 || h == 0 {
        return;
    }
    let r = ((2.0 * sigma).ceil() as i64).clamp(1, 6);
    let side = (2 * r + 1) as usize;
    let weight: Vec<f32> = (-r..=r)
        .flat_map(|dy| {
            (-r..=r)
                .map(move |dx| (-((dx * dx + dy * dy) as f64) / (2.0 * sigma * sigma)).exp() as f32)
        })
        .collect();
    // Whole-number weights that add up to less than 2^16. Each is less than one
    // below the real one (scaled alike), and the rounding of the real sums is
    // less than one in all.
    let scale = 65000.0 / weight.iter().map(|&v| v as f64).sum::<f64>();
    let whole: Vec<u16> = weight.iter().map(|&v| (v as f64 * scale) as u16).collect();
    let total: usize = whole.iter().map(|&v| v as usize).sum();

    // The labels with transparent pads, so the windows need no border case.
    let r = r as usize;
    const LEFT: usize = 8;
    let words = w.div_ceil(64);
    let stride = LEFT + 64 * words + 24;
    let block = (h + 2 * r).div_ceil(pieces(workers));
    // SAFETY: every element is written, none is read.
    let src: Vec<u16> = unsafe {
        new_rows(
            stride * (h + 2 * r),
            stride,
            block,
            workers,
            |first, chunk| {
                for (y, row) in (first..).zip(chunk.chunks_mut(stride)) {
                    if y < r || y >= h + r {
                        row.fill(clear);
                        continue;
                    }
                    row[..LEFT].fill(clear);
                    row[LEFT..][..w].copy_from_slice(&labels[(y - r) * w..][..w]);
                    row[LEFT + w..].fill(clear);
                }
            },
        )
    };
    let at = |y: usize| (y + r) * stride + LEFT;
    // Two bitmaps per row: the pixel and its `r` neighbours to either side
    // have one label; it has the label of the pixel below it.
    // SAFETY: as above.
    let bits: Vec<u64> = unsafe {
        new_rows(
            2 * words * h,
            2 * words,
            h.div_ceil(pieces(workers)),
            workers,
            |first, chunk| {
                let mut same = vec![0u64; words];
                for (y, row) in (first..).zip(chunk.chunks_mut(2 * words)) {
                    let (flat, below) = row.split_at_mut(words);
                    let line = &src[at(y)..][..w];
                    k::equal_bits(&line[..w - 1], &line[1..], &mut same);
                    erode(&same, r, flat);
                    if y + 1 < h {
                        k::equal_bits(line, &src[at(y + 1)..][..w], below);
                    } else {
                        below.fill(u64::MAX);
                    }
                }
            },
        )
    };
    let majority = k::Votes {
        src: &src,
        stride,
        weight: &whole,
        side,
        total: total as u16,
        margin: whole.len() as u16 + 8,
        clear,
    };
    // Only pixels near borders vote, so rows cost very different amounts:
    // small blocks of rows are handed out as workers become free.
    par_rows(labels, w, 8, workers, |first_row, chunk| {
        let mut votes: Vec<(u16, f32)> = Vec::new();
        let mut active = vec![0u64; words];
        for (y, line) in (first_row..).zip(chunk.chunks_mut(w)) {
            let (y0, y1) = (y.saturating_sub(r), (y + r).min(h - 1));
            // Pixels whose window is not all their own label.
            active.fill(u64::MAX);
            for yy in y0..=y1 {
                let row = &bits[2 * words * yy..][..2 * words];
                let (flat, below) = row.split_at(words);
                if yy < y1 {
                    for ((a, f), b) in active.iter_mut().zip(flat).zip(below) {
                        *a &= f & b;
                    }
                } else {
                    for (a, f) in active.iter_mut().zip(flat) {
                        *a &= f;
                    }
                }
            }
            for a in &mut active {
                *a = !*a;
            }
            k::majority_row(&majority, at(y), &mut active, line);
            for (i, &bits) in active.iter().enumerate() {
                let mut left = bits;
                while left != 0 {
                    let x = i * 64 + left.trailing_zeros() as usize;
                    left &= left - 1;
                    // The window's part inside the picture, row by row in
                    // order; every label adds its weights in that order.
                    let (x0, x1) = (x.saturating_sub(r), (x + r).min(w - 1));
                    let from = &src[at(y0) + x0..];
                    let k0 = &weight[(y0 + r - y) * side + x0 + r - x..];
                    let size = (x1 + 1 - x0, y1 + 1 - y0);
                    line[x] = k::vote(from, stride, k0, side, size, clear).unwrap_or_else(|| {
                        // More labels than slots: a list, each label adding
                        // its own taps.
                        votes.clear();
                        for yy in 0..size.1 {
                            let row = &from[yy * stride..][..size.0];
                            for (&l, &k) in row.iter().zip(&k0[yy * side..]) {
                                if l == clear {
                                    continue;
                                }
                                match votes.iter_mut().find(|v| v.0 == l) {
                                    Some(v) => v.1 += k,
                                    None => votes.push((l, k)),
                                }
                            }
                        }
                        let mut best = votes[0];
                        for &(l, v) in &votes {
                            if v > best.1 || (v == best.1 && l < best.0) {
                                best = (l, v);
                            }
                        }
                        best.0
                    });
                }
            }
        }
    });
}
