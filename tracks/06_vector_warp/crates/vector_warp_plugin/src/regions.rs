//! Connected regions (4-connectivity) of a label image, and the removal of
//! regions smaller than a minimum area by merging them into the neighbour
//! they share the longest border with. Every tie-break is explicit.

pub const NONE: u32 = u32::MAX;

pub struct Components {
    /// Component id per pixel; ids follow the raster order of the first pixel.
    pub id: Vec<u32>,
    pub count: usize,
    /// Palette label of each component.
    pub label: Vec<u16>,
    /// Horizontal runs `(first pixel, length)` of all components, grouped by
    /// component (raster order inside a component); component `c` owns
    /// `runs[run_start[c]..run_start[c + 1]]`.
    runs: Vec<(u32, u32)>,
    run_start: Vec<u32>,
    areas: Vec<u32>,
}

impl Components {
    pub fn area(&self, c: usize) -> usize {
        self.areas[c] as usize
    }

    /// The pixels of component `c`, in raster order.
    pub fn pixels(&self, c: usize) -> impl Iterator<Item = u32> + Clone + '_ {
        self.runs[self.run_start[c] as usize..self.run_start[c + 1] as usize]
            .iter()
            .flat_map(|&(s, l)| s..s + l)
    }
}

/// Union-find with path halving; the smaller index stays the root.
fn find(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        let p = parent[x as usize];
        parent[x as usize] = parent[p as usize];
        x = parent[x as usize];
    }
    x
}

/// Join run `r` (pixels `x..e` of its row, label `l`) with the runs `prev` of
/// the row above (starting at pixel `above_row`) that overlap it and carry
/// the same label; the smaller root stays the root.
#[allow(clippy::too_many_arguments)]
fn join_above(
    labels: &[u16],
    runs: &[(u32, u32)],
    parent: &mut [u32],
    prev: std::ops::Range<usize>,
    above_row: usize,
    (x, e): (usize, usize),
    l: u16,
    r: u32,
) {
    for q in prev {
        let (qs, ql) = runs[q];
        let (qx0, qx1) = (
            qs as usize - above_row,
            qs as usize - above_row + ql as usize,
        );
        if qx1 <= x {
            continue;
        }
        if qx0 >= e {
            break;
        }
        if labels[qs as usize] == l {
            let a = find(parent, q as u32);
            let b = find(parent, r);
            if a != b {
                let (lo, hi) = if a < b { (a, b) } else { (b, a) };
                parent[hi as usize] = lo;
            }
        }
    }
}

/// The runs of rows `y0..y1` joined into sets among themselves (run indices
/// local to the band), and the index of the first run of every row.
struct Band {
    runs: Vec<(u32, u32)>,
    parent: Vec<u32>,
    row_first: Vec<u32>,
}

fn band(labels: &[u16], w: usize, (y0, y1): (usize, usize)) -> Band {
    let mut runs: Vec<(u32, u32)> = Vec::new();
    let mut parent: Vec<u32> = Vec::new();
    let mut row_first = Vec::with_capacity(y1 - y0);
    let mut prev = 0..0; // run indices of the previous row
    for y in y0..y1 {
        let row = y * w;
        let first = runs.len();
        row_first.push(first as u32);
        let mut x = 0;
        while x < w {
            let l = labels[row + x];
            let mut e = x + 1;
            while e < w && labels[row + e] == l {
                e += 1;
            }
            let r = runs.len() as u32;
            runs.push(((row + x) as u32, (e - x) as u32));
            parent.push(r);
            if !prev.is_empty() {
                join_above(
                    labels,
                    &runs,
                    &mut parent,
                    prev.clone(),
                    row - w,
                    (x, e),
                    l,
                    r,
                );
            }
            x = e;
        }
        prev = first..runs.len();
    }
    Band {
        runs,
        parent,
        row_first,
    }
}

/// Connected-component labelling on runs of equal labels: runs of one row are
/// joined with the overlapping runs of the same label in the row above, so
/// the work scales with the number of runs, not the number of pixels. Bands
/// of rows are labelled side by side and then joined across their borders;
/// the sets, and so the result, do not depend on the number of bands.
pub fn components(labels: &[u16], w: usize, h: usize, workers: usize) -> Components {
    let n = w * h;
    let bands_n = if w == 0 {
        1
    } else {
        workers.clamp(1, h.max(1))
    };
    let per = h.div_ceil(bands_n).max(1);
    let spans: Vec<(usize, usize)> = (0..h.max(1))
        .step_by(per)
        .map(|y0| (y0, (y0 + per).min(h)))
        .collect();
    let mut bands: Vec<Band> = if spans.len() == 1 {
        vec![band(labels, w, spans[0])]
    } else {
        std::thread::scope(|scope| {
            let handles: Vec<_> = spans
                .iter()
                .map(|&span| scope.spawn(move || band(labels, w, span)))
                .collect();
            ae_plugin_kit::scoped::join_all(handles)
        })
    };
    // Put the bands one after another, shifting their run indices.
    let total: usize = bands.iter().map(|b| b.runs.len()).sum();
    let mut runs: Vec<(u32, u32)> = Vec::with_capacity(total);
    let mut parent: Vec<u32> = Vec::with_capacity(total);
    let mut row_first: Vec<u32> = Vec::with_capacity(h + 1);
    for b in &mut bands {
        let base = runs.len() as u32;
        runs.append(&mut b.runs);
        parent.extend(b.parent.iter().map(|&p| p + base));
        row_first.extend(b.row_first.iter().map(|&f| f + base));
    }
    row_first.push(runs.len() as u32);
    // Join the first row of every band with the last row of the band above.
    for &(y0, _) in spans.iter().skip(1) {
        let row = y0 * w;
        let prev = row_first[y0 - 1] as usize..row_first[y0] as usize;
        for r in row_first[y0] as usize..row_first[y0 + 1] as usize {
            let (s, l) = runs[r];
            let x = s as usize - row;
            let lab = labels[s as usize];
            join_above(
                labels,
                &runs,
                &mut parent,
                prev.clone(),
                row - w,
                (x, x + l as usize),
                lab,
                r as u32,
            );
        }
    }
    // Every root is the smallest run of its set and every parent is smaller
    // than its run, so one pass in order points every run at its root.
    for r in 0..parent.len() {
        let p = parent[r] as usize;
        parent[r] = parent[p];
    }
    // Number the sets in order of their first run (= first pixel).
    let mut comp_of = vec![0u32; runs.len()];
    let mut label = Vec::new();
    let mut areas: Vec<u32> = Vec::new();
    let mut nruns: Vec<u32> = Vec::new();
    for r in 0..runs.len() {
        let root = parent[r] as usize;
        let c = if root == r {
            label.push(labels[runs[r].0 as usize]);
            areas.push(0);
            nruns.push(0);
            (label.len() - 1) as u32
        } else {
            comp_of[root]
        };
        comp_of[r] = c;
        areas[c as usize] += runs[r].1;
        nruns[c as usize] += 1;
    }
    let mut id = vec![0u32; n];
    if w > 0 {
        ae_plugin_kit::parallel::for_each_row_chunk(&mut id, w, workers, |first_row, chunk| {
            let first = first_row * w;
            let rows = chunk.len() / w;
            for r in row_first[first_row] as usize..row_first[first_row + rows] as usize {
                let (s, l) = runs[r];
                chunk[s as usize - first..(s + l) as usize - first].fill(comp_of[r]);
            }
        });
    }
    let mut run_start = Vec::with_capacity(label.len() + 1);
    let mut acc = 0u32;
    for &k in &nruns {
        run_start.push(acc);
        acc += k;
    }
    run_start.push(acc);
    let mut fill = run_start.clone();
    let mut sorted = vec![(0u32, 0u32); runs.len()];
    for (r, &c) in comp_of.iter().enumerate() {
        sorted[fill[c as usize] as usize] = runs[r];
        fill[c as usize] += 1;
    }
    Components {
        id,
        count: label.len(),
        label,
        runs: sorted,
        run_start,
        areas,
    }
}

/// For every component: `true` if no `k` x `k` square of pixels fits inside
/// it, i.e. it is a line thinner than `k` pixels (or a short stub).
fn thin_flags(comps: &Components, w: usize, h: usize, k: usize, workers: usize) -> Vec<bool> {
    let id = &comps.id;
    // `wide[p]`: the `k` pixels from `p` to the right are all in its component.
    let mut wide = vec![false; w * h];
    ae_plugin_kit::parallel::for_each_row_chunk(&mut wide, w, workers, |first_row, chunk| {
        for (row, line) in chunk.chunks_mut(w).enumerate() {
            let s = &id[(first_row + row) * w..][..w];
            let mut x = 0;
            while x < w {
                let mut e = x + 1;
                while e < w && s[e] == s[x] {
                    e += 1;
                }
                if e - x >= k {
                    line[x..=e - k].fill(true);
                }
                x = e;
            }
        }
    });
    // A square fits where `k` wide pixels of one component lie on top of each
    // other. Columns are independent, so strips of them run side by side; a
    // component is thick if any strip finds a square (order does not matter).
    let strip = |x0: usize, x1: usize| -> Vec<bool> {
        let mut thick = vec![false; comps.count];
        let mut run = vec![0u32; x1 - x0];
        for y in 0..h {
            let row = y * w;
            for (x, n) in (x0..x1).zip(run.iter_mut()) {
                let p = row + x;
                if !wide[p] {
                    *n = 0;
                    continue;
                }
                *n = if *n > 0 && id[p - w] == id[p] {
                    *n + 1
                } else {
                    1
                };
                if *n >= k as u32 {
                    thick[id[p] as usize] = true;
                }
            }
        }
        thick
    };
    let strips = workers.clamp(1, w.max(1));
    let thick = if strips == 1 {
        strip(0, w)
    } else {
        let per = w.div_ceil(strips);
        std::thread::scope(|scope| {
            let strip = &strip;
            let parts: Vec<_> = (0..w)
                .step_by(per)
                .map(|x0| scope.spawn(move || strip(x0, (x0 + per).min(w))))
                .collect();
            let mut thick = vec![false; comps.count];
            for part in ae_plugin_kit::scoped::join_all(parts) {
                for (t, p) in thick.iter_mut().zip(part) {
                    *t |= p;
                }
            }
            thick
        })
    };
    thick.iter().map(|&t| !t).collect()
}

/// `thin_flags` after a pass of `merge_small`: `prev` were the components
/// before it, `prev_thin` their flags and `merged[o]` whether `o` was merged
/// away. A component that holds an old one which kept its pixels and was
/// thick is thick (the same square fits in it); the others are looked at
/// anew. The flags are those `thin_flags` gives.
fn thin_flags_after(
    comps: &Components,
    prev: &Components,
    prev_thin: &[bool],
    merged: &[bool],
    w: usize,
    k: usize,
) -> Vec<bool> {
    let mut thick = vec![false; comps.count];
    for o in 0..prev.count {
        if !merged[o] && !prev_thin[o] {
            let p = prev.runs[prev.run_start[o] as usize].0 as usize;
            thick[comps.id[p] as usize] = true;
        }
    }
    (0..comps.count)
        .map(|c| !(thick[c] || has_square(comps, c, w, k)))
        .collect()
}

/// Whether a `k` x `k` square of pixels fits inside component `c` (as
/// `thin_flags` tells it: `k` rows on top of each other, each with `k`
/// pixels of the component from the same column on).
fn has_square(comps: &Components, c: usize, w: usize, k: usize) -> bool {
    if comps.area(c) < k * k {
        return false;
    }
    // The runs are in raster order; one run is a whole stretch of the row.
    let runs = &comps.runs[comps.run_start[c] as usize..comps.run_start[c + 1] as usize];
    let x0 = runs.iter().map(|&(s, _)| s as usize % w).min().unwrap_or(0);
    let x1 = runs
        .iter()
        .map(|&(s, l)| s as usize % w + l as usize)
        .max()
        .unwrap_or(0);
    let mut n = vec![0u32; x1 - x0];
    let mut wide = vec![false; x1 - x0];
    let mut i = 0;
    let mut last = None;
    while i < runs.len() {
        let y = runs[i].0 as usize / w;
        if last.is_some_and(|l: usize| y != l + 1) {
            n.fill(0);
        }
        wide.fill(false);
        while i < runs.len() && runs[i].0 as usize / w == y {
            let (s, l) = (runs[i].0 as usize % w - x0, runs[i].1 as usize);
            if l >= k {
                wide[s..=s + l - k].fill(true);
            }
            i += 1;
        }
        for (n, &wd) in n.iter_mut().zip(&wide) {
            *n = if wd { *n + 1 } else { 0 };
            if *n >= k as u32 {
                return true;
            }
        }
        last = Some(y);
    }
    false
}

/// Merge every region of fewer than `min_area` pixels, or thinner than
/// `min_width` pixels (no square of that side fits in it), into its best
/// neighbour. Returns the components of the result.
pub fn merge_small(
    labels: &mut [u16],
    w: usize,
    h: usize,
    min_area: usize,
    min_width: usize,
    workers: usize,
) -> Components {
    merge_passes(labels, w, h, min_area, min_width, workers, true)
}

/// `merge_small` with the thin flags looked at anew in every pass (what
/// carrying them over must give).
#[cfg(test)]
pub fn merge_small_fresh(
    labels: &mut [u16],
    w: usize,
    h: usize,
    min_area: usize,
    min_width: usize,
    workers: usize,
) -> Components {
    merge_passes(labels, w, h, min_area, min_width, workers, false)
}

fn merge_passes(
    labels: &mut [u16],
    w: usize,
    h: usize,
    min_area: usize,
    min_width: usize,
    workers: usize,
    carry: bool,
) -> Components {
    if min_area <= 1 && min_width <= 1 {
        return components(labels, w, h, workers);
    }
    // The components, flags and merged components of the previous pass.
    let mut prev: Option<(Components, Vec<bool>, Vec<bool>)> = None;
    for _pass in 0..8 {
        let comps = components(labels, w, h, workers);
        let thin = if min_width > 1 {
            match &prev {
                Some((pc, pt, pm)) if carry => thin_flags_after(&comps, pc, pt, pm, w, min_width),
                _ => thin_flags(&comps, w, h, min_width, workers),
            }
        } else {
            vec![false; comps.count]
        };
        let mut small: Vec<usize> = (0..comps.count)
            .filter(|&c| comps.area(c) < min_area || thin[c])
            .collect();
        if small.is_empty() {
            return comps;
        }
        small.sort_unstable_by_key(|&c| (comps.area(c), c));
        let mut changed = false;
        let mut merged = vec![false; comps.count];
        for c in small {
            let own = comps.label[c];
            let mut counts: Vec<(u16, u32)> = Vec::new();
            for p in comps.pixels(c) {
                let p = p as usize;
                let (x, y) = (p % w, p / w);
                let mut look = |q: usize| {
                    let l = labels[q];
                    if l != own {
                        match counts.iter_mut().find(|e| e.0 == l) {
                            Some(e) => e.1 += 1,
                            None => counts.push((l, 1)),
                        }
                    }
                };
                if x > 0 {
                    look(p - 1);
                }
                if x + 1 < w {
                    look(p + 1);
                }
                if y > 0 {
                    look(p - w);
                }
                if y + 1 < h {
                    look(p + w);
                }
            }
            let best = counts
                .iter()
                .max_by(|a, b| a.1.cmp(&b.1).then(b.0.cmp(&a.0)))
                .map(|e| e.0);
            if let Some(best) = best {
                for p in comps.pixels(c) {
                    labels[p as usize] = best;
                }
                merged[c] = true;
                changed = true;
            }
        }
        if !changed {
            // Nothing moved: the components are still those of `labels`.
            return comps;
        }
        prev = Some((comps, thin, merged));
    }
    components(labels, w, h, workers)
}

/// Give every pixel with `mask[p]` the label of the nearest unmasked pixel
/// (two chamfer sweeps; ties go to the earlier neighbour in sweep order).
pub fn fill_masked(labels: &mut [u16], mask: &[bool], w: usize, h: usize, workers: usize) {
    const FAR: u32 = u32::MAX;
    // Only masked pixels ever change (an unmasked one is at distance 0): the
    // sweeps go over just those, in raster order and back.
    let bands = workers.clamp(1, h.max(1));
    let rows = h.div_ceil(bands);
    let list: Vec<u32> = ae_plugin_kit::parallel::par_map(bands, workers, |b| {
        let (y0, y1) = ((b * rows).min(h), ((b + 1) * rows).min(h));
        (y0 * w..y1 * w)
            .filter(|&p| mask[p])
            .map(|p| p as u32)
            .collect::<Vec<u32>>()
    })
    .concat();
    let mut dist = vec![0u32; w * h];
    for &p in &list {
        dist[p as usize] = FAR;
    }
    let relax = |labels: &mut [u16], dist: &mut [u32], p: usize, q: usize, cost: u32| {
        if dist[q] != FAR && dist[q] + cost < dist[p] {
            dist[p] = dist[q] + cost;
            labels[p] = labels[q];
        }
    };
    for &p in &list {
        let p = p as usize;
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
    for &p in list.iter().rev() {
        let p = p as usize;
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

/// Label slots for `smooth_labels`' votes.
const SLOTS: usize = 8;

/// One window row of `smooth_labels`' votes into up to `SLOTS` label slots:
/// every slot adds every tap, the tap's weight where it has the slot's label
/// and +0 elsewhere (which leaves a sum as it is), so each slot gets exactly
/// the sum of its own taps in window order. A new label takes the next slot
/// (which has only added +0 so far). False when one label too many turns up.
#[cfg(not(target_arch = "x86_64"))]
fn vote_row(
    srow: &[u16],
    wrow: &[f32],
    clear: u16,
    lab: &mut [u32; SLOTS],
    sum: &mut [f32; SLOTS],
    n: &mut usize,
) -> bool {
    for (&l, &k) in srow.iter().zip(wrow) {
        let mut hit = false;
        for (sl, sv) in lab.iter().zip(sum.iter_mut()) {
            let eq = *sl == l as u32;
            *sv += if eq { k } else { 0.0 };
            hit |= eq;
        }
        if !hit && l != clear {
            if *n == SLOTS {
                return false;
            }
            lab[*n] = l as u32;
            sum[*n] += k;
            *n += 1;
        }
    }
    true
}

/// The same with the slots in the lanes of two SSE registers: every lane does
/// the same operations in the same order, so the sums are identical.
#[cfg(target_arch = "x86_64")]
fn vote_row(
    srow: &[u16],
    wrow: &[f32],
    clear: u16,
    lab: &mut [u32; SLOTS],
    sum: &mut [f32; SLOTS],
    n: &mut usize,
) -> bool {
    use std::arch::x86_64::*;
    // Lane `i` of the eight: all ones there, zeros elsewhere.
    const LANE: [i32; 15] = [0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0];
    // SAFETY: SSE2 is part of every x86_64 CPU; the loads and stores are
    // unaligned ones of four 32-bit lanes inside eight-element arrays (and
    // inside `LANE`: offsets 7 - i and 11 - i for i in 0..8).
    unsafe {
        let (lp, sp) = (lab.as_mut_ptr(), sum.as_mut_ptr());
        let (mut la, mut lb) = (
            _mm_loadu_si128(lp.cast()),
            _mm_loadu_si128(lp.add(4).cast()),
        );
        let (mut sa, mut sb) = (_mm_loadu_ps(sp), _mm_loadu_ps(sp.add(4)));
        let mut ok = true;
        for (&l, &k) in srow.iter().zip(wrow) {
            let lv = _mm_set1_epi32(l as i32);
            let kv = _mm_set1_ps(k);
            let (ea, eb) = (_mm_cmpeq_epi32(la, lv), _mm_cmpeq_epi32(lb, lv));
            sa = _mm_add_ps(sa, _mm_and_ps(_mm_castsi128_ps(ea), kv));
            sb = _mm_add_ps(sb, _mm_and_ps(_mm_castsi128_ps(eb), kv));
            if _mm_movemask_epi8(_mm_or_si128(ea, eb)) == 0 && l != clear {
                if *n == SLOTS {
                    ok = false;
                    break;
                }
                let ma = _mm_loadu_si128(LANE.as_ptr().add(7 - *n).cast());
                let mb = _mm_loadu_si128(LANE.as_ptr().add(11 - *n).cast());
                la = _mm_or_si128(_mm_andnot_si128(ma, la), _mm_and_si128(ma, lv));
                lb = _mm_or_si128(_mm_andnot_si128(mb, lb), _mm_and_si128(mb, lv));
                sa = _mm_add_ps(sa, _mm_and_ps(_mm_castsi128_ps(ma), kv));
                sb = _mm_add_ps(sb, _mm_and_ps(_mm_castsi128_ps(mb), kv));
                *n += 1;
            }
        }
        _mm_storeu_si128(lp.cast(), la);
        _mm_storeu_si128(lp.add(4).cast(), lb);
        _mm_storeu_ps(sp, sa);
        _mm_storeu_ps(sp.add(4), sb);
        ok
    }
}

/// Smooth the borders between labels: every pixel takes the label with the
/// largest Gaussian-weighted vote in its neighbourhood (sigma in pixels).
/// Single-pixel noise, hatching and stair steps vanish while straight and
/// gently curved borders stay where they are. Transparent pixels neither vote
/// nor change. Ties go to the lowest label; each pixel is computed on its own,
/// so the result does not depend on the number of threads.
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
    let src = labels.to_vec();
    // `flat[p]`: the row's pixels within `r` of `p` (those inside the picture)
    // all have its label. A pixel whose window is flat in every row, with the
    // same label, gets only its own vote and keeps it, so it is skipped.
    let mut flat = vec![false; w * h];
    ae_plugin_kit::parallel::for_each_row_chunk(&mut flat, w, workers, |first_row, chunk| {
        let r = r as usize;
        for (row, line) in chunk.chunks_mut(w).enumerate() {
            let s = &src[(first_row + row) * w..][..w];
            let mut x = 0;
            while x < w {
                let mut e = x + 1;
                while e < w && s[e] == s[x] {
                    e += 1;
                }
                // Run x..e: pixel i is flat if i - r >= x (or x == 0) and
                // i + r < e (or e == w).
                let lo = if x == 0 { 0 } else { x + r };
                let hi = if e == w { w } else { e.saturating_sub(r) };
                for f in line.iter_mut().take(hi).skip(lo) {
                    *f = true;
                }
                x = e;
            }
        }
    });
    // Only pixels near borders vote, so rows cost very different amounts:
    // small blocks of rows are handed out as workers become free.
    ae_plugin_kit::parallel::par_rows(labels, w, 8, workers, |first_row, chunk| {
        let mut votes: Vec<(u16, f32)> = Vec::with_capacity(side * side);
        let ru = r as usize;
        for (row, line) in chunk.chunks_mut(w).enumerate() {
            let y = (first_row + row) as i64;
            let (y0, y1) = ((y - r).max(0) as usize, (y + r).min(h as i64 - 1) as usize);
            for (x, out) in line.iter_mut().enumerate() {
                let own = src[y as usize * w + x];
                if own == clear {
                    continue;
                }
                if (y0..=y1).all(|yy| flat[yy * w + x] && src[yy * w + x] == own) {
                    continue;
                }
                // The window's part inside the picture, row by row in order;
                // every label adds its weights in that order.
                let (x0, x1) = (x.saturating_sub(ru), (x + ru).min(w - 1));
                let yu = y as usize;
                let (src, weight) = (&src[..], &weight[..]);
                let rows = || {
                    (y0..=y1).map(move |yy| {
                        let srow = &src[yy * w + x0..=yy * w + x1];
                        (
                            srow,
                            &weight[(yy + ru - yu) * side + (x0 + ru - x)..][..srow.len()],
                        )
                    })
                };
                // The largest vote; equal votes go to the lowest label (the
                // same whatever order the labels are looked at in).
                let pick = |votes: &mut dyn Iterator<Item = (u16, f32)>| {
                    let mut best = (own, f32::NEG_INFINITY);
                    for (l, v) in votes {
                        if v > best.1 || (v == best.1 && l < best.0) {
                            best = (l, v);
                        }
                    }
                    best.0
                };
                // Up to `SLOTS` labels: slots (see `vote_row`).
                let mut lab = [u32::MAX; SLOTS];
                let mut sum = [0.0f32; SLOTS];
                let mut n = 0;
                let mut many = false;
                for (srow, wrow) in rows() {
                    if !vote_row(srow, wrow, clear, &mut lab, &mut sum, &mut n) {
                        many = true;
                        break;
                    }
                }
                *out = if !many {
                    pick(&mut (0..n).map(|j| (lab[j] as u16, sum[j])))
                } else {
                    // More labels: a list, each label adding its own taps.
                    votes.clear();
                    for (srow, wrow) in rows() {
                        for (&l, &k) in srow.iter().zip(wrow) {
                            if l == clear {
                                continue;
                            }
                            match votes.iter_mut().find(|v| v.0 == l) {
                                Some(v) => v.1 += k,
                                None => votes.push((l, k)),
                            }
                        }
                    }
                    pick(&mut votes.iter().copied())
                };
            }
        }
    });
}
