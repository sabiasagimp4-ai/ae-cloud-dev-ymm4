//! Work whose results decide whether later work is needed at all.

use ae_plugin_kit::pool;
use std::sync::Mutex;

enum Item<T> {
    /// Not begun.
    Open,
    /// A thread is at it.
    Begun,
    Made(T),
}

struct State<T, K> {
    items: Vec<Item<T>>,
    /// Everything before this one is settled.
    settled: usize,
    /// Everything before this one has been looked at.
    seen: usize,
    /// Marks of the kept items, and those of all that were made.
    marks: Vec<bool>,
    likely: Vec<bool>,
    keep: K,
}

/// Goes through the items `0..n` in order: the ones whose `place` no kept
/// item has marked yet are made and kept, and mark places in turn.
///
/// The next items without a mark are made side by side. One that lies on a
/// mark of an unsettled item waits, as it is most likely not needed; an item
/// that got a mark meanwhile is dropped.
pub fn in_order<T: Send, K: FnMut(usize, T) + Send>(
    n: usize,
    places: usize,
    workers: usize,
    place: impl Fn(usize) -> usize + Sync,
    make: impl Fn(usize) -> T + Sync,
    mark: impl Fn(&mut [bool], &T) + Sync,
    keep: K,
) {
    let state = Mutex::new(State {
        items: (0..n).map(|_| Item::Open).collect(),
        settled: 0,
        seen: 0,
        marks: vec![false; places],
        likely: vec![false; places],
        keep,
    });
    // The next item to make.
    let next = |s: &mut State<T, K>| -> Option<usize> {
        while s.settled < n {
            let i = s.settled;
            if !s.marks[place(i)] {
                match std::mem::replace(&mut s.items[i], Item::Begun) {
                    Item::Open => return Some(i),
                    Item::Begun => break,
                    Item::Made(v) => {
                        mark(&mut s.marks, &v);
                        (s.keep)(i, v);
                    }
                }
            }
            s.settled += 1;
        }
        s.seen = s.seen.max(s.settled);
        while s.seen < n {
            let i = s.seen;
            s.seen += 1;
            let at = place(i);
            if matches!(s.items[i], Item::Open) && !s.marks[at] && !s.likely[at] {
                s.items[i] = Item::Begun;
                return Some(i);
            }
        }
        // What is left is up to the threads that are still making something.
        None
    };
    pool::run(workers.clamp(1, n.max(1)), &|_| {
        let mut todo = next(&mut state.lock().expect("no panics"));
        while let Some(i) = todo {
            let v = make(i);
            let s = &mut *state.lock().expect("no panics");
            mark(&mut s.likely, &v);
            s.items[i] = Item::Made(v);
            todo = next(s);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn as_one_after_the_other() {
        let mut rng = ae_detmath::SplitMix64::new(8);
        for (n, places) in [(0, 1), (1, 1), (40, 9), (700, 300), (3000, 500)] {
            let at: Vec<usize> = (0..n)
                .map(|_| (rng.next_f64() * places as f64) as usize)
                .collect();
            let covers: Vec<Vec<usize>> = (0..n)
                .map(|_| {
                    let from = (rng.next_f64() * places as f64) as usize;
                    (from..(from + 7).min(places)).collect()
                })
                .collect();
            let mut marks = vec![false; places];
            let mut want = Vec::new();
            for i in 0..n {
                if !marks[at[i]] {
                    covers[i].iter().for_each(|&p| marks[p] = true);
                    want.push(i);
                }
            }
            for workers in [1, 2, 5] {
                let mut kept = Vec::new();
                in_order(
                    n,
                    places,
                    workers,
                    |i| at[i],
                    |i| covers[i].clone(),
                    |marks, v| v.iter().for_each(|&p| marks[p] = true),
                    |i, v| {
                        assert_eq!(v, covers[i]);
                        kept.push(i);
                    },
                );
                assert_eq!(kept, want);
            }
        }
    }
}
