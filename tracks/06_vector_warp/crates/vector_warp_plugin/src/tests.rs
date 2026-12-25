//! Unit tests of the effect. Expected values come from what the effect is
//! meant to do (a flat image stays flat, a bloated square is round, ...), not
//! from the plug-in's own output.

use super::raster::rasterize;
use super::*;
use std::f64::consts::FRAC_1_SQRT_2;

/// The defaults with the size settings in plain pixels: these pictures are
/// tiny, and the tests are about pixel sizes.
fn fixed() -> Settings {
    Settings {
        scale_to_size: false,
        ..Settings::default()
    }
}

fn opaque(r: f32, g: f32, b: f32) -> Rgba {
    [r, g, b, 1.0]
}

fn build(w: usize, h: usize, f: impl Fn(usize, usize) -> Rgba) -> Image {
    let mut px = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            px.push(f(x, y));
        }
    }
    Image::new(w, h, px)
}

/// 64x64: black everywhere, a white square of `side` pixels at the centre.
fn square_image(side: usize) -> Image {
    let lo = (64 - side) / 2;
    build(64, 64, |x, y| {
        if (lo..lo + side).contains(&x) && (lo..lo + side).contains(&y) {
            opaque(1.0, 1.0, 1.0)
        } else {
            opaque(0.0, 0.0, 0.0)
        }
    })
}

fn two(colors: u32) -> Settings {
    Settings {
        colors,
        // Most tests are about regions; strokes have their own tests.
        keep_lines: 0.0,
        edge_smooth: 0.0,
        gradient: 0.0,
        edge_snap: 0.0,
        ..fixed()
    }
}

/// Distance from the centre to the edge of the white shape along a ray.
fn extent(img: &Image, dx: f64, dy: f64) -> f64 {
    let (cx, cy) = (img.width as f64 / 2.0, img.height as f64 / 2.0);
    let mut r = 0.0;
    loop {
        r += 0.05;
        let (x, y) = (cx + dx * r, cy + dy * r);
        if x < 0.0 || y < 0.0 || x >= img.width as f64 || y >= img.height as f64 {
            return r;
        }
        let p = img.pixels[y as usize * img.width + x as usize];
        if p[0] <= 0.5 {
            return r;
        }
    }
}

/// Radius at the middle of an edge over radius at a corner: 1/sqrt(2) for a
/// square, 1 for a circle, less than that for a star.
fn roundness(img: &Image) -> f64 {
    extent(img, 1.0, 0.0) / extent(img, FRAC_1_SQRT_2, FRAC_1_SQRT_2)
}

#[test]
fn a_flat_opaque_image_is_unchanged_whatever_the_settings() {
    let img = build(37, 23, |_, _| opaque(0.3, 0.6, 0.9));
    for (pb, dec, pt, cols) in [
        (0.0, 0.0, PathType::Smooth, 8),
        (100.0, 100.0, PathType::Polygon, 2),
        (-100.0, 50.0, PathType::Smooth, 64),
    ] {
        let s = Settings {
            pucker_bloat: pb,
            decimate: dec,
            path_type: pt,
            colors: cols,
            ..fixed()
        };
        assert_eq!(render(s, &img).pixels, img.pixels, "{s:?}");
    }
}

#[test]
fn pucker_and_bloat_zero_posterizes_exactly() {
    // Two flat colours with straight edges: the posterization is the input.
    let img = square_image(24);
    for pt in [PathType::Smooth, PathType::Polygon] {
        let s = Settings {
            path_type: pt,
            ..two(2)
        };
        assert_eq!(render(s, &img).pixels, img.pixels, "{pt:?}");
    }
}

#[test]
fn bloat_rounds_a_square_and_pucker_makes_it_a_star() {
    let img = square_image(24);
    let at = |pb: f32, pt: PathType| {
        roundness(&render(
            Settings {
                pucker_bloat: pb,
                path_type: pt,
                ..two(2)
            },
            &img,
        ))
    };
    let flat = at(0.0, PathType::Smooth);
    assert!((flat - FRAC_1_SQRT_2).abs() < 0.06, "square: {flat}");
    let bloat = at(100.0, PathType::Smooth);
    let pucker = at(-100.0, PathType::Smooth);
    assert!(
        (0.9..=1.1).contains(&bloat),
        "bloat should be round: {bloat}"
    );
    assert!(pucker < 0.6, "pucker should be a star: {pucker}");
    // Polygon paths bend the same way (their segments are cubics too).
    assert!(at(100.0, PathType::Polygon) > 0.9);
    assert!(at(-100.0, PathType::Polygon) < 0.6);
    // In between: monotonic.
    assert!(at(50.0, PathType::Smooth) > flat);
    assert!(at(-50.0, PathType::Smooth) < flat);
}

#[test]
fn centroid_scale_expands_a_square_about_its_centre_and_shrinks_it() {
    let img = square_image(24);
    let half_side = |scale: f32| {
        extent(
            &render(
                Settings {
                    centroid_scale: scale,
                    ..two(2)
                },
                &img,
            ),
            1.0,
            0.0,
        )
    };
    let flat = half_side(100.0);
    assert!((flat - 12.0).abs() < 1.5, "square half-side: {flat}");
    let expanded = half_side(130.0);
    assert!(
        (expanded - 15.6).abs() < 1.5,
        "130% should widen the square: {expanded}"
    );
    let shrunk = half_side(70.0);
    assert!(
        (shrunk - 8.4).abs() < 1.5,
        "70% should narrow the square: {shrunk}"
    );
    // 100% is exactly the default look.
    assert_eq!(
        render(
            Settings {
                centroid_scale: 100.0,
                ..two(2)
            },
            &img
        )
        .pixels,
        render(Settings { ..two(2) }, &img).pixels
    );
}

#[test]
fn anchors_on_the_image_border_do_not_move() {
    // Two halves: every anchor of both regions is on the border.
    let img = build(40, 20, |x, _| {
        if x < 20 {
            opaque(1.0, 0.0, 0.0)
        } else {
            opaque(0.0, 0.0, 1.0)
        }
    });
    for pb in [-100.0, 100.0] {
        let s = Settings {
            pucker_bloat: pb,
            ..two(2)
        };
        assert_eq!(render(s, &img).pixels, img.pixels, "{pb}");
    }
    // Shrinking only: expanding would cover the other half, which is the
    // effect itself, not a border anchor moving. Shrinkage opens gaps that
    // Gap Fill covers with the backing colour, so the picture is unchanged.
    for scale in [0.0, 70.0] {
        let s = Settings {
            centroid_scale: scale,
            ..two(2)
        };
        assert_eq!(render(s, &img).pixels, img.pixels, "{scale}");
    }
}

fn disc_image() -> Image {
    build(128, 128, |x, y| {
        let (dx, dy) = (x as f32 + 0.5 - 64.0, y as f32 + 0.5 - 64.0);
        if dx * dx + dy * dy < 40.0 * 40.0 {
            opaque(1.0, 0.8, 0.2)
        } else {
            opaque(0.1, 0.2, 0.5)
        }
    })
}

#[test]
fn decimate_reduces_the_anchors() {
    let img = disc_image();
    let count = |dec: f32| {
        vectorize(
            &Settings {
                smoothness: 0.0,
                decimate: dec,
                ..two(2)
            },
            &img,
        )
        .anchor_count()
    };
    let (c0, c50, c90, c100) = (count(0.0), count(50.0), count(90.0), count(100.0));
    assert!(
        c0 > 200,
        "all lattice vertices are kept at tolerance 0: {c0}"
    );
    assert!(c50 < c0 * 6 / 10 && c50 > c0 * 4 / 10, "{c0} -> {c50}");
    assert!(c90 < c0 / 5, "{c0} -> {c90}");
    assert!(
        (6..=12).contains(&c100),
        "a few corners and a triangle: {c100}"
    );
    // A larger tolerance also removes anchors.
    let smooth = |t: f32| {
        vectorize(
            &Settings {
                smoothness: t,
                ..two(2)
            },
            &img,
        )
        .anchor_count()
    };
    assert!(smooth(0.0) > smooth(1.0) && smooth(1.0) > smooth(4.0));
}

#[test]
fn decimate_makes_the_outline_polygonal() {
    let img = disc_image();
    let s = Settings {
        decimate: 100.0,
        path_type: PathType::Polygon,
        ..two(2)
    };
    let out = render(s, &img);
    // The disc became a triangle: far fewer yellow pixels than a disc.
    let yellow = |p: &Rgba| p[0] > 0.9;
    let before = img.pixels.iter().filter(|p| yellow(p)).count();
    let after = out.pixels.iter().filter(|p| yellow(p)).count();
    assert!(after < before * 6 / 10, "{before} -> {after}");
}

/// Smooth blobs in four flat colours, every pixel opaque.
fn blobs() -> Image {
    build(96, 96, |x, y| {
        let (x, y) = (x as f32, y as f32);
        let v = (x * 0.13).sin() + (y * 0.17).cos() + ((x + y) * 0.07).sin();
        match ((v * 1.5).floor() as i32).rem_euclid(4) {
            0 => opaque(1.0, 0.0, 0.0),
            1 => opaque(0.0, 1.0, 0.0),
            2 => opaque(0.0, 0.0, 1.0),
            _ => opaque(1.0, 1.0, 0.0),
        }
    })
}

/// Pixels not covered by any region polygon when none of them is a
/// full-canvas base: gaps between neighbours.
fn uncovered(img: &Image, s: &Settings) -> usize {
    let scene = vectorize(s, img);
    let mut colors = vec![[0.0; 4], [0.0; 4]];
    colors.extend_from_slice(&scene.colors[1..]);
    let polys: Vec<Poly> = scene
        .regions
        .iter()
        .filter(|r| r.path.len() >= 2)
        .map(|r| Poly::new(r.rank + 1, flatten(&r.path)))
        .collect();
    rasterize(
        img.width,
        img.height,
        &polys,
        &colors,
        &vec![1; img.width * img.height],
        1,
    )
    .iter()
    .filter(|p| p[3] < 1.0)
    .count()
}

#[test]
fn neighbouring_regions_leave_no_gap() {
    let img = blobs();
    for (smoothness, decimate, pt) in [
        (0.0, 0.0, PathType::Smooth),
        (1.5, 0.0, PathType::Smooth),
        (3.0, 70.0, PathType::Smooth),
        (3.0, 90.0, PathType::Polygon),
        (0.0, 100.0, PathType::Smooth),
    ] {
        let s = Settings {
            smoothness,
            decimate,
            path_type: pt,
            min_region: 2.0,
            ..two(4)
        };
        assert_eq!(uncovered(&img, &s), 0, "{s:?}");
    }
}

#[test]
fn an_opaque_image_stays_opaque() {
    let img = blobs();
    for pb in [-100.0, 0.0, 100.0] {
        let s = Settings {
            pucker_bloat: pb,
            decimate: 60.0,
            ..two(4)
        };
        assert!(render(s, &img).pixels.iter().all(|p| p[3] == 1.0), "{pb}");
    }
}

#[test]
fn transparency_is_a_region_and_a_hole_stays_a_hole() {
    // An opaque white ring on transparent; hidden red under alpha 0.
    let img = build(64, 64, |x, y| {
        let (dx, dy) = (x as f32 + 0.5 - 32.0, y as f32 + 0.5 - 32.0);
        let d2 = dx * dx + dy * dy;
        if (10.0f32 * 10.0..28.0 * 28.0).contains(&d2) {
            opaque(1.0, 1.0, 1.0)
        } else {
            [1.0, 0.0, 0.0, 0.0]
        }
    });
    let out = render(two(2), &img);
    let at = |x: usize, y: usize| out.pixels[y * 64 + x];
    assert_eq!(at(32, 32)[3], 0.0, "the hole is transparent");
    assert_eq!(at(1, 1)[3], 0.0, "outside is transparent");
    assert_eq!(
        at(32, 8),
        opaque(1.0, 1.0, 1.0),
        "the ring is white, not tinted red"
    );
    // Same with the warp on: the hole is still a hole.
    let out = render(
        Settings {
            pucker_bloat: 50.0,
            ..two(2)
        },
        &img,
    );
    assert_eq!(out.pixels[32 * 64 + 32][3], 0.0);
}

#[test]
fn partial_alpha_becomes_binary_and_the_edges_are_anti_aliased() {
    let img = build(32, 32, |x, _| {
        if x < 16 {
            [1.0, 1.0, 1.0, 0.3]
        } else {
            [1.0, 1.0, 1.0, 0.9]
        }
    });
    let out = render(two(2), &img);
    assert!(out.pixels.iter().all(|p| p[3] == 0.0 || p[3] == 1.0));
    assert_eq!(out.pixels[16][3], 1.0);
    assert_eq!(out.pixels[15][3], 0.0);
    // A diagonal edge has partial alpha and straight (unchanged) RGB.
    let img = build(48, 48, |x, y| {
        if x + 1 > y {
            opaque(0.2, 0.6, 1.0)
        } else {
            [0.0, 0.0, 0.0, 0.0]
        }
    });
    // (At tolerance 0 the staircase of lattice edges is kept pixel-exact; the
    // default tolerance turns it into a straight diagonal.)
    let out = render(two(2), &img);
    let edge: Vec<&Rgba> = out
        .pixels
        .iter()
        .filter(|p| p[3] > 0.05 && p[3] < 0.95)
        .collect();
    assert!(!edge.is_empty());
    for p in edge {
        assert!(
            (p[0] - 0.2).abs() < 1e-6 && (p[1] - 0.6).abs() < 1e-6 && (p[2] - 1.0).abs() < 1e-6
        );
    }
}

#[test]
fn small_regions_are_merged_and_the_size_follows_the_downsample() {
    // A 3x3 black speck (area 9) on white.
    let img = build(40, 40, |x, y| {
        if (10..13).contains(&x) && (10..13).contains(&y) {
            opaque(0.0, 0.0, 0.0)
        } else {
            opaque(1.0, 1.0, 1.0)
        }
    });
    let black = |img: &Image| img.pixels.iter().filter(|p| p[0] < 0.5).count();
    let keep = Settings {
        min_region: 0.0,
        ..two(2)
    };
    assert_eq!(black(&render(keep, &img)), 9);
    // Min Region 4 = 16 pixels at full resolution: the speck goes.
    let merge = Settings {
        min_region: 4.0,
        ..two(2)
    };
    assert_eq!(black(&render(merge, &img)), 0);
    // At half resolution the same setting means 2x2 = 4 pixels: it stays.
    let half = Settings {
        downsample: Downsample::uniform(0.5),
        ..merge
    };
    assert_eq!(black(&render(half, &img)), 9);
}

#[test]
fn the_same_input_gives_the_same_output_for_every_worker_count() {
    let img = blobs();
    let s = Settings {
        pucker_bloat: 40.0,
        decimate: 30.0,
        ..two(4)
    };
    let a = render(s, &img);
    assert_eq!(a.pixels, render(s, &img).pixels);
    let scene = vectorize(&s, &img);
    let polys: Vec<Poly> = scene
        .regions
        .iter()
        .filter(|r| r.path.len() >= 2)
        .map(|r| Poly::new(r.rank, flatten(&r.path)))
        .collect();
    let one = rasterize(96, 96, &polys, &scene.colors, &scene.backing, 1);
    for workers in [2, 3, 7] {
        let many = rasterize(96, 96, &polys, &scene.colors, &scene.backing, workers);
        assert!(one
            .iter()
            .zip(&many)
            .all(|(a, b)| a.map(f32::to_bits) == b.map(f32::to_bits)));
    }
}

#[test]
fn colours_are_reduced_to_the_requested_number() {
    // 6 distinct flat colours, reduced to 3: exactly 3 remain.
    let img = build(60, 10, |x, _| {
        let k = x / 10;
        opaque(k as f32 / 5.0, 1.0 - k as f32 / 5.0, (k % 2) as f32)
    });
    let distinct = |img: &Image| {
        let mut v: Vec<[u32; 3]> = img
            .pixels
            .iter()
            .map(|p| [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()])
            .collect();
        v.sort_unstable();
        v.dedup();
        v.len()
    };
    let s = |c| Settings {
        min_region: 0.0,
        ..two(c)
    };
    assert_eq!(distinct(&render(s(3), &img)), 3);
    // ... and the full count keeps all six, unchanged.
    assert_eq!(render(s(6), &img).pixels, img.pixels);
}

#[test]
fn outline_is_drawn_on_the_edges_but_not_on_the_image_border() {
    let img = square_image(24);
    let s = Settings {
        outline_width: 2.0,
        outline_color: [1.0, 0.0, 0.0],
        ..two(2)
    };
    let out = render(s, &img);
    let at = |x: usize, y: usize| out.pixels[y * 64 + x];
    // On the square's edge (x = 20): red. On the image border: untouched.
    assert!(at(20, 32)[0] > 0.9 && at(20, 32)[1] < 0.1);
    assert_eq!(at(0, 32), opaque(0.0, 0.0, 0.0));
    assert_eq!(at(63, 32), opaque(0.0, 0.0, 0.0));
    // Width 0 draws nothing.
    assert_eq!(render(two(2), &img).pixels, img.pixels);
}

#[test]
fn views_show_paths_over_nothing_or_over_the_input() {
    let img = square_image(24);
    let paths = render(
        Settings {
            view: View::Paths,
            ..two(2)
        },
        &img,
    );
    assert_eq!(
        paths.pixels[32 * 64 + 32][3],
        0.0,
        "nothing under the paths"
    );
    assert!(paths.pixels.iter().any(|p| p[3] > 0.9));
    let over_input = render(
        Settings {
            view: View::Overlay,
            ..two(2)
        },
        &img,
    );
    assert_eq!(over_input.pixels[32 * 64 + 32], opaque(1.0, 1.0, 1.0));
}

#[test]
fn degenerate_sizes_and_values_do_not_panic() {
    for (w, h) in [(1, 1), (1, 9), (9, 1), (2, 2)] {
        let img = build(w, h, |x, y| opaque((x % 2) as f32, (y % 2) as f32, 0.5));
        let _ = render(fixed(), &img);
    }
    let img = build(8, 8, |x, y| {
        [f32::NAN, f32::INFINITY, -3.0, (x + y) as f32 / 14.0]
    });
    let s = Settings {
        smoothness: f32::NAN,
        min_region: f32::INFINITY,
        pucker_bloat: f32::NAN,
        decimate: f32::NAN,
        ..fixed()
    };
    let out = render(s, &img);
    assert!(out.pixels.iter().flatten().all(|v| v.is_finite()));
    assert_eq!(render(fixed(), &Image::new(0, 0, vec![])).pixels.len(), 0);
}

/// A picture with many colours and a half-transparent pixel.
fn busy() -> Image {
    build(48, 40, |x, y| {
        let a = if (x + y) % 11 == 0 { 0.4 } else { 1.0 };
        [
            (x * 5 % 17) as f32 / 17.0,
            (y * 7 % 13) as f32 / 13.0,
            ((x * y) % 19) as f32 / 19.0,
            a,
        ]
    })
}

fn error_to(a: &Image, b: &Image) -> f64 {
    a.pixels
        .iter()
        .zip(&b.pixels)
        .map(|(p, q)| (0..3).map(|i| (p[i] - q[i]).abs() as f64).sum::<f64>())
        .sum()
}

#[test]
fn level_zero_returns_the_input_exactly() {
    let img = busy();
    for view in [View::Result, View::Overlay] {
        let s = Settings {
            colors: 3,
            smoothness: 30.0,
            min_region: 20.0,
            pucker_bloat: 100.0,
            decimate: 90.0,
            outline_width: 5.0,
            view,
            level: 0.0,
            ..fixed()
        };
        assert_eq!(render(s, &img).pixels, img.pixels, "{view:?}");
    }
    let s = Settings {
        view: View::Paths,
        level: 0.0,
        ..fixed()
    };
    assert!(render(s, &img).pixels.iter().all(|p| p[3] == 0.0));
}

#[test]
fn level_100_is_the_plain_settings_and_lower_levels_stay_closer_to_the_input() {
    // A smooth ramp: fewer colours always means a larger error.
    let img = build(64, 32, |x, y| {
        opaque(x as f32 / 63.0, y as f32 / 31.0, (x + y) as f32 / 94.0)
    });
    let base = Settings {
        colors: 4,
        smoothness: 2.0,
        min_region: 2.0,
        gradient: 0.0,
        ..fixed()
    };
    let full = render(base, &img);
    let at = |level: f32| render(Settings { level, ..base }, &img);
    assert_eq!(at(100.0).pixels, full.pixels);
    let (e100, e50, e5) = (
        error_to(&at(100.0), &img),
        error_to(&at(50.0), &img),
        error_to(&at(5.0), &img),
    );
    assert!(e5 < e50 && e50 < e100, "{e5} {e50} {e100}");
}

#[test]
fn a_gap_takes_the_colour_that_was_there_before_the_warp() {
    // One small square on a 16x16 canvas; everything it does not cover was
    // region 2 (red) before the warp, so the gap must be red, not rank 0.
    let sq = |x0: f64, x1: f64| vec![[x0, x0], [x1, x0], [x1, x1], [x0, x1]];
    let polys = vec![Poly::new(1, sq(4.0, 12.0))];
    let colors = vec![[0.0; 4], [0.0, 0.0, 1.0, 1.0], [1.0, 0.0, 0.0, 1.0]];
    let backing = vec![2u32; 16 * 16];
    let img = rasterize(16, 16, &polys, &colors, &backing, 1);
    assert_eq!(img[0], [1.0, 0.0, 0.0, 1.0]);
    assert_eq!(img[8 * 16 + 8], [0.0, 0.0, 1.0, 1.0]);
    assert!(img.iter().all(|p| p[3] == 1.0));
}

#[test]
fn lines_thinner_than_min_width_are_merged_away() {
    // A white page with a 1 px black line and a 5 px black bar.
    let img = build(64, 64, |_, y| {
        if y == 20 || (40..45).contains(&y) {
            opaque(0.0, 0.0, 0.0)
        } else {
            opaque(1.0, 1.0, 1.0)
        }
    });
    let dark = |min_width: f32| {
        let s = Settings {
            min_width,
            min_region: 0.0,
            ..two(2)
        };
        let out = render(s, &img);
        let row = |y: usize| out.pixels[y * 64 + 10][0];
        (row(20), row(42))
    };
    let (line, bar) = dark(0.0);
    assert!(line < 0.01 && bar < 0.01, "kept at 0: {line} {bar}");
    let (line, bar) = dark(3.0);
    assert!(line > 0.99, "the 1 px line is gone: {line}");
    assert!(bar < 0.01, "the 5 px bar stays: {bar}");
}

#[test]
fn a_thin_dark_line_becomes_a_stroke_and_is_not_lost() {
    // A white page with a 2 px black line and a 5 px black bar.
    let img = build(64, 64, |_, y| {
        if (20..22).contains(&y) || (40..45).contains(&y) {
            opaque(0.0, 0.0, 0.0)
        } else {
            opaque(1.0, 1.0, 1.0)
        }
    });
    let s = |keep_lines| Settings {
        keep_lines,
        min_region: 0.0,
        min_width: 4.0,
        ..two(2)
    };
    let out = render(s(15.0), &img);
    let row = |y: usize| out.pixels[y * 64 + 32][0];
    assert!(
        row(20) < 0.1 && row(21) < 0.3,
        "line kept: {} {}",
        row(20),
        row(21)
    );
    assert!(
        row(18) > 0.9 && row(23) > 0.9,
        "and not fatter: {} {} {} {}",
        row(18),
        row(19),
        row(22),
        row(23)
    );
    assert!(row(42) < 0.01, "the bar stays");
    assert!(row(38) > 0.99 && row(46) > 0.99, "and is not fatter");
    // Off: the line is merged away as before.
    assert!(render(s(0.0), &img).pixels[20 * 64 + 32][0] > 0.99);
    // One stroke outline on top, a handful of anchors.
    let scene = vectorize(&s(15.0), &img);
    let top = scene.regions.iter().map(|r| r.rank).max().unwrap();
    let strokes: Vec<_> = scene.regions.iter().filter(|r| r.rank == top).collect();
    assert_eq!(strokes.len(), 1);
    assert!(
        strokes[0].path.len() <= 8,
        "{} anchors",
        strokes[0].path.len()
    );
}

/// Labels for the region tests: blocks and stripes of a few labels with
/// specks and short lines scattered over them (a fixed pseudo-random walk).
fn patchwork(w: usize, h: usize, seed: u32) -> Vec<u16> {
    let mut state = seed;
    let mut rnd = move || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        state >> 8
    };
    let mut labels: Vec<u16> = (0..w * h)
        .map(|p| ((p % w / 9 + p / w / 6 * 2) % 5) as u16)
        .collect();
    for _ in 0..w * h / 12 {
        let (x, y) = (rnd() as usize % w, rnd() as usize % h);
        let (len, l, across) = (1 + rnd() as usize % 9, (rnd() % 5) as u16, rnd() % 2 == 0);
        for i in 0..len {
            let (xx, yy) = if across { (x + i, y) } else { (x, y + i) };
            if xx < w && yy < h {
                labels[yy * w + xx] = l;
            }
        }
    }
    labels
}

#[test]
fn merging_components_matches_looking_at_the_picture_again() {
    use super::regions::{merge_small, merge_small_by_passes};
    for (seed, (w, h)) in [(1u32, (61usize, 47usize)), (7, (90, 33)), (42, (40, 80))] {
        let labels = patchwork(w, h, seed);
        for (min_area, min_width) in [(0, 2), (6, 3), (20, 4), (3, 5), (50, 0), (200, 9)] {
            for workers in [1, 4] {
                let (mut a, mut b) = (labels.clone(), labels.clone());
                let ca = merge_small(&mut a, w, h, min_area, min_width, workers);
                merge_small_by_passes(&mut b, w, h, min_area, min_width);
                let cb = merge_small(&mut b, w, h, 0, 0, 1);
                assert_eq!(a, b, "seed {seed} area {min_area} width {min_width}");
                assert_eq!(ca.id, cb.id);
                assert_eq!(ca.label, cb.label);
            }
        }
    }
}

#[test]
fn filling_masked_pixels_matches_full_chamfer_sweeps() {
    use super::regions::fill_masked;
    // The sweeps over every pixel, skipping the unmasked ones.
    fn reference(labels: &mut [u16], mask: &[bool], w: usize, h: usize) {
        let mut dist: Vec<u32> = mask.iter().map(|&m| if m { u32::MAX } else { 0 }).collect();
        let mut relax = |labels: &mut [u16], p: usize, q: usize, cost: u32| {
            if dist[q] != u32::MAX && dist[q] + cost < dist[p] {
                dist[p] = dist[q] + cost;
                labels[p] = labels[q];
            }
        };
        let forward: [(isize, isize, u32); 4] = [(-1, 0, 2), (0, -1, 2), (-1, -1, 3), (1, -1, 3)];
        let order: Vec<usize> = (0..w * h).collect();
        for (pass, dirs) in [(0, forward), (1, forward.map(|(x, y, c)| (-x, -y, c)))] {
            let mut ps = order.clone();
            if pass == 1 {
                ps.reverse();
            }
            for p in ps {
                if !mask[p] {
                    continue;
                }
                let (x, y) = ((p % w) as isize, (p / w) as isize);
                for (dx, dy, c) in dirs {
                    let (xx, yy) = (x + dx, y + dy);
                    if xx >= 0 && yy >= 0 && (xx as usize) < w && (yy as usize) < h {
                        relax(labels, p, yy as usize * w + xx as usize, c);
                    }
                }
            }
        }
    }
    for (seed, (w, h)) in [(3u32, (50usize, 37usize)), (9, (17, 64))] {
        let labels = patchwork(w, h, seed);
        let mask: Vec<bool> = patchwork(w, h, seed + 1).iter().map(|&l| l == 0).collect();
        for workers in [1, 5] {
            let (mut a, mut b) = (labels.clone(), labels.clone());
            fill_masked(&mut a, &mask, w, h, workers);
            reference(&mut b, &mask, w, h);
            assert_eq!(a, b, "seed {seed}");
        }
    }
}

#[test]
fn smoothing_removes_specks_and_keeps_a_straight_border() {
    use super::regions::smooth_labels;
    let (w, h) = (40usize, 30usize);
    let mut labels: Vec<u16> = (0..w * h).map(|p| if p % w < 20 { 0 } else { 1 }).collect();
    labels[10 * w + 5] = 1; // a speck in the left half
    labels[20 * w + 30] = 0; // and one in the right half
    let before = labels.clone();
    let mut a = labels.clone();
    smooth_labels(&mut a, w, h, 1.5, u16::MAX, 1);
    let want: Vec<u16> = (0..w * h).map(|p| if p % w < 20 { 0 } else { 1 }).collect();
    assert_eq!(a, want, "specks gone, border unchanged");
    // Same result with many threads, and sigma 0 changes nothing.
    let mut b = labels.clone();
    smooth_labels(&mut b, w, h, 1.5, u16::MAX, 7);
    assert_eq!(a, b);
    smooth_labels(&mut labels, w, h, 0.0, u16::MAX, 1);
    assert_eq!(labels, before);
}

#[test]
fn a_ramp_gets_a_gradient_fill_and_a_flat_region_stays_flat() {
    // Left half: a horizontal ramp inside one level; right half: flat grey.
    let img = build(64, 32, |x, _| {
        if x < 32 {
            let v = 0.30 + 0.04 * x as f32 / 31.0;
            opaque(v, v, v)
        } else {
            opaque(0.9, 0.9, 0.9)
        }
    });
    let base = Settings {
        colors: 2,
        denoise: 0.0,
        edge_smooth: 0.0,
        keep_lines: 0.0,
        ..fixed()
    };
    let flat = render(
        Settings {
            gradient: 0.0,
            ..base
        },
        &img,
    );
    let grad = render(base, &img);
    let row = |o: &Image, x: usize| o.pixels[10 * 64 + x][0];
    assert_eq!(row(&flat, 2), row(&flat, 29), "flat fill is constant");
    assert!(
        row(&grad, 29) - row(&grad, 2) > 0.02,
        "gradient follows the ramp"
    );
    assert_eq!(row(&grad, 40), row(&grad, 60), "flat region stays flat");
    assert!(error_to(&grad, &img) < error_to(&flat, &img));
    let again = render(base, &img);
    assert_eq!(grad.pixels, again.pixels, "deterministic");
}

#[test]
fn edge_snap_follows_an_anti_aliased_disc_and_leaves_no_gap() {
    // A disc with exact area coverage per pixel (8x8 samples).
    let img = build(64, 64, |x, y| {
        let mut inside = 0;
        for j in 0..8 {
            for i in 0..8 {
                let (px, py) = (
                    x as f64 + (i as f64 + 0.5) / 8.0,
                    y as f64 + (j as f64 + 0.5) / 8.0,
                );
                if (px - 31.3).powi(2) + (py - 32.6).powi(2) < 20.4f64.powi(2) {
                    inside += 1;
                }
            }
        }
        let f = inside as f32 / 64.0;
        opaque(0.9 - 0.7 * f, 0.85 - 0.6 * f, 0.8 - 0.3 * f)
    });
    let base = Settings {
        colors: 2,
        denoise: 0.0,
        edge_smooth: 0.0,
        keep_lines: 0.0,
        gradient: 0.0,
        ..fixed()
    };
    let plain = render(
        Settings {
            edge_snap: 0.0,
            ..base
        },
        &img,
    );
    let snapped = render(
        Settings {
            edge_snap: 0.5,
            ..base
        },
        &img,
    );
    assert!(snapped.pixels.iter().all(|p| p[3] > 0.999), "no gap");
    assert!(
        error_to(&snapped, &img) < error_to(&plain, &img),
        "{} {}",
        error_to(&snapped, &img),
        error_to(&plain, &img)
    );
    assert_eq!(
        snapped.pixels,
        render(
            Settings {
                edge_snap: 0.5,
                ..base
            },
            &img
        )
        .pixels
    );
}

#[test]
fn the_edge_between_two_regions_is_not_a_line() {
    // Light left half, dark right half: nothing here is a thin line.
    let img = build(64, 64, |x, _| {
        if x < 32 {
            opaque(0.9, 0.9, 0.9)
        } else {
            opaque(0.2, 0.2, 0.2)
        }
    });
    let s = Settings {
        keep_lines: 15.0,
        min_width: 4.0,
        ..two(2)
    };
    assert_eq!(vectorize(&s, &img).regions.len(), 2);
}

#[test]
fn a_disc_is_a_handful_of_curves_that_follow_it() {
    let img = disc_image();
    let s = two(2);
    let scene = vectorize(&s, &img);
    let out = draw(&s, &img, &scene);
    // The disc is traced with few anchors, not one per pixel step.
    let disc = scene.regions.iter().map(|r| r.path.len()).min().unwrap();
    assert!(disc <= 16, "{disc} anchors for a disc");
    // And the curves stay within a pixel of the staircase.
    let wrong = out
        .pixels
        .iter()
        .zip(&img.pixels)
        .filter(|(a, b)| (a[2] - b[2]).abs() > 0.5)
        .count();
    assert!(wrong < 60, "{wrong} pixels differ from the disc");
}

#[test]
fn close_junctions_are_drawn_as_one() {
    // Four regions meet at two junctions 3 px apart (the split is at y = 30
    // on the left and y = 33 on the right).
    let img = build(64, 64, |x, y| {
        let split = if x < 32 { 30 } else { 33 };
        match (x < 32, y < split) {
            (true, true) => opaque(1.0, 0.0, 0.0),
            (true, false) => opaque(0.0, 1.0, 0.0),
            (false, true) => opaque(0.0, 0.0, 1.0),
            (false, false) => opaque(1.0, 1.0, 0.0),
        }
    });
    let scene = vectorize(&two(4), &img);
    let mut near: Vec<[f64; 2]> = Vec::new();
    for r in &scene.regions {
        for a in &r.path {
            let close = (a.p[0] - 32.0).abs() < 6.0 && (a.p[1] - 31.5).abs() < 6.0;
            if close && !near.contains(&a.p) {
                near.push(a.p);
            }
        }
    }
    assert_eq!(near.len(), 1, "{near:?}");
    // The regions still tile the picture.
    assert_eq!(uncovered(&img, &two(4)), 0);
}

#[test]
fn denoise_smooths_grain_but_keeps_the_edge() {
    // Two flat areas with a fixed pseudo-random grain (+-0.06) on top.
    let grain = |x: usize, y: usize| ((x * 7 + y * 13 + x * y) % 11) as f32 / 11.0 * 0.12 - 0.06;
    let img = build(64, 64, |x, y| {
        let g = grain(x, y);
        if x < 32 {
            opaque(0.8 + g, 0.3 + g, 0.2)
        } else {
            opaque(0.2, 0.3 + g, 0.8 + g)
        }
    });
    let out = denoise::bilateral(&img, 3, 1);
    // Away from the edge the grain is mostly gone (it was up to 0.06).
    let worst = (8..56)
        .flat_map(|y| (0..64).map(move |x| (x, y)))
        .filter(|&(x, _)| !(26..38).contains(&x))
        .map(|(x, y)| {
            let want = if x < 32 { 0.8 } else { 0.2 };
            (out.pixels[y * 64 + x][0] - want).abs()
        })
        .fold(0.0, f32::max);
    assert!(worst < 0.03, "grain left: {worst}");
    // The edge has not moved or blurred: the pixels next to it keep their side.
    for y in [5, 30, 58] {
        assert!(out.pixels[y * 64 + 31][0] > 0.7, "left of the edge is red");
        assert!(
            out.pixels[y * 64 + 32][0] < 0.3,
            "right of the edge is blue"
        );
    }
    // Radius 0 and transparent pixels are left alone.
    assert_eq!(denoise::bilateral(&img, 0, 1).pixels, img.pixels);
    let clear = build(8, 8, |_, _| [0.5, 0.5, 0.5, 0.0]);
    assert_eq!(denoise::bilateral(&clear, 2, 1).pixels, clear.pixels);
    // The thread count does not matter.
    assert_eq!(denoise::bilateral(&img, 3, 4).pixels, out.pixels);
}

#[test]
fn size_settings_shrink_on_layers_smaller_than_1080p() {
    assert_eq!(size_factor(1920.0, 1080.0), 1.0);
    assert_eq!(size_factor(3840.0, 2160.0), 1.0);
    assert_eq!(size_factor(0.0, 0.0), 1.0);
    // 1/6 of the width and height: the square root of 1/6.
    assert!((size_factor(320.0, 180.0) - (1.0f32 / 6.0).sqrt()).abs() < 1e-6);
    assert!(
        size_factor(960.0, 540.0) < 1.0 && size_factor(960.0, 540.0) > size_factor(320.0, 180.0)
    );
}

#[test]
fn a_small_layer_keeps_a_region_that_fixed_pixels_would_merge() {
    // A 3x3 square on a 64x64 layer: smaller than Min Region 4 px, but larger
    // once the size settings shrink with the layer.
    let img = build(64, 64, |x, y| {
        if (30..33).contains(&x) && (30..33).contains(&y) {
            opaque(1.0, 0.0, 0.0)
        } else {
            opaque(0.0, 0.0, 1.0)
        }
    });
    let s = |scale| Settings {
        colors: 2,
        denoise: 0.0,
        scale_to_size: scale,
        ..Settings::default()
    };
    assert!(render(s(false), &img).pixels[31 * 64 + 31][0] < 0.5);
    assert!(render(s(true), &img).pixels[31 * 64 + 31][0] > 0.5);
}

#[test]
fn thin_bright_lines_become_strokes_as_dark_ones_do() {
    // A grey page with a 2 px white line and a 2 px black line.
    let img = build(64, 64, |_, y| match y {
        20..=21 => opaque(1.0, 1.0, 1.0),
        40..=41 => opaque(0.0, 0.0, 0.0),
        _ => opaque(0.5, 0.5, 0.5),
    });
    let s = |keep_lines| Settings {
        keep_lines,
        min_region: 0.0,
        min_width: 4.0,
        ..two(3)
    };
    let out = render(s(15.0), &img);
    let row = |y: usize| out.pixels[y * 64 + 32][0];
    assert!(
        row(20) > 0.9 && row(21) > 0.7,
        "white line kept: {} {}",
        row(20),
        row(21)
    );
    assert!(
        row(40) < 0.1 && row(41) < 0.3,
        "black line kept: {} {}",
        row(40),
        row(41)
    );
    for y in [17, 24, 30, 37, 44] {
        assert!((row(y) - 0.5).abs() < 0.05, "page at {y}: {}", row(y));
    }
    // Off: both are merged away.
    let off = render(s(0.0), &img);
    assert!((off.pixels[20 * 64 + 32][0] - 0.5).abs() < 0.05);
    assert!((off.pixels[40 * 64 + 32][0] - 0.5).abs() < 0.05);
    // Two stroke outlines (filled by winding sign), one per line.
    let scene = vectorize(&s(15.0), &img);
    assert_eq!(scene.regions.iter().filter(|r| r.positive).count(), 2);
}
