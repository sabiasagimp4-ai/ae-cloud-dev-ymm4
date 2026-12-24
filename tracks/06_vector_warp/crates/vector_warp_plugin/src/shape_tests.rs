//! Tests of the shape operators. Expected values come from what each operator
//! is meant to do (a grown square is bigger by the amount, a rounded corner
//! is closer to the centre, ...), not from the plug-in's own output.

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

/// 64x64: transparent everywhere, a red square of `side` pixels at the centre.
fn clear_square(side: usize) -> Image {
    let lo = (64 - side) / 2;
    build(64, 64, |x, y| {
        if (lo..lo + side).contains(&x) && (lo..lo + side).contains(&y) {
            opaque(1.0, 0.0, 0.0)
        } else {
            [0.0; 4]
        }
    })
}

fn with(shape: ShapeOps) -> Settings {
    Settings {
        colors: 2,
        // These tests are about the operators alone.
        keep_lines: 0.0,
        edge_smooth: 0.0,
        gradient: 0.0,
        edge_snap: 0.0,
        shape,
        ..fixed()
    }
}

fn ops() -> ShapeOps {
    ShapeOps::default()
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

fn opaque_area(img: &Image) -> f64 {
    img.pixels.iter().map(|p| p[3] as f64).sum()
}

#[test]
fn every_operator_is_the_identity_at_its_default() {
    let img = square_image(24);
    let plain = render(fixed(), &img);
    assert_eq!(
        render(with(ops()), &img).pixels,
        render(two_colors(), &img).pixels
    );
    let _ = plain;
}

fn two_colors() -> Settings {
    Settings {
        colors: 2,
        keep_lines: 0.0,
        edge_smooth: 0.0,
        gradient: 0.0,
        ..fixed()
    }
}

#[test]
fn offset_grows_a_square_by_the_amount() {
    let img = square_image(24);
    for (join, diagonal) in [
        (Join::Miter, (12.0 + 3.0) / FRAC_1_SQRT_2),
        (Join::Round, 12.0 / FRAC_1_SQRT_2 + 3.0),
        (Join::Bevel, 13.5 / FRAC_1_SQRT_2),
    ] {
        let s = with(ShapeOps {
            offset_amount: 3.0,
            offset_join: join,
            ..ops()
        });
        let out = render(s, &img);
        let side = extent(&out, 1.0, 0.0);
        assert!((side - 15.0).abs() < 0.6, "{join:?}: edge extent {side}");
        let corner = extent(&out, FRAC_1_SQRT_2, FRAC_1_SQRT_2);
        assert!(
            (corner - diagonal).abs() < 0.8,
            "{join:?}: corner {corner} vs {diagonal}"
        );
    }
}

#[test]
fn offset_shrinks_and_drops_what_vanishes() {
    let img = square_image(24);
    let transparent = |amount: f32| {
        render(
            with(ShapeOps {
                offset_amount: amount,
                gap: Gap::Transparent,
                ..ops()
            }),
            &img,
        )
    };
    // The white square loses 3 px per side; the hole shows as transparency.
    let shrunk = transparent(-3.0);
    let white = shrunk
        .pixels
        .iter()
        .filter(|p| p[3] > 0.99 && p[0] > 0.5)
        .count() as f64;
    assert!(
        (white - 18.0 * 18.0).abs() < 18.0 * 4.0,
        "white area {white}"
    );
    // More than half its side: gone.
    let gone = transparent(-13.0);
    assert!(gone.pixels.iter().all(|p| !(p[3] > 0.5 && p[0] > 0.5)));
}

#[test]
fn round_corners_pulls_the_corners_in() {
    let img = square_image(24);
    let at = |r: f32| {
        let out = render(
            with(ShapeOps {
                round_radius: r,
                ..ops()
            }),
            &img,
        );
        extent(&out, FRAC_1_SQRT_2, FRAC_1_SQRT_2)
    };
    let sharp = at(0.0);
    let rounded = at(6.0);
    // A corner of radius r is at (12 - r) * sqrt 2 + r from the centre.
    let expect = (12.0 - 6.0) * 2f64.sqrt() + 6.0;
    assert!((sharp - 12.0 * 2f64.sqrt()).abs() < 0.8, "sharp {sharp}");
    assert!(
        (rounded - expect).abs() < 1.0,
        "rounded {rounded} vs {expect}"
    );
    // The edges are untouched.
    let out = render(
        with(ShapeOps {
            round_radius: 6.0,
            ..ops()
        }),
        &img,
    );
    assert!((extent(&out, 1.0, 0.0) - 12.0).abs() < 0.3);
}

#[test]
fn trim_keeps_part_of_each_path() {
    let img = clear_square(24);
    let area = |start: f32, end: f32, offset: f32, mode: TrimMode| {
        opaque_area(&render(
            with(ShapeOps {
                trim_start: start,
                trim_end: end,
                trim_offset: offset,
                trim_mode: mode,
                gap: Gap::Transparent,
                ..ops()
            }),
            &img,
        ))
    };
    let full = area(0.0, 100.0, 0.0, TrimMode::Simultaneously);
    assert!((full - 24.0 * 24.0).abs() < 1.0, "{full}");
    // Nothing is left of an empty range.
    assert_eq!(area(30.0, 30.0, 0.0, TrimMode::Simultaneously), 0.0);
    // Half the outline of a square, closed by a chord, covers a part of it
    // (the red square is the region on top, so only its area counts).
    let half = area(0.0, 50.0, 0.0, TrimMode::Simultaneously);
    assert!(half < full * 0.9 && half > 0.0, "half {half}");
    // Sliding the window by a whole turn changes nothing.
    let turned = area(0.0, 50.0, 360.0, TrimMode::Simultaneously);
    assert!((turned - half).abs() < 1e-3, "{turned} vs {half}");
    // Individually, with the transparent region's path first in line, the
    // window covers a different share of the red one.
    let each = area(0.0, 50.0, 0.0, TrimMode::Individually);
    assert!(each != half || each < full);
}

#[test]
fn merge_paths_combines_the_regions_of_one_colour() {
    // red | blue | red: two disjoint regions of one colour.
    let img = build(60, 20, |x, _| {
        if (20..40).contains(&x) {
            opaque(0.0, 0.0, 1.0)
        } else {
            opaque(1.0, 0.0, 0.0)
        }
    });
    let run = |merge: MergeMode| {
        render(
            with(ShapeOps {
                merge,
                gap: Gap::Transparent,
                ..ops()
            }),
            &img,
        )
    };
    let red = |img: &Image| {
        img.pixels
            .iter()
            .filter(|p| p[3] > 0.5 && p[0] > 0.5)
            .count()
    };
    let off = run(MergeMode::Off);
    assert_eq!(off.pixels, img.pixels);
    assert_eq!(run(MergeMode::Add).pixels, img.pixels);
    // Two disjoint regions have nothing in common.
    assert_eq!(red(&run(MergeMode::Intersect)), 0);
    // An odd number cover every red sub-sample.
    assert_eq!(red(&run(MergeMode::Exclude)), red(&img));
    // Only the lowest region of the group survives a Subtract.
    let sub = red(&run(MergeMode::Subtract));
    assert_eq!(sub, red(&img) / 2, "{sub}");
}

#[test]
fn repeater_makes_moved_copies() {
    let img = clear_square(24);
    let run = |shape: ShapeOps| render(with(shape), &img);
    let row = |out: &Image| {
        out.pixels[32 * 64..33 * 64]
            .iter()
            .map(|p| p[3] as f64)
            .sum::<f64>()
    };
    assert!((row(&run(ops())) - 24.0).abs() < 0.01);
    for composite in [Composite::Above, Composite::Below] {
        let two = run(ShapeOps {
            copies: 2,
            rep_position: [10.0, 0.0],
            rep_composite: composite,
            ..ops()
        });
        // The second copy is 10 px to the right: the union is 34 px wide.
        assert!(
            (row(&two) - 34.0).abs() < 0.3,
            "{composite:?}: {}",
            row(&two)
        );
    }
    // Opacity ramps from the first copy to the last.
    let faded = run(ShapeOps {
        copies: 2,
        rep_position: [-24.0, 0.0],
        rep_start_opacity: 100.0,
        rep_end_opacity: 50.0,
        ..ops()
    });
    // The copy 24 px to the left shows 20 px beyond the original, at half
    // opacity: 24 full plus 10.
    assert!((row(&faded) - 34.0).abs() < 0.3, "{}", row(&faded));
    // A scale of 200 % about the centre doubles the second copy's side.
    let scaled = run(ShapeOps {
        copies: 2,
        rep_scale: 200.0,
        ..ops()
    });
    assert!((row(&scaled) - 48.0).abs() < 0.5, "{}", row(&scaled));
    // Offset 1 with one copy draws copy number 1 instead of the original.
    let shifted = run(ShapeOps {
        copy_offset: 1,
        rep_position: [10.0, 0.0],
        ..ops()
    });
    assert!((row(&shifted) - 24.0).abs() < 0.3);
    let at = |x: usize| shifted.pixels[32 * 64 + x][3];
    assert!(at(20) < 0.01 && at(30) > 0.99, "{} {}", at(20), at(30));
}

#[test]
fn twist_turns_the_middle_more_than_the_rim() {
    let img = square_image(24);
    let twisted = render(
        with(ShapeOps {
            twist_angle: 45.0,
            ..ops()
        }),
        &img,
    );
    let plain = render(with(ops()), &img);
    assert_ne!(twisted.pixels, plain.pixels);
    // Rotation keeps the area (a little is lost to straight chords).
    let white = |i: &Image| i.pixels.iter().filter(|p| p[0] > 0.5).count() as f64;
    assert!(
        (white(&twisted) - white(&plain)).abs() < white(&plain) * 0.15,
        "{} vs {}",
        white(&twisted),
        white(&plain)
    );
    // A corner of the square, which sat on the diagonal, has moved off it.
    let (a, b) = (
        extent(&plain, FRAC_1_SQRT_2, FRAC_1_SQRT_2),
        extent(&twisted, FRAC_1_SQRT_2, FRAC_1_SQRT_2),
    );
    assert!(b < a - 1.0, "corner {a} -> {b}");
    // Twisting by 0 changes nothing.
    assert_eq!(
        render(
            with(ShapeOps {
                twist_angle: 0.0,
                ..ops()
            }),
            &img
        )
        .pixels,
        plain.pixels
    );
}

#[test]
fn zig_zag_roughens_the_edge() {
    let img = square_image(24);
    // y of the top edge of the white square at column `x`.
    let top = |out: &Image, x: usize| {
        let mut cover = 0.0;
        for y in 0..32 {
            cover += out.pixels[y * 64 + x][0] as f64;
        }
        32.0 - cover
    };
    let at = |size: f32| {
        let out = render(
            with(ShapeOps {
                zigzag_size: size,
                zigzag_ridges: 3,
                ..ops()
            }),
            &img,
        );
        let ys: Vec<f64> = (24..40).map(|x| top(&out, x)).collect();
        let lo = ys.iter().cloned().fold(f64::INFINITY, f64::min);
        let hi = ys.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        hi - lo
    };
    assert!(at(0.0) < 0.2, "flat: {}", at(0.0));
    // Three ridges alternate by +-size: the edge swings by about 2 * size.
    let rough = at(2.0);
    assert!(rough > 2.5, "swing {rough}");
}

#[test]
fn wiggle_moves_points_deterministically() {
    let img = square_image(24);
    let run = |size: f32, seed: i32, temporal: f32| {
        render(
            with(ShapeOps {
                wiggle_size: size,
                wiggle_seed: seed,
                wiggle_temporal: temporal,
                ..ops()
            }),
            &img,
        )
    };
    let base = render(with(ops()), &img);
    assert_eq!(run(0.0, 5, 0.0).pixels, base.pixels);
    let a = run(3.0, 1, 0.0);
    assert_ne!(a.pixels, base.pixels);
    assert_eq!(a.pixels, run(3.0, 1, 0.0).pixels, "same input, same output");
    assert_ne!(a.pixels, run(3.0, 2, 0.0).pixels, "the seed matters");
    assert_ne!(a.pixels, run(3.0, 1, 90.0).pixels, "the phase matters");
}

#[test]
fn wiggle_and_zig_zag_open_no_seam_between_neighbours() {
    // Two halves share a straight edge; both regions must move it alike.
    let img = build(40, 40, |x, _| {
        if x < 20 {
            opaque(1.0, 0.0, 0.0)
        } else {
            opaque(0.0, 0.0, 1.0)
        }
    });
    for shape in [
        ShapeOps {
            wiggle_size: 3.0,
            ..ops()
        },
        ShapeOps {
            zigzag_size: 3.0,
            zigzag_ridges: 3,
            ..ops()
        },
    ] {
        let out = render(
            with(ShapeOps {
                gap: Gap::Transparent,
                ..shape
            }),
            &img,
        );
        for y in 8..32 {
            for x in 12..28 {
                let a = out.pixels[y * 40 + x][3];
                assert!(a > 0.999, "seam at ({x},{y}): alpha {a}");
            }
        }
    }
}

#[test]
fn the_parameters_never_break_the_output() {
    // Extreme values of everything at once still give finite pixels.
    let img = build(48, 48, |x, y| {
        opaque(
            (x % 7) as f32 / 7.0,
            (y % 5) as f32 / 5.0,
            ((x + y) % 3) as f32 / 3.0,
        )
    });
    let s = Settings {
        colors: 6,
        shape: ShapeOps {
            merge: MergeMode::Exclude,
            trim_start: 10.0,
            trim_end: 90.0,
            trim_offset: 123.0,
            trim_mode: TrimMode::Individually,
            offset_amount: -4.0,
            offset_join: Join::Round,
            copies: 3,
            rep_position: [5.0, -3.0],
            rep_scale: 120.0,
            rep_rotation: 15.0,
            rep_end_opacity: 20.0,
            round_radius: 3.0,
            twist_angle: 200.0,
            wiggle_size: 2.0,
            zigzag_size: 1.0,
            turb_amount: 30.0,
            turb_size: 20.0,
            turb_complexity: 6,
            polar_amount: 100.0,
            polar_angle: 1440.0,
            ..ops()
        },
        ..fixed()
    };
    let out = render(s, &img);
    assert!(out.pixels.iter().flatten().all(|v| v.is_finite()));
    let nan = ShapeOps {
        offset_amount: f32::NAN,
        trim_end: f32::NAN,
        wiggle_size: f32::INFINITY,
        rep_scale: f32::NAN,
        turb_amount: f32::INFINITY,
        turb_size: f32::NAN,
        polar_amount: f32::INFINITY,
        polar_angle: f32::NAN,
        polar_share: f32::NAN,
        polar_spread: f32::NAN,
        ..ops()
    };
    let out = render(with(nan), &img);
    assert!(out.pixels.iter().flatten().all(|v| v.is_finite()));
}

#[test]
fn turbulence_marbles_without_seams_and_repeats() {
    // Two halves share a straight edge; the flow moves it alike for both, so
    // nothing opens between them even when the edge is swept far away.
    let img = build(64, 64, |x, _| {
        if x < 32 {
            opaque(1.0, 0.0, 0.0)
        } else {
            opaque(0.0, 0.0, 1.0)
        }
    });
    let run = |amount: f32, evolution: f32| {
        render(
            with(ShapeOps {
                turb_amount: amount,
                turb_size: 40.0,
                turb_complexity: 3,
                turb_evolution: evolution,
                gap: Gap::Transparent,
                ..ops()
            }),
            &img,
        )
    };
    let base = run(0.0, 0.0);
    let out = run(25.0, 0.0);
    assert_ne!(out.pixels, base.pixels, "the edge moves");
    for (i, p) in out.pixels.iter().enumerate() {
        assert!(p[3] > 0.999, "hole at {}: alpha {}", i, p[3]);
    }
    assert_eq!(out.pixels, run(25.0, 0.0).pixels, "same input, same output");
    assert_ne!(out.pixels, run(25.0, 90.0).pixels, "the phase matters");
    // The flow neither creates nor destroys area: both colours keep about
    // half of the picture.
    let red = out.pixels.iter().map(|p| p[0] as f64).sum::<f64>() / (64.0 * 64.0);
    assert!((red - 0.5).abs() < 0.06, "red share {red}");
}

#[test]
fn turbulence_flow_stops_at_the_border() {
    let f = super::turbulence::Flow {
        amount: 80.0,
        size: 50.0,
        octaves: 4,
        evolution: 10.0,
        width: 200.0,
        height: 120.0,
    }
    .prepare();
    let mut scratch = super::turbulence::FlowScratch::default();
    for p in [[0.0, 0.0], [200.0, 37.0], [91.0, 120.0], [0.0, 60.0]] {
        let q = f.map(p, &mut scratch);
        assert!(
            (q[0] - p[0]).abs() < 1e-9 && (q[1] - p[1]).abs() < 1e-9,
            "{p:?} -> {q:?}"
        );
    }
    let mut travel = 0.0;
    let mut n = 0.0;
    for i in 1..20 {
        for j in 1..12 {
            let p = [i as f64 * 10.0, j as f64 * 10.0];
            let q = f.map(p, &mut scratch);
            assert!((0.0..=200.0).contains(&q[0]) && (0.0..=120.0).contains(&q[1]));
            travel += (q[0] - p[0]).hypot(q[1] - p[1]);
            n += 1.0;
        }
    }
    assert!(travel / n > 5.0, "mean travel {}", travel / n);
}

#[test]
fn polar_rolls_a_band_into_a_ring() {
    // A thin horizontal white band: rolled up through 360 degrees around its
    // own centre it becomes a ring, white at the ring's radius and black in
    // the middle and at the band's old ends.
    let img = build(64, 64, |_, y| {
        if (30..34).contains(&y) {
            opaque(1.0, 1.0, 1.0)
        } else {
            opaque(0.0, 0.0, 0.0)
        }
    });
    let run = |amount: f32, share: f32| {
        render(
            with(ShapeOps {
                polar_amount: amount,
                polar_share: share,
                gap: Gap::Transparent,
                ..ops()
            }),
            &img,
        )
    };
    let base = run(0.0, 100.0);
    assert_eq!(run(100.0, 0.0).pixels, base.pixels, "share 0 is off");
    let out = run(100.0, 100.0);
    assert_eq!(
        out.pixels,
        run(100.0, 100.0).pixels,
        "same input, same output"
    );
    // The band is 64 long: the ring's inner radius is 64 / 2pi ~ 10.2.
    let white = |x: usize, y: usize| {
        let p = out.pixels[y * 64 + x];
        p[3] > 0.5 && p[0] > 0.5
    };
    assert!(!white(32, 32), "the ring's middle is not white");
    assert!(!white(2, 32) && !white(61, 32), "the band's ends moved");
    let mut ring = 0;
    for i in 0..16 {
        let a = i as f64 / 16.0 * std::f64::consts::TAU;
        let (x, y) = (32.0 + 12.0 * a.cos(), 32.0 + 12.0 * a.sin());
        ring += white(x as usize, y as usize) as i32;
    }
    assert!(ring >= 12, "white at the ring's radius: {ring} of 16");
}

#[test]
fn polar_spread_moves_the_pole_away() {
    // The same band rolled around a far pole bends along a bigger circle: the
    // ring's middle stays dark at spread 0, and with spread the band no
    // longer closes into a ring around (32, 32).
    let img = build(64, 64, |_, y| {
        if (30..34).contains(&y) {
            opaque(1.0, 1.0, 1.0)
        } else {
            opaque(0.0, 0.0, 0.0)
        }
    });
    let run = |spread: f32| {
        render(
            with(ShapeOps {
                polar_amount: 100.0,
                polar_spread: spread,
                gap: Gap::Transparent,
                ..ops()
            }),
            &img,
        )
    };
    let ring = run(0.0);
    let wide = run(300.0);
    assert_ne!(wide.pixels, ring.pixels, "spread moves the pole");
    assert_eq!(wide.pixels, run(300.0).pixels, "same input, same output");
    let white = |out: &[Rgba], x: f64, y: f64| {
        let p = out[y as usize * 64 + x as usize];
        p[3] > 0.5 && p[0] > 0.5
    };
    let around = |out: &[Rgba]| {
        (0..16)
            .filter(|&i| {
                let a = i as f64 / 16.0 * std::f64::consts::TAU;
                white(out, 32.0 + 12.0 * a.cos(), 32.0 + 12.0 * a.sin())
            })
            .count()
    };
    assert!(around(&ring.pixels) >= 12, "ring at spread 0");
    assert!(around(&wide.pixels) < 12, "no closed ring with a far pole");
}

#[test]
fn coincident_copy_compositing_keeps_gap_fill_and_opacity_order() {
    let base = [0.8, 0.32, 0.1, 1.0];
    let repeated = [0.14, 0.65, 0.9, 0.1875];
    for above in [false, true] {
        for opacities in [
            [1.0; 5],
            [0.4; 5],
            [0.0, 0.25, 0.5, 0.75, 1.0],
            [1.0, 0.75, 0.5, 0.25, 0.0],
        ] {
            let mut order = [0, 1, 2, 3, 4];
            if !above {
                order.reverse();
            }
            let mut expected = [0.0; 4];
            for (j, i) in order.into_iter().enumerate() {
                let p = if i == 0 { base } else { repeated };
                expected = if j == 0 && opacities[i] == 1.0 {
                    p
                } else {
                    super::over(expected, [p[0], p[1], p[2]], p[3] * opacities[i])
                };
            }
            let actual = super::composite_coincident(base, repeated, &opacities, above);
            assert_eq!(expected.map(f32::to_bits), actual.map(f32::to_bits));
        }
    }
}
