//! Clamped-edge Sobel gradients on a row-major scalar plane.

/// Return the raw Sobel gradient at `(x, y)`, with each coordinate clamped to
/// the plane bounds. Keep the source grouping and evaluation order verbatim.
pub fn gradient_clamped(
    plane: &[f32],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
) -> [f32; 2] {
    assert!(width > 0 && height > 0 && x < width && y < height);
    assert!(plane.len() >= width * height);
    let xm = x.saturating_sub(1);
    let xp = (x + 1).min(width - 1);
    let ym = y.saturating_sub(1);
    let yp = (y + 1).min(height - 1);
    let a = plane[ym * width + xm];
    let b = plane[ym * width + x];
    let c = plane[ym * width + xp];
    let d = plane[y * width + xm];
    let e = plane[y * width + xp];
    let f = plane[yp * width + xm];
    let g = plane[yp * width + x];
    let h = plane[yp * width + xp];
    let gx = (c + 2.0f32 * e + h) - (a + 2.0f32 * d + f);
    let gy = (f + 2.0f32 * g + h) - (a + 2.0f32 * b + c);
    [gx, gy]
}

/// Return the magnitude of [`gradient_clamped`].
pub fn magnitude(plane: &[f32], width: usize, height: usize, x: usize, y: usize) -> f32 {
    let [gx, gy] = gradient_clamped(plane, width, height, x, y);
    (gx * gx + gy * gy).sqrt()
}
