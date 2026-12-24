//! 3 x 3 matrices. Inverses are computed at compile time (`const fn`), so a
//! space and its inverse always agree to rounding and the constants cannot
//! drift apart.

/// A row-major 3 x 3 matrix.
pub type Mat3 = [[f64; 3]; 3];

/// `m v`.
#[inline]
pub fn mul(m: &Mat3, v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// `a b`.
pub const fn product(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut out = [[0.0; 3]; 3];
    let mut r = 0;
    while r < 3 {
        let mut c = 0;
        while c < 3 {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
            c += 1;
        }
        r += 1;
    }
    out
}

/// The inverse (adjugate / determinant). Panics at compile time for a
/// singular matrix.
pub const fn inverse(m: &Mat3) -> Mat3 {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = m[1][2] * m[2][0] - m[1][0] * m[2][2];
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    assert!(det != 0.0, "singular matrix");
    let d = 1.0 / det;
    [
        [
            c00 * d,
            (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * d,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * d,
        ],
        [
            c01 * d,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * d,
            (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * d,
        ],
        [
            c02 * d,
            (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * d,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * d,
        ],
    ]
}

/// Scales every entry.
pub const fn scaled(m: &Mat3, k: f64) -> Mat3 {
    let mut out = *m;
    let mut r = 0;
    while r < 3 {
        let mut c = 0;
        while c < 3 {
            out[r][c] *= k;
            c += 1;
        }
        r += 1;
    }
    out
}

/// Rows `Y`, `(B - Y) / (2 (1 - kb))`, `(R - Y) / (2 (1 - kr))`: luma and
/// colour differences for the luma weights `kr`, `kb` (YCbCr; YUV and YDbDr
/// with other scales via `cb_max`, `cr_max`: the largest |Cb|, |Cr|).
pub const fn luma_chroma(kr: f64, kb: f64, cb_max: f64, cr_max: f64) -> Mat3 {
    let kg = 1.0 - kr - kb;
    let cb = cb_max / (1.0 - kb);
    let cr = cr_max / (1.0 - kr);
    [
        [kr, kg, kb],
        [-kr * cb, -kg * cb, (1.0 - kb) * cb],
        [(1.0 - kr) * cr, -kg * cr, -kb * cr],
    ]
}

#[cfg(test)]
#[allow(clippy::needless_range_loop)]
mod tests {
    use super::*;

    #[test]
    fn inverse_times_matrix_is_identity() {
        let m = [[2.0, 1.0, 0.5], [-1.0, 3.0, 0.25], [0.1, 0.2, 4.0]];
        let p = product(&inverse(&m), &m);
        for r in 0..3 {
            for c in 0..3 {
                let want = if r == c { 1.0 } else { 0.0 };
                assert!((p[r][c] - want).abs() < 1e-15);
            }
        }
    }

    #[test]
    fn ycbcr_rows() {
        let m = luma_chroma(0.2126, 0.0722, 0.5, 0.5);
        let white = mul(&m, [1.0; 3]);
        assert!((white[0] - 1.0).abs() < 1e-15 && white[1].abs() < 1e-15 && white[2].abs() < 1e-15);
        assert!((mul(&m, [0.0, 0.0, 1.0])[1] - 0.5).abs() < 1e-15);
        assert!((mul(&m, [1.0, 0.0, 0.0])[2] - 0.5).abs() < 1e-15);
    }
}
