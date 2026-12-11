//! Linear colour mapping of a 2-D aggregate to RGBA bytes, as datashader's
//! `shade(how="linear")` with a matplotlib colormap computes it.

/// A matplotlib colormap as bytes, plus colours for finite values outside the span.
pub struct Palette<'a> {
    /// `N + 3` rows: the `N` colours, then under, over and bad, as matplotlib's
    /// `(cmap._lut * 255).astype(np.uint8)`.
    pub lut: &'a [[u8; 4]],
    /// Replaces the colour of finite values below the span.
    pub under: Option<[u8; 4]>,
    /// Replaces the colour of finite values above the span.
    pub over: Option<[u8; 4]>,
}

/// An aggregate element type; the clip and the span comparisons run in it.
pub trait Sample: Copy + PartialOrd + std::ops::Sub<Output = Self> + Into<f64> {
    fn from_f64(v: f64) -> Self;
    fn is_nan(self) -> bool;
    fn is_finite(self) -> bool;
}

impl Sample for f32 {
    #[allow(clippy::cast_possible_truncation)]
    fn from_f64(v: f64) -> Self {
        v as f32
    }
    fn is_nan(self) -> bool {
        f32::is_nan(self)
    }
    fn is_finite(self) -> bool {
        f32::is_finite(self)
    }
}

impl Sample for f64 {
    fn from_f64(v: f64) -> Self {
        v
    }
    fn is_nan(self) -> bool {
        f64::is_nan(self)
    }
    fn is_finite(self) -> bool {
        f64::is_finite(self)
    }
}

struct Span<T> {
    lo: T,
    hi: T,
    width: f64,
}

impl Palette<'_> {
    fn colors(&self) -> usize {
        self.lut.len() - 3
    }

    #[allow(clippy::float_cmp)]
    fn pixel<T: Sample>(&self, x: T, span: &Span<T>) -> [u8; 4] {
        let n = self.colors();
        if x.is_nan() {
            let [r, g, b, _] = self.lut[n + 2];
            return [r, g, b, 0];
        }
        if x.is_finite() {
            if let Some(c) = self.over.filter(|_| x > span.hi) {
                return c;
            }
            if let Some(c) = self.under.filter(|_| x < span.lo) {
                return c;
            }
        }
        // numpy's clip, written out so signed zeros pick the same side.
        let clipped = if x > span.lo { x } else { span.lo };
        let clipped = if clipped < span.hi { clipped } else { span.hi };
        // The offset subtracts in the aggregate's dtype, the division in float64.
        let scaled = (clipped - span.lo).into() / span.width;
        let mut xa = scaled * n as f64;
        if xa == n as f64 {
            xa = (n - 1) as f64;
        }
        let index = if xa.is_nan() {
            n + 2
        } else if xa < 0.0 {
            n
        } else if xa >= n as f64 {
            n + 1
        } else {
            xa as usize
        };
        let mut rgba = self.lut[index];
        rgba[3] = if scaled.is_nan() { 0 } else { 255 };
        rgba
    }
}

/// RGBA bytes, `values.len() * 4` long, for a row-major aggregate `ncols` wide.
///
/// Values clip into `span`, map linearly onto the colormap with matplotlib's
/// index arithmetic, and are opaque unless NaN. Finite values outside the span
/// take `palette.under` / `palette.over` when given. An all-NaN aggregate is
/// all zeros. With `flip`, the last input row is the first output row.
///
/// # Panics
///
/// If `palette.lut` has fewer than four rows or `ncols` does not divide
/// `values.len()`.
#[must_use]
pub fn shade_linear<T: Sample>(
    values: &[T],
    ncols: usize,
    palette: &Palette<'_>,
    span: (f64, f64),
    flip: bool,
) -> Vec<u8> {
    assert!(palette.lut.len() >= 4, "the lut needs at least one colour");
    let mut out = vec![0u8; values.len() * 4];
    if values.is_empty() {
        return out;
    }
    assert!(
        values.len().is_multiple_of(ncols),
        "ncols must divide values.len()"
    );
    let span = Span {
        lo: T::from_f64(span.0),
        hi: T::from_f64(span.1),
        width: span.1 - span.0,
    };
    let nrows = values.len() / ncols;
    let mut any = false;
    for (r, out_row) in out.chunks_exact_mut(ncols * 4).enumerate() {
        let src = if flip { nrows - 1 - r } else { r };
        let row = &values[src * ncols..(src + 1) * ncols];
        for (&x, px) in row.iter().zip(out_row.as_chunks_mut::<4>().0) {
            any |= !x.is_nan();
            *px = palette.pixel(x, &span);
        }
    }
    if !any {
        out.fill(0);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{shade_linear, Palette};

    const LUT: [[u8; 4]; 7] = [
        [10, 0, 0, 255],
        [20, 0, 0, 255],
        [30, 0, 0, 255],
        [40, 0, 0, 255],
        [1, 1, 1, 9],
        [2, 2, 2, 9],
        [3, 3, 3, 9],
    ];

    fn shade(values: &[f64], under: Option<[u8; 4]>, over: Option<[u8; 4]>) -> Vec<[u8; 4]> {
        let palette = Palette {
            lut: &LUT,
            under,
            over,
        };
        shade_linear(values, values.len(), &palette, (0.0, 1.0), false)
            .as_chunks::<4>()
            .0
            .to_vec()
    }

    #[test]
    fn maps_bins_and_clips_the_span_edges() {
        let px = shade(&[-1.0, 0.0, 0.3, 0.5, 0.99, 1.0, 2.0], None, None);
        let red: Vec<u8> = px.iter().map(|p| p[0]).collect();
        assert_eq!(red, [10, 10, 20, 30, 40, 40, 40]);
        assert!(px.iter().all(|p| p[3] == 255));
    }

    #[test]
    fn nan_takes_the_bad_colour_transparent() {
        assert_eq!(shade(&[f64::NAN, 0.5], None, None)[0], [3, 3, 3, 0]);
    }

    #[test]
    fn all_nan_is_zero() {
        assert_eq!(shade(&[f64::NAN; 3], None, None), vec![[0; 4]; 3]);
    }

    #[test]
    fn finite_out_of_range_takes_under_and_over() {
        let (u, o) = ([7, 7, 7, 7], [8, 8, 8, 8]);
        let px = shade(
            &[-1.0, 2.0, f64::NEG_INFINITY, f64::INFINITY],
            Some(u),
            Some(o),
        );
        assert_eq!(px, [u, o, [10, 0, 0, 255], [40, 0, 0, 255]]);
    }

    #[test]
    fn zero_width_span_is_transparent_bad() {
        let palette = Palette {
            lut: &LUT,
            under: None,
            over: None,
        };
        let out = shade_linear(&[1.0f32, 1.0], 2, &palette, (1.0, 1.0), false);
        assert_eq!(out, [3, 3, 3, 0, 3, 3, 3, 0]);
    }

    #[test]
    fn flip_reverses_rows() {
        let palette = Palette {
            lut: &LUT,
            under: None,
            over: None,
        };
        let out = shade_linear(&[0.0f32, 0.9], 1, &palette, (0.0, 1.0), true);
        assert_eq!(out, [40, 0, 0, 255, 10, 0, 0, 255]);
    }
}
