use crate::raster::{add, mean, Coord, BLOCK_ROWS, PARALLEL_MIN_CELLS};
use rayon::prelude::*;

/// Cell corners from 2-D cell centers, as datashader's `infer_interval_breaks_2d`.
/// numba runs `2 * c` and `0.25 * s` in float64 and stores the result in the coordinate dtype.
fn breaks<T: Coord>(c: &[T], m: usize, n: usize) -> Vec<T> {
    let at = |i: usize, j: usize| c[i * n + j];
    let twice_minus = |a: T, b: T| T::of(2.0 * a.into() - b.into());
    let quarter = |a: T, b: T, c: T, d: T| T::of(0.25 * (a + b + c + d).into());
    let w = n + 2;
    let mut padded = vec![T::of(0.0); (m + 2) * w];
    for i in 0..m {
        padded[(i + 1) * w] = twice_minus(at(i, 0), at(i, 1));
        padded[(i + 1) * w + 1] = at(i, 0);
        padded[(i + 1) * w + n] = at(i, n - 1);
        padded[(i + 1) * w + n + 1] = twice_minus(at(i, n - 1), at(i, n - 2));
    }
    for j in 0..n {
        padded[j + 1] = twice_minus(at(0, j), at(1, j));
        padded[w + j + 1] = at(0, j);
        padded[m * w + j + 1] = at(m - 1, j);
        padded[(m + 1) * w + j + 1] = twice_minus(at(m - 1, j), at(m - 2, j));
    }
    padded[0] = twice_minus(padded[1], padded[2]);
    padded[n + 1] = twice_minus(padded[n], padded[n - 1]);
    padded[(m + 1) * w] = twice_minus(padded[(m + 1) * w + 1], padded[(m + 1) * w + 2]);
    padded[(m + 1) * w + n + 1] = twice_minus(padded[(m + 1) * w + n], padded[(m + 1) * w + n - 1]);

    let p = |i: usize, j: usize| padded[i * w + j];
    let mut out = vec![T::of(0.0); (m + 1) * (n + 1)];
    for i in 1..m {
        for j in 1..n {
            out[i * (n + 1) + j] = quarter(at(i - 1, j - 1), at(i - 1, j), at(i, j - 1), at(i, j));
        }
    }
    for j in 0..=n {
        out[j] = quarter(p(0, j), p(0, j + 1), p(1, j), p(1, j + 1));
        out[m * (n + 1) + j] = quarter(p(m, j), p(m, j + 1), p(m + 1, j), p(m + 1, j + 1));
    }
    for i in 1..m {
        out[i * (n + 1)] = quarter(p(i, 0), p(i, 1), p(i + 1, 0), p(i + 1, 1));
        out[i * (n + 1) + n] = quarter(p(i, n), p(i, n + 1), p(i + 1, n), p(i + 1, n + 1));
    }
    out
}

/// Quads per cull span: few enough that a tilted grid row stays in few bands.
const SEGMENT: usize = 32;

/// Marks a corner that is not finite. Truncation to int32 never reaches it.
const NOT_FINITE: i64 = i64::MIN;

/// Corners in whole pixels.
/// numpy subtracts and scales in the coordinate dtype, then truncates to int32.
fn pixels<T: Coord>(c: &[T], m: usize, n: usize, (lo, hi): (f64, f64), size: usize) -> Vec<i64> {
    let (lo, scale) = (T::of(lo), T::of(size as f64 / (hi - lo)));
    breaks(c, m, n)
        .into_iter()
        .map(|b| {
            let v: f64 = ((b - lo) * scale).into();
            if v.is_finite() {
                i64::from(v as i32)
            } else {
                NOT_FINITE
            }
        })
        .collect()
}

/// datashader's `QuadMeshCurvilinear` scan of one quad: the pixels whose corner point is inside it.
/// Only rows in `band` are visited; the subpixel rule runs on the whole canvas first.
fn scan(
    xv: [i64; 5],
    yv: [i64; 5],
    (width, height): (i64, i64),
    band: (i64, i64),
    mut hit: impl FnMut(usize, usize),
) {
    let span = |v: [i64; 5]| {
        (
            v[0].min(v[1]).min(v[2]).min(v[3]),
            v[0].max(v[1]).max(v[2]).max(v[3]),
        )
    };
    let ((xmin, xmax), (ymin, ymax)) = (span(xv), span(yv));
    if xmin >= width || xmax < 0 || ymin >= height || ymax < 0 {
        return;
    }
    let (xmin, mut xmax, ymin, mut ymax) =
        (xmin.max(0), xmax.min(width), ymin.max(0), ymax.min(height));
    if xmin == xmax || ymin == ymax {
        if xmin == xmax && xmax < width {
            xmax += 1;
        }
        if ymin == ymax && ymax < height {
            ymax += 1;
        }
        for yi in ymin.max(band.0)..ymax.min(band.1) {
            for xi in xmin..xmax {
                hit(xi as usize, yi as usize);
            }
        }
        return;
    }
    let rising: [i64; 4] = std::array::from_fn(|k| (yv[k + 1] - yv[k]).signum());
    for yi in ymin.max(band.0)..ymax.min(band.1) {
        let crosses: [bool; 4] = std::array::from_fn(|k| (yv[k] > yi) != (yv[k + 1] > yi));
        for xi in xmin..xmax {
            let mut inside = false;
            for k in 0..4 {
                if !crosses[k] || (xv[k] < xi && xv[k + 1] < xi) {
                    continue;
                }
                let (ax, ay) = (xv[k] - xi, yv[k] - yi);
                let (bx, by) = (xv[k + 1] - xi, yv[k + 1] - yi);
                inside ^= (bx * ay - by * ax) * rising[k] < 0;
            }
            if inside {
                hit(xi as usize, yi as usize);
            }
        }
    }
}

/// How the cells under a pixel combine, as datashader's reduction of the same name.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Reduction {
    Mean,
    /// The first non-NaN cell in row-major order.
    First,
}

/// The `height` x `width` canvas of an `m` x `n` grid with 2-D cell-center coordinates, row-major,
/// as datashader's curvilinear `Canvas.quadmesh`. Quads with a non-finite corner add nothing.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn apply<V: Copy + Into<f64> + Sync, X: Coord, Y: Coord>(
    reduction: Reduction,
    values: &[V],
    x: &[X],
    y: &[Y],
    (m, n): (usize, usize),
    x_range: (f64, f64),
    y_range: (f64, f64),
    width: usize,
    height: usize,
) -> Vec<f64> {
    let xs = pixels(x, m, n, x_range, width);
    let ys = pixels(y, m, n, y_range, height);
    let segments = n.div_ceil(SEGMENT);
    let spans: Vec<(i64, i64)> = (0..m * segments)
        .map(|s| {
            let (j, i0) = (s / segments, (s % segments) * SEGMENT);
            let i1 = (i0 + SEGMENT).min(n);
            [j, j + 1]
                .into_iter()
                .flat_map(|r| &ys[r * (n + 1) + i0..=r * (n + 1) + i1])
                .filter(|&&v| v != NOT_FINITE)
                .fold((i64::MAX, i64::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)))
        })
        .collect();
    let corners = [(0, 0), (0, 1), (1, 1), (1, 0), (0, 0)];
    let canvas = (width as i64, height as i64);
    let fill = |(b, block): (usize, &mut [f64])| {
        let rows = block.len() / width;
        let r0 = b * BLOCK_ROWS;
        let band = (r0 as i64, (r0 + rows) as i64);
        let first = reduction == Reduction::First;
        let mut sums = vec![if first { f64::NAN } else { 0.0 }; block.len()];
        let mut counts = vec![0_u32; if first { 0 } else { block.len() }];
        for (s, &(lo, hi)) in spans.iter().enumerate() {
            if hi < band.0 || lo >= band.1 {
                continue;
            }
            let (j, i0) = (s / segments, (s % segments) * SEGMENT);
            'quads: for i in i0..(i0 + SEGMENT).min(n) {
                let v: f64 = values[j * n + i].into();
                if v.is_nan() {
                    continue;
                }
                let (mut xv, mut yv) = ([0_i64; 5], [0_i64; 5]);
                for (k, (dj, di)) in corners.into_iter().enumerate() {
                    let at = (j + dj) * (n + 1) + i + di;
                    if xs[at] == NOT_FINITE || ys[at] == NOT_FINITE {
                        continue 'quads;
                    }
                    (xv[k], yv[k]) = (xs[at], ys[at]);
                }
                scan(xv, yv, canvas, band, |xi, yi| {
                    let k = (yi - r0) * width + xi;
                    if !first {
                        add(&mut sums[k], &mut counts[k], v);
                    } else if sums[k].is_nan() {
                        sums[k] = v;
                    }
                });
            }
        }
        if first {
            block.copy_from_slice(&sums);
        } else {
            for (o, (s, c)) in block.iter_mut().zip(sums.into_iter().zip(counts)) {
                *o = mean(s, c);
            }
        }
    };
    let mut out = vec![f64::NAN; width * height];
    if out.len() < PARALLEL_MIN_CELLS {
        out.chunks_mut(width * BLOCK_ROWS)
            .enumerate()
            .for_each(fill);
    } else {
        out.par_chunks_mut(width * BLOCK_ROWS)
            .enumerate()
            .for_each(fill);
    }
    out
}
