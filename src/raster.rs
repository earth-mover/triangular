use rayon::prelude::*;
use std::ops::{Add, Div, Mul, Sub};

/// An output smaller than this runs on the calling thread: rayon dispatch costs more than the work.
pub(crate) const PARALLEL_MIN_CELLS: usize = 1 << 16;

/// Coordinate arithmetic runs in the coordinate dtype, as numpy runs it, so float32 grids round alike.
pub trait Coord:
    Copy
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Into<f64>
    + Sync
{
    /// A Python scalar, converted to this dtype as numpy converts it.
    #[must_use]
    fn of(v: f64) -> Self;
    fn finite(self) -> bool;
    #[must_use]
    fn magnitude(self) -> Self;
}

impl Coord for f32 {
    fn of(v: f64) -> Self {
        v as f32
    }
    fn finite(self) -> bool {
        self.is_finite()
    }
    fn magnitude(self) -> Self {
        self.abs()
    }
}

impl Coord for f64 {
    fn of(v: f64) -> Self {
        v
    }
    fn finite(self) -> bool {
        self.is_finite()
    }
    fn magnitude(self) -> Self {
        self.abs()
    }
}

/// The source cells under each output index of one axis.
pub struct Axis {
    first: Vec<usize>,
    count: Vec<usize>,
    offset: usize,
    reverse: bool,
    len: usize,
}

impl Axis {
    fn span(&self, k: usize) -> std::ops::Range<usize> {
        self.first[k]..self.first[k] + self.count[k]
    }

    fn source(&self, k: usize) -> usize {
        let k = self.offset + k;
        if self.reverse {
            self.len - 1 - k
        } else {
            k
        }
    }
}

/// How each output cell takes its value from the source grid.
pub enum Plan {
    Empty,
    Nearest {
        rows: Vec<Option<usize>>,
        cols: Vec<Option<usize>>,
    },
    Mean {
        rows: Axis,
        cols: Axis,
        column_major: bool,
    },
}

fn is_even<T: Coord>(c: &[T]) -> bool {
    let n = c.len();
    let (start, stop) = (c[0], c[n - 1]);
    let delta = stop - start;
    let div = T::of((n - 1) as f64);
    let step = delta / div;
    let (rtol, atol) = (T::of(1e-5), T::of(1e-8));
    c.iter().enumerate().all(|(i, &v)| {
        let at = T::of(i as f64);
        let even = if i == n - 1 {
            stop
        } else if step == T::of(0.0) {
            at / div * delta + start
        } else {
            at * step + start
        };
        if v.finite() && even.finite() {
            (v - even).magnitude() <= atol + rtol * even.magnitude()
        } else {
            v == even
        }
    })
}

fn bounds<T: Coord>(c: &[T]) -> (T, T) {
    let n = c.len();
    let half = T::of(0.5);
    let (v0, v1, vnm1, vn) = (c[0], c[1], c[n - 2], c[n - 1]);
    if vn < v0 {
        return (v0 + half * (v0 - v1), vn - half * (vnm1 - vn));
    }
    (v0 - half * (v1 - v0), vn + half * (vn - vnm1))
}

struct Scale {
    up: bool,
    step: f64,
    translate: f64,
    src: usize,
}

impl Scale {
    fn of<T: Coord>(c: &[T], (lo, hi): (f64, f64), out: usize) -> Self {
        let (src0, src1) = bounds(c);
        let src = c.len();
        let extent = src1 - src0;
        let cell: f64 = (extent / T::of(src as f64)).into();
        let extent: f64 = extent.into();
        Self {
            up: cell.abs() >= ((hi - lo) / out as f64).abs(),
            step: (src as f64 * (hi - lo)) / (out as f64 * extent),
            translate: src as f64 * (lo - src0.into()) / extent,
            src,
        }
    }

    fn at(&self, k: f64) -> f64 {
        (self.step * k + self.translate).floor()
    }

    fn nearest(&self, out: usize) -> Vec<Option<usize>> {
        (0..out)
            .map(|k| {
                let v = self.at(k as f64 + 0.5);
                (v >= 0.0 && v < self.src as f64).then_some(v as usize)
            })
            .collect()
    }

    /// Datashader orders the ends of a descending span on y only, so a descending x gives no cells.
    fn blocks(&self, out: usize, order_ends: bool) -> Axis {
        let src = self.src as i64;
        let (first, count) = (0..out)
            .map(|k| {
                let (a, b) = (self.at(k as f64) as i64, self.at(k as f64 + 1.0) as i64);
                let (a, b) = if order_ends && self.step < 0.0 {
                    (a.min(b), a.max(b))
                } else {
                    (a, b)
                };
                let (a, b) = (a.max(0), b.min(src));
                (a as usize, (b - a).max(0) as usize)
            })
            .unzip();
        Axis {
            first,
            count,
            offset: 0,
            reverse: false,
            len: self.src,
        }
    }
}

/// numpy's searchsorted, with its shortcut for ascending keys: widened `stop` arrays are not
/// always sorted, and on those the shortcut changes the answer.
fn searchsorted<K: PartialOrd + Copy>(
    arr: &[K],
    keys: impl IntoIterator<Item = K>,
    right: bool,
) -> Vec<usize> {
    let before = |a: K, b: K| if right { a <= b } else { a < b };
    let (mut lo, mut hi) = (0, arr.len());
    let mut last: Option<K> = None;
    keys.into_iter()
        .map(|key| {
            if before(last.unwrap_or(key), key) {
                hi = arr.len();
            } else {
                lo = 0;
                hi = if hi < arr.len() { hi + 1 } else { arr.len() };
            }
            last = Some(key);
            while lo < hi {
                let mid = lo + ((hi - lo) >> 1);
                if before(arr[mid], key) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            lo
        })
        .collect()
}

fn pixel_cells<T: Coord>(c: &[T], (lo, hi): (f64, f64), n: usize) -> Option<Axis> {
    let half = T::of(0.5);
    let last = c.len() - 1;
    let breaks = std::iter::once(c[0] - half * (c[1] - c[0]))
        .chain(c.windows(2).map(|w| w[0] + half * (w[1] - w[0])))
        .chain(std::iter::once(c[last] + half * (c[last] - c[last - 1])));
    let (lo_t, extent) = (T::of(lo), T::of(hi - lo));
    let mut scaled: Vec<T> = breaks.map(|b| (b - lo_t) / extent).collect();
    let reverse = scaled[0] > scaled[1];
    if reverse {
        scaled.reverse();
    }
    let m0 = searchsorted(&scaled, [T::of(0.0)], true)[0].saturating_sub(1);
    let m1 = searchsorted(&scaled, [T::of(1.0)], false)[0];
    if m0 == m1 {
        return None;
    }
    let edges: Vec<i64> = scaled
        .get(m0..(m1 + 1).min(scaled.len()))
        .unwrap_or_default()
        .iter()
        .map(|&s| (Into::<f64>::into(s * T::of(n as f64)) as i64).clamp(0, n as i64))
        .collect();
    let start = edges
        .get(..edges.len().saturating_sub(1))
        .unwrap_or_default();
    let mut stop = edges.get(1..).unwrap_or_default().to_vec();
    // A quad narrower than a pixel still covers one, unless it sits on the far edge.
    for (s, t) in start.iter().zip(stop.iter_mut()) {
        if s == t && *t != n as i64 {
            *t += 1;
        }
    }
    let pixels = 0..n as i64;
    let first = searchsorted(&stop, pixels.clone(), true);
    let sliced = m1.min(c.len()).saturating_sub(m0);
    let count = searchsorted(start, pixels, true)
        .iter()
        .zip(&first)
        .map(|(&upto, &f)| upto.saturating_sub(f).min(sliced.saturating_sub(f)))
        .collect();
    Some(Axis {
        first,
        count,
        offset: m0,
        reverse,
        len: c.len(),
    })
}

/// How datashader's `Canvas.quadmesh` mean fills a `height` x `width` canvas from a grid with
/// 1-D coordinates `x` and `y`, each at least two long.
pub fn plan<X: Coord, Y: Coord>(
    x: &[X],
    y: &[Y],
    x_range: (f64, f64),
    y_range: (f64, f64),
    width: usize,
    height: usize,
) -> Plan {
    if is_even(x) && is_even(y) {
        let sx = Scale::of(x, x_range, width);
        let sy = Scale::of(y, y_range, height);
        if sx.up == sy.up {
            return if sx.up {
                Plan::Nearest {
                    rows: sy.nearest(height),
                    cols: sx.nearest(width),
                }
            } else {
                Plan::Mean {
                    rows: sy.blocks(height, true),
                    cols: sx.blocks(width, false),
                    column_major: false,
                }
            };
        }
    }
    match (
        pixel_cells(x, x_range, width),
        pixel_cells(y, y_range, height),
    ) {
        (Some(cols), Some(rows)) => Plan::Mean {
            rows,
            cols,
            column_major: true,
        },
        _ => Plan::Empty,
    }
}

/// A row-major source grid.
#[derive(Clone, Copy)]
pub struct Grid<'a, V> {
    pub data: &'a [V],
    pub ncols: usize,
}

impl<'a, V> Grid<'a, V> {
    fn row(&self, r: usize) -> &'a [V] {
        &self.data[r * self.ncols..(r + 1) * self.ncols]
    }
}

/// A NaN adds +0.0, which changes no sum: a sum that starts at +0.0 is never -0.0.
#[inline]
pub(crate) fn add(sum: &mut f64, count: &mut u32, v: f64) {
    let nan = v.is_nan();
    *sum += if nan { 0.0 } else { v };
    *count += u32::from(!nan);
}

/// Consecutive pixels that each take the next `k` source columns, from `start`.
struct Run {
    pixels: std::ops::Range<usize>,
    start: usize,
    k: usize,
}

fn runs(start: &[usize], count: &[usize]) -> Vec<Run> {
    let mut out: Vec<Run> = Vec::new();
    for (i, (&s, &k)) in start.iter().zip(count).enumerate() {
        match out.last_mut() {
            Some(run) if run.k == k && run.start + run.k * run.pixels.len() == s => {
                run.pixels.end = i + 1;
            }
            _ => out.push(Run {
                pixels: i..i + 1,
                start: s,
                k,
            }),
        }
    }
    out
}

/// A fixed `K` unrolls each pixel's add chain, so the loads and NaN tests overlap the adds.
fn add_run<V: Copy + Into<f64>, const K: usize>(sums: &mut [f64], counts: &mut [u32], cells: &[V]) {
    for ((sum, count), chunk) in sums.iter_mut().zip(counts).zip(cells.as_chunks::<K>().0) {
        let (mut s, mut n) = (*sum, 0);
        for &v in chunk {
            add(&mut s, &mut n, v.into());
        }
        *sum = s;
        *count += n;
    }
}

/// Past 8 cells a pixel, unrolled blocks of 8 keep the loads ahead of the in-order adds.
fn add_wide<V: Copy + Into<f64>>(sums: &mut [f64], counts: &mut [u32], cells: &[V], k: usize) {
    for ((sum, count), chunk) in sums.iter_mut().zip(counts).zip(cells.chunks_exact(k)) {
        let (blocks, rest) = chunk.as_chunks::<8>();
        let (mut s, mut n) = (*sum, 0);
        for block in blocks {
            for &v in block {
                add(&mut s, &mut n, v.into());
            }
        }
        for &v in rest {
            add(&mut s, &mut n, v.into());
        }
        *sum = s;
        *count += n;
    }
}

fn add_runs<V: Copy + Into<f64>>(sums: &mut [f64], counts: &mut [u32], src: &[V], runs: &[Run]) {
    for run in runs {
        let sums = &mut sums[run.pixels.clone()];
        let counts = &mut counts[run.pixels.clone()];
        let cells = &src[run.start..run.start + run.k * run.pixels.len()];
        match run.k {
            0 => {}
            1 => add_run::<V, 1>(sums, counts, cells),
            2 => add_run::<V, 2>(sums, counts, cells),
            3 => add_run::<V, 3>(sums, counts, cells),
            4 => add_run::<V, 4>(sums, counts, cells),
            5 => add_run::<V, 5>(sums, counts, cells),
            6 => add_run::<V, 6>(sums, counts, cells),
            7 => add_run::<V, 7>(sums, counts, cells),
            8 => add_run::<V, 8>(sums, counts, cells),
            k => add_wide(sums, counts, cells, k),
        }
    }
}

pub(crate) fn mean(sum: f64, count: u32) -> f64 {
    if count > 0 {
        sum / f64::from(count)
    } else {
        f64::NAN
    }
}

/// Upsampled rows repeat, so a row that takes the same source row as the one above is a copy.
fn nearest<V: Copy + Into<f64>>(
    block: &mut [f64],
    rows: &[Option<usize>],
    cols: &[Option<usize>],
    grid: Grid<'_, V>,
    width: usize,
) {
    for (dj, &r) in rows.iter().take(block.len() / width).enumerate() {
        let Some(r) = r else { continue };
        let (done, rest) = block.split_at_mut(dj * width);
        let line = &mut rest[..width];
        if dj > 0 && rows[dj - 1] == Some(r) {
            line.copy_from_slice(&done[(dj - 1) * width..]);
            continue;
        }
        let src = grid.row(r);
        for (slot, c) in line.iter_mut().zip(cols) {
            if let Some(c) = *c {
                *slot = src[c].into();
            }
        }
    }
}

/// The source columns under each pixel: `count[i]` cells from `start[i]`, stepping down if
/// `reverse`.
pub struct Columns {
    start: Vec<usize>,
    count: Vec<usize>,
    widest: usize,
    reverse: bool,
    runs: Vec<Run>,
}

impl Columns {
    fn of(axis: &Axis) -> Self {
        let start: Vec<usize> = (0..axis.first.len())
            .map(|i| {
                if axis.count[i] > 0 {
                    axis.source(axis.first[i])
                } else {
                    0
                }
            })
            .collect();
        Self {
            runs: runs(&start, &axis.count),
            start,
            count: axis.count.clone(),
            widest: axis.count.iter().copied().max().unwrap_or(0),
            reverse: axis.reverse,
        }
    }
}

/// Adds the `t`th cell of each pixel's columns in `src`. A pass over all pixels keeps the
/// adds independent, so they overlap: one pixel's own adds must stay in order to match.
fn add_column<V: Copy + Into<f64>, const REVERSE: bool>(
    sums: &mut [f64],
    counts: &mut [u32],
    src: &[V],
    cols: &Columns,
    t: usize,
) {
    let spans = cols.start.iter().zip(&cols.count);
    for ((sum, count), (&start, &n)) in sums.iter_mut().zip(counts.iter_mut()).zip(spans) {
        let inside = t < n;
        let k = match (inside, REVERSE) {
            (false, _) => start,
            (true, true) => start - t,
            (true, false) => start + t,
        };
        let v = if inside { src[k].into() } else { f64::NAN };
        add(sum, count, v);
    }
}

/// All pixels of an output row take the same source rows, so a fixed row count `L` unrolls
/// the adds under each column.
fn add_columns<V: Copy + Into<f64>, const L: usize>(
    sums: &mut [f64],
    counts: &mut [u32],
    lines: &[&[V]],
    cols: &Columns,
) {
    let Ok(lines) = <&[&[V]; L]>::try_from(lines) else {
        return;
    };
    let spans = cols.start.iter().zip(&cols.count);
    for ((sum, count), (&start, &n)) in sums.iter_mut().zip(counts.iter_mut()).zip(spans) {
        let (mut s, mut m) = (*sum, 0);
        for t in 0..n {
            let c = if cols.reverse { start - t } else { start + t };
            for src in lines {
                add(&mut s, &mut m, src[c].into());
            }
        }
        *sum = s;
        *count += m;
    }
}

/// Each pixel sums its cells in datashader's order: rows then columns for a row-major plan,
/// columns then rows otherwise.
fn block_means<V: Copy + Into<f64>>(
    block: &mut [f64],
    j0: usize,
    (rows, cols): (&Axis, &Columns),
    grid: Grid<'_, V>,
    width: usize,
    column_major: bool,
) {
    let mut sums = vec![0.0_f64; width];
    let mut counts = vec![0_u32; width];
    let mut lines: Vec<&[V]> = Vec::new();
    let pass = |sums: &mut [f64], counts: &mut [u32], src: &[V], t: usize| {
        if cols.reverse {
            add_column::<V, true>(sums, counts, src, cols, t);
        } else {
            add_column::<V, false>(sums, counts, src, cols, t);
        }
    };
    for (dj, line) in block.chunks_mut(width).enumerate() {
        lines.clear();
        lines.extend(rows.span(j0 + dj).map(|r| grid.row(rows.source(r))));
        if lines.is_empty() {
            continue;
        }
        sums.fill(0.0);
        counts.fill(0);
        if column_major {
            match lines.len() {
                1 => add_columns::<V, 1>(&mut sums, &mut counts, &lines, cols),
                2 => add_columns::<V, 2>(&mut sums, &mut counts, &lines, cols),
                3 => add_columns::<V, 3>(&mut sums, &mut counts, &lines, cols),
                4 => add_columns::<V, 4>(&mut sums, &mut counts, &lines, cols),
                5 => add_columns::<V, 5>(&mut sums, &mut counts, &lines, cols),
                6 => add_columns::<V, 6>(&mut sums, &mut counts, &lines, cols),
                7 => add_columns::<V, 7>(&mut sums, &mut counts, &lines, cols),
                8 => add_columns::<V, 8>(&mut sums, &mut counts, &lines, cols),
                _ => {
                    for t in 0..cols.widest {
                        for src in &lines {
                            pass(&mut sums, &mut counts, src, t);
                        }
                    }
                }
            }
        } else if cols.reverse {
            for src in &lines {
                for t in 0..cols.widest {
                    pass(&mut sums, &mut counts, src, t);
                }
            }
        } else {
            for src in &lines {
                add_runs(&mut sums, &mut counts, src, &cols.runs);
            }
        }
        for (slot, (&sum, &count)) in line.iter_mut().zip(sums.iter().zip(&counts)) {
            *slot = mean(sum, count);
        }
    }
}

/// Rows of output one task fills, so repeated rows and running sums stay within a task.
pub(crate) const BLOCK_ROWS: usize = 16;

/// The `height` x `width` canvas `plan` gives from `grid`, row-major.
#[must_use]
pub fn apply<V: Copy + Into<f64> + Sync>(
    plan: &Plan,
    grid: Grid<'_, V>,
    height: usize,
    width: usize,
) -> Vec<f64> {
    let mut out = vec![f64::NAN; height * width];
    if width == 0 {
        return out;
    }
    let columns = match plan {
        Plan::Mean { cols, .. } => Some(Columns::of(cols)),
        _ => None,
    };
    let fill = |(b, block): (usize, &mut [f64])| {
        let j0 = b * BLOCK_ROWS;
        match plan {
            Plan::Empty => {}
            Plan::Nearest { rows, cols } => nearest(block, &rows[j0..], cols, grid, width),
            Plan::Mean {
                rows, column_major, ..
            } => {
                if let Some(cols) = &columns {
                    block_means(block, j0, (rows, cols), grid, width, *column_major);
                }
            }
        }
    };
    let chunk = width * BLOCK_ROWS;
    if out.len() < PARALLEL_MIN_CELLS {
        out.chunks_mut(chunk).enumerate().for_each(fill);
    } else {
        out.par_chunks_mut(chunk).enumerate().for_each(fill);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{apply, plan, Grid};

    const GRID: [[f64; 4]; 4] = [
        [1.0, 2.0, 3.0, 4.0],
        [5.0, 6.0, f64::NAN, 8.0],
        [9.0, 10.0, 11.0, 12.0],
        [13.0, 14.0, 15.0, 16.0],
    ];
    const EVEN: [f64; 4] = [0.5, 1.5, 2.5, 3.5];

    fn render(x: &[f64], size: usize) -> Vec<f64> {
        let p = plan(x, &EVEN, (0.0, 4.0), (0.0, 4.0), size, size);
        let grid = Grid {
            data: GRID.as_flattened(),
            ncols: 4,
        };
        apply(&p, grid, size, size)
    }

    #[test]
    fn downsamples_to_block_means_skipping_nan() {
        assert_eq!(render(&EVEN, 2), vec![3.5, 5.0, 11.5, 13.5]);
    }

    #[test]
    fn upsamples_to_the_nearest_cell() {
        let out = render(&EVEN, 8);
        assert_eq!(&out[..8], &[1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0]);
        assert!(out[8 * 2 + 4].is_nan());
    }
}
