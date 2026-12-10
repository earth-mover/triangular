use rayon::prelude::*;

/// A tile smaller than this runs on the calling thread: rayon dispatch costs more than the work.
const PARALLEL_MIN_CELLS: usize = 1 << 16;

/// The source cells one output index covers: `count` cells from `first`.
#[derive(Clone, Copy)]
pub struct Spans<'a> {
    pub first: &'a [usize],
    pub count: &'a [usize],
}

impl Spans<'_> {
    fn len(&self) -> usize {
        self.first.len()
    }

    fn range(&self, i: usize) -> std::ops::Range<usize> {
        self.first[i]..self.first[i] + self.count[i]
    }
}

/// The mean of the non-NaN source cells under each output cell, NaN where there are none.
/// `column_major` sets the order of the float64 sum in one output cell, to match another
/// implementation bit for bit.
pub fn span_mean(
    cell: impl Fn(usize, usize) -> f64 + Sync,
    rows: Spans<'_>,
    cols: Spans<'_>,
    column_major: bool,
) -> Vec<f64> {
    let width = cols.len();
    let mut out = vec![f64::NAN; rows.len() * width];
    let fill = |(j, line): (usize, &mut [f64])| {
        for (i, slot) in line.iter_mut().enumerate() {
            let mut sum = 0.0_f64;
            let mut count = 0_u32;
            let mut add = |r: usize, c: usize| {
                let v = cell(r, c);
                if !v.is_nan() {
                    sum += v;
                    count += 1;
                }
            };
            if column_major {
                for c in cols.range(i) {
                    for r in rows.range(j) {
                        add(r, c);
                    }
                }
            } else {
                for r in rows.range(j) {
                    for c in cols.range(i) {
                        add(r, c);
                    }
                }
            }
            if count > 0 {
                *slot = sum / f64::from(count);
            }
        }
    };
    if width == 0 {
        return out;
    }
    if out.len() < PARALLEL_MIN_CELLS {
        out.chunks_mut(width).enumerate().for_each(fill);
    } else {
        out.par_chunks_mut(width).enumerate().for_each(fill);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{span_mean, Spans};

    const GRID: [[f64; 3]; 2] = [[1.0, 2.0, f64::NAN], [4.0, 5.0, 6.0]];

    fn cell(r: usize, c: usize) -> f64 {
        GRID[r][c]
    }

    #[test]
    fn averages_each_block_and_skips_nan() {
        let rows = Spans {
            first: &[0],
            count: &[2],
        };
        let cols = Spans {
            first: &[0, 2],
            count: &[2, 1],
        };
        assert_eq!(span_mean(cell, rows, cols, false), vec![3.0, 6.0]);
    }

    #[test]
    fn empty_and_all_nan_blocks_are_nan() {
        let rows = Spans {
            first: &[0],
            count: &[1],
        };
        let cols = Spans {
            first: &[0, 2],
            count: &[0, 1],
        };
        assert!(span_mean(cell, rows, cols, true).iter().all(|v| v.is_nan()));
    }
}
