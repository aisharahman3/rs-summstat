// summstat: descriptive statistics over f64 data.
//
// Two ways to use it:
//   * free functions (mean, variance, ...) that take a &[f64], for when
//     you already have the data in memory;
//   * the `Running` accumulator, which folds values one at a time using
//     Welford's algorithm and never stores the sample.

/// Arithmetic mean. Empty input returns NaN.
pub fn mean(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return f64::NAN;
    }
    xs.iter().sum::<f64>() / xs.len() as f64
}

/// Population variance (divides by N). Empty input returns NaN.
pub fn variance_pop(xs: &[f64]) -> f64 {
    let n = xs.len();
    if n == 0 {
        return f64::NAN;
    }
    let m = mean(xs);
    xs.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / n as f64
}

/// Sample variance (Bessel's correction, divides by N-1). Fewer than two
/// points returns NaN.
pub fn variance_sample(xs: &[f64]) -> f64 {
    let n = xs.len();
    if n < 2 {
        return f64::NAN;
    }
    let m = mean(xs);
    xs.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (n - 1) as f64
}

/// Sample standard deviation.
pub fn stddev_sample(xs: &[f64]) -> f64 {
    variance_sample(xs).sqrt()
}

/// Median. Averages the two central values for even-length input.
/// Copies and sorts, so the caller's slice is left untouched.
pub fn median(xs: &[f64]) -> f64 {
    quantile(xs, 0.5)
}

/// Linear-interpolation quantile, `q` in [0, 1]. This matches the default
/// ("type 7") definition used by NumPy and R's `quantile()`.
pub fn quantile(xs: &[f64], q: f64) -> f64 {
    if xs.is_empty() {
        return f64::NAN;
    }
    let mut v = xs.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if v.len() == 1 {
        return v[0];
    }
    let pos = q * (v.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    v[lo] * (1.0 - frac) + v[hi] * frac
}

/// Fisher (excess) skewness of the sample. Positive means a longer right
/// tail. Uses the population moment estimator (biased), matching the
/// common `g1` definition.
pub fn skewness(xs: &[f64]) -> f64 {
    let n = xs.len();
    if n < 2 {
        return f64::NAN;
    }
    let m = mean(xs);
    let var = variance_pop(xs);
    let s = var.sqrt();
    let m3 = xs.iter().map(|x| (x - m).powi(3)).sum::<f64>() / n as f64;
    m3 / s.powi(3)
}

/// Excess kurtosis (kurtosis minus 3). A normal distribution sits at 0.
pub fn kurtosis_excess(xs: &[f64]) -> f64 {
    let n = xs.len();
    if n < 2 {
        return f64::NAN;
    }
    let m = mean(xs);
    let var = variance_pop(xs);
    let m4 = xs.iter().map(|x| (x - m).powi(4)).sum::<f64>() / n as f64;
    m4 / (var * var) - 3.0
}

/// Smallest and largest values, or `None` for empty input.
pub fn range(xs: &[f64]) -> Option<(f64, f64)> {
    let mut it = xs.iter().copied();
    let first = it.next()?;
    let mut lo = first;
    let mut hi = first;
    for x in it {
        if x < lo {
            lo = x;
        }
        if x > hi {
            hi = x;
        }
    }
    Some((lo, hi))
}

/// Streaming mean/variance accumulator (Welford). Numerically stable and
/// O(1) in memory — feed it values as they arrive.
#[derive(Clone, Copy, Debug, Default)]
pub struct Running {
    count: u64,
    mean: f64,
    m2: f64,
}

impl Running {
    pub fn new() -> Self {
        Running::default()
    }

    /// Fold one observation into the accumulator.
    pub fn push(&mut self, x: f64) {
        self.count += 1;
        let delta = x - self.mean;
        self.mean += delta / self.count as f64;
        let delta2 = x - self.mean;
        self.m2 += delta * delta2;
    }

    pub fn count(&self) -> u64 {
        self.count
    }

    pub fn mean(&self) -> f64 {
        if self.count == 0 {
            f64::NAN
        } else {
            self.mean
        }
    }

    /// Sample variance seen so far.
    pub fn variance_sample(&self) -> f64 {
        if self.count < 2 {
            f64::NAN
        } else {
            self.m2 / (self.count - 1) as f64
        }
    }

    pub fn stddev_sample(&self) -> f64 {
        self.variance_sample().sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f64 = 1e-9;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < EPS
    }

    #[test]
    fn basic_mean() {
        assert!(close(mean(&[1.0, 2.0, 3.0, 4.0]), 2.5));
        assert!(mean(&[]).is_nan());
    }

    #[test]
    fn variance_definitions() {
        let data = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
        // Textbook example: population variance 4, sample variance 32/7.
        assert!(close(variance_pop(&data), 4.0));
        assert!(close(variance_sample(&data), 32.0 / 7.0));
        assert!(close(stddev_sample(&data), (32.0f64 / 7.0).sqrt()));
    }

    #[test]
    fn median_odd_and_even() {
        assert!(close(median(&[3.0, 1.0, 2.0]), 2.0));
        assert!(close(median(&[1.0, 2.0, 3.0, 4.0]), 2.5));
    }

    #[test]
    fn quantiles_type7() {
        let d = [1.0, 2.0, 3.0, 4.0];
        assert!(close(quantile(&d, 0.0), 1.0));
        assert!(close(quantile(&d, 1.0), 4.0));
        // 0.25 quantile, NumPy default: 1 + 0.75 = 1.75.
        assert!(close(quantile(&d, 0.25), 1.75));
    }

    #[test]
    fn skew_symmetric_is_zero() {
        let sym = [1.0, 2.0, 3.0, 4.0, 5.0];
        assert!(close(skewness(&sym), 0.0));
    }

    #[test]
    fn skew_right_tailed_positive() {
        let right = [1.0, 1.0, 1.0, 2.0, 10.0];
        assert!(skewness(&right) > 0.0);
    }

    #[test]
    fn kurtosis_reference() {
        // Excess kurtosis of {0,1,2,3,4} works out to -1.3 exactly.
        let d = [0.0, 1.0, 2.0, 3.0, 4.0];
        assert!(close(kurtosis_excess(&d), -1.3));
    }

    #[test]
    fn min_max() {
        assert_eq!(range(&[3.0, -1.0, 7.0, 2.0]), Some((-1.0, 7.0)));
        assert_eq!(range(&[]), None);
    }

    #[test]
    fn running_matches_batch() {
        let data = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
        let mut r = Running::new();
        for &x in &data {
            r.push(x);
        }
        assert_eq!(r.count(), 8);
        assert!(close(r.mean(), mean(&data)));
        assert!(close(r.variance_sample(), variance_sample(&data)));
    }

    #[test]
    fn running_empty_is_nan() {
        let r = Running::new();
        assert!(r.mean().is_nan());
        assert!(r.variance_sample().is_nan());
    }
}
