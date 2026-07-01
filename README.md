# summstat

Descriptive statistics over `f64` data with zero dependencies.

Free functions operate on a `&[f64]`:

| function            | notes                                        |
|---------------------|----------------------------------------------|
| `mean`              | arithmetic mean                              |
| `variance_pop`      | divides by N                                 |
| `variance_sample`   | divides by N-1 (Bessel)                       |
| `stddev_sample`     | sqrt of the sample variance                  |
| `median`            | central value / average of two              |
| `quantile(xs, q)`   | linear-interpolation, NumPy/R "type 7"       |
| `skewness`          | Fisher g1                                     |
| `kurtosis_excess`   | kurtosis - 3 (normal == 0)                    |
| `range`             | `Option<(min, max)>`                          |

For streaming data there's `Running`, a Welford accumulator:

```rust
use summstat::Running;

let mut r = Running::new();
for x in [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0] {
    r.push(x);
}
assert_eq!(r.count(), 8);
// mean 5.0, sample variance 32/7 -- computed in O(1) memory.
```

Empty or too-short inputs return `NaN` rather than panicking, so guard with
`is_nan()` if that matters to you.

## License

ISC.
