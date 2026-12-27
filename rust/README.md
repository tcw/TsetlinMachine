# Rust core

A fast, single-threaded training core for the multiclass Tsetlin Machine, with a small Python wrapper.
No dependencies besides Rust (2024 edition), and numpy for the wrapper.

```sh
cd rust
cargo test --release
cargo build --release
python3 demo.py
```

```python
from tsetlin import TsetlinMachine

tm = TsetlinMachine(features=12, classes=2, clauses=20, T=15, s=3.9, weighted=False)
tm.fit(x, y, epochs=50)      # x: rows of 0 and 1, y: class numbers
tm.predict(x)
tm.rules(names, top=10)      # the learned rules as text
```

It follows `TMClassifier` in [tmu](https://github.com/cair/tmu) 0.7.1 by Ole-Christoffer
Granmo (MIT licence): the same feedback, 8-bit counters, literal budget and boosted true positives. The random numbers
differ, so results agree on average and not number by number.

**Left out:** dropping clauses or literals, type III feedback, convolution, regression and the GPU.

Compared with tmu 0.7.1 on one CPU core, same settings, 6 seeds for tmu and 12 for Rust. The time covers turning the
numbers into yes/no features, training, and scoring after each pass:

| Data | tmu | Rust | Test score, tmu | Test score, Rust |
|---|---|---|---|---|
| 1,000 rows, 15 passes | 2.66 s | 0.17 s | 0.939 ± 0.012 | 0.942 ± 0.006 |
| 30,000 rows, 2 passes | 9.58 s | 0.29 s | 0.923 ± 0.003 | 0.922 ± 0.002 |
| 36,600 rows, 1 pass | 8.50 s | 0.78 s | 0.609 ± 0.011 | 0.607 ± 0.009 |

The scores are accuracy, accuracy and average precision, ± two standard errors. These runs used weighted clauses.

**Try `weighted=False` when many training answers are wrong.** On the noisy XOR data of this repository, where 40% are
wrong, 25 passes gave 93% (tmu, 16 seeds) and 96% (Rust, 12 seeds) with equal votes, but only 74% in both with weights.

**How it is fast:** a clause's counters are stored as eight bit planes, so one operation updates 64 literals, and the
random bits come from eight generators side by side. `.cargo/config.toml` builds for the processor of your own machine,
so build it where it will run.
