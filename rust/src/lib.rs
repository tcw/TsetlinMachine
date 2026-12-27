//! Training core of the multiclass Tsetlin machine, with or without clause weights. It follows TMClassifier in tmu 0.7.1 step by step, with the same
//! settings and the same defaults, but without its extras (dropping clauses, type III feedback, images).
//!
//! A clause is an AND of literals: the facts first, then the same facts negated. Each literal has an 8-bit counter,
//! and is part of the clause when the counter's top bit is set. The counters are stored as eight bit planes, so one
//! operation updates 64 literals.

const PLANES: usize = 8;

/// Eight xorshift generators side by side, which the compiler turns into vector instructions.
struct Random {
    lanes: [u64; 8],
    next: usize,
}

impl Random {
    fn new(seed: u64) -> Self {
        let mut z = seed;
        let lanes = std::array::from_fn(|_| {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            (x ^ (x >> 31)) | 1
        });
        Random { lanes, next: 8 }
    }

    #[inline]
    fn step(&mut self) -> [u64; 8] {
        for x in &mut self.lanes {
            *x ^= *x << 13;
            *x ^= *x >> 7;
            *x ^= *x << 17;
        }
        self.lanes
    }

    #[inline]
    fn word(&mut self) -> u64 {
        if self.next == 8 {
            self.step();
            self.next = 0;
        }
        self.next += 1;
        self.lanes[self.next - 1]
    }

    /// True with probability p.
    #[inline]
    fn chance(&mut self, p: f32) -> bool {
        ((self.word() >> 40) as f32) < p * (1u32 << 24) as f32
    }

    fn below(&mut self, n: usize) -> usize {
        (((self.word() >> 32) * n as u64) >> 32) as usize
    }

    /// Fills `out` with bits that are each set with probability p, given as 12 binary digits.
    #[inline]
    fn sparse(&mut self, p: u32, out: &mut [u64]) {
        let low = p.trailing_zeros().min(11);
        for chunk in out.chunks_mut(8) {
            let mut bits = [0u64; 8];
            for digit in low..12 {
                let r = self.step();
                if p >> digit & 1 == 1 {
                    for i in 0..8 {
                        bits[i] |= r[i];
                    }
                } else {
                    for i in 0..8 {
                        bits[i] &= r[i];
                    }
                }
            }
            chunk.copy_from_slice(&bits[..chunk.len()]);
        }
        self.next = 8;
    }
}

/// The clauses of one answer. The first half votes for the answer and the second half against it.
struct Bank {
    counters: Vec<u64>, // clause, plane, word
    weights: Vec<i32>,
    fired: Vec<bool>,
}

pub struct Machine {
    words: usize,
    clauses: usize,
    t: i32,
    forget: u32,
    max_literals: u32,
    weighted: bool,
    last_word: u64,
    banks: Vec<Bank>,
    random: Random,
    noise: Vec<u64>,
}

/// Adds one to the counters picked by `mask(word)`, stopping at the top.
#[inline]
fn raise(counters: &mut [u64], words: usize, mask: impl Fn(usize) -> u64) {
    for w in 0..words {
        let mut carry = mask(w);
        for p in 0..PLANES {
            let old = counters[p * words + w];
            counters[p * words + w] = old ^ carry;
            carry &= old;
        }
        for p in 0..PLANES {
            counters[p * words + w] |= carry;
        }
    }
}

/// Takes one from the counters picked by `mask(word)`, stopping at zero.
#[inline]
fn lower(counters: &mut [u64], words: usize, mask: impl Fn(usize) -> u64) {
    for w in 0..words {
        let mut borrow = mask(w);
        for p in 0..PLANES {
            let old = counters[p * words + w];
            counters[p * words + w] = old ^ borrow;
            borrow &= !old;
        }
        for p in 0..PLANES {
            counters[p * words + w] &= !borrow;
        }
    }
}

impl Machine {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        answers: usize,
        clauses: usize,
        literals: usize,
        t: i32,
        s: f32,
        max_literals: u32,
        weighted: bool,
        seed: u64,
    ) -> Self {
        let words = literals.div_ceil(64);
        let bank = || Bank {
            // Every counter starts just below the limit for being included.
            counters: (0..clauses * PLANES * words)
                .map(|i| {
                    if i / words % PLANES == PLANES - 1 {
                        0
                    } else {
                        !0
                    }
                })
                .collect(),
            weights: (0..clauses)
                .map(|j| if j < clauses / 2 { 1 } else { -1 })
                .collect(),
            fired: vec![false; clauses],
        };
        Machine {
            words,
            clauses,
            t,
            forget: ((4096.0 / s).round() as u32).clamp(1, 4095),
            max_literals,
            weighted,
            last_word: if literals.is_multiple_of(64) {
                !0
            } else {
                (1 << (literals % 64)) - 1
            },
            banks: (0..answers).map(|_| bank()).collect(),
            random: Random::new(seed),
            noise: vec![0; words],
        }
    }

    fn update(&mut self, answer: usize, row: &[u64], wanted: bool) {
        let (words, half, size) = (self.words, self.clauses / 2, PLANES * self.words);
        let (bank, random) = (&mut self.banks[answer], &mut self.random);
        let mut sum = 0;
        for j in 0..self.clauses {
            let included = &bank.counters[j * size + size - words..(j + 1) * size];
            let missing = included.iter().zip(row).fold(0, |m, (i, x)| m | (i & !x));
            bank.fired[j] = missing == 0;
            sum += if missing == 0 { bank.weights[j] } else { 0 };
        }
        let sum = sum.clamp(-self.t, self.t);
        let p = (if wanted { self.t - sum } else { self.t + sum }) as f32 / (2 * self.t) as f32;
        if p <= 0.0 {
            return;
        }
        let step = if wanted { 1 } else { -1 };
        for (w, &fired) in bank.weights.iter_mut().zip(&bank.fired) {
            // A weight never changes sign.
            if self.weighted && fired && *w != -step && random.chance(p) {
                *w += step;
            }
        }
        let last = words - 1;
        let edge = |w: usize| if w == last { self.last_word } else { !0 };
        for j in 0..self.clauses {
            if !random.chance(p) {
                continue;
            }
            let fired = bank.fired[j];
            let counters = &mut bank.counters[j * size..(j + 1) * size];
            if (j < half) == wanted {
                // Type I feedback: learn patterns that are common for this answer.
                random.sparse(self.forget, &mut self.noise);
                let noise = &self.noise;
                let used: u32 = counters[size - words..]
                    .iter()
                    .map(|x| x.count_ones())
                    .sum();
                if fired && used <= self.max_literals {
                    raise(counters, words, |w| row[w]);
                    lower(counters, words, |w| !row[w] & noise[w] & edge(w));
                } else {
                    lower(counters, words, |w| noise[w] & edge(w));
                }
            } else if fired {
                // Type II feedback: this clause fired for the wrong answer, so add literals that would have stopped it.
                raise(counters, words, |w| !row[w] & edge(w));
            }
        }
    }

    /// One pass over the rows in random order. `x` holds the packed literals of each row.
    pub fn epoch(&mut self, x: &[u64], y: &[u32]) {
        let mut order: Vec<usize> = (0..y.len()).collect();
        for i in (1..order.len()).rev() {
            order.swap(i, self.random.below(i + 1));
        }
        for e in order {
            let row = &x[e * self.words..(e + 1) * self.words];
            let target = y[e] as usize;
            self.update(target, row, true);
            let other = self.random.below(self.banks.len() - 1);
            self.update(other + (other >= target) as usize, row, false);
        }
    }
}

// The functions that Python calls.

#[unsafe(no_mangle)]
pub extern "C" fn tm_new(
    answers: usize,
    clauses: usize,
    literals: usize,
    t: i32,
    s: f32,
    max_literals: u32,
    weighted: bool,
    seed: u64,
) -> *mut Machine {
    Box::into_raw(Box::new(Machine::new(
        answers,
        clauses,
        literals,
        t,
        s,
        max_literals,
        weighted,
        seed,
    )))
}

/// # Safety
/// `m` comes from `tm_new`, `x` holds rows * words numbers and `y` holds `rows` answers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tm_epoch(m: *mut Machine, x: *const u64, y: *const u32, rows: usize) {
    unsafe {
        let m = &mut *m;
        let x = std::slice::from_raw_parts(x, rows * m.words);
        m.epoch(x, std::slice::from_raw_parts(y, rows));
    }
}

/// # Safety
/// `m` comes from `tm_new`, `included` has room for answers * clauses * words, `weights` for answers * clauses.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tm_read(m: *const Machine, included: *mut u64, weights: *mut i32) {
    unsafe {
        let m = &*m;
        let n = m.clauses * m.words;
        for (a, bank) in m.banks.iter().enumerate() {
            let out = std::slice::from_raw_parts_mut(included.add(a * n), n);
            for (j, row) in out.chunks_mut(m.words).enumerate() {
                let from = (j * PLANES + PLANES - 1) * m.words;
                row.copy_from_slice(&bank.counters[from..from + m.words]);
            }
            std::slice::from_raw_parts_mut(weights.add(a * m.clauses), m.clauses)
                .copy_from_slice(&bank.weights);
        }
    }
}

/// # Safety
/// `m` comes from `tm_new` and is not used again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tm_free(m: *mut Machine) {
    drop(unsafe { Box::from_raw(m) });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counters_stop_at_both_ends() {
        let mut c = vec![0u64; PLANES];
        for _ in 0..300 {
            raise(&mut c, 1, |_| 1);
        }
        assert!(c.iter().all(|p| *p == 1));
        for _ in 0..300 {
            lower(&mut c, 1, |_| 1);
        }
        assert!(c.iter().all(|p| *p == 0));
    }

    #[test]
    fn sparse_bits_have_the_right_share() {
        let mut r = Random::new(1);
        for p in [205u32, 1024, 2731] {
            let mut out = vec![0u64; 13];
            let ones: u32 = (0..2000)
                .map(|_| {
                    r.sparse(p, &mut out);
                    out.iter().map(|x| x.count_ones()).sum::<u32>()
                })
                .sum();
            let share = ones as f64 / (2000.0 * 13.0 * 64.0);
            assert!((share - p as f64 / 4096.0).abs() < 0.003, "{share} for {p}");
        }
    }

    /// XOR of two facts among twelve, with 10% wrong answers in training: no single fact helps on its own.
    #[test]
    fn learns_xor() {
        let mut r = Random::new(7);
        let row = |r: &mut Random| {
            let f = r.word() & 0xFFF;
            (f | (!f & 0xFFF) << 12, (f ^ f >> 1) as u32 & 1)
        };
        let (mut x, mut y) = (vec![], vec![]);
        for _ in 0..2000 {
            let (a, b) = row(&mut r);
            x.push(a);
            y.push(b ^ r.chance(0.1) as u32);
        }
        let mut m = Machine::new(2, 20, 24, 10, 3.9, 32, false, 3);
        for _ in 0..30 {
            m.epoch(&x, &y);
        }
        let vote = |bank: &Bank, x: u64| -> i32 {
            (0..20)
                .filter(|j| bank.counters[j * PLANES + 7] & !x == 0)
                .map(|j| bank.weights[j])
                .sum()
        };
        let right = (0..1000)
            .filter(|_| {
                let (x, y) = row(&mut r);
                (vote(&m.banks[1], x) > vote(&m.banks[0], x)) as u32 == y
            })
            .count();
        assert!(right > 980, "{right} of 1000");
    }
}
