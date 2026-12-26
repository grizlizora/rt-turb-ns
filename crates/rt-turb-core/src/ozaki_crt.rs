//! True prime-moduli Chinese Remainder Theorem (Ozaki-II CRT) dot product
//! using 6 large 31-bit coprime primes (`M ~ 2^186`) & overflow-free Garner mixed-radix in `i128`.

#[inline]
fn mod_pow(mut base: i128, mut exp: i128, modu: i128) -> i128 {
    let mut res = 1i128;
    base = base.rem_euclid(modu);
    while exp > 0 {
        if (exp & 1) == 1 { res = (res * base) % modu; }
        base = (base * base) % modu;
        exp >>= 1;
    }
    res
}

fn garner_digits(residues: [i128; 6], primes: [i128; 6]) -> [i128; 6] {
    let mut digits = [0i128; 6];
    for k in 0..6 {
        let pk = primes[k];
        let mut x_mod = 0i128;
        let mut p_acc = 1i128;
        for j in 0..k {
            x_mod = (x_mod + digits[j] * p_acc) % pk;
            p_acc = (p_acc * (primes[j] % pk)) % pk;
        }
        let inv = mod_pow(p_acc, pk - 2, pk);
        digits[k] = ((residues[k] - x_mod).rem_euclid(pk) * inv) % pk;
    }
    digits
}

fn eval_mixed_radix_f64(digits: [i128; 6], primes: [i128; 6]) -> f64 {
    let mut acc = 0.0_f64;
    for k in (0..6).rev() { acc = acc * (primes[k] as f64) + (digits[k] as f64); }
    acc
}

/// Compute high-precision dot product via 6 coprime 31-bit primes (`q_scale = 2^24`) without overflow.
pub fn ozaki_ii_crt_dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    const PRIMES: [i128; 6] = [
        2_147_483_647, 2_147_483_629, 2_147_483_587,
        2_147_483_579, 2_147_483_563, 2_147_483_549,
    ];
    let max_a = a.iter().fold(0.0_f64, |m, &v| if !m.is_finite() || !v.is_finite() { f64::NAN } else { m.max(v.abs()) });
    let max_b = b.iter().fold(0.0_f64, |m, &v| if !m.is_finite() || !v.is_finite() { f64::NAN } else { m.max(v.abs()) });
    if !max_a.is_finite() || !max_b.is_finite() { return f64::NAN; }
    if max_a == 0.0 || max_b == 0.0 { return 0.0; }
    let q_scale = (1_u64 << 24) as f64;
    let qa: Vec<i128> = a.iter().map(|&v| ((v / max_a) * q_scale).round() as i128).collect();
    let qb: Vec<i128> = b.iter().map(|&v| ((v / max_b) * q_scale).round() as i128).collect();
    let residues: [i128; 6] = std::array::from_fn(|k| {
        let p = PRIMES[k];
        qa.iter().zip(&qb).fold(0i128, |acc, (&x, &y)| {
            (acc + (x.rem_euclid(p) * y.rem_euclid(p)) % p) % p
        })
    });
    let digits = garner_digits(residues, PRIMES);
    let signed_f64 = if digits[5] > PRIMES[5] / 2 {
        let neg_res: [i128; 6] = std::array::from_fn(|k| (-residues[k]).rem_euclid(PRIMES[k]));
        -eval_mixed_radix_f64(garner_digits(neg_res, PRIMES), PRIMES)
    } else {
        eval_mixed_radix_f64(digits, PRIMES)
    };
    (signed_f64 / (q_scale * q_scale)) * max_a * max_b
}
