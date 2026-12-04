use std::slice;
// Both formats put the combat flag and audit size immediately before the sections.
const HEADER: usize = if cfg!(sparse_packets) { 24 } else { 20 };
fn get32(p: &[u8], k: usize) -> usize {
    u32::from_le_bytes(p[k..k + 4].try_into().unwrap()) as usize
}
fn get16(p: &[u8], k: usize) -> usize {
    u16::from_le_bytes(p[k..k + 2].try_into().unwrap()) as usize
}

// All output buffers refer to numpy arrays owned by the Python caller. The first
// pass counts exact capacities, the second pass validates every index before use.
#[no_mangle]
pub unsafe extern "C" fn scan(buf: *const u8, size: usize, b: usize, out: *mut i32) -> i32 {
    let p = slice::from_raw_parts(buf, size);
    let mut k = 0;
    let mut ntotal = 0;
    let mut atotal = 0;
    for _ in 0..b {
        if k + HEADER > size {
            return 1;
        }
        let n = get32(p, k);
        let a = get32(p, k + 4);
        let np = get32(p, k + 8);
        let refs = get32(p, k + HEADER - 4);
        if n == 0 || a == 0 || n > 65535 || a > 65535 || np > 65535 {
            return 2;
        }
        ntotal += n;
        atotal += a;
        let numeric_bytes = if cfg!(sparse_packets) {
            let length = get32(p, k + 12);
            if length < 6 * n || length > (6 + 14 * 32) * n {
                return 3;
            }
            length
        } else {
            420 * n
        };
        k += HEADER + n * 66 + numeric_bytes + 3 * a + 6 * np + 4 * refs;
        if k > size {
            return 3;
        }
    }
    if k != size {
        return 4;
    }
    *out = ntotal as i32;
    *out.add(1) = atotal as i32;
    0
}
#[no_mangle]
pub unsafe extern "C" fn parse(
    buf: *const u8,
    size: usize,
    b: usize,
    meta: *mut i32,
    map: *mut i32,
    acts: *mut i32,
    kinds: *mut u8,
    splits: *mut i32,
    which: *mut i32,
    combat: *mut u8,
    refpos: *mut i32,
    refnum: *mut i32,
) -> i32 {
    let p = slice::from_raw_parts(buf, size);
    let mut k = 0;
    let mut t = 0;
    let mut a = 0;
    let mut remap = Vec::new();
    *splits = 0;
    for j in 0..b {
        let n = get32(p, k);
        let na = get32(p, k + 4);
        let np = get32(p, k + 8);
        let nr = get32(p, k + HEADER - 4);
        *combat.add(j) = p[k + HEADER - 8];
        let sec = k + HEADER;
        let flags = sec + n;
        let cat = flags + n;
        let cont = cat + 64 * n;
        let ax = if cfg!(sparse_packets) {
            let packed = get32(p, k + 12);
            let mut expected = 6 * n;
            for token in 0..n {
                let index = cont + 6 * token;
                let mask = get16(p, index + 4);
                if get32(p, index) != expected || mask >= (1 << 14) {
                    return -3;
                }
                expected += 32 * mask.count_ones() as usize;
            }
            if expected != packed { return -3; }
            cont + packed
        } else {
            cont + 420 * n
        };
        let kind = ax + na * 2;
        let pt = kind + na;
        let pv = pt + np * 2;
        let pw = pv + np * 2;
        let rf = pw + np * 2;
        let t0 = t;
        remap.clear();
        for s in 0..n {
            if p[flags + s] & 4 == 0 {
                *map.add(2 * t) = j as i32;
                *map.add(2 * t + 1) = s as i32;
                remap.push(t as i32);
                t += 1;
            } else {
                remap.push(-1);
            }
        }
        if remap[0] < 0 {
            return -1;
        }
        for x in 0..na {
            let pos = get16(p, ax + 2 * x);
            if pos >= n || remap[pos] < 0 {
                return -2;
            }
            *acts.add(a) = remap[pos];
            *kinds.add(a) = p[kind + x];
            *which.add(a) = j as i32;
            a += 1;
        }
        let data = [sec, cat, cont, pt, pv, pw, np, t0, t];
        for (i, v) in data.into_iter().enumerate() {
            *meta.add(9 * j + i) = v as i32;
        }
        *splits.add(j + 1) = a as i32;
        *refpos.add(j) = rf as i32;
        *refnum.add(j) = nr as i32;
        k = rf + 4 * nr;
    }
    t as i32
}
#[no_mangle]
pub unsafe extern "C" fn choose(v: *const f32, splits: *const i32, b: usize, out: *mut u32) -> i32 {
    for j in 0..b {
        let lo = *splits.add(j) as usize;
        let hi = *splits.add(j + 1) as usize;
        let mut best = 0;
        let mut value = f32::NEG_INFINITY;
        for i in lo..hi {
            let x = *v.add(i);
            if !x.is_finite() {
                return 1;
            }
            if x > value {
                value = x;
                best = i - lo;
            }
        }
        *out.add(j) = best as u32;
    }
    0
}
