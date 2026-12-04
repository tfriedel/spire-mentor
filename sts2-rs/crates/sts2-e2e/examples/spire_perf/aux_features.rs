#[inline]
fn ou16(p: &[u8], i: usize) -> usize {
    u16::from_le_bytes([p[i], p[i + 1]]) as usize
}
#[inline]
fn ou32(p: &[u8], i: usize) -> usize {
    u32::from_le_bytes(p[i..i + 4].try_into().unwrap()) as usize
}
#[inline]
fn halfnum(bits: u16) -> f32 {
    let sign = (u32::from(bits) & 0x8000) << 16;
    let e = (u32::from(bits) >> 10) & 31;
    let m = u32::from(bits) & 1023;
    match e {
        0 => {
            if m == 0 {
                f32::from_bits(sign)
            } else {
                (if sign == 0 { 1. } else { -1. }) * (m as f32) * 5.9604645e-8
            }
        }
        31 => f32::from_bits(sign | 0x7f800000 | (m << 13)),
        _ => f32::from_bits(sign | ((e + 112) << 23) | (m << 13)),
    }
}
fn ooc_turn(sec: &[u8], cat: &[u8], num: &[u8], acts: &[u8], kinds: &[u8]) -> CompactTurn {
    let n = sec.len();
    let mut f = [0f32; SF];
    let mut ids = [0u16; SI];
    let catat = |t: usize, c: usize| ou16(cat, 64 * t + 2 * c) as u16;
    let feature = |t: usize, c: usize| -> f32 {
        let mask = ou16(num, 6 * t + 4);
        let bit = 1usize << (c / 16);
        if mask & bit == 0 {
            return 0.;
        }
        let group = (mask & (bit - 1)).count_ones() as usize;
        let index = ou32(num, 6 * t) + 32 * group + 2 * (c % 16);
        halfnum(ou16(num, index) as u16)
    };
    // Read a run of features one sparse block at a time. No packet regeneration.
    let half_table = {
        static TABLE: std::sync::OnceLock<Box<[f32]>> = std::sync::OnceLock::new();
        TABLE.get_or_init(|| (0..=u16::MAX).map(halfnum).collect())
    };
    let copy_features = |t: usize, start: usize, out: &mut [f32]| {
        let row = 6 * t;
        let mask = ou16(num, row + 4);
        let base = ou32(num, row);
        let mut copied = 0;
        while copied < out.len() {
            let c = start + copied;
            let bit = 1usize << (c / 16);
            let size = (16 - (c % 16)).min(out.len() - copied);
            let slice = &mut out[copied..copied + size];
            if mask & bit == 0 {
                slice.fill(0.);
            } else {
                let group = (mask & (bit - 1)).count_ones() as usize;
                let index = base + 32 * group + 2 * (c % 16);
                for (i, value) in slice.iter_mut().enumerate() {
                    *value = half_table[ou16(num, index + 2 * i)];
                }
            }
            copied += size;
        }
    };
    copy_features(0, 122, &mut f[..24]);
    let dtype = catat(0, 15);
    ids[12] = 6500 + dtype % 128;
    ids[13] = catat(0, 17);
    ids[14] = catat(0, 20);
    let mut deck = 0;
    let mut rel = 0;
    let mut offer = 0;
    let mut pot = 0;
    let mut map = 0;
    let mut bosses = 0;
    for (t, &kind) in sec.iter().enumerate() {
        let id = catat(t, 17);
        match kind {
            29 => {
                if deck < 42 {
                    ids[30 + deck] = id;
                }
                deck += 1;
                if t > 0 {
                    f[45] += feature(t, 122 + 47);
                }
            }
            8 => {
                if rel < 12 {
                    ids[18 + rel] = id;
                }
                rel += 1;
            }
            9 => {
                if pot < 5 {
                    ids[73 + pot] = id;
                }
                pot += 1;
            }
            30 => {
                if offer < 12 {
                    ids[offer] = id;
                }
                offer += 1;
            }
            31 => {
                map += 1;
                let room = usize::from(catat(t, 21).min(15));
                f[48 + room] += 1. / 20.;
            }
            23 => {
                if bosses < 3 {
                    ids[15 + bosses] = id;
                }
                bosses += 1;
            }
            27 | 28 => {
                let base = if kind == 27 { 32 } else { 36 };
                copy_features(t, 170, &mut f[base..base + 4]);
            }
            _ => (),
        }
    }
    f[24] = deck as f32 / 40.;
    f[25] = rel as f32 / 24.;
    f[26] = pot as f32 / 5.;
    f[27] = offer as f32 / 16.;
    f[28] = map as f32 / 32.;
    f[29] = n as f32 / 90.;
    f[30] = kinds.len() as f32 / 24.;
    f[31] = bosses as f32 / 3.;
    let battle = sec.iter().any(|&v| v == 0);
    if battle {
        let mut hand = 0;
        let mut foe = 0;
        let mut pile = 0;
        for (t, &section) in sec.iter().enumerate() {
            let id = catat(t, 17);
            match section {
                0 => {
                    copy_features(t, 25, &mut f[32..56]);
                }
                1 => {
                    if hand < 12 {
                        ids[hand] = id;
                    }
                    hand += 1;
                }
                11 => {
                    if foe < 3 {
                        ids[15 + foe] = id;
                    }
                    foe += 1;
                }
                2 | 3 | 4 | 5 | 6 | 7 => {
                    if pile < 42 {
                        ids[30 + pile] = id;
                    }
                    pile += 1;
                }
                _ => (),
            }
        }
        f[24] = hand as f32 / 10.;
        f[25] = foe as f32 / 5.;
        f[26] = pile as f32 / 30.;
    }
    let mut choices = Vec::with_capacity(kinds.len());
    for (i, &kind) in kinds.iter().enumerate() {
        let t = ou16(acts, 2 * i);
        let mut af = [0.; AF];
        let mut ai = [0; AI];
        ai[0] = 4096 + u16::from(kind);
        ai[1] = catat(t, 17);
        ai[2] = catat(t, 18);
        ai[3] = catat(t, 19);
        ai[4] = catat(t, 20);
        let room = catat(t, 21);
        let pos = catat(t, 22);
        ai[5] =
            6700 + ((u32::from(dtype) * 37 + u32::from(room) * 17 + u32::from(pos)) % 1400) as u16;
        copy_features(t, 146, &mut af[..32]);
        copy_features(t, 0, &mut af[32..56]);
        af[56] = i as f32 / kinds.len() as f32;
        af[57] = room as f32 / 16.;
        af[58] = pos as f32 / 64.;
        af[59] = catat(t, 1) as f32 / 8.;
        af[60] = catat(t, 0) as f32 / 1000.;
        af[61] = kinds.len() as f32 / 20.;
        af[62] = sec[t] as f32 / 64.;
        af[63] = dtype as f32 / 32.;
        if battle {
            copy_features(t, 98, &mut af[..24]);
            af[31] = feature(t, 122 + 46);
        }
        let bin = (kind % 16) as usize;
        f[64 + bin] += 1. / 12.;
        choices.push(CompactOption { f: af, ids: ai });
    }
    CompactTurn { f, ids, choices }
}
