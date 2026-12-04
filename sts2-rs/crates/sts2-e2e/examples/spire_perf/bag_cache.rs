#[derive(Clone)]
pub(crate) struct BagState<const D: usize> {
    owner: usize,
    ids: [u16; 80],
    present: [bool; 6],
    sums: [[f32; D]; 6],
}
impl<const D: usize> Default for BagState<D> {
    fn default() -> Self {
        Self {
            owner: 0,
            ids: [0; 80],
            present: [false; 6],
            sums: [[0.; D]; 6],
        }
    }
}
struct OptEntry<const D: usize> {
    ids: [u16; 6],
    sum: [f32; D],
    valid: bool,
}
pub(crate) struct OptTable<const D: usize> {
    owner: usize,
    entries: Vec<OptEntry<D>>,
}
impl<const D: usize> OptTable<D> {
    fn new() -> Self {
        Self {
            owner: 0,
            entries: (0..512)
                .map(|_| OptEntry {
                    ids: [0; 6],
                    sum: [0.; D],
                    valid: false,
                })
                .collect(),
        }
    }
    fn sum(&mut self, owner: usize, ids: &[u16; 6], table: &[f32]) -> &[f32; D] {
        if self.owner != owner {
            self.owner = owner;
            for e in &mut self.entries {
                e.valid = false;
            }
        }
        let mut h = 0x1234567u32;
        for &v in ids {
            h = (h ^ u32::from(v)).wrapping_mul(0x9e3779b1);
            h ^= h >> 15;
        }
        let e = &mut self.entries[(h as usize) & 511];
        if !e.valid || e.ids != *ids {
            e.ids = *ids;
            e.valid = true;
            e.sum.fill(0.);
            for (j, &id) in ids.iter().enumerate() {
                if id != 0 {
                    let at = (j * 8192 + id as usize) * D;
                    for k in 0..D {
                        e.sum[k] += table[at + k];
                    }
                }
            }
        }
        &e.sum
    }
}
fn add_bags<const D: usize>(
    state: &mut [f32; D],
    ids: &[u16; 80],
    weights: &[f32],
    owner: usize,
    cache: &mut BagState<D>,
) {
    if cache.owner != owner {
        cache.present = [false; 6];
        cache.owner = owner;
    }
    for (group, &(a, b)) in [(0, 12), (12, 18), (18, 30), (30, 48), (48, 72), (72, 80)]
        .iter()
        .enumerate()
    {
        if !cache.present[group] || cache.ids[a..b] != ids[a..b] {
            let sum = &mut cache.sums[group];
            sum.fill(0.);
            let mut count = 0;
            for &id in &ids[a..b] {
                if id != 0 {
                    count += 1;
                    let at = (group * 8192 + id as usize) * D;
                    for k in 0..D {
                        sum[k] += weights[at + k];
                    }
                }
            }
            if count > 0 {
                let inv = 1. / (count as f32).sqrt();
                for x in sum {
                    x.clone_from(&(*x * inv));
                }
            }
            cache.ids[a..b].copy_from_slice(&ids[a..b]);
            cache.present[group] = true;
        }
        for (x, &v) in state.iter_mut().zip(&cache.sums[group]) {
            *x += v;
        }
    }
}
