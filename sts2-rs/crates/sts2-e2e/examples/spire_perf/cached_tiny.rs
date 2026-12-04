use super::{add_bags, BagState, CompactTurn, OptTable, AF, SF};

const WIDTH: usize = 48;
const H2: usize = 32;
const EMB: usize = 8;
const VOC: usize = 8192;
pub(super) struct Tiny {
    s: Vec<f32>,
    o: Vec<f32>,
    sb: [f32; WIDTH],
    b2: [f32; H2],
    w2: Vec<f32>,
    wc: Vec<f32>,
    wo: [f32; H2],
    bias: f32,
    sbags: Vec<f32>,
    obags: Vec<f32>,
}
#[inline]
fn accumulate<const D: usize>(out: &mut [f32; D], w: &[f32], coef: f32) {
    if coef != 0. {
        for (v, &a) in out.iter_mut().zip(w) {
            *v = coef.mul_add(a, *v);
        }
    }
}
fn precompute(e: &[f32], w: &[f32], nbase: usize) -> Vec<f32> {
    let mut vals = vec![0f32; 6 * VOC * WIDTH];
    for pos in 0..6 {
        let pw = &w[(nbase + pos * EMB) * WIDTH..];
        for id in 1..VOC {
            let offset = (pos * VOC + id) * WIDTH;
            let v: &mut [f32; WIDTH] = (&mut vals[offset..offset + WIDTH]).try_into().unwrap();
            for (j, &x) in e[id * EMB..(id + 1) * EMB].iter().enumerate() {
                accumulate(v, &pw[j * WIDTH..(j + 1) * WIDTH], x);
            }
        }
    }
    vals
}
impl Tiny {
    pub(super) fn load(path: &str) -> Result<Self, String> {
        let data = std::fs::read(path).map_err(|e| e.to_string())?;
        if data.get(..4) != Some(b"SQT1") {
            return Err("invalid quick policy format".into());
        }
        let mut i = 4;
        let mut read = |n: usize| -> Result<Vec<f32>, String> {
            let end = i + 4 * n;
            let vals = data
                .get(i..end)
                .ok_or("incomplete quick policy")?
                .chunks_exact(4)
                .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
                .collect();
            i = end;
            Ok(vals)
        };
        let emb = read(VOC * EMB)?;
        let sw = read(128 * WIDTH)?;
        let sb = read(WIDTH)?.try_into().unwrap();
        let ow = read(112 * WIDTH)?;
        let w2 = read(WIDTH * H2)?;
        let b2 = read(H2)?.try_into().unwrap();
        let wc = read(WIDTH * H2)?;
        let wo = read(H2)?.try_into().unwrap();
        let bias = read(1)?[0];
        if i != data.len() {
            return Err("trailing quick policy weights".into());
        }
        let sbags = precompute(&emb, &sw, SF);
        let obags = precompute(&emb, &ow, AF);
        Ok(Self {
            s: sw[..SF * WIDTH].to_vec(),
            o: ow[..AF * WIDTH].to_vec(),
            sb,
            b2,
            w2,
            wc,
            wo,
            bias,
            sbags,
            obags,
        })
    }
    pub(super) fn choose(
        &self,
        turn: &CompactTurn,
        scratch: &mut Vec<[f32; WIDTH]>,
        cut: f32,
        bag: &mut BagState<WIDTH>,
        table: &mut OptTable<WIDTH>,
    ) -> Option<usize> {
        let mut st = self.sb;
        for (j, &x) in turn.f.iter().enumerate() {
            accumulate(
                &mut st,
                &self.s[j * WIDTH..(j + 1) * WIDTH],
                x.clamp(-12., 12.),
            );
        }
        let owner = self as *const _ as usize;
        add_bags(&mut st, &turn.ids, &self.sbags, owner, bag);
        scratch.clear();
        let mut peak = [0f32; WIDTH];
        for opt in &turn.choices {
            let mut h = st;
            for (j, &x) in opt.f.iter().enumerate() {
                accumulate(
                    &mut h,
                    &self.o[j * WIDTH..(j + 1) * WIDTH],
                    x.clamp(-12., 12.),
                );
            }
            let projection = table.sum(owner, &opt.ids, &self.obags);
            accumulate(&mut h, projection, 1.);

            for (u, m) in h.iter_mut().zip(&mut peak) {
                *u = u.max(0.);
                *m = m.max(*u);
            }
            scratch.push(h);
        }
        let mut c = self.b2;
        for (j, &x) in peak.iter().enumerate() {
            accumulate(&mut c, &self.wc[j * H2..(j + 1) * H2], x);
        }
        let (mut best, mut second, mut idx) = (f32::NEG_INFINITY, f32::NEG_INFINITY, 0);
        for (i, vec) in scratch.iter().enumerate() {
            let mut v = c;
            for (j, &x) in vec.iter().enumerate() {
                accumulate(&mut v, &self.w2[j * H2..(j + 1) * H2], x);
            }
            let mut y = self.bias;
            for (&z, &w) in v.iter().zip(&self.wo) {
                y = z.max(0.).mul_add(w, y);
            }
            if y > best {
                second = best;
                best = y;
                idx = i;
            } else if y > second {
                second = y;
            }
        }
        (best - second >= cut).then_some(idx)
    }
}
