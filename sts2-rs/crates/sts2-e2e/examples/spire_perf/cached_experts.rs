use std::sync::atomic::{AtomicBool, AtomicU64};
const WIDTH: usize = 96;
const H2: usize = 64;
const EMB: usize = 16;
const VOC: usize = 8192;
struct Specialist {
    wh: Vec<f32>,
    wm: Vec<f32>,
    avg: Vec<f32>,
    bias: [f32; H2],
    output: [f32; H2],
    scalar: f32,
    quadratic: [f32; H2],
    scale: f32,
}
struct QuickNet {
    auxiliary_experts: bool,
    experts: Vec<Specialist>,
    cross: [f32; WIDTH],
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
    threshold: f32,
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
impl QuickNet {
    fn load(path: &str, threshold: f32) -> Result<Self, String> {
        let data = std::fs::read(path).map_err(|e| e.to_string())?;
        let format = data.get(..4);
        let auxiliary_experts = format == Some(b"SQO2");
        let specialist = auxiliary_experts || format == Some(b"SQP2");
        if !specialist && format != Some(b"SQP1") {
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
        let sw = read(176 * WIDTH)?;
        let sb = read(WIDTH)?.try_into().unwrap();
        let ow = read(160 * WIDTH)?;
        let mut experts = Vec::new();
        let mut cross = [0f32; WIDTH];
        let (w2, b2, wc, wo, bias) = if specialist {
            cross = read(WIDTH)?.try_into().unwrap();
            for _ in 0..8 {
                experts.push(Specialist {
                    wh: read(WIDTH * H2)?,
                    bias: read(H2)?.try_into().unwrap(),
                    wm: read(WIDTH * H2)?,
                    avg: read(WIDTH * H2)?,
                    output: read(H2)?.try_into().unwrap(),
                    scalar: read(1)?[0],
                    quadratic: read(H2)?.try_into().unwrap(),
                    scale: read(1)?[0],
                });
            }
            (Vec::new(), [0.; H2], Vec::new(), [0.; H2], 0.)
        } else {
            (
                read(WIDTH * H2)?,
                read(H2)?.try_into().unwrap(),
                read(WIDTH * H2)?,
                read(H2)?.try_into().unwrap(),
                read(1)?[0],
            )
        };
        if i != data.len() {
            return Err("trailing quick policy weights".into());
        }
        let sbags = precompute(&emb, &sw, SF);
        let obags = precompute(&emb, &ow, AF);
        Ok(Self {
            auxiliary_experts,
            experts,
            cross,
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
            threshold,
        })
    }
    fn choose(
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
        let mut mean = [0f32; WIDTH];
        let is_special = !self.experts.is_empty();
        let group = if turn.f[49] > 0.5 || turn.f[50] > 0.5 {
            3
        } else if turn.f[45] > 0.3 {
            2
        } else if turn.choices.len() >= 5 {
            1
        } else {
            0
        };
        let expert_index = if self.auxiliary_experts {
            turn.ids[12].wrapping_sub(6500) as usize % 8
        } else {
            group + if turn.f[42] > 0.5 { 4 } else { 0 }
        };
        let expert = if is_special {
            Some(&self.experts[expert_index])
        } else {
            None
        };
        let mut gain = [1f32; WIDTH];
        if is_special {
            for j in 0..WIDTH {
                gain[j] += self.cross[j] * st[j];
            }
        }
        for opt in &turn.choices {
            let mut h = if is_special { [0.; WIDTH] } else { st };
            for (j, &x) in opt.f.iter().enumerate() {
                accumulate(
                    &mut h,
                    &self.o[j * WIDTH..(j + 1) * WIDTH],
                    x.clamp(-12., 12.),
                );
            }
            let projection = table.sum(owner, &opt.ids, &self.obags);
            accumulate(&mut h, projection, 1.);

            if is_special {
                for i in 0..WIDTH {
                    h[i] = (st[i] + h[i] * gain[i]).max(0.);
                    peak[i] = peak[i].max(h[i]);
                    mean[i] += h[i];
                }
            } else {
                for (u, m) in h.iter_mut().zip(&mut peak) {
                    *u = u.max(0.);
                    *m = m.max(*u);
                }
            }
            scratch.push(h);
        }
        let (wh, wmax, bias, wo, offset, scale) = if let Some(e) = expert {
            (&e.wh, &e.wm, e.bias, &e.output, e.scalar, e.scale)
        } else {
            (&self.w2, &self.wc, self.b2, &self.wo, self.bias, 1.)
        };
        let mut c = bias;
        for (j, &x) in peak.iter().enumerate() {
            accumulate(&mut c, &wmax[j * H2..(j + 1) * H2], x);
        }
        if let Some(e) = expert {
            let inv = 1. / (turn.choices.len() as f32);
            for (j, &x) in mean.iter().enumerate() {
                accumulate(&mut c, &e.avg[j * H2..(j + 1) * H2], x * inv);
            }
        }
        let (mut best, mut second, mut idx) = (f32::NEG_INFINITY, f32::NEG_INFINITY, 0);
        for (i, vec) in scratch.iter().enumerate() {
            let mut v = c;
            for (j, &x) in vec.iter().enumerate() {
                accumulate(&mut v, &wh[j * H2..(j + 1) * H2], x);
            }
            let mut y = offset;
            for (&z, &w) in v.iter().zip(wo) {
                y = z.max(0.).mul_add(w, y);
            }
            if let Some(e) = expert {
                let mut sq = 0.;
                for (&z, &w) in v.iter().zip(&e.quadratic) {
                    let a = z.max(0.);
                    sq = (a * a).mul_add(w, sq);
                }
                y += sq;
            }
            if y > best {
                second = best;
                best = y;
                idx = i;
            } else if y > second {
                second = y;
            }
        }
        (best - second >= cut * scale).then_some(idx)
    }
}
