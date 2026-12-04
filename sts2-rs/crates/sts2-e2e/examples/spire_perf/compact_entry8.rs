use serde_json::Value;
use sts2_e2e::env::Decision;
use sts2_e2e::sctx::Rl2;
use sts2_e2e::vocab::{self, Reg};
const SF: usize = 80;
const SI: usize = 80;
const AF: usize = 64;
const AI: usize = 6;
struct CompactOption {
    f: [f32; AF],
    ids: [u16; AI],
}
struct CompactTurn {
    f: [f32; SF],
    ids: [u16; SI],
    choices: Vec<CompactOption>,
}
fn entries<'a>(v: &'a Value, key: &str) -> &'a [Value] {
    v.get(key)
        .and_then(Value::as_array)
        .map_or(&[], Vec::as_slice)
}
fn number(v: &Value, key: &str) -> f32 {
    v.get(key).and_then(Value::as_f64).unwrap_or(0.) as f32
}
fn flag(v: &Value, key: &str) -> f32 {
    v.get(key).and_then(Value::as_bool).unwrap_or(false) as u8 as f32
}
fn vid(v: &Value, key: &str, reg: Reg) -> u16 {
    vocab::load().id(reg, v.get(key).and_then(Value::as_str))
}
fn power(v: &Value, key: &str) -> f32 {
    entries(v, "powers")
        .iter()
        .find(|p| p.get("name").and_then(Value::as_str) == Some(key))
        .map_or(0., |p| number(p, "amount"))
}
fn intent_dmg(m: &Value) -> f32 {
    entries(m, "intents")
        .iter()
        .filter(|i| {
            matches!(
                i.get("kind").and_then(Value::as_str),
                Some("Attack" | "DeathBlow")
            )
        })
        .map(|i| {
            i.get("effective_amount")
                .or_else(|| i.get("amount"))
                .and_then(Value::as_f64)
                .unwrap_or(0.) as f32
                * number(i, "times").max(1.)
        })
        .sum()
}
fn hashname(s: &str) -> u16 {
    let mut h = 2166136261u32;
    for &b in s.as_bytes() {
        h = (h ^ u32::from(b)).wrapping_mul(16777619);
    }
    (h % 2047) as u16 + 4353
}
fn compact_turn(d: &Decision, rm: &sts2_core::run_manager::RunManager) -> Option<CompactTurn> {
    if d.dtype != sts2_e2e::contracts::dt::COMBAT_TURN {
        return None;
    }
    if d.combat.as_ref().is_some_and(|c| c.d_bv.is_null()) {
        return compact_native(d, rm);
    }
    let cv = d.combat.as_ref()?;
    let s = &cv.snap;
    let deferred = cv.deferred_hand();
    let raw = deferred.is_some();
    let p = if raw {
        cv.d_bv.get("player")?
    } else {
        s.get("player")?
    };
    let hand: Vec<&Value> = deferred.unwrap_or_else(|| entries(s, "hand").iter().collect());
    let enemies = if raw {
        entries(&cv.d_bv, "encounter")
    } else {
        entries(s, "enemies")
    };
    let bag = if raw { p } else { s };
    let preview = if raw {
        cv.cached_preview.as_ref()
    } else {
        None
    };
    let damage_of = |idx: usize, c: &Value, target: Option<usize>| -> f32 {
        if let Some((dm, _)) = preview {
            return dm.get(idx).map_or(0., |m| {
                target
                    .and_then(|i| m.get(&i))
                    .copied()
                    .unwrap_or_else(|| m.values().copied().max().unwrap_or(0))
                    .max(0) as f32
            });
        }
        c.get("dmg").and_then(Value::as_object).map_or(0., |m| {
            target
                .and_then(|i| m.get(&i.to_string()))
                .and_then(Value::as_f64)
                .unwrap_or_else(|| m.values().filter_map(Value::as_f64).fold(0f64, f64::max))
                as f32
        })
    };
    let block_of = |idx: usize, c: &Value| -> f32 {
        preview.map_or_else(
            || number(c, "blk"),
            |(_, b)| b.get(idx).copied().flatten().unwrap_or(0) as f32,
        )
    };
    let rl = Rl2::of(&cv.bv);
    if rl.x.len() != d.obs_actions.len() {
        return None;
    }
    let mut f = [0f32; SF];
    let mut ids = [0u16; SI];
    let count = rl.state.len().min(32);
    f[..count].copy_from_slice(&rl.state[..count]);
    let hp = number(p, "hp");
    let block = number(p, "block");
    let energy = number(p, "energy");
    let incoming: f32 = enemies
        .iter()
        .filter(|m| flag(m, "is_dead") == 0.)
        .map(intent_dmg)
        .sum();
    let total_hp: f32 = enemies
        .iter()
        .map(|m| number(m, "hp") + number(m, "block"))
        .sum();
    let turns = cv.turn as f32;
    let general = [
        hp / 100.,
        number(p, "max_hp") / 100.,
        hp / number(p, "max_hp").max(1.),
        block / 30.,
        energy / 5.,
        number(p, "max_energy") / 5.,
        (incoming - block).max(0.) / 40.,
        incoming / 40.,
        total_hp / 150.,
        turns / 20.,
        d.act as f32 / 3.,
        d.floor as f32 / 60.,
        hand.len() as f32 / 10.,
        enemies.len() as f32 / 5.,
        d.members.len() as f32 / 20.,
        entries(bag, "relics").len() as f32 / 20.,
        entries(bag, "potions").len() as f32 / 5.,
        cv.bv.is_elite as u8 as f32,
        (cv.room == "boss") as u8 as f32,
        rm.run_state.master_deck.len() as f32 / 40.,
    ];
    f[32..32 + general.len()].copy_from_slice(&general);
    for (i, key) in [
        "STRENGTH",
        "DEXTERITY",
        "VULNERABLE",
        "WEAK",
        "FRAIL",
        "BARRICADE",
        "DEMON_FORM",
        "RUPTURE",
        "CORRUPTION",
        "RAGE",
        "METALLICIZE",
        "BERSERK",
    ]
    .iter()
    .enumerate()
    {
        f[52 + i] = power(bag, key) / 10.;
    }
    let mut best_dmg = 0f32;
    let mut best_blk = 0f32;
    let mut damage_sum = 0f32;
    let mut block_sum = 0f32;
    for (i, c) in hand.iter().enumerate() {
        if i < 12 {
            ids[i] = vid(c, "id", Reg::Card);
        }
        let damage = damage_of(i, c, None);
        let block = block_of(i, c);
        best_dmg = best_dmg.max(damage);
        best_blk = best_blk.max(block);
        damage_sum += damage;
        block_sum += block;
    }
    f[64] = best_dmg / 40.;
    f[65] = best_blk / 30.;
    f[66] = damage_sum / 100.;
    f[67] = block_sum / 60.;
    for (i, e) in enemies.iter().take(6).enumerate() {
        ids[12 + i] = vid(e, "kind", Reg::Monster);
    }
    for (i, w) in entries(bag, "powers").iter().take(12).enumerate() {
        ids[18 + i] = vid(w, "name", Reg::Power);
        if i < 6 {
            f[68 + i] = number(w, "amount") / 10.;
        }
    }
    for (i, r) in entries(bag, "relics").iter().take(18).enumerate() {
        ids[30 + i] = vid(r, "id", Reg::Relic);
    }
    for (i, c) in rm.run_state.master_deck.iter().take(24).enumerate() {
        ids[48 + i] = vocab::load().id(Reg::Card, Some(c.card_id.to_python_name()));
    }
    ids[72] = vocab::load().id(Reg::Encounter, cv.encounter_id);
    for (i, v) in entries(bag, "potions").iter().take(5).enumerate() {
        ids[73 + i] = vocab::load().id(Reg::Potion, v.as_str());
    }
    let mut choices = Vec::with_capacity(d.members.len());
    for class in &d.members {
        let a = *class.first()?;
        let act = d.obs_actions.get(a)?;
        let mut v = [0f32; AF];
        let mut id = [0u16; AI];
        let src = rl.x.get(a)?;
        let n = src.len().min(24);
        v[..n].copy_from_slice(&src[..n]);
        let kind = *d.kinds.get(a)?;
        id[0] = 4096 + u16::from(kind);
        id[5] = hashname(&rl.keys[a]);
        let ci = act
            .get("card_index")
            .and_then(Value::as_u64)
            .map(|x| x as usize);
        let ti = act
            .get("target_index")
            .and_then(Value::as_u64)
            .map(|x| x as usize);
        let t = ti.and_then(|i| enemies.get(i));
        if let Some(c) = ci.and_then(|i| hand.get(i)) {
            id[1] = vid(c, "id", Reg::Card);
            id[2] = vid(c, "enchantment", Reg::Enchantment);
            let damage = damage_of(ci.unwrap(), c, ti);
            let blk = block_of(ci.unwrap(), c);
            let cost = number(c, "cost");
            let vars = [
                ci.unwrap_or(0) as f32 / 10.,
                cost / 3.,
                number(c, "base_cost") / 3.,
                number(c, "base_damage") / 30.,
                number(c, "base_block") / 20.,
                damage / 40.,
                blk / 30.,
                flag(c, "upgraded"),
                number(c, "calculated_value") / 40.,
                (energy - cost) / 5.,
                (incoming - block - blk).max(0.) / 40.,
                damage / best_dmg.max(1.),
                blk / best_blk.max(1.),
                number(c, "enchantment_amount") / 10.,
                number(c, "affliction_stacks") / 10.,
                class.len() as f32 / 5.,
            ];
            v[24..40].copy_from_slice(&vars);
            for (j, f) in [
                "ethereal",
                "unplayable",
                "innate",
                "sly",
                "sly_turn",
                "retain_turn",
            ]
            .iter()
            .enumerate()
            {
                v[40 + j] = entries(c, "flags").iter().any(|x| x.as_str() == Some(f)) as u8 as f32;
            }
            if let Some(m) = t {
                v[61] = (damage >= number(m, "hp") + number(m, "block")) as u8 as f32;
                v[62] = (number(m, "hp") + number(m, "block") - damage).max(0.) / 80.;
            }
        }
        if let Some(m) = t {
            id[3] = vid(m, "kind", Reg::Monster);
            let y = [
                ti.unwrap() as f32 / 5.,
                number(m, "hp") / 100.,
                number(m, "max_hp") / 100.,
                number(m, "block") / 30.,
                number(m, "hp") / number(m, "max_hp").max(1.),
                intent_dmg(m) / 40.,
                power(m, "VULNERABLE") / 5.,
                power(m, "WEAK") / 5.,
                power(m, "STRENGTH") / 10.,
                power(m, "ARTIFACT") / 4.,
                power(m, "INTANGIBLE") / 4.,
                power(m, "THORNS") / 10.,
            ];
            v[46..58].copy_from_slice(&y);
        }
        if let Some(j) = act.get("slot").and_then(Value::as_u64) {
            if let Some(x) = entries(bag, "potions").get(j as usize) {
                id[4] = vocab::load().id(Reg::Potion, x.as_str());
            }
        }
        v[58] = (a as f32) / (d.obs_actions.len() as f32).max(1.);
        v[59] = (d.obs_actions.len() as f32) / 24.;
        v[60] = incoming.min(block) / 40.;
        choices.push(CompactOption { f: v, ids: id });
    }
    Some(CompactTurn { f, ids, choices })
}
include!("compact_native8.rs");
