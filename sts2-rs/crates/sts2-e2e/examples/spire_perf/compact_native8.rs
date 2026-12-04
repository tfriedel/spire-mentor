#[inline]
fn static_vocab_id(reg: Reg, name: Option<&'static str>) -> u16 {
    use std::cell::Cell;
    thread_local! {
        static NAMES: [Cell<(usize, usize, usize, u8, u16)>; 1024] =
            const { [const { Cell::new((0,0,0,0,0)) }; 1024] };
    }
    let name = match name {
        Some(n) if !n.is_empty() => n,
        _ => return 0,
    };
    let table = vocab::load();
    let owner = table as *const _ as usize;
    let addr = name.as_ptr() as usize;
    let j = ((addr >> 2) ^ (addr >> 12) ^ (reg as usize * 101)) & 1023;
    NAMES.with(|cache| {
        let (previous, key, len, domain, id) = cache[j].get();
        if owner == previous && addr == key && name.len() == len && reg as u8 == domain {
            return id;
        }
        let id = table.id(reg, Some(name));
        cache[j].set((owner, addr, name.len(), reg as u8, id));
        id
    })
}
fn compact_native(d: &Decision, rm: &sts2_core::run_manager::RunManager) -> Option<CompactTurn> {
    native_features(d, rm, true)
}
fn native_features(
    d: &Decision,
    rm: &sts2_core::run_manager::RunManager,
    rich: bool,
) -> Option<CompactTurn> {
    if d.dtype != sts2_e2e::contracts::dt::COMBAT_TURN {
        return None;
    }
    use sts2_core::{CreatureUid, Intent};
    let cv = d.combat.as_ref()?;
    let num_hand = cv.compact_hand_len();
    let bv = &cv.bv;
    let player = &bv.player;
    let preview = cv.cached_preview.as_ref();
    if rich && preview.is_none() {
        return None;
    }
    let rl = if rich {
        Some(cv.compact_rollout().unwrap_or_else(|| {
            let old = Rl2::of(bv);
            let sf = old.state[..32].try_into().unwrap();
            let rows = old
                .x
                .iter()
                .zip(&old.keys)
                .map(|(x, k)| (x[..24].try_into().unwrap(), hashname(k)))
                .collect();
            (sf, rows)
        }))
    } else {
        None
    };
    if rl
        .as_ref()
        .is_some_and(|(_, rows)| rows.len() != d.action_count())
    {
        return None;
    }
    let mut f = [0f32; SF];
    let mut ids = [0u16; SI];
    if let Some((state, _)) = &rl {
        f[..32].copy_from_slice(state);
    }
    let hp = player.current_hp.clamp(0, player.max_hp.max(1)) as f32;
    let block = player.block.max(0) as f32;
    let energy = player.energy.max(0) as f32;
    let mut powers = bv
        .player
        .creature_uid
        .and_then(|u| bv.creatures.iter().find(|c| c.id == u.0))
        .map(|c| c.powers.to_vec())
        .unwrap_or_default();
    for &u in &player.powers {
        if !powers.contains(&u) {
            powers.push(u);
        }
    }
    for (i, uid) in powers.iter().enumerate() {
        let w = bv.powers.get_by_id(uid.0)?;
        let name = w.kind.python_name();
        if i < 12 {
            ids[18 + i] = static_vocab_id(Reg::Power, Some(name));
            if i < 6 {
                f[68 + i] = w.amount as f32 / 10.;
            }
        }
        if let Some(k) = [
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
        .position(|&x| x == name)
        {
            if f[52 + k] == 0. {
                f[52 + k] = w.amount as f32 / 10.;
            }
        }
    }
    let mut enemies = Vec::with_capacity(bv.enemy_uids.len());
    let (mut incoming, mut total_hp) = (0f32, 0f32);
    for (i, uid) in bv.enemy_uids.iter().enumerate() {
        let e = bv.creatures.iter().find(|e| e.id == uid.0)?;
        let name = e.species?.python_name();
        let id = static_vocab_id(Reg::Monster, Some(name));
        if i < 6 {
            ids[12 + i] = id;
        }
        let ehp = e.current_hp.clamp(0, e.max_hp.max(1)) as f32;
        let eblock = e.block.max(0) as f32;
        let intent = match e.intent {
            Some(Intent::Attack { damage }) | Some(Intent::DeathBlow { damage }) => {
                Some((damage, 1))
            }
            Some(Intent::MultiAttack { damage, hits }) => Some((damage, i32::from(hits))),
            _ => None,
        };
        let dmg = intent.map_or(0., |(damage, times)| {
            sts2_core::combat_loop::preview_damage_to_player(
                bv,
                sts2_core::hooks::CreatureRef::Enemy(CreatureUid(e.id)),
                damage,
                sts2_core::hooks::ValueProps::MOVE,
                None,
            ) as f32
                * times.max(1) as f32
        });
        let mut ep = [0f32; 6];
        for u in &e.powers {
            let pow = bv.powers.get_by_id(u.0)?;
            let j = match pow.kind.python_name() {
                "VULNERABLE" => 0,
                "WEAK" => 1,
                "STRENGTH" => 2,
                "ARTIFACT" => 3,
                "INTANGIBLE" => 4,
                "THORNS" => 5,
                _ => continue,
            };
            if ep[j] == 0. {
                ep[j] = pow.amount as f32;
            }
        }
        if e.current_hp > 0 {
            incoming += dmg;
        }
        total_hp += ehp + eblock;
        enemies.push((
            id,
            ehp,
            eblock,
            [
                i as f32 / 5.,
                ehp / 100.,
                e.max_hp.max(1) as f32 / 100.,
                eblock / 30.,
                ehp / e.max_hp.max(1) as f32,
                dmg / 40.,
                ep[0] / 5.,
                ep[1] / 5.,
                ep[2] / 10.,
                ep[3] / 4.,
                ep[4] / 4.,
                ep[5] / 10.,
            ],
        ));
    }
    let general = [
        hp / 100.,
        player.max_hp.max(1) as f32 / 100.,
        hp / player.max_hp.max(1) as f32,
        block / 30.,
        energy / 5.,
        sts2_core::combat_loop::effective_max_energy(bv) as f32 / 5.,
        (incoming - block).max(0.) / 40.,
        incoming / 40.,
        total_hp / 150.,
        cv.turn as f32 / 20.,
        d.act as f32 / 3.,
        d.floor as f32 / 60.,
        num_hand as f32 / 10.,
        enemies.len() as f32 / 5.,
        d.members.len() as f32 / 20.,
        bv.relics.len() as f32 / 20.,
        player.potions.len() as f32 / 5.,
        bv.is_elite as u8 as f32,
        (cv.room == "boss") as u8 as f32,
        rm.run_state.master_deck.len() as f32 / 40.,
    ];
    f[32..52].copy_from_slice(&general);
    let (mut best_damage, mut best_block, mut sum_damage, mut sum_block) = (0f32, 0f32, 0f32, 0f32);
    for i in 0..num_hand {
        let c = cv.compact_card(i)?;
        if i < 12 {
            ids[i] = c.id;
        }
        let (dmg, blk) = if rich {
            let (ds, bs) = preview?;
            (
                ds[i].values().copied().max().unwrap_or(0).max(0) as f32,
                bs[i].unwrap_or(0) as f32,
            )
        } else {
            (0., 0.)
        };
        best_damage = best_damage.max(dmg);
        best_block = best_block.max(blk);
        sum_damage += dmg;
        sum_block += blk;
    }
    f[64] = best_damage / 40.;
    f[65] = best_block / 30.;
    f[66] = sum_damage / 100.;
    f[67] = sum_block / 60.;
    for (i, r) in bv.relics.iter().take(18).enumerate() {
        ids[30 + i] = static_vocab_id(Reg::Relic, Some(r.kind.python_name()));
    }
    for (i, c) in rm.run_state.master_deck.iter().take(24).enumerate() {
        ids[48 + i] = static_vocab_id(Reg::Card, Some(c.card_id.to_python_name()));
    }
    ids[72] = static_vocab_id(Reg::Encounter, cv.encounter_id);
    for (i, p) in player.potions.iter().take(5).enumerate() {
        ids[73 + i] = static_vocab_id(Reg::Potion, Some(p.python_name()));
    }
    let mut choices = Vec::with_capacity(d.members.len());
    for class in &d.members {
        let a = class[0];
        let (ci, ti, slot) = d.action_fields(a);
        let mut v = [0.; AF];
        let mut id = [0; AI];
        if let Some((_, rows)) = &rl {
            v[..24].copy_from_slice(&rows[a].0);
            id[5] = rows[a].1;
        }
        id[0] = 4096 + u16::from(d.kinds[a]);
        let en = ti.and_then(|i| enemies.get(i));
        if let Some(i) = ci.filter(|&i| i < num_hand) {
            let c = cv.compact_card(i)?;
            id[1] = c.id;
            id[2] = c.enchant;
            let (dam, blk) = if rich {
                let (ds, bs) = preview?;
                let dm = &ds[i];
                (
                    ti.and_then(|j| dm.get(&j))
                        .copied()
                        .unwrap_or_else(|| dm.values().copied().max().unwrap_or(0))
                        as f32,
                    bs[i].unwrap_or(0) as f32,
                )
            } else {
                (0., 0.)
            };
            let cost = c.cost;
            v[24..40].copy_from_slice(&[
                i as f32 / 10.,
                cost / 3.,
                c.base_cost / 3.,
                c.damage / 30.,
                c.block / 20.,
                dam / 40.,
                blk / 30.,
                c.upgraded,
                c.calculated / 40.,
                (energy - cost) / 5.,
                (incoming - block - blk).max(0.) / 40.,
                dam / best_damage.max(1.),
                blk / best_block.max(1.),
                c.enchant_amount / 10.,
                c.stacks / 10.,
                class.len() as f32 / 5.,
            ]);
            for (j, bit) in [1u8, 4, 2, 8, 16, 32].iter().enumerate() {
                v[40 + j] = (c.flag_bits & bit != 0) as u8 as f32;
            }
            if let Some((_, h, b, _)) = en {
                v[61] = (dam >= h + b) as u8 as f32;
                v[62] = (h + b - dam).max(0.) / 80.;
            }
        }
        if let Some((kind, _, _, a)) = en {
            id[3] = *kind;
            v[46..58].copy_from_slice(a);
        }
        if let Some(j) = slot {
            if let Some(p) = player.potions.get(j as usize) {
                id[4] = static_vocab_id(Reg::Potion, Some(p.python_name()));
            }
        }
        v[58] = a as f32 / (d.action_count() as f32).max(1.);
        v[59] = d.action_count() as f32 / 24.;
        v[60] = incoming.min(block) / 40.;
        if !rich {
            v[29..31].fill(0.);
            v[34..37].fill(0.);
            v[61..63].fill(0.);
        }
        choices.push(CompactOption { f: v, ids: id });
    }
    Some(CompactTurn { f, ids, choices })
}
