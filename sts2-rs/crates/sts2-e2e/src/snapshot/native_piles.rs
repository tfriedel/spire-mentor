use super::{json, pyjson, Value};
use std::cell::RefCell;
use std::collections::HashMap;
use sts2_core::cards::{Card, CardType, VarKey};
use sts2_core::{CardUid, CombatState, PowerKind};

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Face {
    id: &'static str,
    kind: &'static str,
    up: bool,
    base: i32,
    cost: i32,
    damage: i32,
    block: i32,
    calculated: Option<i32>,
    flags: u8,
    enchant: Option<(&'static str, i32)>,
    affliction: Option<(&'static str, i32)>,
}
impl Face {
    fn read(state: &CombatState, card: &Card, mods: bool, hex: bool, in_hand: bool) -> Self {
        let mut flags = 0;
        if sts2_core::card_effects::card_ethereal_inst(card)
            || card.combat_var(VarKey::EtherealThisCombat) == 1
            || (hex && sts2_core::combat_loop::card_is_hexed(card))
        {
            flags |= 1;
        }
        if sts2_core::card_effects::card_innate_inst(card) {
            flags |= 2;
        }
        if sts2_core::card_effects::card_unplayable_inst(card) {
            flags |= 4;
        }
        if in_hand {
            if sts2_core::card_effects::card_sly_in(card.card_id, state.game_version)
                || state.player.sly_this_combat.contains(&card.uid)
            {
                flags |= 8;
            } else if state.player.sly_this_turn.contains(&card.uid) {
                flags |= 16;
            }
            if !sts2_core::card_effects::card_retain_inst(card)
                && state.player.retain_this_turn.contains(&card.uid)
            {
                flags |= 32;
            }
        }
        Self {
            id: card.card_id.to_python_name(),
            kind: match card.card_type {
                CardType::Status => "status",
                CardType::Curse => "curse",
                _ => "card",
            },
            up: card.upgraded,
            base: if card.base_cost() < 0 {
                i32::from(card.base_cost())
            } else {
                card.local_cost().max(0)
            },
            cost: sts2_core::hooks::effective_card_cost_inst_with_mask(state, card, card.uid, mods),
            damage: card.base_damage,
            block: card.base_block,
            calculated: sts2_content::cards::preview::calculated_value(state, card, None),
            flags,
            enchant: card.enchantments.first().map(|(id, n)| (id.wire_name(), n)),
            affliction: card.affliction.map(|a| {
                (
                    sts2_wire::state_dict::card_affliction_kind_wire_name(a.kind),
                    a.stacks,
                )
            }),
        }
    }

    fn object(self) -> Value {
        let mut v = json!({"id":self.id,"kind":self.kind,"upgraded":self.up,
                         "base_cost":self.base,"base_damage":self.damage,"base_block":self.block,"cost":self.cost});
        let m = v.as_object_mut().unwrap();
        if let Some(x) = self.calculated {
            m.insert("calculated_value".into(), x.into());
        }
        if self.flags != 0 {
            let flags = [
                (1, "ethereal"),
                (2, "innate"),
                (32, "retain_turn"),
                (8, "sly"),
                (16, "sly_turn"),
                (4, "unplayable"),
            ]
            .into_iter()
            .filter(|&(bit, _s)| self.flags & bit != 0)
            .map(|(_bit, s)| Value::from(s))
            .collect();
            m.insert("flags".into(), Value::Array(flags));
        }
        if let Some((id, n)) = self.enchant {
            m.insert("enchantment".into(), id.into());
            m.insert("enchantment_amount".into(), n.into());
        }
        if let Some((id, n)) = self.affliction {
            m.insert("affliction".into(), id.into());
            m.insert("affliction_stacks".into(), n.into());
        }
        v
    }
}
use std::sync::Arc;

#[derive(Clone, Copy, Debug)]
pub struct CardNumbers {
    pub id: u16,
    pub enchant: u16,
    pub cost: f32,
    pub base_cost: f32,
    pub damage: f32,
    pub block: f32,
    pub upgraded: f32,
    pub calculated: f32,
    pub enchant_amount: f32,
    pub stacks: f32,
    pub flag_bits: u8,
}
#[derive(Debug)]
pub(crate) struct EncodedFace {
    pub(crate) small: CardNumbers,
    pub(crate) id: u16,
    pub(crate) upgraded: bool,
    pub(crate) enchanted: bool,
    pub(crate) cat: Vec<i16>,
    pub(crate) numbers: Vec<f32>,
    order: String,
    pub(crate) prototype: Value,
    pub(crate) escaped: String,
}

#[derive(Clone, Debug)]
pub(crate) struct HandFace {
    pub(crate) face: Arc<EncodedFace>,
    pub(crate) variables: [i32; 8],
}
#[derive(Clone, Debug)]
pub(crate) struct Piles {
    pub(crate) hand: Vec<HandFace>,
    // Unknown draw, discard, exhaust, pinned top, pinned bottom, in play.
    pub(crate) groups: [Vec<(Arc<EncodedFace>, usize)>; 6],
    pub(crate) lengths: [usize; 6],
}
type Cache = HashMap<Face, Arc<EncodedFace>>;
thread_local! {
    // Keys include live costs, upgrades, and status values; the cache is cleared at its size cap.
    #[allow(clippy::disallowed_methods)]
    static FACES: RefCell<(Option<sts2_core::GameVersion>,Cache)> = RefCell::new((None,HashMap::new()));
}
fn get_face(cache: &mut Cache, f: Face) -> Arc<EncodedFace> {
    cache
        .entry(f)
        .or_insert_with(|| {
            let v = f.object();
            let (cat, numbers) = crate::sctx::card_template(&v);
            let card_id = crate::vocab::load().id(crate::vocab::Reg::Card, Some(f.id));
            let small = CardNumbers {
                id: card_id,
                enchant: crate::vocab::load()
                    .id(crate::vocab::Reg::Enchantment, f.enchant.map(|e| e.0)),
                cost: f.cost as f32,
                base_cost: f.base as f32,
                damage: f.damage as f32,
                block: f.block as f32,
                upgraded: f32::from(u8::from(f.up)),
                calculated: f.calculated.unwrap_or(0) as f32,
                enchant_amount: f.enchant.map_or(0, |e| e.1) as f32,
                stacks: f.affliction.map_or(0, |a| a.1) as f32,
                flag_bits: f.flags,
            };
            Arc::new(EncodedFace {
                small,
                id: card_id,
                upgraded: f.up,
                enchanted: f.enchant.is_some_and(|(id, _)| !id.is_empty()),
                escaped: pyjson::dumps(&Value::String(pyjson::dumps(&v))),
                order: pyjson::dumps(&v),
                prototype: v,
                cat,
                numbers,
            })
        })
        .clone()
}
fn multiset(
    faces: impl Iterator<Item = Face>,
    cache: &mut Cache,
) -> Vec<(Arc<EncodedFace>, usize)> {
    let mut counts: Vec<(Face, usize)> = Vec::new();
    for f in faces {
        if let Some((_, n)) = counts.iter_mut().find(|(g, _)| *g == f) {
            *n += 1;
        } else {
            counts.push((f, 1));
        }
    }
    let mut groups: Vec<_> = counts
        .into_iter()
        .map(|(f, n)| (get_face(cache, f), n))
        .collect();
    groups.sort_unstable_by(|a, b| a.0.order.cmp(&b.0.order));
    groups
}
pub(crate) fn project(state: &CombatState, full: bool) -> Result<Piles, String> {
    let p = &state.player;
    let mods = sts2_core::hooks::modify_card_cost_listeners_present(state);
    let hex = state.player_power_amount(PowerKind::Hex) > 0;
    let resolve = |u: &CardUid| -> Result<&Card, String> {
        state
            .cards
            .get(u.get() as usize - 1)
            .filter(|c| c.uid == *u)
            .or_else(|| state.cards.iter().find(|c| c.uid == *u))
            .ok_or_else(|| format!("missing pile card {}", u.get()))
    };
    let face = |u: &CardUid| -> Result<Face, String> {
        Ok(Face::read(state, resolve(u)?, mods, hex, false))
    };
    let draw: Vec<_> = if full {
        p.draw.iter().map(face).collect::<Result<_, _>>()?
    } else {
        Vec::new()
    };
    let discard: Vec<_> = if full {
        p.discard.iter().map(face).collect::<Result<_, _>>()?
    } else {
        Vec::new()
    };
    let exhaust: Vec<_> = if full {
        p.exhaust.iter().map(face).collect::<Result<_, _>>()?
    } else {
        Vec::new()
    };
    let play: Vec<_> = if full {
        p.play.iter().map(face).collect::<Result<_, _>>()?
    } else {
        Vec::new()
    };
    FACES.with(|cell| {
        let mut entry = cell.borrow_mut();
        let version = Some(crate::build::current());
        if entry.0 != version || entry.1.len() > 4096 {
            entry.0 = version;
            entry.1.clear();
        }
        let cache = &mut entry.1;
        let mut groups: [Vec<(Arc<EncodedFace>, usize)>; 6] = std::array::from_fn(|_| Vec::new());
        if full {
            let mut pinned = vec![false; draw.len()];
            for (g, pins) in [
                (3, p.pinned_top.as_slice()),
                (4, p.pinned_bottom.as_slice()),
            ] {
                groups[g] = pins
                    .iter()
                    .filter_map(|u| p.draw.iter().position(|v| v == u))
                    .map(|i| {
                        pinned[i] = true;
                        (get_face(cache, draw[i]), 1)
                    })
                    .collect();
            }
            groups[0] = multiset(
                draw.into_iter()
                    .zip(pinned)
                    .filter_map(|(f, p)| (!p).then_some(f)),
                cache,
            );
            groups[1] = multiset(discard.into_iter(), cache);
            groups[2] = multiset(exhaust.into_iter(), cache);
            groups[5] = play.into_iter().map(|f| (get_face(cache, f), 1)).collect();
        }
        let lengths = std::array::from_fn(|i| groups[i].iter().map(|(_, n)| n).sum());
        let mut hand = Vec::with_capacity(p.hand.len());
        for u in &p.hand {
            let c = resolve(u)?;
            let face = get_face(cache, Face::read(state, c, mods, hex, true));
            let mut variables = [0; 8];
            for (k, v) in &c.combat_vars {
                let name = sts2_wire::state_dict::var_key_wire_name(k);
                if let Some(i) = crate::env::FACE_VARS.iter().position(|&s| s == name) {
                    variables[i] = v;
                } else if name == "generic"
                    && crate::env::GENERIC_FACE_CARDS.contains(&c.card_id.to_python_name())
                {
                    variables[7] = v;
                }
            }
            hand.push(HandFace { face, variables });
        }
        Ok(Piles {
            hand,
            groups,
            lengths,
        })
    })
}
