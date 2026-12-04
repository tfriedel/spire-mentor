//! `ppo.e2e.env.E2EEnv`'s decision driver at inference (default `EnvConfig`:
//! no tokenizer, no capture, no teacher): one Ironclad A10 v0.111.0 run as a
//! stream of stored decisions.
//!
//! ```rust,ignore
//! let mut env = E2eEnv::new(seed);
//! let mut s = env.reset();
//! while let Step::Decision(d) = s {
//!     s = env.step(student.choose(&d, env.rm()));   // a merged-class index
//! }
//! ```
//!
//! What it does, as the Python does it:
//!
//! * **Out of combat** (`_RunEnv._advance`): binds an event before reading
//!   its options (`materialize_event`), masks a full-belt `shop_buy_potion`
//!   (`mask_rejectable`), auto-takes a lone action, and otherwise classifies
//!   the actions (`contracts::classify_ooc`), keys them
//!   (`contracts::ooc_class_keys` over `contracts::ooc_payloads` of the
//!   decision's [`observe`]) and merges them; one merged class is applied
//!   without a decision.
//! * **In combat** (`E2EEnv._combat`): a fight is recognised by its action
//!   kinds (never by `phase()`), starts and ends with the fight's
//!   [`IntentLog`], and every step is classified on the true state and keyed
//!   on the belief view (`cs.belief_view(0)`): `merged_classes`. A lone legal
//!   action or a lone merged class is applied without a decision.
//! * **Step** (`E2EEnv.step(c)`): applies class `c`'s representative (its
//!   first member), a combat action through `combat_to_rm`.
//!
//! The IntentLog sees every combat step that can change it: it records only a
//! round's first snapshot, so a forced step later in a round skips the
//! snapshot (`FAST_PATHS`). The choose fast path (an outcome key only for
//! choose actions whose selected content another choose shares) is Python's
//! default too, and the outcome key of an unshared choose is `""`.
//!
//! Not ported (inference needs none of it): rewards, units, F9 invariant
//! sampling, practice capture, the row batch, counters.
//!
//! ## Over an existing run
//!
//! [`Driver`] is the env without the run: [`Driver::peek`] says what the env
//! does at a run position (a forced step, a decision, the end) without
//! applying anything, and [`Driver::apply`] / [`Driver::apply_with`] apply
//! one action with the env's bookkeeping. [`E2eEnv`] is `loop { peek; apply }`
//! over its own run; a host that owns the run (the workbench) peeks once per
//! position and applies what it chose, and so plays exactly the env's run.
//!
//! A driver that starts late (a run the host already moved) lacks what it
//! would have seen:
//!
//! * **the fight's [`IntentLog`]** (the snapshot's `ehist`, a policy input):
//!   rebuilt by showing the driver every combat position the run passed
//!   through since the fight started, at least the first of every round
//!   ([`Driver::observe_combat_position`], or [`Driver::set_intent_log`]).
//!   Without it the history starts empty at the current round, which only
//!   changes `ehist`.
//! * **`grant_picked`** (`Selection.picked` on a `CARD_GRANT` decision): the
//!   grant picks applied since the open grant opened
//!   ([`Driver::set_grant_picked`]; a move the host applies behind the
//!   driver's back is counted by [`Driver::note_external`]).
//! * **fight tracking** (fight sequence number, rows this fight, last round):
//!   only the per-fight decision cap and the round-reset fallback read it; a
//!   fresh driver starts the fight at the first combat position it sees.

use serde_json::{json, Value};
use smallvec::SmallVec;
pub use sts2_core::potions::CharacterId;
use sts2_core::run_manager::{Phase, RunAction, RunManager};
use sts2_core::{Action, CombatState};
use sts2_wire::emit::names::{character_str, phase_str, result_str};
use sts2_wire::emit::run_manager as emit_rm;

use crate::contracts::{self as ct, ak, dt, SchemaError, Selection};
use crate::intent_log::IntentLog;
use crate::pyjson::{self, as_int, get, get_null, list_or_empty, truthy};
use crate::snapshot;

/// The all-character campaign's build (v0.111.0). A run builder here plays
/// the current table build instead (`build::current`: the lane's, or the
/// net's a host entered), so the Fool's v0.113.0 net gets v0.113.0 runs.
pub const GAME_VERSION: &str = "v0.111.0";
/// The campaign ascension (`factory.ASCENSION`).
pub const ASCENSION: u8 = 10;
/// All steps, forced ones included (`MAX_RUN_STEPS`): a backstop.
pub const MAX_RUN_STEPS: u64 = 200_000;

/// Per-copy card variables that change the card face (`FACE_VARS`): a play
/// key is refined by the ones a card carries. `enchantment_used`: Vigorous
/// adds its amount until the card's first play, and an Anger clone made in
/// `OnPlay` keeps it, so a spent and a fresh copy preview differently (#1097).
pub const FACE_VARS: [&str; 7] = [
    "rampage_damage",
    "claw_buff",
    "genetic_algorithm_block",
    "ritual_dagger_damage",
    "momentum_damage",
    "ethereal_this_combat",
    "enchantment_used",
];

/// Cards whose `generic` combat var is part of their face
/// (`GENERIC_FACE_CARDS`, GH #1854): Mad Science keeps its TinkerTime mode
/// (Attack / Skill / Power) and rider there. On every other card `generic` is
/// a scratch counter, so it refines only these.
pub const GENERIC_FACE_CARDS: [&str; 1] = ["MAD_SCIENCE"];

/// The run-level forms of combat actions (`COMBAT_RUN_KINDS`). A fight's
/// `discard_potion` rides on a run with the potion popup ("ooc-potion",
/// GH #1606); the env plays combat from `cs.legal_actions()`, which has none.
const COMBAT_RUN_KINDS: [&str; 6] = [
    "play_card",
    "end_turn",
    "drink_potion",
    "combat_resolve_choice",
    "combat_resolve_choice_take_first",
    "discard_potion",
];

/// The run actions the run encoder need not encode (`FILL_RUN_ACTIONS`): the
/// potion popup's ("ooc-potion", GH #1606) and the reward screen's ("#1069",
/// GH #1620). The screen's own actions must still have a surface.
pub(crate) const FILL_RUN_ACTIONS: [&str; 5] = [
    "use_potion_ooc",
    "discard_potion",
    "take_reward",
    "skip_reward",
    "proceed_rewards",
];

/// The run-action kinds the run encoder has a surface for
/// (`encoder._KIND_SURFACE`, `assert_encodable`).
pub(crate) const ENCODABLE: [&str; 21] = [
    "move",
    "pick_card_reward",
    "sacrifice_card_reward",
    "pick_relic_reward",
    "skip_relic",
    "pick_boss_relic",
    "smith_card",
    "remove_deck_card",
    "upgrade_deck_card",
    "transform_deck_card",
    "enchant_deck_card",
    "grant_deck_card",
    "shop_buy_card",
    "shop_buy_relic",
    "shop_buy_potion",
    "shop_remove_card",
    "leave_shop",
    "rest_option",
    "event_choice",
    "collect_treasure",
    "potion_swap",
];

const DECK_MUTATION: [&str; 5] = [
    "remove_deck_card",
    "upgrade_deck_card",
    "transform_deck_card",
    "enchant_deck_card",
    "grant_deck_card",
];

pub(crate) type R<T> = Result<T, String>;

pub(crate) fn schema(e: SchemaError) -> String {
    e.to_string()
}

pub(crate) fn action_name(a: &Value) -> &str {
    get(a, "action").and_then(Value::as_str).unwrap_or("")
}

/// Install the engine's content registries (cards, relics, potions) and the
/// co-op teammate policy, as `import sts2_rs` does. Idempotent; every env
/// constructor calls it. Without it relic and potion effects silently no-op
/// on the run path (Burning Blood never heals).
pub fn ensure_engine_installed() {
    sts2_content::cards::dispatch::install_default_registry();
    sts2_content::relics::dispatch::ensure_installed();
    sts2_content::potions::dispatch::ensure_installed();
    sts2_core::coop::register_teammate_policy(sts2_mcts::expert::teammate_policy);
}

/// The campaign run for `seed`: `factory.new_run` (Ironclad, A10, v0.111.0,
/// Neow start, `act1="roll"`, `mode="agent"`, interactive potion swap on),
/// built as `sts2_rs.RunManager(...)` builds it.
///
/// # Panics
///
/// If `seed` is outside `[0, 2**31)` (the factory's assert).
#[must_use]
pub fn new_run(seed: i64) -> RunManager {
    new_run_at(seed, ASCENSION)
}

/// [`new_run`] at another ascension (the workbench lets the player pick
/// one; the student only ever trained at [`ASCENSION`]).
///
/// # Panics
///
/// If `seed` is outside `[0, 2**31)`.
#[must_use]
pub fn new_run_at(seed: i64, ascension: u8) -> RunManager {
    new_run_for(seed, CharacterId::Ironclad, ascension)
}

/// The characters the all-character student (GH #1197) plays, in the
/// schema's order (`ppo.e2e.factory.CHARACTERS`).
pub const CHARACTERS: [CharacterId; 5] = [
    CharacterId::Ironclad,
    CharacterId::Silent,
    CharacterId::Defect,
    CharacterId::Regent,
    CharacterId::Necrobinder,
];

/// The characters a build's students play: [`CHARACTERS`], and from
/// v0.113.0 on The Fool too (`build.characters`, GH #1535).
#[must_use]
pub fn characters_for(gv: sts2_core::GameVersion) -> &'static [CharacterId] {
    const LATER: [CharacterId; 6] = [
        CharacterId::Ironclad,
        CharacterId::Silent,
        CharacterId::Defect,
        CharacterId::Regent,
        CharacterId::Necrobinder,
        CharacterId::Fool,
    ];
    if gv == sts2_core::GameVersion::V0_111_0 {
        &CHARACTERS
    } else {
        &LATER
    }
}

/// One of [`CHARACTERS`] by name (any case).
///
/// # Errors
///
/// A name that is not one of [`CHARACTERS`].
pub fn parse_character(name: &str) -> Result<CharacterId, String> {
    parse_character_for(name, sts2_core::GameVersion::V0_111_0)
}

/// One of `gv`'s characters ([`characters_for`]) by name (any case).
///
/// # Errors
///
/// A name that is not one of them.
pub fn parse_character_for(name: &str, gv: sts2_core::GameVersion) -> Result<CharacterId, String> {
    characters_for(gv)
        .iter()
        .copied()
        .find(|c| character_str(*c).eq_ignore_ascii_case(name.trim()))
        .ok_or_else(|| format!("the e2e student does not play {name:?}"))
}

/// [`new_run_at`] for `character` (the all-character student, GH #1197:
/// `factory.new_run(seed, character=...)`).
///
/// # Panics
///
/// If `seed` is outside `[0, 2**31)`.
#[must_use]
pub fn new_run_for(seed: i64, character: CharacterId, ascension: u8) -> RunManager {
    assert!(
        (0..1_i64 << 31).contains(&seed),
        "seed {seed} outside [0, 2**31)"
    );
    ensure_engine_installed();
    let gv = crate::build::current();
    let master_seed = u64::try_from(seed).unwrap_or(0);
    let effective_seed = i32::try_from(seed).unwrap_or(0);
    let rm = sts2_content::run_callbacks::new_run_manager_for_character_with_ascension(
        effective_seed,
        character,
        ascension,
    );
    finish_run(rm, gv, master_seed)
}

/// The game's seed alphabet (`SeedHelper._characters`: no `O`, no `I`).
const GAME_SEED_ALPHABET: &str = "0123456789ABCDEFGHJKLMNPQRSTUVWXYZ";

/// A typed game seed as the game reads it (`SeedHelper.CanonicalizeSeed`:
/// upper-cased, `O`→`0`, `I`→`1`, trimmed).
///
/// # Errors
///
/// The seed is empty, or has a character outside the game's alphabet.
pub fn canonical_game_seed(seed: &str) -> Result<String, String> {
    let s = sts2_core::canonicalize_seed(seed);
    if s.is_empty() {
        return Err("the seed is empty".to_string());
    }
    if let Some(c) = s.chars().find(|c| !GAME_SEED_ALPHABET.contains(*c)) {
        return Err(format!(
            "seed character '{c}' is not in the game's alphabet"
        ));
    }
    Ok(s)
}

/// [`new_run_at`] for a game seed string: the run the v0.111.0 game deals for
/// `seed` (canonicalised, then `RunRngSet`'s XxHash64), with the same setup.
///
/// # Errors
///
/// See [`canonical_game_seed`].
pub fn new_run_from_game_seed(seed: &str, ascension: u8) -> Result<RunManager, String> {
    new_run_from_game_seed_for(seed, CharacterId::Ironclad, ascension)
}

/// [`new_run_from_game_seed`] for `character`.
///
/// # Errors
///
/// See [`canonical_game_seed`].
pub fn new_run_from_game_seed_for(
    seed: &str,
    character: CharacterId,
    ascension: u8,
) -> Result<RunManager, String> {
    let canonical = canonical_game_seed(seed)?;
    ensure_engine_installed();
    let gv = crate::build::current();
    let master_seed = gv.run_seed_hash(&canonical);
    // The i32 view `sts2_rs.RunManager(string_seed=...)` constructs with.
    #[allow(clippy::cast_possible_truncation)]
    let effective_seed = master_seed as i32;
    let rm = sts2_content::run_callbacks::new_run_manager_for_character_with_ascension(
        effective_seed,
        character,
        ascension,
    );
    Ok(finish_run(rm, gv, master_seed))
}

/// The campaign's run setup shared by [`new_run_at`] and
/// [`new_run_from_game_seed`].
fn finish_run(rm: RunManager, gv: sts2_core::GameVersion, master_seed: u64) -> RunManager {
    let mut rm = rm
        .with_game_version(gv)
        .with_run_seed(master_seed)
        .with_neow_start();
    rm.run_state.interactive_card_removal = false;
    rm.run_state.interactive_card_upgrade = false;
    rm.run_state.interactive_card_transform = false;
    rm.run_state.interactive_potion_swap = true;
    rm.run_state.direct_event_relic_grant = false;
    rm.run_state.set_agent_decisions();
    let mut rm = rm.with_rolled_act1();
    sts2_content::run_callbacks::initialize_run_setup(&mut rm);
    rm
}

/// Whether a run-level action list is a fight's (`is_combat`: by kind).
#[must_use]
/// The player's current HP: the fight's while one is on, else the run's.
pub fn hp_now(rm: &RunManager) -> i64 {
    rm.combat.as_ref().map_or_else(
        || i64::from(rm.run_state.current_hp),
        |c| i64::from(c.player.current_hp),
    )
}

pub fn is_combat(actions: &[Value]) -> bool {
    !actions.is_empty()
        && actions
            .iter()
            .all(|a| COMBAT_RUN_KINDS.contains(&action_name(a)))
}

/// `ppo.env.classify_surface(phase, actions)`.
#[must_use]
pub fn classify_surface(phase: &str, actions: &[Value]) -> Option<&'static str> {
    if actions
        .first()
        .is_some_and(|a| action_name(a) == "smith_card")
    {
        return Some("card-pick");
    }
    if !actions.is_empty()
        && actions
            .iter()
            .all(|a| DECK_MUTATION.contains(&action_name(a)))
    {
        return Some("card-pick");
    }
    if !actions.is_empty() && actions.iter().all(|a| action_name(a) == "potion_swap") {
        return Some("potion-swap");
    }
    match phase {
        "map_choice" => Some("path"),
        "card_reward" | "boss_relic" => Some("card-pick"),
        "event" => Some("event"),
        "shop" => Some("shop"),
        "rest_site" => Some("rest"),
        "treasure" => Some("treasure"),
        _ => None,
    }
}

/// `ppo.env.mask_rejectable`: in a shop with a full belt, drop
/// `shop_buy_potion` (a graceful no-op the engine accepts).
#[must_use]
pub fn mask_rejectable(rm: &RunManager, phase: &str, actions: Vec<Value>) -> Vec<Value> {
    if rm.deck_select_cancelable() {
        // GH #1790: Smith's and Cook's cancel on a `deck_select_screens` run
        // is never offered (no kind names it), nor a reward-screen card
        // removal's (GH #2087): the student declines it with
        // `skip_reward` / `proceed_rewards` instead.
        let masked: Vec<Value> = actions
            .iter()
            .filter(|a| action_name(a) != "confirm_deck_selection")
            .cloned()
            .collect();
        return if masked.is_empty() { actions } else { masked };
    }
    if phase == "event" {
        // A run that shows a human the lethal event options (the workbench's
        // `offer_lethal_event_options`) still hides them from the student,
        // as every agent-mode run does. A surviving option always remains.
        let withheld = sts2_content::events::dispatch::agent_withheld_event_options(&rm.run_state);
        if withheld.is_empty() {
            return actions;
        }
        return actions
            .into_iter()
            .filter(|a| {
                let idx = get(a, "idx").and_then(Value::as_u64);
                !(action_name(a) == "event_choice"
                    && idx.is_some_and(|i| withheld.iter().any(|&w| w as u64 == i)))
            })
            .collect();
    }
    if phase != "shop" {
        return actions;
    }
    let held = emit_rm::potions(rm).len();
    if i64::try_from(held).unwrap_or(i64::MAX) < i64::from(rm.run_state.max_potion_slots) {
        return actions;
    }
    let masked: Vec<Value> = actions
        .iter()
        .filter(|a| action_name(a) != "shop_buy_potion")
        .cloned()
        .collect();
    if masked.is_empty() {
        actions
    } else {
        masked
    }
}

/// `ppo.env._drop_deck_select_picks` (GH #1790): on a pick-N deck select
/// picked into, the open kind's offer lists lose the picked positions (the
/// pick actions index the offer minus them) and `deck_select_picked_deck`
/// names the picked master-deck cards. A no-op otherwise.
fn drop_deck_select_picks(rm: &RunManager, o: &mut serde_json::Map<String, Value>) {
    let Some(kind) = rm.deck_select_picked_kind() else {
        return;
    };
    let picked = rm.deck_select_picked();
    let keys: &[&str] = match kind {
        "removal" => &["card_removal_options", "card_removal_option_enchantments"],
        "upgrade" => &["upgrade_select_deck_indices"],
        "transform" => &["transform_select_deck_indices"],
        _ => &["enchant_select_deck_indices"],
    };
    for k in keys {
        if let Some(Value::Array(a)) = o.get_mut(*k) {
            let kept: Vec<Value> = std::mem::take(a)
                .into_iter()
                .enumerate()
                .filter(|(i, _)| !picked.contains(i))
                .map(|(_, v)| v)
                .collect();
            *a = kept;
        }
    }
    o.insert(
        "deck_select_picked_deck".into(),
        json!(rm.deck_select_picked_deck_indices()),
    );
}

fn ench_list(v: Vec<Option<(String, i64)>>) -> Value {
    json!(v)
}

/// The ascension the observation carries (`R_ASC`, `bosses_left`): the
/// run's own, a rung of the standard ladder the student was trained on.
///
/// A Blitz run's `ascension_level` is not one: it is the Blitz level 0..=5,
/// a SET of standard levels (`AscensionHelper.GetLevelForBlitz`, GH #1347).
/// There the observation carries the standard level with the same fights
/// ([`sts2_core::runstate::RunState::combat_ascension`]: 0, 8 with
/// ToughEnemies, 9 with DeadlyEnemies), which is also what the fight's own
/// state holds. Standard and Dread runs are unchanged.
#[must_use]
pub fn obs_ascension(rm: &RunManager) -> i64 {
    i64::from(rm.run_state.combat_ascension())
}

/// `ppo.env.observe(rm, phase, surface, seed, ascension)`: the run
/// observation (`run_obs`), as Python's dict serializes. Binds the event on an
/// event surface (idempotent).
pub fn observe(
    rm: &mut RunManager,
    phase: &str,
    surface: Option<&str>,
    seed: i64,
    ascension: i64,
) -> Value {
    observe_surface(rm, phase, surface, seed, ascension, true)
}

fn observe_surface(
    rm: &mut RunManager,
    phase: &str,
    surface: Option<&str>,
    seed: i64,
    ascension: i64,
    serialize_map: bool,
) -> Value {
    let deck = emit_rm::master_deck_detailed(rm);
    let mut o = pyjson::obj();
    o.insert("phase".into(), json!(phase));
    o.insert("surface".into(), json!(surface));
    o.insert("seed".into(), json!(seed));
    o.insert("ascension".into(), json!(ascension));
    o.insert("deck".into(), json!(deck));
    o.insert(
        "deck_enchantments".into(),
        ench_list(emit_rm::master_deck_enchantments(rm)),
    );
    o.insert("relics".into(), json!(emit_rm::relics(rm)));
    o.insert("potions".into(), json!(emit_rm::potions(rm)));
    // The native tokenizer already freezes this map at its first read on each floor.
    if serialize_map {
        o.insert("map".into(), emit_rm::full_map(rm));
    }
    o.insert("map_coord".into(), json!(emit_rm::map_coord(rm)));
    // metrics_snapshot
    o.insert("ascension".into(), json!(obs_ascension(rm)));
    o.insert("total_floor".into(), json!(rm.run_state.total_floor));
    o.insert("act_index".into(), json!(rm.run_state.act_index));
    o.insert("act_floor".into(), json!(rm.run_state.act_floor));
    o.insert("hp".into(), json!(rm.run_state.current_hp));
    o.insert("max_hp".into(), json!(rm.run_state.max_hp));
    o.insert("gold".into(), json!(emit_rm::gold(rm)));
    o.insert("deck_size".into(), json!(deck.len()));
    o.insert(
        "num_upgraded".into(),
        json!(deck.iter().filter(|(_, u)| *u).count()),
    );
    o.insert("num_relics".into(), json!(emit_rm::relics(rm).len()));
    o.insert("num_potions".into(), json!(emit_rm::potions(rm).len()));
    match surface {
        Some("card-pick") => {
            let upgradable: Vec<usize> = rm
                .run_state
                .master_deck
                .iter()
                .enumerate()
                .filter(|(_, c)| c.is_upgradable())
                .map(|(i, _)| i)
                .collect();
            o.insert(
                "card_reward_option_ids".into(),
                json!(emit_rm::card_reward_option_ids(rm)),
            );
            o.insert(
                "card_reward_option_upgraded".into(),
                json!(emit_rm::card_reward_option_upgraded(rm)),
            );
            o.insert(
                "card_reward_option_enchantments".into(),
                ench_list(emit_rm::card_reward_option_enchantments(rm)),
            );
            o.insert(
                "card_reward_bundles".into(),
                json!(emit_rm::card_reward_bundles(rm)),
            );
            o.insert(
                "relic_reward_ids".into(),
                json!(emit_rm::relic_reward_ids(rm)),
            );
            o.insert(
                "boss_relic_options".into(),
                json!(emit_rm::boss_relic_options(rm)),
            );
            o.insert("smith_options".into(), json!(emit_rm::smith_options(rm)));
            o.insert(
                "smith_option_enchantments".into(),
                ench_list(emit_rm::smith_option_enchantments(rm)),
            );
            o.insert(
                "card_removal_options".into(),
                json!(emit_rm::card_removal_options(rm)),
            );
            o.insert(
                "card_removal_option_enchantments".into(),
                ench_list(emit_rm::card_removal_option_enchantments(rm)),
            );
            o.insert(
                "card_grant_options".into(),
                json!(emit_rm::card_grant_options(rm)),
            );
            o.insert(
                "card_grant_option_enchantments".into(),
                ench_list(emit_rm::card_grant_option_enchantments(rm)),
            );
            o.insert(
                "transform_select_deck_indices".into(),
                json!(rm.transform_eligible_deck_indices()),
            );
            o.insert(
                "enchant_select_deck_indices".into(),
                json!(rm.enchant_eligible_deck_indices()),
            );
            o.insert(
                "pending_enchantment".into(),
                json!(rm
                    .run_state
                    .pending_deck_enchants
                    .first()
                    .map(|p| p.enchantment.python_name())),
            );
            o.insert("upgrade_select_deck_indices".into(), json!(upgradable));
            drop_deck_select_picks(rm, &mut o);
        }
        Some("shop") => {
            o.insert("shop".into(), emit_rm::shop_inventory(rm));
        }
        Some("event") => {
            sts2_content::events::dispatch::bind_pending_event_callback(&mut rm.run_state);
            o.insert("event_name".into(), json!(current_event_name(rm)));
            o.insert("event_options".into(), emit_rm::event_option_infos(rm));
        }
        Some("rest") => {
            // `ppo.env.observe`: the engine's current option ids.
            let ids: Vec<&str> = rm
                .run_state
                .rest_site_options()
                .iter()
                .map(sts2_core::runstate::RestSiteOption::option_id)
                .collect();
            o.insert("rest_option_labels".into(), json!(ids));
        }
        Some("potion-swap") => {
            o.insert(
                "pending_potion_swap".into(),
                json!(rm
                    .run_state
                    .pending_potion_swaps
                    .first()
                    .map(|k| format!("{k:?}"))),
            );
        }
        _ => {}
    }
    Value::Object(o)
}

/// `rm.current_event_name()`.
#[must_use]
pub fn current_event_name(rm: &RunManager) -> Option<String> {
    rm.run_state
        .current_event
        .map(|id| id.python_name().to_string())
}

/// `fight_room(rm)`: `monster`, `elite` or `boss` (anything else reads as
/// `monster`).
#[must_use]
pub fn fight_room(rm: &RunManager) -> &'static str {
    match get(&emit_rm::current_room(rm), "room_type").and_then(Value::as_str) {
        Some("elite") => "elite",
        Some("boss") => "boss",
        _ => "monster",
    }
}

/// `combat_bench.oracle.combat_to_rm`: a `legal_actions` dict as the
/// `RunManager.take_action` dict.
///
/// # Errors
///
/// A kind with no run-action form.
pub fn combat_to_rm(a: &Value) -> R<Value> {
    Ok(match action_name(a) {
        "play" => json!({
            "action": "play_card",
            "hand_idx": get_null(a, "card_index"),
            "target_index": get_null(a, "target_index"),
        }),
        "drink_potion" | "potion" => json!({
            "action": "drink_potion",
            "potion_slot": get_null(a, "slot"),
            "target_index": get_null(a, "target_index"),
        }),
        "choose" => {
            let sel = list_or_empty(a, "selection").to_vec();
            if sel.len() <= 1 {
                json!({"action": "combat_resolve_choice", "option": sel.first().cloned()})
            } else {
                json!({"action": "combat_resolve_choice_selection", "selection": sel})
            }
        }
        "end_turn" => json!({"action": "end_turn"}),
        other => return Err(format!("no run-action form for combat action {other:?}")),
    })
}

/// `RunManager.take_action(dict)`, with the explicit multi-pick
/// `combat_resolve_choice_selection` routed as the `PyO3` binding routes it.
/// Returns the result string.
///
/// # Errors
///
/// An action dict the parser refuses.
pub fn take_run_action(rm: &mut RunManager, a: &Value) -> R<&'static str> {
    if action_name(a) == "combat_resolve_choice_selection" {
        let sel: SmallVec<[u8; 4]> = list_or_empty(a, "selection")
            .iter()
            .map(|x| {
                as_int(x)
                    .and_then(|i| u8::try_from(i).ok())
                    .ok_or_else(|| format!("bad selection entry {x}"))
            })
            .collect::<R<_>>()?;
        return Ok(result_str(&rm.resolve_combat_choice_selection(sel)));
    }
    let ra = sts2_wire::emit::run_action_from_value(a).map_err(|e| e.to_string())?;
    Ok(result_str(&rm.take_action(ra)))
}

/// `parse_bridge_action`: a `legal_actions`-shape dict as a core [`Action`]
/// (`CombatState.apply`'s decoder, solo seat).
///
/// # Errors
///
/// An unknown kind or a missing / out-of-range index.
pub fn bridge_action(a: &Value) -> R<Action> {
    let u8_of = |k: &str| -> R<Option<u8>> {
        match get(a, k) {
            None | Some(Value::Null) => Ok(None),
            Some(v) => as_int(v)
                .and_then(|i| u8::try_from(i).ok())
                .map(Some)
                .ok_or_else(|| format!("apply: '{k}' must be a u8, got {v}")),
        }
    };
    let req = |k: &str| -> R<u8> { u8_of(k)?.ok_or_else(|| format!("apply: missing '{k}'")) };
    if u8_of("ally_index")?.is_some() {
        return Err("apply: co-op ally actions are not supported".to_owned());
    }
    Ok(match action_name(a) {
        "play" => Action::PlayCard {
            hand_index: req("card_index")?,
            target: u8_of("target_index")?,
        },
        "end_turn" => Action::EndTurn,
        "potion" | "drink_potion" => Action::DrinkPotion {
            potion_slot: req("slot")?,
            target: u8_of("target_index")?,
        },
        "choose" => {
            let mut sel: SmallVec<[u8; 4]> = SmallVec::new();
            match get(a, "selection") {
                Some(Value::Array(xs)) => {
                    for x in xs {
                        sel.push(
                            as_int(x)
                                .and_then(|i| u8::try_from(i).ok())
                                .ok_or_else(|| format!("apply: bad selection entry {x}"))?,
                        );
                    }
                }
                _ => sel.push(req("index")?),
            }
            Action::ResolveChoice { selection: sel }
        }
        other => return Err(format!("apply: unknown action {other:?}")),
    })
}

/// The wire's `player.class` of the launch character (`_BASE_CLASS`). Its
/// rows keep the frozen schema's play classes; another character's also
/// split on the star cost (GH #1407).
const BASE_CLASS: &str = "ironclad";

/// `_face_vars(raw_card, stars=)`: what refines a play key. The card's
/// [`FACE_VARS`] (and `generic` on a [`GENERIC_FACE_CARDS`] card), and with `stars` its star cost now (`star_cost_live`) where
/// that is not the printed one (free this turn or this combat, Void Form,
/// Brilliant Scarf). A copy at its printed cost adds nothing, so its key is
/// the schema's.
fn face_vars(card: &Value, stars: bool) -> serde_json::Map<String, Value> {
    let cv = get_null(card, "combat_vars");
    let mut out = pyjson::obj();
    for k in FACE_VARS {
        if let Some(v) = get(&cv, k).filter(|v| truthy(v)) {
            out.insert(k.to_owned(), v.clone());
        }
    }
    let generic_face = get(card, "id")
        .and_then(Value::as_str)
        .is_some_and(|id| GENERIC_FACE_CARDS.contains(&id));
    if generic_face {
        if let Some(v) = get(&cv, "generic").filter(|v| truthy(v)) {
            out.insert("generic".to_owned(), v.clone());
        }
    }
    if stars {
        if let Some(live) = get(card, "star_cost_live").filter(|v| !v.is_null()) {
            if get(card, "base_star_cost") != Some(live) {
                out.insert("star_cost_live".to_owned(), live.clone());
            }
        }
    }
    out
}

/// One combat state classified and deduped as the env does
/// (`merged_classes`).
#[derive(Clone, Debug)]
pub struct CombatClasses {
    /// `COMBAT_TURN` or `COMBAT_CHOICE`.
    pub dtype: u8,
    /// Action kind per member.
    pub kinds: Vec<u8>,
    /// The members in the belief view's index space.
    pub obs_actions: Vec<Value>,
    /// Merged class per member.
    pub classes: Vec<usize>,
    /// Member indices per class, in order.
    pub members: Vec<Vec<usize>>,
    /// Merge key per member.
    pub keys: Vec<String>,
}

/// `combat_keys(bv, d_bv, acts)`: `contracts::combat_class_keys` with each
/// play key refined by the card's [`FACE_VARS`], and the choose fast path
/// (the outcome key only for a choose whose selection another one shares).
///
/// # Errors
///
/// A schema error, or an action the belief view cannot apply.
pub fn combat_keys(bv: &CombatState, d_bv: &Value, acts: &[Value]) -> R<Vec<String>> {
    let deck = get(d_bv, "deck").unwrap_or(&Value::Null);
    let hand = list_or_empty(deck, "hand");
    let player = get(d_bv, "player").unwrap_or(&Value::Null);
    let pots = list_or_empty(player, "potions");
    let choice = sts2_wire::emit::pending_choice(bv);
    let shared: Option<std::collections::HashSet<usize>> = match choice.as_ref() {
        Some(ch) if truthy(ch) => {
            let mut sel: Vec<(usize, Vec<String>)> = Vec::new();
            for (i, a) in acts.iter().enumerate() {
                if action_name(a) == "choose" {
                    sel.push((i, ct::selected_keys(a, ch, deck).map_err(schema)?));
                }
            }
            let mut n: std::collections::BTreeMap<&Vec<String>, usize> =
                std::collections::BTreeMap::new();
            for (_, k) in &sel {
                *n.entry(k).or_default() += 1;
            }
            Some(
                sel.iter()
                    .filter(|(_, k)| n[k] > 1)
                    .map(|(i, _)| *i)
                    .collect(),
            )
        }
        _ => None,
    };
    let mut outcome = |i: usize| -> Result<String, SchemaError> {
        if shared.as_ref().is_some_and(|s| !s.contains(&i)) {
            return Ok(String::new());
        }
        let mut c = bv.clone();
        let act = bridge_action(&acts[i]).map_err(SchemaError)?;
        let _ = sts2_core::apply(&mut c, act);
        snapshot::choose_outcome_key(&c).map_err(SchemaError)
    };
    let keys = ct::combat_class_keys(acts, hand, pots, choice.as_ref(), &mut outcome, deck)
        .map_err(schema)?;
    // GH #1407: another character's fight also splits a play on a star cost
    // that is not the printed one. An Ironclad fight keeps the schema's.
    let stars = get(player, "class")
        .and_then(Value::as_str)
        .is_some_and(|c| c != BASE_CLASS);
    let mut out = Vec::with_capacity(keys.len());
    for (k, a) in keys.into_iter().zip(acts) {
        if action_name(a) == "play" {
            let fv = get(a, "card_index")
                .and_then(as_int)
                .and_then(|i| usize::try_from(i).ok())
                .and_then(|i| hand.get(i))
                .map(|c| face_vars(c, stars))
                .unwrap_or_default();
            if !fv.is_empty() {
                out.push(pyjson::dumps(&json!([k, fv])));
                continue;
            }
        }
        out.push(k);
    }
    Ok(out)
}

/// Policy-only turn with no pending choice. Canonical face text is cached with the numeric card features.
fn record_plain_history(log: &mut IntentLog, bv: &CombatState, wire: &Value, round: i64) -> R<()> {
    if log.last_round == Some(round) {
        return Ok(());
    }
    // The regular live-enemy path needs only the three fields the history consumes.
    // The existing snapshot path handles dead-enemy power removal.
    if wire.is_null()
        && bv.enemy_uids.iter().all(|uid| {
            sts2_core::creature_by_id(&bv.creatures, uid.0)
                .is_some_and(|c| c.current_hp > 0 && c.species.is_some())
        })
    {
        log.last_round = Some(round);
        for uid in &bv.enemy_uids {
            let creature = sts2_core::creature_by_id(&bv.creatures, uid.0).unwrap();
            let head = creature.intent.map_or_else(
                || json!({"kind": "NONE"}),
                |intent| sts2_wire::emit::combat::policy_head_intent(intent, bv, *uid),
            );
            log.record(
                round,
                uid.0.get().to_string(),
                json!(creature.species.unwrap().python_name()),
                head,
            );
        }
        return Ok(());
    }
    let owned;
    let src = if wire.is_null() {
        owned = sts2_wire::emit::combat::policy_without_piles(bv).map_err(|e| e.to_string())?;
        &owned
    } else {
        wire
    };
    let corpse = snapshot::with_corpse_intents(bv, src);
    log.update(&snapshot::history_view(
        corpse.as_ref().unwrap_or(src),
        round,
    ));
    Ok(())
}
fn turn_classes(
    legal: &[Value],
    piles: &snapshot::native_piles::Piles,
    wire: &Value,
    bv: &CombatState,
) -> R<CombatClasses> {
    let (dtype, kinds) = ct::classify_combat(legal, false).map_err(schema)?;
    let potions = wire
        .get("player")
        .and_then(|p| p.get("potions"))
        .and_then(Value::as_array);
    let mut keys = Vec::with_capacity(legal.len());
    for (i, (a, &kind)) in legal.iter().zip(&kinds).enumerate() {
        let target = a.get("target_index").unwrap_or(&Value::Null);
        let key = match kind {
            ak::PLAY | ak::PLAY_TARGET => {
                let ci = a
                    .get("card_index")
                    .and_then(Value::as_u64)
                    .ok_or("play without card index")? as usize;
                let h = piles.hand.get(ci).ok_or("play outside hand")?;
                let k = format!("[\"play\", {}, {}]", h.face.escaped, pyjson::dumps(target));
                if h.variables.iter().all(|v| *v == 0) {
                    k
                } else {
                    let mut fv = serde_json::Map::new();
                    for (j, &v) in h.variables.iter().enumerate() {
                        if v != 0 {
                            let name = FACE_VARS.get(j).copied().unwrap_or("generic");
                            fv.insert(name.into(), v.into());
                        }
                    }
                    pyjson::dumps(&json!([k, fv]))
                }
            }
            ak::POTION | ak::POTION_TARGET => {
                let id = a
                    .get("slot")
                    .and_then(Value::as_u64)
                    .and_then(|slot| potions?.get(slot as usize));
                if wire.is_null() {
                    let slot = a
                        .get("slot")
                        .and_then(Value::as_u64)
                        .and_then(|j| bv.player.potions.get(j as usize))
                        .map(|p| p.python_name());
                    pyjson::dumps(&json!(["potion", slot, target]))
                } else {
                    pyjson::dumps(&json!(["potion", id, target]))
                }
            }
            _ => pyjson::dumps(&json!([ct::kind_name(kind), i])),
        };
        keys.push(key);
    }
    let (classes, members) = ct::classes_from_keys(&keys);
    Ok(CombatClasses {
        dtype,
        kinds,
        obs_actions: legal.to_vec(),
        classes,
        members,
        keys,
    })
}

// The headless numerical runner needs class representatives but never consumes their display strings.
fn numerical_classes(
    legal: &[Value],
    piles: &snapshot::native_piles::Piles,
    bv: &CombatState,
) -> R<CombatClasses> {
    #[derive(PartialEq)]
    enum Key {
        Card(usize, [i32; 8], Option<u64>),
        Potion(Option<&'static str>, Option<u64>),
        Individual(usize),
    }
    let (dtype, kinds) = ct::classify_combat(legal, false).map_err(schema)?;
    let mut unique = Vec::new();
    let mut classes = Vec::with_capacity(legal.len());
    let mut members: Vec<Vec<usize>> = Vec::new();
    for (i, (&kind, a)) in kinds.iter().zip(legal).enumerate() {
        let target = a.get("target_index").and_then(Value::as_u64);
        let k = match kind {
            ak::PLAY | ak::PLAY_TARGET => {
                let c = a
                    .get("card_index")
                    .and_then(Value::as_u64)
                    .and_then(|j| piles.hand.get(j as usize))
                    .ok_or("missing visible card")?;
                Key::Card(
                    std::sync::Arc::as_ptr(&c.face) as usize,
                    c.variables,
                    target,
                )
            }
            ak::POTION | ak::POTION_TARGET => Key::Potion(
                a.get("slot")
                    .and_then(Value::as_u64)
                    .and_then(|j| bv.player.potions.get(j as usize))
                    .map(|p| p.python_name()),
                target,
            ),
            _ => Key::Individual(i),
        };
        let group = unique
            .iter()
            .position(|prior| prior == &k)
            .unwrap_or_else(|| {
                let n = unique.len();
                unique.push(k);
                members.push(Vec::new());
                n
            });
        classes.push(group);
        members[group].push(i);
    }
    Ok(CombatClasses {
        dtype,
        kinds,
        classes,
        members,
        keys: Vec::new(),
        obs_actions: legal.to_vec(),
    })
}
fn simple_combat_menu(rm: &RunManager) -> Option<Vec<RunAction>> {
    let fight = rm.combat.as_ref()?;
    if fight.pending_choice.is_some()
        || !fight.allies.is_empty()
        || fight.phase != sts2_core::CombatPhase::PlayerPlayPhase
    {
        return None;
    }
    let mut out = rm.get_available_actions();
    let mut end = false;
    for action in &out {
        match action {
            RunAction::PlayCard { .. }
            | RunAction::DrinkPotion { .. }
            | RunAction::DiscardPotion { .. } => (),
            RunAction::EndTurn => end = true,
            _ => return None,
        }
    }
    out.retain(|a| !matches!(a, RunAction::DiscardPotion { .. }));
    end.then_some(out)
}
fn bridge_plain(a: RunAction) -> Value {
    let core = match a {
        RunAction::PlayCard { hand_idx, target } => sts2_core::Action::PlayCard {
            hand_index: hand_idx as u8,
            target: target.map(|v| v as u8),
        },
        RunAction::DrinkPotion {
            potion_slot,
            target,
        } => sts2_core::Action::DrinkPotion {
            potion_slot: potion_slot as u8,
            target: target.map(|v| v as u8),
        },
        RunAction::EndTurn => sts2_core::Action::EndTurn,
        _ => unreachable!("only plain actions enter this path"),
    };
    sts2_wire::emit::combat::combat_action_to_value(&core)
}
fn menu_classes(
    menu: &[RunAction],
    piles: &snapshot::native_piles::Piles,
    bv: &CombatState,
) -> R<CombatClasses> {
    #[derive(PartialEq)]
    enum Key {
        Play(usize, [i32; 8], Option<u32>),
        Potion(Option<&'static str>, Option<u32>),
        End,
    }
    let mut keys = Vec::new();
    let mut kinds = Vec::with_capacity(menu.len());
    let mut classes = Vec::with_capacity(menu.len());
    let mut members: Vec<Vec<usize>> = Vec::new();
    for (i, a) in menu.iter().enumerate() {
        let (kind, key) = match a {
            RunAction::PlayCard { hand_idx, target } => {
                let card = piles.hand.get(*hand_idx).ok_or("play outside hand")?;
                (
                    if target.is_some() {
                        ak::PLAY_TARGET
                    } else {
                        ak::PLAY
                    },
                    Key::Play(
                        std::sync::Arc::as_ptr(&card.face) as usize,
                        card.variables,
                        *target,
                    ),
                )
            }
            RunAction::DrinkPotion {
                potion_slot,
                target,
            } => (
                if target.is_some() {
                    ak::POTION_TARGET
                } else {
                    ak::POTION
                },
                Key::Potion(
                    bv.player.potions.get(*potion_slot).map(|v| v.python_name()),
                    *target,
                ),
            ),
            RunAction::EndTurn => (ak::END_TURN, Key::End),
            _ => return Err("unexpected run action".into()),
        };
        kinds.push(kind);
        let g = keys.iter().position(|k| *k == key).unwrap_or_else(|| {
            let n = keys.len();
            keys.push(key);
            members.push(Vec::new());
            n
        });
        classes.push(g);
        members[g].push(i);
    }
    Ok(CombatClasses {
        dtype: dt::COMBAT_TURN,
        kinds,
        classes,
        members,
        keys: Vec::new(),
        obs_actions: Vec::new(),
    })
}
fn small_action(v: &Value) -> Option<RunAction> {
    let t = v
        .get("target_index")
        .and_then(Value::as_u64)
        .map(u32::try_from)
        .transpose()
        .ok()?;
    Some(match action_name(v) {
        "play" => RunAction::PlayCard {
            hand_idx: v.get("card_index")?.as_u64()? as usize,
            target: t,
        },
        "drink_potion" | "potion" => RunAction::DrinkPotion {
            potion_slot: v.get("slot")?.as_u64()? as usize,
            target: t,
        },
        "end_turn" => RunAction::EndTurn,
        _ => return None,
    })
}

/// `merged_classes(cs, legal, view=(bv, d_bv, _))`: classify the true state's
/// legal actions and dedupe them on the belief view.
///
/// # Errors
///
/// A schema error or an unmappable choice.
pub fn merged_classes(
    cs: &CombatState,
    legal: &[Value],
    bv: &CombatState,
    d_bv: &Value,
) -> R<CombatClasses> {
    let cs_choice = sts2_wire::emit::pending_choice(cs);
    let bv_choice = sts2_wire::emit::pending_choice(bv);
    let (dtype, kinds) = ct::classify_combat(legal, cs_choice.is_some()).map_err(schema)?;
    let acts = snapshot::obs_actions(legal, cs_choice.as_ref(), bv_choice.as_ref())?;
    let keys = combat_keys(bv, d_bv, &acts)?;
    let (classes, members) = ct::classes_from_keys(&keys);
    Ok(CombatClasses {
        dtype,
        kinds,
        obs_actions: acts,
        classes,
        members,
        keys,
    })
}

impl CombatView {
    /// The compact expert needs only the first 32 state and 24 action values.
    /// Reuse the grouped menu's original legal action order on ordinary turns.
    pub fn compact_rollout(&self) -> Option<([f32; 32], Vec<([f32; 24], u16)>)> {
        use sts2_core::Action;
        use sts2_mcts::{
            expert,
            rollout_net::{self, ActionKey, StepCtx},
        };
        let menu = self.native_menu.as_ref()?;
        let actions: Vec<Action> = menu
            .iter()
            .map(|a| {
                Some(match a {
                    RunAction::PlayCard { hand_idx, target } => Action::PlayCard {
                        hand_index: u8::try_from(*hand_idx).ok()?,
                        target: target.map(|v| v as u8),
                    },
                    RunAction::DrinkPotion {
                        potion_slot,
                        target,
                    } => Action::DrinkPotion {
                        potion_slot: u8::try_from(*potion_slot).ok()?,
                        target: target.map(|v| v as u8),
                    },
                    RunAction::EndTurn => Action::EndTurn,
                    _ => return None,
                })
            })
            .collect::<Option<_>>()?;
        let ctx = StepCtx::new(&self.bv, &actions);
        let mut state: [f32; 32] = ctx.state[..32].try_into().unwrap();
        rollout_net::set_live_max_energy(&mut state, &self.bv);
        let priorities =
            expert::heuristic_priorities(&self.bv, &actions, expert::END_TURN_PRIORITY);
        let rows = actions
            .iter()
            .zip(priorities)
            .map(|(a, priority)| {
                let (k, x) = rollout_net::action_features(&self.bv, &ctx, a, priority);
                let (prefix, name, suffix) = match k {
                    ActionKey::Card { id, upgraded } => (
                        "card:",
                        id.to_python_name(),
                        if upgraded { "+" } else { "" },
                    ),
                    ActionKey::Potion(id) => ("potion:", id.python_name(), ""),
                    ActionKey::EndTurn => ("", "end_turn", ""),
                    ActionKey::Choice => ("", "choice", ""),
                    ActionKey::Other => ("", "other", ""),
                };
                let hash = prefix
                    .bytes()
                    .chain(name.bytes())
                    .chain(suffix.bytes())
                    .fold(2166136261u32, |value, b| {
                        (value ^ u32::from(b)).wrapping_mul(16777619)
                    });
                (x[..24].try_into().unwrap(), (hash % 2047) as u16 + 4353)
            })
            .collect();
        Some((state, rows))
    }
    pub fn compact_hand_len(&self) -> usize {
        self.projected_piles.as_ref().map_or(0, |p| p.hand.len())
    }
    pub fn compact_card(&self, i: usize) -> Option<&snapshot::native_piles::CardNumbers> {
        Some(&self.projected_piles.as_ref()?.hand.get(i)?.face.small)
    }
    pub fn deferred_hand(&self) -> Option<Vec<&Value>> {
        self.deferred.then(|| {
            self.projected_piles
                .as_ref()
                .expect("deferred hand")
                .hand
                .iter()
                .map(|h| &h.face.prototype)
                .collect()
        })
    }
}
/// Whether a stored decision is a combat or an out-of-combat one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecisionKind {
    /// A fight's decision (`COMBAT_TURN`, `COMBAT_CHOICE`).
    Combat,
    /// An out-of-combat decision.
    Ooc,
}

impl DecisionKind {
    /// `"combat"` / `"ooc"`, as the fixtures spell it.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Combat => "combat",
            Self::Ooc => "ooc",
        }
    }
}

/// A combat decision's view: what `tokens.encode_combat` reads.
#[derive(Clone, Debug)]
pub struct CombatView {
    pub(crate) deferred: bool,
    pub(crate) native_menu: Option<Vec<RunAction>>,
    pub cached_preview: Option<(
        Vec<std::collections::BTreeMap<usize, i32>>,
        Vec<Option<i32>>,
    )>,
    pub(crate) projected_piles: Option<snapshot::native_piles::Piles>,
    /// `cs.belief_view(0)`: the honest state the policy may read.
    pub bv: CombatState,
    /// `state_to_dict(bv)`.
    pub d_bv: Value,
    /// The honest snapshot with this fight's `ehist`.
    pub snap: Value,
    /// `monster` / `elite` / `boss`.
    pub room: &'static str,
    /// `bv.encounter_id` (RUNCTX `X_ID_AUX`).
    pub encounter_id: Option<&'static str>,
    /// Fight sequence number in the segment.
    pub fight: usize,
    /// The fight's round counter.
    pub turn: i64,
    /// Stored rows of this fight before this one.
    pub fight_row: usize,
}

/// An out-of-combat decision's view.
#[derive(Clone, Debug)]
pub struct OocView {
    /// `rm.phase()`.
    pub phase: &'static str,
    /// `classify_surface(phase, actions)`.
    pub surface: Option<&'static str>,
    /// `ppo.env.observe(...)` (the tokenizer reads `honest_obs` of it).
    pub run_obs: Value,
}

/// One stored decision (`E2EDecision`): at least two merged classes.
///
/// The student answers with a class index into `members`; the env applies
/// the class's first member. The live run is [`E2eEnv::rm`] (read it, never
/// mutate it, until the next step).
#[derive(Clone, Debug)]
pub struct Decision {
    /// Index of this stored row in the run.
    pub row: usize,
    /// Combat or out of combat.
    pub kind: DecisionKind,
    /// `contracts::dt` id.
    pub dtype: u8,
    /// Action kind per member.
    pub kinds: Vec<u8>,
    /// Combat: `cs.legal_actions()` (true state); OOC: the run actions.
    pub actions: Vec<Value>,
    /// Combat: the members in the belief view's index space; OOC: `actions`.
    pub obs_actions: Vec<Value>,
    /// Merged class per member (`member_class`).
    pub classes: Vec<usize>,
    /// Member indices per class, in member order.
    pub members: Vec<Vec<usize>>,
    /// Merge key per member.
    pub keys: Vec<String>,
    /// The open selection (`COMBAT_CHOICE`, `CARD_GRANT`).
    pub sel: Selection,
    /// `rm.current_event_name()` on `EVENT` and `NEOW`.
    pub event_name: Option<String>,
    /// `rm.act_index`.
    pub act: u8,
    /// `rm.total_floor()`.
    pub floor: i32,
    /// The combat view (combat decisions).
    pub combat: Option<CombatView>,
    /// The run observation (OOC decisions).
    pub ooc: Option<OocView>,
}

impl Decision {
    pub fn action_count(&self) -> usize {
        self.combat
            .as_ref()
            .and_then(|c| c.native_menu.as_ref())
            .map_or(self.obs_actions.len(), Vec::len)
    }
    pub fn action_fields(&self, i: usize) -> (Option<usize>, Option<usize>, Option<usize>) {
        if let Some(menu) = self.combat.as_ref().and_then(|c| c.native_menu.as_ref()) {
            return match menu[i] {
                RunAction::PlayCard { hand_idx, target } => {
                    (Some(hand_idx), target.map(|v| v as usize), None)
                }
                RunAction::DrinkPotion {
                    potion_slot,
                    target,
                } => (None, target.map(|v| v as usize), Some(potion_slot)),
                _ => (None, None, None),
            };
        }
        let a = &self.obs_actions[i];
        let val = |k: &str| a.get(k).and_then(Value::as_u64).map(|j| j as usize);
        (val("card_index"), val("target_index"), val("slot"))
    }
    /// A decision as plain data: its type, its merged classes (each with the
    /// run-action dict of every member, the representative first) and the
    /// selection it is part of.
    #[must_use]
    pub fn to_value(&self) -> Value {
        let d = self;
        let classes: Vec<Value> = d
            .members
            .iter()
            .enumerate()
            .map(|(ci, members)| {
                let actions: Vec<Value> = members
                    .iter()
                    .map(|&ai| d.actions.get(ai).cloned().unwrap_or(Value::Null))
                    .collect();
                let obs_actions: Vec<Value> = members
                    .iter()
                    .map(|&ai| d.obs_actions.get(ai).cloned().unwrap_or(Value::Null))
                    .collect();
                let kind = members
                    .first()
                    .and_then(|&ai| d.kinds.get(ai))
                    .map_or("", |&k| ct::kind_name(k));
                json!({
                    "class": ci,
                    "kind": kind,
                    "actions": actions,
                    "obs_actions": obs_actions,
                })
            })
            .collect();
        json!({
            "row": d.row,
            "kind": d.kind.as_str(),
            "decision_type": ct::dtype_name(d.dtype),
            "is_combat": d.is_combat(),
            "n_classes": d.n_classes(),
            "classes": classes,
            "selection": d.sel.to_value(),
            "event_name": d.event_name,
            "act": d.act,
            "floor": d.floor,
            "turn": d.turn(),
            "surface": d.ooc.as_ref().and_then(|o| o.surface),
            "phase": d.ooc.as_ref().map(|o| o.phase),
        })
    }

    /// Number of merged classes (the policy's options).
    #[must_use]
    pub fn n_classes(&self) -> usize {
        self.members.len()
    }

    /// Whether this is a combat decision.
    #[must_use]
    pub fn is_combat(&self) -> bool {
        self.kind == DecisionKind::Combat
    }

    /// The action kind of each class (its representative's): `cls_kind`.
    #[must_use]
    pub fn cls_kind(&self) -> Vec<u8> {
        self.members.iter().map(|m| self.kinds[m[0]]).collect()
    }

    /// The fight's round (combat), else `None` (the fixture's `turn`).
    #[must_use]
    pub fn turn(&self) -> Option<i64> {
        self.combat.as_ref().map(|c| c.turn)
    }
}

/// The end of a run.
#[derive(Clone, Debug)]
pub struct Terminal {
    /// `won`, `lost`, `capped` or `error`.
    pub outcome: &'static str,
    /// The run was won.
    pub won: bool,
    /// The cap that ended a capped run (`steps`, `turns`, `fight_decisions`,
    /// `run_decisions`).
    pub cap: Option<&'static str>,
    /// What went wrong, for an `error` run.
    pub error: Option<String>,
    /// Stored decisions.
    pub rows: usize,
    /// All steps, forced ones included.
    pub steps: u64,
    /// `rm.total_floor()` at the end.
    pub floor: i32,
    /// `rm.act_index` at the end.
    pub act: u8,
}

/// What [`E2eEnv::reset`] and [`E2eEnv::step`] return.
#[derive(Clone, Debug)]
pub enum Step {
    /// A stored decision: answer with [`E2eEnv::step`].
    Decision(Box<Decision>),
    /// The run is over.
    Terminal(Terminal),
}

/// How an action the env takes is applied (and checked).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ApplyKind {
    /// An out-of-combat run action. `strict`: an engine rejection
    /// (`shop_purchase_failed`, `shop_remove_card_failed`,
    /// `invalid_for_phase`) is an error (`_RunEnv.step`); the run stepper's
    /// own lone-action auto-take is not strict (`_advance`).
    Run {
        /// Treat an engine rejection as an error.
        strict: bool,
    },
    /// A combat action in its run-action form (`_combat_apply`).
    Combat,
}

/// A step the env takes without asking the student: apply
/// [`Forced::action`] with [`Driver::apply`] and peek again.
#[derive(Clone, Debug)]
pub struct Forced {
    /// The run-action dict (`RunManager.take_action`'s; a combat action is
    /// already in its run form, [`combat_to_rm`]).
    pub action: Value,
    /// How to apply it.
    pub kind: ApplyKind,
}

/// What the env does at the current run position ([`Driver::peek`]).
#[derive(Clone, Debug)]
pub enum Next {
    /// A forced step (a lone legal action, a lone merged class).
    Forced(Forced),
    /// A stored decision: answer with one of its classes and apply the
    /// class's representative ([`Decision::class_action`]).
    Decision(Box<Decision>),
    /// The run is over (or capped / errored).
    Terminal(Terminal),
}

impl Decision {
    /// The run-action dict and its [`ApplyKind`] for merged class `class`
    /// (its first member), as [`E2eEnv::step`] applies it.
    ///
    /// # Errors
    ///
    /// `class` out of range, or a combat action with no run-action form.
    pub fn class_action(&self, class: usize) -> R<(Value, ApplyKind)> {
        let ai = *self
            .members
            .get(class)
            .and_then(|m| m.first())
            .ok_or_else(|| format!("class {class} out of range ({})", self.members.len()))?;
        self.member_action(ai)
    }

    /// The run-action dict and its [`ApplyKind`] for member `ai`.
    ///
    /// # Errors
    ///
    /// `ai` out of range, or a combat action with no run-action form.
    pub fn member_action(&self, ai: usize) -> R<(Value, ApplyKind)> {
        let a = self
            .actions
            .get(ai)
            .ok_or_else(|| format!("action {ai} out of range"))?;
        if self.is_combat() {
            Ok((combat_to_rm(a)?, ApplyKind::Combat))
        } else {
            Ok((a.clone(), ApplyKind::Run { strict: true }))
        }
    }
}

/// The open card grant as the driver sees it: `(options, pick)`, for
/// [`Driver::note_external`].
pub type GrantMark = Option<(usize, usize)>;

/// The live fight (`_Fight`).
#[derive(Clone, Debug)]
struct Fight {
    seq: usize,
    room: &'static str,
    at: (u8, Option<(i32, i32)>),
    ilog: IntentLog,
    round: i64,
    rows: usize,
}

/// `E2EEnv`'s driver state without the run: everything the env carries
/// besides the `RunManager` (fight tracking and its [`IntentLog`],
/// `grant_picked`, step / row counters, the terminal).
///
/// The env is `loop { peek; apply }`: [`Driver::peek`] looks at the run's
/// current position and says what the env does there — a [`Next::Forced`]
/// step, a [`Next::Decision`] or the [`Next::Terminal`] — WITHOUT applying
/// anything; [`Driver::apply`] (or [`Driver::apply_with`], when the caller
/// owns how actions reach its run) applies one action with the env's
/// bookkeeping. [`E2eEnv`] is exactly that loop over its own run, so a host
/// that owns the run (the workbench) reproduces the env by peeking once per
/// position and applying what it chose.
///
/// `peek` is not idempotent at a decision (it counts the row, `fight_rows`
/// / `MAX_RUN_DECISIONS` caps read the counts): ask "what would the student
/// do here?" on a clone.
#[derive(Clone, Debug)]
pub struct Driver {
    compact_policy: bool,
    native_piles: bool,
    defer_observation: bool,
    defer_previews: bool,
    seed: i64,
    steps: u64,
    max_steps: u64,
    grant_picked: i64,
    fight: Option<Fight>,
    fights: usize,
    rows: usize,
    terminal: Option<Terminal>,
}

impl Driver {
    /// A fresh driver (a run start, or the first look at a run).
    #[must_use]
    pub fn new(seed: i64) -> Self {
        ensure_engine_installed();
        Self {
            compact_policy: false,
            native_piles: false,
            defer_observation: false,
            defer_previews: false,
            seed,
            steps: 0,
            max_steps: MAX_RUN_STEPS,
            grant_picked: 0,
            fight: None,
            fights: 0,
            rows: 0,
            terminal: None,
        }
    }

    /// Stored decisions so far.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// All steps so far, forced ones included.
    #[must_use]
    pub const fn steps(&self) -> u64 {
        self.steps
    }

    /// The terminal, once the run has ended.
    #[must_use]
    pub const fn terminal(&self) -> Option<&Terminal> {
        self.terminal.as_ref()
    }

    /// Grant picks applied since the open card grant opened.
    #[must_use]
    pub const fn grant_picked(&self) -> i64 {
        self.grant_picked
    }

    /// Set the grant picks applied since the open grant opened.
    pub fn set_grant_picked(&mut self, n: i64) {
        self.grant_picked = n;
    }

    /// The live fight's intent log, if a fight is tracked.
    #[must_use]
    pub fn intent_log(&self) -> Option<&IntentLog> {
        self.fight.as_ref().map(|f| &f.ilog)
    }

    /// Follow the live fight's enemies through a rebuild that renamed
    /// their uids (`(uid then, uid now)`, GH #1651). A no-op outside a fight.
    pub fn remap_enemies(&mut self, pairs: &[(u32, u32)]) {
        if let Some(f) = self.fight.as_mut() {
            f.ilog.remap(pairs);
        }
    }

    /// Replace the live fight's intent log (starting the fight if the run
    /// is in one and none is tracked).
    pub fn set_intent_log(&mut self, rm: &RunManager, ilog: IntentLog) {
        if self.fight.is_none() && in_combat(rm) {
            self.start_fight(rm);
        }
        if let Some(f) = self.fight.as_mut() {
            f.ilog = ilog;
        }
    }

    /// Show the driver the current combat position (after an action the
    /// caller applied to the run behind its back): starts or rolls the fight
    /// as the env would and feeds its [`IntentLog`]. A no-op outside a fight.
    ///
    /// # Errors
    ///
    /// The combat state could not be emitted.
    pub fn observe_combat_position(&mut self, rm: &RunManager) -> R<()> {
        if !in_combat(rm) {
            if self.fight.is_some() && rm.phase() != Phase::Combat {
                self.fight = None;
            }
            return Ok(());
        }
        self.track_fight(rm);
        let cs = rm.combat.as_ref().ok_or("no combat state")?;
        let bv = snapshot::belief_view(cs);
        let d_bv = snapshot::state_dict(&bv)?;
        let rnd = round_of(&d_bv);
        let f = self.roll_fight(rm, rnd);
        f.round = rnd;
        let room = f.room;
        let snap = snapshot_of(&bv, &d_bv, room);
        if let Some(f) = self.fight.as_mut() {
            f.ilog.update(&snap);
        }
        Ok(())
    }

    /// What the env does at `rm`'s current position (see the type docs).
    /// Binds a pending event's callback (idempotent), nothing else touches
    /// the run.
    pub fn peek(&mut self, rm: &mut RunManager) -> Next {
        if let Some(t) = self.terminal.as_ref() {
            return Next::Terminal(t.clone());
        }
        match self.peek_inner(rm) {
            Ok(n) => n,
            Err(e) => Next::Terminal(self.error(rm, e)),
        }
    }

    /// Apply `action` (a run-action dict) to `rm` with the env's
    /// bookkeeping. Returns the engine's result string.
    ///
    /// # Errors
    ///
    /// An action the parser refuses, or (strict) one the engine rejects.
    /// The error is NOT recorded as the terminal (the caller decides).
    pub fn apply(
        &mut self,
        rm: &mut RunManager,
        action: &Value,
        kind: ApplyKind,
    ) -> R<&'static str> {
        self.apply_with(rm, action, kind, take_run_action)
    }

    /// [`Self::apply`] with the caller's own way of putting `action` on the
    /// run (`take`: the run and the dict → the result string), for a host
    /// that wraps `take_action` (display logs and the like).
    ///
    /// # Errors
    ///
    /// Whatever `take` returns, or (strict) an engine rejection.
    pub fn apply_with<F>(
        &mut self,
        rm: &mut RunManager,
        action: &Value,
        kind: ApplyKind,
        take: F,
    ) -> R<&'static str>
    where
        F: FnOnce(&mut RunManager, &Value) -> R<&'static str>,
    {
        match kind {
            ApplyKind::Combat => {
                let res = take(rm, action)?;
                self.steps += 1;
                if rm.is_over() || rm.phase() != Phase::Combat {
                    self.fight = None;
                }
                Ok(res)
            }
            ApplyKind::Run { strict } => {
                self.note_grant(rm, action);
                let res = take(rm, action)?;
                if strict
                    && matches!(
                        res,
                        "shop_purchase_failed" | "shop_remove_card_failed" | "invalid_for_phase"
                    )
                {
                    return Err(format!("engine rejected action {action}: {res}"));
                }
                self.steps += 1;
                Ok(res)
            }
        }
    }

    /// The open grant before an action the driver does not see as a dict
    /// (a host's own verb): pass it to [`Self::note_external`] after the
    /// action.
    #[must_use]
    pub fn grant_mark(rm: &RunManager) -> GrantMark {
        rm.run_state
            .pending_card_grants
            .first()
            .map(|g| (g.options.len(), g.pick))
    }

    /// The bookkeeping of an action applied behind the driver's back (a
    /// human's move in the workbench): one step; out of combat,
    /// `grant_picked` counts the action as a grant pick iff a grant was open
    /// before (`before`, [`Self::grant_mark`]) and it closed or lost a pick
    /// (a confirm that closes a grant counts too — harmless, the next action
    /// resets it); in combat, the fight ends as [`ApplyKind::Combat`] ends
    /// it.
    pub fn note_external(&mut self, rm: &RunManager, before: GrantMark, combat: bool) {
        self.steps += 1;
        if combat {
            if rm.is_over() || rm.phase() != Phase::Combat {
                self.fight = None;
            }
            return;
        }
        let picked = match (before, Self::grant_mark(rm)) {
            (Some(_), None) => true,
            (Some((_, p0)), Some((_, p1))) => p1 < p0,
            _ => false,
        };
        if picked {
            self.grant_picked += 1;
        } else {
            self.grant_picked = 0;
        }
    }

    /// `_RunEnv.take`'s `grant_picked` bookkeeping, before the action.
    fn note_grant(&mut self, rm: &RunManager, action: &Value) {
        if action_name(action) == "grant_deck_card" {
            let idx = get(action, "idx")
                .filter(|v| truthy(v))
                .and_then(as_int)
                .unwrap_or(0);
            let n = i64::try_from(emit_rm::card_grant_options(rm).len()).unwrap_or(0);
            if idx < n {
                self.grant_picked += 1;
            }
        } else {
            self.grant_picked = 0;
        }
    }

    // ── one look (`_advance` + `_ooc` / `_combat`, minus the applies) ───

    fn peek_inner(&mut self, rm: &mut RunManager) -> R<Next> {
        if rm.is_over() {
            return Ok(self.finish(rm, "lost"));
        }
        if self.steps >= self.max_steps {
            return Ok(self.finish(rm, "max_steps"));
        }
        let mut phase = phase_str(rm.phase());
        if phase == "event" {
            sts2_content::events::dispatch::bind_pending_event_callback(&mut rm.run_state);
            // The Fake Merchant's page is its shop (GH #1607).
            rm.open_fake_merchant_if_bound();
            phase = phase_str(rm.phase());
        }
        if self.native_piles && rm.phase() == Phase::Combat {
            if let Some(menu) = simple_combat_menu(rm) {
                return self.combat(rm, Some(menu));
            }
        }
        let actions = available(rm);
        if actions.is_empty() {
            return Ok(self.finish(rm, "no_actions"));
        }
        let actions = mask_rejectable(rm, phase, actions);
        if is_combat(&actions) {
            return self.combat(rm, None);
        }
        if self.fight.is_some() && rm.phase() != Phase::Combat {
            self.fight = None;
        }
        if let Some(a) = claws_auto_pick(rm, &actions) {
            return Ok(Next::Forced(Forced {
                action: a,
                kind: ApplyKind::Run { strict: false },
            }));
        }
        if let Some(a) = actions.iter().find(|a| {
            let n = action_name(a);
            !ENCODABLE.contains(&n) && !FILL_RUN_ACTIONS.contains(&n)
        }) {
            return Err(format!(
                "unencodable action kind {:?} (phase {phase:?})",
                action_name(a)
            ));
        }
        let surface = classify_surface(phase, &actions);
        if actions.len() == 1 {
            return Ok(Next::Forced(Forced {
                action: actions[0].clone(),
                kind: ApplyKind::Run { strict: false },
            }));
        }
        let asc = obs_ascension(rm);
        let obs = observe_surface(rm, phase, surface, self.seed, asc, !self.native_piles);
        self.ooc(rm, phase, surface, actions, obs)
    }

    /// `_ooc`: a stored OOC decision, or the lone merged class as a forced
    /// step.
    fn ooc(
        &mut self,
        rm: &RunManager,
        phase: &'static str,
        surface: Option<&'static str>,
        actions: Vec<Value>,
        obs: Value,
    ) -> R<Next> {
        let has = |n: &str| actions.iter().any(|a| action_name(a) == n);
        let event = if has("event_choice") {
            current_event_name(rm)
        } else {
            None
        };
        let grant_n = has("grant_deck_card").then(|| emit_rm::card_grant_options(rm).len());
        let bundles =
            get(&obs, "card_reward_bundles").is_some_and(truthy) && has("pick_card_reward");
        let (dtype, kinds) =
            ct::classify_ooc(&actions, event.as_deref(), bundles, grant_n).map_err(schema)?;
        let payloads = ct::ooc_payloads(&obs, &actions, &kinds).map_err(schema)?;
        let keys = ct::ooc_class_keys(&kinds, &payloads).map_err(schema)?;
        let (classes, members) = ct::classes_from_keys(&keys);
        if members.len() == 1 {
            return Ok(Next::Forced(Forced {
                action: actions[members[0][0]].clone(),
                kind: ApplyKind::Run { strict: true },
            }));
        }
        check_caps(actions.len(), members.len(), dtype)?;
        let sel = if dtype == dt::CARD_GRANT {
            Selection {
                min: rm
                    .run_state
                    .pending_card_grants
                    .first()
                    .map_or(0, |g| i64::try_from(g.min_pick).unwrap_or(i64::MAX)),
                max: i64::try_from(emit_rm::card_grant_options(rm).len()).unwrap_or(0),
                picked: self.grant_picked,
                can_skip: kinds.contains(&ak::GRANT_CONFIRM),
            }
        } else {
            Selection::default()
        };
        let event_name = if matches!(dtype, dt::EVENT | dt::NEOW) {
            current_event_name(rm)
        } else {
            None
        };
        if self.rows >= ct::MAX_RUN_DECISIONS {
            return Ok(Next::Terminal(self.cap(rm, "run_decisions")));
        }
        let d = Decision {
            row: self.rows,
            kind: DecisionKind::Ooc,
            dtype,
            kinds,
            obs_actions: actions.clone(),
            actions,
            classes,
            members,
            keys,
            sel,
            event_name,
            act: rm.run_state.act_index,
            floor: rm.run_state.total_floor,
            combat: None,
            ooc: Some(OocView {
                phase,
                surface,
                run_obs: obs,
            }),
        };
        self.rows += 1;
        Ok(Next::Decision(Box::new(d)))
    }

    /// `_combat`: one look at a fight position — a forced step, a stored
    /// decision, or a cap.
    fn combat(&mut self, rm: &RunManager, menu: Option<Vec<RunAction>>) -> R<Next> {
        if self.steps >= self.max_steps {
            return Ok(Next::Terminal(self.cap(rm, "steps")));
        }
        let cs = rm
            .combat
            .as_ref()
            .ok_or("the run offers combat actions but has no combat state")?;
        let legal = if menu.is_some() {
            Vec::new()
        } else {
            match sts2_wire::emit::legal_actions(cs) {
                Value::Array(a) => a,
                _ => Vec::new(),
            }
        };
        let number = menu.as_ref().map_or(legal.len(), Vec::len);
        let raw = |i: usize| {
            menu.as_ref()
                .map_or_else(|| legal[i].clone(), |m| bridge_plain(m[i]))
        };
        if number == 0 {
            return Err("the run offers combat actions but the fight has none".to_owned());
        }
        self.track_fight(rm);
        // A forced action on a round already observed contributes no policy row or history.
        // Only the compact policy runner can skip constructing that unused observation.
        let round = i64::from(cs.round);
        if self.compact_policy
            && number == 1
            && round <= ct::MAX_FIGHT_TURNS
            && self
                .fight
                .as_ref()
                .is_some_and(|f| f.round == round && f.ilog.last_round == Some(round))
        {
            return Ok(Next::Forced(Forced {
                action: combat_to_rm(&raw(0))?,
                kind: ApplyKind::Combat,
            }));
        }
        let mut bv = snapshot::belief_view(cs);
        let native_piles = self.native_piles && bv.allies.is_empty() && bv.pending_choice.is_none();
        let d_bv = if native_piles && self.defer_observation {
            Value::Null
        } else if native_piles {
            sts2_wire::emit::combat::policy_without_piles(&bv).map_err(|e| e.to_string())?
        } else if self.compact_policy {
            sts2_wire::emit::combat::policy_observation(&bv).map_err(|e| e.to_string())?
        } else {
            snapshot::state_dict(&bv)?
        };
        let rnd = if native_piles {
            i64::from(bv.round)
        } else {
            round_of(&d_bv)
        };
        self.roll_fight(rm, rnd).round = rnd;
        if rnd > ct::MAX_FIGHT_TURNS {
            return Ok(Next::Terminal(self.cap(rm, "turns")));
        }
        let forced = |a: &Value| -> R<Next> {
            Ok(Next::Forced(Forced {
                action: combat_to_rm(a)?,
                kind: ApplyKind::Combat,
            }))
        };
        let f = self.fight.as_mut().ok_or("no fight")?;
        if number == 1 && f.ilog.last_round == Some(rnd) {
            return forced(&raw(0));
        }
        let room = f.room;
        if native_piles && number == 1 {
            record_plain_history(&mut f.ilog, &bv, &d_bv, rnd)?;
            return forced(&raw(0));
        }
        let deferred = native_piles && self.defer_observation;
        let projected_piles = if native_piles {
            Some(snapshot::native_piles::project(&bv, !deferred)?)
        } else {
            None
        };
        let cached_preview = if native_piles && !(deferred && self.defer_previews) {
            Some(sts2_wire::emit::combat::policy_hand_previews_mut(&mut bv))
        } else {
            None
        };
        let snap = if deferred {
            if f.ilog.last_round != Some(rnd) {
                record_plain_history(&mut f.ilog, &bv, &d_bv, rnd)?;
            }
            Value::Null
        } else {
            let v = if let Some((dmg, blk)) = &cached_preview {
                let corpse = snapshot::with_corpse_intents(&bv, &d_bv);
                snapshot::snapshot_from_parts_piles(
                    corpse.as_ref().unwrap_or(&d_bv),
                    dmg,
                    blk,
                    None,
                    room,
                    projected_piles.as_ref(),
                )
            } else {
                snapshot_of(&bv, &d_bv, room)
            };
            f.ilog.observe(v)
        };
        if number == 1 {
            return forced(&raw(0));
        }
        let cc = if let Some(projected) = &projected_piles {
            if let Some(m) = &menu {
                menu_classes(m, projected, &bv)?
            } else if deferred {
                numerical_classes(&legal, projected, &bv)?
            } else {
                turn_classes(&legal, projected, &d_bv, &bv)?
            }
        } else {
            merged_classes(cs, &legal, &bv, &d_bv)?
        };
        if cc.members.len() == 1 {
            return forced(&raw(cc.members[0][0]));
        }
        check_caps(number, cc.members.len(), cc.dtype)?;
        let (seq, fight_rows) = {
            let f = self.fight.as_ref().ok_or("no fight")?;
            (f.seq, f.rows)
        };
        if fight_rows >= ct::MAX_FIGHT_DECISIONS {
            return Ok(Next::Terminal(self.cap(rm, "fight_decisions")));
        }
        if self.rows >= ct::MAX_RUN_DECISIONS {
            return Ok(Next::Terminal(self.cap(rm, "run_decisions")));
        }
        let sel = if matches!(cc.dtype, dt::COMBAT_CHOICE | dt::CARD_GRANT) {
            ct::combat_selection(sts2_wire::emit::pending_choice(&bv).as_ref(), &cc.kinds)
        } else {
            Selection::default()
        };
        let (actions, observed) = if let Some(menu) = menu.as_ref().filter(|_| !deferred) {
            let rows: Vec<_> = menu.iter().copied().map(bridge_plain).collect();
            (rows.clone(), rows)
        } else {
            (legal, cc.obs_actions)
        };
        let d = Decision {
            row: self.rows,
            kind: DecisionKind::Combat,
            dtype: cc.dtype,
            kinds: cc.kinds,
            actions,
            obs_actions: observed,
            classes: cc.classes,
            members: cc.members,
            keys: cc.keys,
            sel,
            event_name: None,
            act: rm.run_state.act_index,
            floor: rm.run_state.total_floor,
            combat: Some(CombatView {
                projected_piles,
                deferred,
                cached_preview,
                native_menu: menu,
                encounter_id: emit_rm::combat_encounter_id(rm),
                bv,
                d_bv,
                snap,
                room,
                fight: seq,
                turn: rnd,
                fight_row: fight_rows,
            }),
            ooc: None,
        };
        if let Some(f) = self.fight.as_mut() {
            f.rows += 1;
        }
        self.rows += 1;
        Ok(Next::Decision(Box::new(d)))
    }

    /// Start a fight if none is tracked, and roll it when the run moved to
    /// another map node (`_start_fight` / the `where` check).
    fn track_fight(&mut self, rm: &RunManager) {
        let at = (rm.run_state.act_index, emit_rm::map_coord(rm));
        if self.fight.as_ref().is_some_and(|f| f.at != at) {
            self.fight = None;
        }
        if self.fight.is_none() {
            self.start_fight(rm);
        }
    }

    /// The round-reset fallback: a round below the fight's starts a new one.
    fn roll_fight(&mut self, rm: &RunManager, rnd: i64) -> &mut Fight {
        if self.fight.as_ref().is_none_or(|f| rnd < f.round) {
            self.start_fight(rm);
        }
        self.fight.as_mut().expect("a fight was just started")
    }

    fn start_fight(&mut self, rm: &RunManager) {
        self.fight = Some(Fight {
            seq: self.fights,
            room: fight_room(rm),
            at: (rm.run_state.act_index, emit_rm::map_coord(rm)),
            ilog: IntentLog::new(),
            round: 0,
            rows: 0,
        });
        self.fights += 1;
    }

    // ── the end ─────────────────────────────────────────────────────────

    fn end(
        &mut self,
        rm: &RunManager,
        outcome: &'static str,
        won: bool,
        cap: Option<&'static str>,
        error: Option<String>,
    ) -> Terminal {
        self.fight = None;
        let t = Terminal {
            outcome,
            won,
            cap,
            error,
            rows: self.rows,
            steps: self.steps,
            floor: rm.run_state.total_floor,
            act: rm.run_state.act_index,
        };
        self.terminal = Some(t.clone());
        t
    }

    /// End the run as an `error` (records the terminal).
    pub fn error(&mut self, rm: &RunManager, e: String) -> Terminal {
        self.end(rm, "error", false, None, Some(e))
    }

    fn cap(&mut self, rm: &RunManager, reason: &'static str) -> Terminal {
        self.end(rm, "capped", false, Some(reason), None)
    }

    /// `_terminal`: the run stepper's end.
    fn finish(&mut self, rm: &RunManager, outcome: &'static str) -> Next {
        let won = rm.run_state.player_won;
        let outcome = if won { "won" } else { outcome };
        if outcome == "no_actions" {
            let msg = format!(
                "NoActions: no legal action at act {}, floor {}, phase {:?}, step {}",
                rm.run_state.act_index,
                rm.run_state.total_floor,
                phase_str(rm.phase()),
                self.steps
            );
            return Next::Terminal(self.error(rm, msg));
        }
        if outcome == "max_steps" {
            return Next::Terminal(self.cap(rm, "steps"));
        }
        let out = if won { "won" } else { "lost" };
        Next::Terminal(self.end(rm, out, won, None, None))
    }
}

/// What [`E2eEnv::step`] applies for the pending decision.
#[derive(Clone, Debug)]
struct Pending {
    combat: bool,
    actions: Vec<Value>,
    representatives: Vec<usize>,
    compact: Option<Vec<RunAction>>,
}

/// The decision driver over one run (`E2EEnv`): a [`Driver`] that owns its
/// run and loops `peek` / `apply` through the forced steps.
#[derive(Clone, Debug)]
pub struct E2eEnv {
    rm: RunManager,
    drv: Driver,
    pending: Option<Pending>,
}

impl E2eEnv {
    /// A fresh campaign run for `seed` ([`new_run`]).
    #[must_use]
    pub fn new(seed: i64) -> Self {
        Self::over_run(new_run(seed), seed)
    }

    /// A fresh campaign run for `seed` as `character` ([`new_run_for`] at
    /// the training ascension).
    #[must_use]
    pub fn new_for(seed: i64, character: CharacterId) -> Self {
        Self::over_run(new_run_for(seed, character, ASCENSION), seed)
    }

    /// The env over a run the caller built, at any point of it (see the
    /// module docs for the driver state this cannot recover). `seed` is only
    /// the observation's `seed` field (the tokenizer drops it).
    #[must_use]
    pub fn over_run(rm: RunManager, seed: i64) -> Self {
        Self {
            rm,
            drv: Driver::new(seed),
            pending: None,
        }
    }

    /// Use the single-player Ironclad inference view, which omits replay-only fields.
    #[must_use]
    pub fn with_lazy_previews(mut self, enabled: bool) -> Self {
        self.drv.defer_previews = enabled;
        self
    }
    pub fn prepare_previews(&self, decision: &mut Decision) {
        if let Some(cv) = decision
            .combat
            .as_mut()
            .filter(|c| c.deferred && c.cached_preview.is_none())
        {
            cv.cached_preview = Some(sts2_wire::emit::combat::policy_hand_previews_mut(
                &mut cv.bv,
            ));
        }
    }
    #[must_use]
    pub fn with_deferred_observation(mut self, enabled: bool) -> Self {
        self.drv.defer_observation = enabled;
        self
    }
    pub fn hydrate(&self, decision: &mut Decision) -> R<()> {
        self.prepare_previews(decision);
        if let Some(cv) = decision.combat.as_mut().filter(|v| v.deferred) {
            if let Some(menu) = &cv.native_menu {
                let actions: Vec<_> = menu.iter().copied().map(bridge_plain).collect();
                decision.actions = actions.clone();
                decision.obs_actions = actions;
            }
            cv.d_bv =
                sts2_wire::emit::combat::policy_without_piles(&cv.bv).map_err(|e| e.to_string())?;
            let p = snapshot::native_pile_view(&cv.bv)?;
            let (dmg, blk) = cv.cached_preview.as_ref().expect("deferred previews");
            let corpse = snapshot::with_corpse_intents(&cv.bv, &cv.d_bv);
            let mut snap = snapshot::snapshot_from_parts_piles(
                corpse.as_ref().unwrap_or(&cv.d_bv),
                dmg,
                blk,
                None,
                cv.room,
                Some(&p),
            );
            let hist = self
                .drv
                .fight
                .as_ref()
                .ok_or("missing fight for deferred observation")?
                .ilog
                .history(&snap);
            if let Some(m) = snap.as_object_mut() {
                m.insert("ehist".into(), hist);
            }
            cv.snap = snap;
            cv.projected_piles = Some(p);
            cv.deferred = false;
        }
        Ok(())
    }
    #[must_use]
    pub fn with_native_piles(mut self, enabled: bool) -> Self {
        self.drv.native_piles = enabled;
        self
    }
    #[must_use]
    pub fn with_compact_policy(mut self) -> Self {
        self.drv.compact_policy = true;
        self
    }

    /// The live run.
    #[must_use]
    pub const fn rm(&self) -> &RunManager {
        &self.rm
    }

    /// The driver state.
    #[must_use]
    pub const fn driver(&self) -> &Driver {
        &self.drv
    }

    /// Give the run back.
    #[must_use]
    pub fn into_run_manager(self) -> RunManager {
        self.rm
    }

    /// Stored decisions so far.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.drv.rows()
    }

    /// The terminal, once the run has ended.
    #[must_use]
    pub const fn terminal(&self) -> Option<&Terminal> {
        self.drv.terminal()
    }

    /// Grant picks applied since the open card grant opened.
    pub fn set_grant_picked(&mut self, n: i64) {
        self.drv.set_grant_picked(n);
    }

    /// The live fight's intent log, if a fight is tracked.
    #[must_use]
    pub fn intent_log(&self) -> Option<&IntentLog> {
        self.drv.intent_log()
    }

    /// Replace the live fight's intent log (starting the fight if the run
    /// is in one and none is tracked).
    pub fn set_intent_log(&mut self, ilog: IntentLog) {
        self.drv.set_intent_log(&self.rm, ilog);
    }

    /// [`Driver::observe_combat_position`] on the env's run.
    ///
    /// # Errors
    ///
    /// The combat state could not be emitted.
    pub fn observe_combat_position(&mut self) -> R<()> {
        self.drv.observe_combat_position(&self.rm)
    }

    /// Re-deal the live fight's hidden state from `seed` alone
    /// ([`sts2_core::blindfold::blindfold_root`]): the unknown draw order and
    /// every combat RNG stream. Returns `false` outside a fight.
    ///
    /// The belief view, the legal actions and so the pending decision are
    /// unchanged: only what the player cannot see moves. A rollout that
    /// clones the env must call this BEFORE it steps, or it reads the true
    /// draw order and the true rolls.
    pub fn redeal_hidden(&mut self, seed: u64) -> bool {
        self.rm.combat.as_mut().is_some_and(|cs| {
            sts2_core::blindfold::blindfold_root(cs, seed);
            true
        })
    }

    /// Advance to the first stored decision.
    pub fn reset(&mut self) -> Step {
        self.pending = None;
        self.run_to_decision()
    }

    /// Apply merged class `choice` of the pending decision (its first
    /// member) and advance to the next stored decision.
    ///
    /// # Panics
    ///
    /// Without a pending decision, or with `choice` out of range.
    pub fn step(&mut self, choice: usize) -> Step {
        let p = self
            .pending
            .as_ref()
            .expect("step() without a pending decision");
        let ai = p.representatives[choice];
        self.step_action(ai)
    }

    /// Apply member `ai` of the pending decision's `actions`.
    ///
    /// # Panics
    ///
    /// Without a pending decision, or with `ai` out of range.
    pub fn step_action(&mut self, ai: usize) -> Step {
        let p = self
            .pending
            .take()
            .expect("step_action() without a pending decision");
        if let Some(native) = p.compact {
            let _result = self.rm.take_action(native[ai]);
            self.drv.steps += 1;
            if self.rm.is_over() || self.rm.phase() != Phase::Combat {
                self.drv.fight = None;
            }
            return self.run_to_decision();
        }
        assert!(ai < p.actions.len(), "action {ai} out of range");
        let applied = if p.combat {
            combat_to_rm(&p.actions[ai])
                .and_then(|a| self.drv.apply(&mut self.rm, &a, ApplyKind::Combat))
        } else {
            self.drv.apply(
                &mut self.rm,
                &p.actions[ai],
                ApplyKind::Run { strict: true },
            )
        };
        if let Err(e) = applied {
            return Step::Terminal(self.drv.error(&self.rm, e));
        }
        self.run_to_decision()
    }

    /// `_drive`: peek, apply the forced steps, stop at a decision or the end.
    fn run_to_decision(&mut self) -> Step {
        loop {
            match self.drv.peek(&mut self.rm) {
                Next::Forced(f) => {
                    if let Err(e) = self.drv.apply(&mut self.rm, &f.action, f.kind) {
                        return Step::Terminal(self.drv.error(&self.rm, e));
                    }
                }
                Next::Decision(d) => {
                    let compact =
                        if let Some(m) = d.combat.as_ref().and_then(|v| v.native_menu.as_ref()) {
                            Some(m.clone())
                        } else if d.combat.as_ref().is_some_and(|v| v.deferred) {
                            d.actions
                                .iter()
                                .map(small_action)
                                .collect::<Option<Vec<_>>>()
                        } else {
                            None
                        };
                    self.pending = Some(Pending {
                        combat: d.is_combat(),
                        actions: if compact.is_some() {
                            Vec::new()
                        } else {
                            d.actions.clone()
                        },
                        compact,
                        representatives: d.members.iter().map(|m| m[0]).collect(),
                    });
                    return Step::Decision(d);
                }
                Next::Terminal(t) => return Step::Terminal(t),
            }
        }
    }
}

/// Whether the run is in a fight: it offers combat actions and has a
/// combat state.
fn in_combat(rm: &RunManager) -> bool {
    is_combat(&available(rm)) && rm.combat.is_some()
}

/// `check_caps`: 255 members, 64 merged classes (SCHEMA.md §7).
fn check_caps(n_members: usize, n_classes: usize, dtype: u8) -> R<()> {
    if n_members > ct::MAX_MEMBERS || n_classes > ct::MAX_OPTIONS {
        return Err(format!(
            "SchemaError: {}: {n_members} members / {n_classes} classes exceed {} / {}",
            ct::dtype_name(dtype),
            ct::MAX_MEMBERS,
            ct::MAX_OPTIONS
        ));
    }
    Ok(())
}

/// The forced step that resolves Claws' optional "up to 6 into Maul" select
/// (GH #1353) without a decision: the first offered card until the cap, then
/// the confirm, which is always last. That is the first six candidates in deck
/// order, the pick the engine made before the select surfaced. The schema
/// (`ironclad-e2e-v111`) has no kind for the confirm, so the select stays out
/// of the policy until a schema revision adds one (`_claws_auto_pick` in
/// `ppo/e2e/env.py`). Both drivers take it: [`Driver::peek`] and the
/// training env's `TrainEnv::advance` (`train.rs`).
pub(crate) fn claws_auto_pick(rm: &RunManager, actions: &[Value]) -> Option<Value> {
    rm.run_state
        .pending_claws_selection
        .as_ref()
        .and_then(|_| actions.first().cloned())
}

pub(crate) fn available(rm: &RunManager) -> Vec<Value> {
    match emit_rm::available_actions(rm) {
        Value::Array(a) => a,
        _ => Vec::new(),
    }
}

pub(crate) fn round_of(d_bv: &Value) -> i64 {
    get(d_bv, "round")
        .filter(|v| truthy(v))
        .and_then(as_int)
        .unwrap_or(0)
}

pub(crate) fn snapshot_of(bv: &CombatState, d_bv: &Value, room: &str) -> Value {
    let pc = sts2_wire::emit::pending_choice(bv);
    let corpses = snapshot::with_corpse_intents(bv, d_bv);
    let d_bv = corpses.as_ref().unwrap_or(d_bv);
    // A "chars" row's live keys are the tokenizer's (`snapshot::live_snapshot`,
    // GH #1197): a row without the event pays for none of them.
    snapshot::snapshot_from_parts(
        d_bv,
        &sts2_wire::emit::card_damage_preview(bv),
        &sts2_wire::emit::card_block_preview(bv),
        pc.as_ref(),
        room,
    )
}

#[cfg(test)]
mod face_var_tests {
    use super::*;

    /// Vigorous adds its amount until a card's first play; an Anger clone
    /// keeps it, so a spent and a fresh copy are two classes (#1097: eval seed
    /// 160000444). Mirrors `test_a_spent_one_shot_enchantment_splits_the_play_class`.
    #[test]
    fn a_spent_one_shot_enchantment_is_a_face_var() {
        let base = serde_json::json!({"id": "ANGER", "kind": "card", "enchantment": "Vigorous", "enchantment_amount": 8});
        let mut fresh = base.clone();
        fresh["combat_vars"] = serde_json::json!({"generated_in_combat": 1});
        let mut spent = base;
        spent["combat_vars"] = serde_json::json!({"enchantment_used": 1});
        assert!(face_vars(&fresh, true).is_empty());
        assert_eq!(
            Value::Object(face_vars(&spent, true)),
            serde_json::json!({"enchantment_used": 1})
        );
    }

    /// GH #1407: a star cost that is not the printed one refines the play
    /// key (0 is the value that matters), only where the caller asks for it.
    /// Mirrors `test_a_free_star_copy_is_its_own_play_class`.
    #[test]
    fn a_discounted_star_cost_is_a_face_var() {
        let paid =
            serde_json::json!({"id": "FALLING_STAR", "star_cost_live": 2, "base_star_cost": 2});
        let free =
            serde_json::json!({"id": "FALLING_STAR", "star_cost_live": 0, "base_star_cost": 2});
        let none = serde_json::json!({"id": "STRIKE_REGENT"});
        let star_x =
            serde_json::json!({"id": "STARDUST", "star_cost_live": -1, "base_star_cost": -1});
        for c in [&paid, &none, &star_x] {
            assert!(face_vars(c, true).is_empty());
        }
        assert_eq!(
            Value::Object(face_vars(&free, true)),
            serde_json::json!({"star_cost_live": 0})
        );
        assert!(face_vars(&free, false).is_empty());
    }

    /// GH #1854: Mad Science keeps its TinkerTime mode in `generic`, so a
    /// moded copy and a default one are two classes; on another card
    /// `generic` is a scratch counter and refines nothing. Mirrors
    /// `test_mad_science_modes_split_the_play_class`.
    #[test]
    fn a_mad_science_mode_is_a_face_var() {
        let plain = serde_json::json!({"id": "MAD_SCIENCE", "base_damage": 12});
        let moded = serde_json::json!({"id": "MAD_SCIENCE", "base_damage": 12, "combat_vars": {"generic": 21}});
        let other = serde_json::json!({"id": "GUILTY", "combat_vars": {"generic": 2}});
        assert!(face_vars(&plain, false).is_empty());
        assert!(face_vars(&other, true).is_empty());
        assert_eq!(
            Value::Object(face_vars(&moded, false)),
            serde_json::json!({"generic": 21})
        );
    }
}

#[cfg(test)]
mod claws_tests {
    use super::*;
    use sts2_core::cards::CardId;
    use sts2_core::relics::RelicId;

    /// GH #1353: the schema has no kind for Claws' confirm, so the env
    /// resolves the select as forced steps: the first six cards, then the
    /// confirm. Mirrors `test_the_e2e_env_takes_the_first_six_without_a_decision`.
    #[test]
    fn claws_is_six_forced_picks_and_a_forced_confirm() {
        let mut rm = new_run(7);
        let deck: Vec<&str> = ["STRIKE_IRONCLAD", "DEFEND_IRONCLAD"].repeat(4);
        sts2_wire::graft::set_master_deck(&mut rm, &json!(deck)).expect("deck");
        rm.run_state.obtain_relic(RelicId::Claws);
        assert!(rm.run_state.pending_claws_selection.is_some());
        let mut driver = Driver::new(7);
        let mut forced = Vec::new();
        while rm.run_state.pending_claws_selection.is_some() {
            let Next::Forced(f) = driver.peek(&mut rm) else {
                panic!("Claws' select must be a forced step");
            };
            forced.push(action_name(&f.action).to_owned());
            driver.apply(&mut rm, &f.action, f.kind).expect("apply");
        }
        let mut expect = vec!["transform_deck_card".to_owned(); 6];
        expect.push("confirm_deck_selection".to_owned());
        assert_eq!(forced, expect);
        let ids: Vec<CardId> = rm.run_state.master_deck.iter().map(|c| c.card_id).collect();
        assert_eq!(&ids[..2], &[CardId::StrikeIronclad, CardId::DefendIronclad]);
        assert!(ids[2..].iter().all(|&c| c == CardId::Maul));
    }
}

#[cfg(test)]
mod reward_removal_tests {
    use super::*;
    use sts2_core::run_manager::RunAction;
    use sts2_core::runstate::ScreenReward;

    /// GH #2087: a card removal taken off the reward screen is cancelable in
    /// the engine, but the student declines it with `skip_reward` instead: its
    /// select offers only the removals, and the decision tokenizes. The
    /// screen is empty while the pick is open (`Phase::Rewards`, no entries).
    #[test]
    fn a_taken_reward_removal_offers_no_cancel_and_tokenizes() {
        let mut rm = new_run(7);
        rm.run_state.reward_screen = true;
        rm.debug_clear_pending_choices();
        rm.debug_open_reward_screen(vec![ScreenReward::CardRemoval(1)]);
        rm.take_action(RunAction::TakeReward { idx: 0 });
        assert!(rm.deck_select_cancelable());
        assert!(rm.reward_screen().is_none());
        let mut env = E2eEnv::over_run(rm, 7);
        let Step::Decision(d) = env.reset() else {
            panic!("a decision");
        };
        assert!(!d.actions.is_empty());
        assert!(
            d.actions
                .iter()
                .all(|a| action_name(a) == "remove_deck_card"),
            "{:?}",
            d.actions
        );
        let mut cache = crate::tokens::TokCache::new();
        crate::tokens::encode(&d, env.rm(), &mut cache).expect("tokenizes");
    }
}
