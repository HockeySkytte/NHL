//! Possession Model v2 (Model 1 + Model 2 Bivariate Poisson + Model 3 / NHLe)
//! native Rust engine backed directly by Moncton Supabase `public.v2_*` tables.
//!
//! - **Player Cards (`20262027`):** Model 3 2026/27 age-adjusted + cross-league
//!   NHLe projections (with calibrated `P10 / P50 / P90` intervals, 3-year
//!   trajectories, and Model 1 EV/PP/PK/Finishing breakdowns) — automatically
//!   covering both NHL veterans AND 2026/27 rookies arriving from NCAA/CHL/USHL!
//! - **Game & Season Projections (`/projections`, `GM Mode`):** Full 3-Stream
//!   Model 2 Bivariate Poisson (`lam3`, `tau_tie`, `en_shift`) + OT logistic
//!   sub-model fusing live Daily Faceoff `lineups` (Stream 1, with Model 3 NHLe
//!   fallback for rookies), Top-Down opponent-adjusted team process & Elo
//!   (Stream 2), and Schedule/Rest/B2B/Travel/PP-vs-PK context (Stream 3).

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use serde_json::{json, Value};

use crate::state::AppState;
use crate::supabase::read::{filters, SbClient};
use crate::util::mt19937::Mt19937;
use crate::util::parse::{parse_locale_float, safe_int, str_value};

pub const MAX_GOALS: usize = 12;
const GRID_DIM: usize = MAX_GOALS + 1;

fn round4(x: f64) -> f64 {
    (x * 1e4).round() / 1e4
}
fn round6(x: f64) -> f64 {
    (x * 1e6).round() / 1e6
}
fn expit(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn log_fact_13() -> &'static [f64; GRID_DIM] {
    static LF: std::sync::OnceLock<[f64; GRID_DIM]> = std::sync::OnceLock::new();
    LF.get_or_init(|| {
        let mut lf = [0.0f64; GRID_DIM];
        for k in 1..GRID_DIM {
            lf[k] = lf[k - 1] + (k as f64).ln();
        }
        lf
    })
}

fn haversine_km(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    let r = 6371.0;
    let p1 = lat1.to_radians();
    let p2 = lat2.to_radians();
    let dp = (lat2 - lat1).to_radians();
    let dl = (lon2 - lon1).to_radians();
    let a = (dp * 0.5).sin().powi(2) + p1.cos() * p2.cos() * (dl * 0.5).sin().powi(2);
    2.0 * r * a.sqrt().min(1.0).asin()
}

// ── Structs ──────────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct Model3ProjRow {
    pub nhl_id: i64,
    pub slq_id: i64,
    pub role: String, // "skater" | "goalie"
    pub player: String,
    pub league: String,
    pub team: String,
    pub position: String,
    pub position2: String,
    pub age_used: f64,
    pub gp: i64,
    pub toi: f64,
    pub nhle_pts_82: f64,
    pub nhle_season_pd_60: f64,
    pub nhle_gsax_on_60: f64,
    pub proj_pts_82_t1_p50: f64,
    pub proj_pts_82_t1_p10: f64,
    pub proj_pts_82_t1_p90: f64,
    pub proj_pts_82_t2_p50: f64,
    pub proj_pts_82_t3_p50: f64,
    pub proj_season_pd_60_t1_p50: f64,
    pub proj_season_pd_60_t1_p10: f64,
    pub proj_season_pd_60_t1_p90: f64,
    pub proj_season_pd_60_t2_p50: f64,
    pub proj_season_pd_60_t3_p50: f64,
    pub proj_event_pd_60_t1_p50: f64,
    pub proj_rapm_net_60_t1_p50: f64,
    pub proj_gsax_on_60_t1_p50: f64,
    pub proj_gsax_on_60_t1_p10: f64,
    pub proj_gsax_on_60_t1_p90: f64,
    pub proj_gsax_on_60_t2_p50: f64,
    pub proj_gsax_on_60_t3_p50: f64,
}

#[derive(Debug, Clone, Default)]
pub struct Model1SeasonSplit {
    pub gp: i64,
    pub toi: f64,
    pub toi_5v5: f64,
    pub toi_ev: f64,
    pub toi_5v4: f64,
    pub toi_5v3_4v3: f64,
    pub toi_sh: f64,
    pub toi_3v3: f64,
    pub event_playdriving: f64,
    pub event_pd_ev: f64,
    pub event_pd_5v4: f64,
    pub event_pd_5v3_4v3: f64,
    pub event_pd_sh: f64,
    pub event_pd_3v3: f64,
    pub preventative_def_5v5: f64,
    pub season_playdriving: f64,
    pub penalties_value: f64,
    pub ixg: f64,
    pub goals: f64,
    pub gax: f64,
    pub total_value: f64,
}

#[derive(Debug, Clone, Default)]
pub struct SkaterStateRow {
    pub season: String,
    pub pos2: String,
    pub team: String,
    pub n_games: i64,
    pub career_toi: f64,
    pub toi_ev: f64,
    pub ev_off: f64,
    pub ev_def: f64,
    pub toi_pp: f64,
    pub pp_pd: f64,
    pub toi_pk: f64,
    pub pk_pd: f64,
    pub toi_all: f64,
    pub gax: f64,
    pub pen: f64,
    pub ema_toi_ev: f64,
    pub ema_toi_pp: f64,
    pub ema_toi_pk: f64,
    pub prior_rapm_off: f64,
    pub prior_rapm_def: f64,
    pub prior_rapm_toi: f64,
    pub prior_rapm_pp: f64,
    pub prior_rapm_pp_toi: f64,
    pub prior_rapm_pk: f64,
    pub prior_rapm_pk_toi: f64,
}

#[derive(Debug, Clone, Default)]
pub struct GoalieStateRow {
    pub season: String,
    pub team: String,
    pub career_sa: f64,
    pub sa: f64,
    pub gsax_on: f64,
    pub form_sa: f64,
    pub form_gsax: f64,
    pub last_day_ord: i64,
    pub starts_season: i64,
}

#[derive(Debug, Clone, Default)]
pub struct TeamStateRow {
    pub season: String,
    pub team: String,
    pub game_date: String,
    pub arena_team: String,
    pub elo_post: f64,
    pub td_poss_off_post: f64,
    pub td_poss_def_post: f64,
    pub td_xg_off_post: f64,
    pub td_xg_def_post: f64,
    pub td_ev_xg_off_post: f64,
    pub td_ev_xg_def_post: f64,
    pub td_slot_off_post: f64,
    pub td_slot_def_post: f64,
    pub td_corsi_off_post: f64,
    pub td_corsi_def_post: f64,
    pub td_goals_off_post: f64,
    pub td_goals_def_post: f64,
    pub td_pp_xg60_post: f64,
    pub td_pk_xg60_post: f64,
    pub td_pen_net_post: f64,
    pub bu_ev_pd_pre: f64,
    pub bu_ev_off_pre: f64,
    pub bu_ev_def_pre: f64,
    pub bu_rapm_off_pre: f64,
    pub bu_rapm_def_pre: f64,
    pub bu_gax_pre: f64,
    pub bu_pp_pre: f64,
    pub bu_pk_pre: f64,
    pub bu_pen_pre: f64,
    pub bu_rookie_share_pre: f64,
    pub team_avg_roster_str_post: f64,
    pub team_avg_goalie_gsax_post: f64,
}

#[derive(Debug, Clone)]
pub struct FeatCfg {
    pub prior_toi_ev_pd: f64,
    pub prior_toi_st_pd: f64,
    pub prior_toi_gax: f64,
    pub prior_toi_pen: f64,
    pub rookie_ev_prior_60: f64,
    pub rookie_toi_threshold: f64,
    pub goalie_prior_sa: f64,
    pub goalie_rookie_gsax_per_sa: f64,
    pub goalie_rookie_sa_threshold: f64,
    pub skater_season_carry: f64,
    pub skater_gax_season_carry: f64,
    pub goalie_season_carry: f64,
    pub elo_carry_nhl: f64,
    pub td_carry_nhl: f64,
}

impl Default for FeatCfg {
    fn default() -> Self {
        Self {
            prior_toi_ev_pd: 280.0,
            prior_toi_st_pd: 80.0,
            prior_toi_gax: 1800.0,
            prior_toi_pen: 600.0,
            rookie_ev_prior_60: -0.06,
            rookie_toi_threshold: 120.0,
            goalie_prior_sa: 950.0,
            goalie_rookie_gsax_per_sa: -0.005,
            goalie_rookie_sa_threshold: 200.0,
            skater_season_carry: 0.72,
            skater_gax_season_carry: 0.55,
            goalie_season_carry: 0.72,
            elo_carry_nhl: 0.62,
            td_carry_nhl: 0.58,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Model2Params {
    pub spec: Vec<(String, String, String)>,
    pub scaler_mean: Vec<f64>,
    pub scaler_scale: Vec<f64>,
    pub poisson_intercept: f64,
    pub poisson_coef: Vec<f64>,
    pub rate_slope: f64,
    pub rate_intercept_adj: f64,
    pub eta_mean: f64,
    pub lam3: f64,
    pub tau_tie: f64,
    pub en_shift: f64,
    pub ot_intercept: f64,
    pub ot_coef: [f64; 2],
    pub ot_fallback_p: f64,
    pub feat_cfg: FeatCfg,
    pub arenas: HashMap<String, (f64, f64, f64)>,
}

#[derive(Debug, Clone)]
pub struct V2Bundle {
    pub nhl_to_slq: HashMap<i64, i64>,
    pub slq_to_nhl: HashMap<i64, i64>,
    /// Keyed by NHL API `player_id` (covers NHL + CHL/NCAA/USHL drafted rookies!).
    pub m3_skaters: HashMap<i64, Model3ProjRow>,
    pub m3_goalies: HashMap<i64, Model3ProjRow>,
    /// NHL 20252026 Model 1 season breakdowns keyed by NHL API `player_id`.
    pub m1_seasons: HashMap<i64, Model1SeasonSplit>,
    /// Live NHL 20262027 Model 1 season breakdowns (when available) keyed by NHL API `player_id`.
    pub m1_live_2627: HashMap<i64, Model1SeasonSplit>,
    /// NHL rolling EMA states (prefers live 20262027, falls back to 20252026) keyed by NHL API `player_id`.
    pub skater_states: HashMap<i64, SkaterStateRow>,
    pub goalie_states: HashMap<i64, GoalieStateRow>,
    /// Latest post-game team states (prefers live 20262027, falls back to 20252026) keyed by team abbrev.
    pub team_states: HashMap<String, TeamStateRow>,
    pub m2_params: Option<Model2Params>,
}

impl V2Bundle {
    pub fn is_ready(&self) -> bool {
        self.m2_params.is_some() && !self.m3_skaters.is_empty() && !self.team_states.is_empty()
    }
}

// ── Loader from Moncton Supabase (`public.v2_*`) ─────────────────────────────

pub async fn load_v2_bundle(state: &AppState) -> Option<Arc<V2Bundle>> {
    if let Some(cached) = state.caches.v2_bundle.get(&()) {
        return Some(cached);
    }
    let sb = state.sb_moncton.as_ref()?.clone();
    let caches = Arc::clone(&state.caches);
    state
        .caches
        .inflight
        .run("v2_bundle", || async move {
            if let Some(cached) = caches.v2_bundle.get(&()) {
                return Some(cached);
            }
            let res = load_v2_bundle_inner(&sb).await;
            if let Some(ref b) = res {
                if b.is_ready() {
                    caches.v2_bundle.insert((), Arc::clone(b));
                }
            }
            res
        })
        .await
}

async fn load_v2_bundle_inner(sb: &SbClient) -> Option<Arc<V2Bundle>> {
    let t0 = std::time::Instant::now();

    let f_bios = filters(&[("nhl_api_player_id", "not.is.null")]);
    let f_nhl_s = filters(&[("league", "eq.NHL"), ("season", "in.(20252026,20262027)")]);
    let f_nhl = filters(&[("league", "eq.NHL")]);

    let (bios_rows, m3_rows, m1_rows, sk_rows, gk_rows, tgs_rows, params_rows) = tokio::join!(
        sb.read("v2_player_bios", "playerid,nhl_api_player_id,player,position,position2", Some(&f_bios), None, None, 0),
        sb.read(
            "v2_model3_projections",
            "role,playerid,player,league,team,position,position2,age_used,gp,toi,nhle_pts_82,nhle_season_pd_60,nhle_gsax_on_60,proj_pts_82_t1_p50,proj_pts_82_t1_p10,proj_pts_82_t1_p90,proj_pts_82_t2_p50,proj_pts_82_t3_p50,proj_season_pd_60_t1_p50,proj_season_pd_60_t1_p10,proj_season_pd_60_t1_p90,proj_season_pd_60_t2_p50,proj_season_pd_60_t3_p50,proj_event_pd_60_t1_p50,proj_rapm_net_60_t1_p50,proj_gsax_on_60_t1_p50,proj_gsax_on_60_t1_p10,proj_gsax_on_60_t1_p90,proj_gsax_on_60_t2_p50,proj_gsax_on_60_t3_p50",
            None, None, None, 0
        ),
        sb.read(
            "v2_model1_player_seasons",
            "season,playerid,gp,toi,toi_5v5,toi_5v5_4v4,toi_5v4,toi_5v3_4v3,toi_sh,toi_3v3,event_playdriving,event_pd_ev,event_pd_5v4,event_pd_5v3_4v3,event_pd_sh,event_pd_3v3,preventative_def_5v5,season_playdriving,penalties_value,ixg,goals,gax,total_value",
            Some(&f_nhl_s), None, None, 0
        ),
        sb.read(
            "v2_model2_skater_states",
            "season,playerid,team,pos2,n_games,career_toi,toi_ev,ev_off,ev_def,toi_pp,pp_pd,toi_pk,pk_pd,toi_all,gax,pen,ema_toi_ev,ema_toi_pp,ema_toi_pk,prior_rapm_off,prior_rapm_def,prior_rapm_toi,prior_rapm_pp,prior_rapm_pp_toi,prior_rapm_pk,prior_rapm_pk_toi",
            Some(&f_nhl_s), None, Some("season.asc"), 0
        ),
        sb.read(
            "v2_model2_goalie_states",
            "season,playerid,team,career_sa,sa,gsax_on,form_sa,form_gsax,last_day_ord,starts_season",
            Some(&f_nhl_s), None, Some("season.asc"), 0
        ),
        sb.read(
            "v2_model2_team_game_states",
            "season,team,game_date,gameid,arena_team,elo_post,td_poss_off_post,td_poss_def_post,td_xg_off_post,td_xg_def_post,td_ev_xg_off_post,td_ev_xg_def_post,td_slot_off_post,td_slot_def_post,td_corsi_off_post,td_corsi_def_post,td_goals_off_post,td_goals_def_post,td_pp_xg60_post,td_pk_xg60_post,td_pen_net_post,bu_ev_pd_pre,bu_ev_off_pre,bu_ev_def_pre,bu_rapm_off_pre,bu_rapm_def_pre,bu_gax_pre,bu_pp_pre,bu_pk_pre,bu_pen_pre,bu_rookie_share_pre,team_avg_roster_str_post,team_avg_goalie_gsax_post",
            Some(&f_nhl_s), None, Some("game_date.desc,gameid.desc"), 0
        ),
        sb.read("v2_model2_params", "league,params_json", Some(&f_nhl), None, None, 1),
    );

    let mut nhl_to_slq = HashMap::new();
    let mut slq_to_nhl = HashMap::new();
    for r in bios_rows.unwrap_or_default() {
        let slq = safe_int(r.get("playerid")).unwrap_or(0);
        let nhl = safe_int(r.get("nhl_api_player_id")).unwrap_or(0);
        if slq > 0 && nhl > 0 {
            slq_to_nhl.insert(slq, nhl);
            nhl_to_slq.insert(nhl, slq);
        }
    }

    let fv = |r: &Value, k: &str| parse_locale_float(r.get(k)).unwrap_or(0.0);

    let mut m3_skaters: HashMap<i64, Model3ProjRow> = HashMap::new();
    let mut m3_goalies: HashMap<i64, Model3ProjRow> = HashMap::new();
    for r in m3_rows.unwrap_or_default() {
        let slq = safe_int(r.get("playerid")).unwrap_or(0);
        let Some(&nhl_id) = slq_to_nhl.get(&slq) else { continue };
        let role = str_value(r.get("role")).to_lowercase();
        let row = Model3ProjRow {
            nhl_id,
            slq_id: slq,
            role: role.clone(),
            player: str_value(r.get("player")),
            league: str_value(r.get("league")).to_uppercase(),
            team: str_value(r.get("team")).to_uppercase(),
            position: str_value(r.get("position")).to_uppercase(),
            position2: str_value(r.get("position2")).to_uppercase(),
            age_used: fv(&r, "age_used"),
            gp: safe_int(r.get("gp")).unwrap_or(0),
            toi: fv(&r, "toi"),
            nhle_pts_82: fv(&r, "nhle_pts_82"),
            nhle_season_pd_60: fv(&r, "nhle_season_pd_60"),
            nhle_gsax_on_60: fv(&r, "nhle_gsax_on_60"),
            proj_pts_82_t1_p50: fv(&r, "proj_pts_82_t1_p50"),
            proj_pts_82_t1_p10: fv(&r, "proj_pts_82_t1_p10"),
            proj_pts_82_t1_p90: fv(&r, "proj_pts_82_t1_p90"),
            proj_pts_82_t2_p50: fv(&r, "proj_pts_82_t2_p50"),
            proj_pts_82_t3_p50: fv(&r, "proj_pts_82_t3_p50"),
            proj_season_pd_60_t1_p50: fv(&r, "proj_season_pd_60_t1_p50"),
            proj_season_pd_60_t1_p10: fv(&r, "proj_season_pd_60_t1_p10"),
            proj_season_pd_60_t1_p90: fv(&r, "proj_season_pd_60_t1_p90"),
            proj_season_pd_60_t2_p50: fv(&r, "proj_season_pd_60_t2_p50"),
            proj_season_pd_60_t3_p50: fv(&r, "proj_season_pd_60_t3_p50"),
            proj_event_pd_60_t1_p50: fv(&r, "proj_event_pd_60_t1_p50"),
            proj_rapm_net_60_t1_p50: fv(&r, "proj_rapm_net_60_t1_p50"),
            proj_gsax_on_60_t1_p50: fv(&r, "proj_gsax_on_60_t1_p50"),
            proj_gsax_on_60_t1_p10: fv(&r, "proj_gsax_on_60_t1_p10"),
            proj_gsax_on_60_t1_p90: fv(&r, "proj_gsax_on_60_t1_p90"),
            proj_gsax_on_60_t2_p50: fv(&r, "proj_gsax_on_60_t2_p50"),
            proj_gsax_on_60_t3_p50: fv(&r, "proj_gsax_on_60_t3_p50"),
        };
        if role == "goalie" {
            m3_goalies.insert(nhl_id, row);
        } else {
            m3_skaters.insert(nhl_id, row);
        }
    }

    let mut m1_seasons: HashMap<i64, Model1SeasonSplit> = HashMap::new();
    let mut m1_live_2627: HashMap<i64, Model1SeasonSplit> = HashMap::new();
    for r in m1_rows.unwrap_or_default() {
        let slq = safe_int(r.get("playerid")).unwrap_or(0);
        let Some(&nhl_id) = slq_to_nhl.get(&slq) else { continue };
        let s_str = str_value(r.get("season"));
        let split = Model1SeasonSplit {
            gp: safe_int(r.get("gp")).unwrap_or(0),
            toi: fv(&r, "toi"),
            toi_5v5: fv(&r, "toi_5v5"),
            toi_ev: fv(&r, "toi_5v5_4v4"),
            toi_5v4: fv(&r, "toi_5v4"),
            toi_5v3_4v3: fv(&r, "toi_5v3_4v3"),
            toi_sh: fv(&r, "toi_sh"),
            toi_3v3: fv(&r, "toi_3v3"),
            event_playdriving: fv(&r, "event_playdriving"),
            event_pd_ev: fv(&r, "event_pd_ev"),
            event_pd_5v4: fv(&r, "event_pd_5v4"),
            event_pd_5v3_4v3: fv(&r, "event_pd_5v3_4v3"),
            event_pd_sh: fv(&r, "event_pd_sh"),
            event_pd_3v3: fv(&r, "event_pd_3v3"),
            preventative_def_5v5: fv(&r, "preventative_def_5v5"),
            season_playdriving: fv(&r, "season_playdriving"),
            penalties_value: fv(&r, "penalties_value"),
            ixg: fv(&r, "ixg"),
            goals: fv(&r, "goals"),
            gax: fv(&r, "gax"),
            total_value: fv(&r, "total_value"),
        };
        if s_str == "20262027" {
            m1_live_2627.insert(nhl_id, split);
        } else {
            m1_seasons.insert(nhl_id, split);
        }
    }

    // Because `sk_rows` is ordered `season.asc`, live 20262027 overwrites 20252026 automatically!
    let mut skater_states: HashMap<i64, SkaterStateRow> = HashMap::new();
    for r in sk_rows.unwrap_or_default() {
        let slq = safe_int(r.get("playerid")).unwrap_or(0);
        let Some(&nhl_id) = slq_to_nhl.get(&slq) else { continue };
        skater_states.insert(
            nhl_id,
            SkaterStateRow {
                season: str_value(r.get("season")),
                pos2: str_value(r.get("pos2")).to_uppercase(),
                team: str_value(r.get("team")).to_uppercase(),
                n_games: safe_int(r.get("n_games")).unwrap_or(0),
                career_toi: fv(&r, "career_toi"),
                toi_ev: fv(&r, "toi_ev"),
                ev_off: fv(&r, "ev_off"),
                ev_def: fv(&r, "ev_def"),
                toi_pp: fv(&r, "toi_pp"),
                pp_pd: fv(&r, "pp_pd"),
                toi_pk: fv(&r, "toi_pk"),
                pk_pd: fv(&r, "pk_pd"),
                toi_all: fv(&r, "toi_all"),
                gax: fv(&r, "gax"),
                pen: fv(&r, "pen"),
                ema_toi_ev: fv(&r, "ema_toi_ev"),
                ema_toi_pp: fv(&r, "ema_toi_pp"),
                ema_toi_pk: fv(&r, "ema_toi_pk"),
                prior_rapm_off: fv(&r, "prior_rapm_off"),
                prior_rapm_def: fv(&r, "prior_rapm_def"),
                prior_rapm_toi: fv(&r, "prior_rapm_toi"),
                prior_rapm_pp: fv(&r, "prior_rapm_pp"),
                prior_rapm_pp_toi: fv(&r, "prior_rapm_pp_toi"),
                prior_rapm_pk: fv(&r, "prior_rapm_pk"),
                prior_rapm_pk_toi: fv(&r, "prior_rapm_pk_toi"),
            },
        );
    }

    let mut goalie_states: HashMap<i64, GoalieStateRow> = HashMap::new();
    for r in gk_rows.unwrap_or_default() {
        let slq = safe_int(r.get("playerid")).unwrap_or(0);
        let Some(&nhl_id) = slq_to_nhl.get(&slq) else { continue };
        goalie_states.insert(
            nhl_id,
            GoalieStateRow {
                season: str_value(r.get("season")),
                team: str_value(r.get("team")).to_uppercase(),
                career_sa: fv(&r, "career_sa"),
                sa: fv(&r, "sa"),
                gsax_on: fv(&r, "gsax_on"),
                form_sa: fv(&r, "form_sa"),
                form_gsax: fv(&r, "form_gsax"),
                last_day_ord: safe_int(r.get("last_day_ord")).unwrap_or(-99999),
                starts_season: safe_int(r.get("starts_season")).unwrap_or(0),
            },
        );
    }

    // Because `tgs_rows` is ordered `game_date.desc, gameid.desc`, the first row per team is latest!
    let mut team_states: HashMap<String, TeamStateRow> = HashMap::new();
    for r in tgs_rows.unwrap_or_default() {
        let tm = str_value(r.get("team")).to_uppercase();
        if tm.is_empty() || team_states.contains_key(&tm) {
            continue;
        }
        team_states.insert(
            tm.clone(),
            TeamStateRow {
                season: str_value(r.get("season")),
                team: tm,
                game_date: str_value(r.get("game_date")),
                arena_team: str_value(r.get("arena_team")).to_uppercase(),
                elo_post: fv(&r, "elo_post"),
                td_poss_off_post: fv(&r, "td_poss_off_post"),
                td_poss_def_post: fv(&r, "td_poss_def_post"),
                td_xg_off_post: fv(&r, "td_xg_off_post"),
                td_xg_def_post: fv(&r, "td_xg_def_post"),
                td_ev_xg_off_post: fv(&r, "td_ev_xg_off_post"),
                td_ev_xg_def_post: fv(&r, "td_ev_xg_def_post"),
                td_slot_off_post: fv(&r, "td_slot_off_post"),
                td_slot_def_post: fv(&r, "td_slot_def_post"),
                td_corsi_off_post: fv(&r, "td_corsi_off_post"),
                td_corsi_def_post: fv(&r, "td_corsi_def_post"),
                td_goals_off_post: fv(&r, "td_goals_off_post"),
                td_goals_def_post: fv(&r, "td_goals_def_post"),
                td_pp_xg60_post: fv(&r, "td_pp_xg60_post"),
                td_pk_xg60_post: fv(&r, "td_pk_xg60_post"),
                td_pen_net_post: fv(&r, "td_pen_net_post"),
                bu_ev_pd_pre: fv(&r, "bu_ev_pd_pre"),
                bu_ev_off_pre: fv(&r, "bu_ev_off_pre"),
                bu_ev_def_pre: fv(&r, "bu_ev_def_pre"),
                bu_rapm_off_pre: fv(&r, "bu_rapm_off_pre"),
                bu_rapm_def_pre: fv(&r, "bu_rapm_def_pre"),
                bu_gax_pre: fv(&r, "bu_gax_pre"),
                bu_pp_pre: fv(&r, "bu_pp_pre"),
                bu_pk_pre: fv(&r, "bu_pk_pre"),
                bu_pen_pre: fv(&r, "bu_pen_pre"),
                bu_rookie_share_pre: fv(&r, "bu_rookie_share_pre"),
                team_avg_roster_str_post: fv(&r, "team_avg_roster_str_post"),
                team_avg_goalie_gsax_post: fv(&r, "team_avg_goalie_gsax_post"),
            },
        );
    }

    let m2_params = params_rows
        .unwrap_or_default()
        .into_iter()
        .next()
        .and_then(|r| parse_m2_params(r.get("params_json")?));

    tracing::info!(
        elapsed_ms = t0.elapsed().as_millis() as u64,
        bios = slq_to_nhl.len(),
        m3_skaters = m3_skaters.len(),
        m3_goalies = m3_goalies.len(),
        teams = team_states.len(),
        has_m2_params = m2_params.is_some(),
        "loaded Moncton v2 Model 1/2/3 bundle"
    );

    Some(Arc::new(V2Bundle {
        nhl_to_slq,
        slq_to_nhl,
        m3_skaters,
        m3_goalies,
        m1_seasons,
        m1_live_2627,
        skater_states,
        goalie_states,
        team_states,
        m2_params,
    }))
}

fn parse_m2_params(v: &Value) -> Option<Model2Params> {
    let f_arr = |k: &str| -> Option<Vec<f64>> {
        Some(
            v.get(k)?
                .as_array()?
                .iter()
                .map(|x| x.as_f64().unwrap_or(0.0))
                .collect(),
        )
    };
    let spec: Vec<(String, String, String)> = v
        .get("spec")?
        .as_array()?
        .iter()
        .filter_map(|item| {
            let a = item.as_array()?;
            if a.len() == 3 {
                Some((
                    a[0].as_str()?.to_string(),
                    a[1].as_str()?.to_string(),
                    a[2].as_str()?.to_string(),
                ))
            } else {
                None
            }
        })
        .collect();

    let ot_c = f_arr("ot_coef").unwrap_or_else(|| vec![0.0, 0.0]);
    let fc = v.get("feat_cfg");
    let fcv = |k: &str, def: f64| fc.and_then(|o| o.get(k)).and_then(|x| x.as_f64()).unwrap_or(def);
    let feat_cfg = FeatCfg {
        prior_toi_ev_pd: fcv("prior_toi_ev_pd", 280.0),
        prior_toi_st_pd: fcv("prior_toi_st_pd", 80.0),
        prior_toi_gax: fcv("prior_toi_gax", 1800.0),
        prior_toi_pen: fcv("prior_toi_pen", 600.0),
        rookie_ev_prior_60: fcv("rookie_ev_prior_60", -0.06),
        rookie_toi_threshold: fcv("rookie_toi_threshold", 120.0),
        goalie_prior_sa: fcv("goalie_prior_sa", 950.0),
        goalie_rookie_gsax_per_sa: fcv("goalie_rookie_gsax_per_sa", -0.005),
        goalie_rookie_sa_threshold: fcv("goalie_rookie_sa_threshold", 200.0),
        skater_season_carry: fcv("skater_season_carry", 0.72),
        skater_gax_season_carry: fcv("skater_gax_season_carry", 0.55),
        goalie_season_carry: fcv("goalie_season_carry", 0.72),
        elo_carry_nhl: fcv("elo_carry_nhl", 0.62),
        td_carry_nhl: fcv("td_carry_nhl", 0.58),
    };

    let mut arenas = HashMap::new();
    if let Some(obj) = v.get("arenas").and_then(|a| a.as_object()) {
        for (k, val) in obj {
            if let Some(arr) = val.as_array() {
                if arr.len() >= 3 {
                    arenas.insert(
                        k.to_uppercase(),
                        (
                            arr[0].as_f64().unwrap_or(45.0),
                            arr[1].as_f64().unwrap_or(-75.0),
                            arr[2].as_f64().unwrap_or(-5.0),
                        ),
                    );
                }
            }
        }
    }

    Some(Model2Params {
        spec,
        scaler_mean: f_arr("scaler_mean")?,
        scaler_scale: f_arr("scaler_scale")?,
        poisson_intercept: v.get("poisson_intercept")?.as_f64()?,
        poisson_coef: f_arr("poisson_coef")?,
        rate_slope: v.get("rate_slope").and_then(|x| x.as_f64()).unwrap_or(1.0),
        rate_intercept_adj: v.get("rate_intercept_adj").and_then(|x| x.as_f64()).unwrap_or(0.0),
        eta_mean: v.get("eta_mean").and_then(|x| x.as_f64()).unwrap_or(1.1),
        lam3: v.get("lam3").and_then(|x| x.as_f64()).unwrap_or(0.0),
        tau_tie: v.get("tau_tie").and_then(|x| x.as_f64()).unwrap_or(0.0),
        en_shift: v.get("en_shift").and_then(|x| x.as_f64()).unwrap_or(0.15),
        ot_intercept: v.get("ot_intercept").and_then(|x| x.as_f64()).unwrap_or(0.0),
        ot_coef: [
            ot_c.first().copied().unwrap_or(0.0),
            ot_c.get(1).copied().unwrap_or(0.0),
        ],
        ot_fallback_p: v.get("ot_fallback_p").and_then(|x| x.as_f64()).unwrap_or(0.51),
        feat_cfg,
        arenas,
    })
}

// ── 1. Model 3 (2026/27) Player Card & GM Mode Projection Builder ────────────

/// Converts our Model 3 2026/27 projections (+ Model 1 EV/PP/PK splits + Model 2
/// EMA role TOI) into the exact JSON schema expected by `/api/player-projections/v2`,
/// `skaters.html`, `goalies.html`, `teams.html`, and `gm_mode.html`.
pub fn build_model3_player_projections_json(
    bundle: &V2Bundle,
    ctx_by_pid: &HashMap<i64, (Option<f64>, Option<f64>, Option<f64>)>,
    roster_map: &serde_json::Map<String, Value>,
) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::with_capacity(bundle.m3_skaters.len() + bundle.m3_goalies.len());

    for (&pid, m3) in &bundle.m3_skaters {
        let rinfo = roster_map.get(&pid.to_string());
        let team = rinfo
            .and_then(|v| v.get("team"))
            .and_then(Value::as_str)
            .map(|s| s.trim().to_uppercase())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| if m3.league == "NHL" { m3.team.clone() } else { String::new() });
        let pos_raw = rinfo
            .and_then(|v| v.get("position"))
            .and_then(Value::as_str)
            .map(|s| s.trim().to_uppercase())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| m3.position2.clone());
        let pos2 = if pos_raw.starts_with('D') { "D" } else { "F" };

        // Expected 2026/27 TOI/game from Model 2 EMA (or positional rookie default)
        let st = bundle.skater_states.get(&pid);
        let (toi_ev, toi_pp, toi_pk) = match st {
            Some(s) => (s.ema_toi_ev.max(5.0), s.ema_toi_pp.max(0.0), s.ema_toi_pk.max(0.0)),
            None => if pos2 == "D" { (14.5, 0.8, 0.8) } else { (12.0, 1.0, 0.4) },
        };
        let toi_tot = (toi_ev + toi_pp + toi_pk).max(6.0);

        // Blend preseason 2026/27 Model 3 prior with live 2026/27 in-season Model 1 performance
        // as each player accumulates ice time (Empirical Bayes prior_toi = 600 min, ~35 games = 50/50!).
        let m1_live = bundle.m1_live_2627.get(&pid).filter(|m| m.toi > 1.0);
        let (blended_pd_60, blend_weight_in_season, live_gp) = if let Some(m26) = m1_live {
            let live_pd_60 = (m26.season_playdriving / m26.toi) * 60.0;
            let w_in = (m26.toi / (m26.toi + 600.0)).clamp(0.0, 0.75);
            (
                (1.0 - w_in) * m3.proj_season_pd_60_t1_p50 + w_in * live_pd_60,
                w_in,
                m26.gp,
            )
        } else {
            (m3.proj_season_pd_60_t1_p50, 0.0, 0)
        };
        let total_pd_game = blended_pd_60 * (toi_tot / 60.0);

        // Prefer live 2026/27 Model 1 splits (blended w/ 2025/26 when early), else 2025/26 splits, else Model 3 NHLe
        let m1_ref = m1_live.or_else(|| bundle.m1_seasons.get(&pid));
        let (evo, evd, pp_raw, sh_raw, gax_g, pd_3v3) = if let Some(m1) = m1_ref {
            let gp_f = (m1.gp.max(1)) as f64;
            let raw_ev_tot = (m1.event_pd_ev + m1.preventative_def_5v5) / gp_f;
            let raw_pp = (m1.event_pd_5v4 + m1.event_pd_5v3_4v3) / gp_f;
            let raw_sh = m1.event_pd_sh / gp_f;
            let raw_3v3 = m1.event_pd_3v3 / gp_f;
            // Shrink raw component deltas smoothly so their sum matches blended `total_pd_game`!
            let raw_sum = raw_ev_tot + raw_pp + raw_sh + raw_3v3;
            let shift = total_pd_game - raw_sum;
            let ev_adj = raw_ev_tot + 0.80 * shift;
            let pp_adj = raw_pp + 0.12 * shift;
            let sh_adj = raw_sh + 0.08 * shift;
            // Split EV into EVO (offensive) vs EVD (defensive + PrevDef) using SkaterState off/def ratio
            let (off_frac, def_frac) = if let Some(s) = st {
                let o = s.ev_off.abs();
                let d = s.ev_def.abs();
                let tot = o + d;
                if tot > 1e-6 {
                    // Use signed ev_off/ev_def split anchored to ev_adj
                    let ev_o_raw = s.ev_off / (s.toi_ev.max(1.0) / 60.0) * (toi_ev / 60.0);
                    let ev_d_raw = s.ev_def / (s.toi_ev.max(1.0) / 60.0) * (toi_ev / 60.0)
                        + (m1.preventative_def_5v5 / gp_f);
                    let e_sh = ev_adj - (ev_o_raw + ev_d_raw);
                    let _ = (o, d);
                    (ev_o_raw + 0.55 * e_sh, ev_d_raw + 0.45 * e_sh)
                } else {
                    (ev_adj * 0.60, ev_adj * 0.40)
                }
            } else {
                (ev_adj * 0.60, ev_adj * 0.40)
            };
            // Heavily regressed finishing (combine live 2026/27 + 2025/26 GAx shrunk by prior 1800 min!)
            let (gax_num, gax_toi) = match (m1_live, bundle.m1_seasons.get(&pid)) {
                (Some(a), Some(b)) => (a.gax + 0.55 * b.gax, a.toi + 0.55 * b.toi),
                (Some(a), None) => (a.gax, a.toi),
                (None, Some(b)) => (0.55 * b.gax, 0.55 * b.toi),
                (None, None) => (0.0, 0.0),
            };
            let gax_eb = (gax_num / (gax_toi + 1800.0)) * toi_tot;
            (off_frac, def_frac, pp_adj, sh_adj, gax_eb, raw_3v3)
        } else {
            // Rookie from NCAA/OHL/WHL/QMJHL/USHL -> pure Model 3 NHLe breakdown!
            let ev_part = total_pd_game * 0.85;
            let pp_part = total_pd_game * 0.12;
            let sh_part = total_pd_game * 0.03;
            let (of, df) = if pos2 == "D" { (0.45, 0.55) } else { (0.65, 0.35) };
            (ev_part * of, ev_part * df, pp_part, sh_part, 0.0, 0.0)
        };
        let _ = (blend_weight_in_season, live_gp);

        // Per-game expected Goals / A1 / A2 from Model 3 `proj_pts_82_t1_p50`
        let pts_pg = (m3.proj_pts_82_t1_p50 / 82.0).max(0.0);
        let g_share = if pos2 == "D" { 0.24 } else { 0.40 };
        let ig = pts_pg * g_share;
        let a1 = pts_pg * (1.0 - g_share) * 0.58;
        let a2 = pts_pg * (1.0 - g_share) * 0.42;

        let ctx = ctx_by_pid.get(&pid).copied().unwrap_or((None, None, None));
        let fmt_ctx = |v: Option<f64>| match v {
            None => Value::Null,
            Some(x) => json!(round6(x)),
        };

        out.push(json!({
            "player_id": pid,
            "name": m3.player,
            "position": pos2,
            "team": team,
            "source_league": m3.league,
            "gp": m3.gp.max(41), // Model 3 already applies full Empirical Bayes shrinkage; no double GP-damping!
            "raw_gp": m3.gp,
            "age": round4(m3.age_used + 1.0), // 2026/27 age
            "model_version": "v2_model3_20262027",
            "projections": {
                "5v5": round6(evo + evd),
                "PP": round6(pp_raw),
                "SH": round6(sh_raw),
                "Other": round6(pd_3v3),
            },
            "evo": round6(evo),
            "evd": round6(evd),
            "pp_raw": round6(pp_raw),
            "sh_raw": round6(sh_raw),
            "gax": round6(gax_g),
            "gsax": 0.0,
            "rookie": 0.0,
            "ig": round6(ig),
            "a1": round6(a1),
            "a2": round6(a2),
            "qot": fmt_ctx(ctx.0),
            "qoc": fmt_ctx(ctx.1),
            "zs": fmt_ctx(ctx.2),
            // Rich Model 3 2026/27..2028/29 fields
            "proj_pts_82": round4(m3.proj_pts_82_t1_p50),
            "proj_pts_82_p10": round4(m3.proj_pts_82_t1_p10),
            "proj_pts_82_p90": round4(m3.proj_pts_82_t1_p90),
            "proj_pts_82_t2": round4(m3.proj_pts_82_t2_p50),
            "proj_pts_82_t3": round4(m3.proj_pts_82_t3_p50),
            "proj_season_pd_60": round4(m3.proj_season_pd_60_t1_p50),
            "proj_season_pd_60_p10": round4(m3.proj_season_pd_60_t1_p10),
            "proj_season_pd_60_p90": round4(m3.proj_season_pd_60_t1_p90),
            "proj_season_pd_60_t3": round4(m3.proj_season_pd_60_t3_p50),
            "proj_rapm_net_60": round4(m3.proj_rapm_net_60_t1_p50),
        }));
    }

    for (&pid, m3) in &bundle.m3_goalies {
        let rinfo = roster_map.get(&pid.to_string());
        let team = rinfo
            .and_then(|v| v.get("team"))
            .and_then(Value::as_str)
            .map(|s| s.trim().to_uppercase())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| if m3.league == "NHL" { m3.team.clone() } else { String::new() });
        // Blend preseason Model 3 GSAx/60 prior with live 2026/27 goalie rolling GSAx form when available
        let gsax_per_game = if let Some(gs) = bundle.goalie_states.get(&pid).filter(|g| g.season == "20262027" && g.sa > 1.0) {
            let live_gsax_game = (gs.gsax_on / gs.sa) * 30.0;
            let w_g = (gs.sa / (gs.sa + 950.0)).clamp(0.0, 0.65);
            (1.0 - w_g) * m3.proj_gsax_on_60_t1_p50 + w_g * live_gsax_game
        } else {
            m3.proj_gsax_on_60_t1_p50
        };
        out.push(json!({
            "player_id": pid,
            "name": m3.player,
            "position": "G",
            "team": team,
            "source_league": m3.league,
            "gp": m3.gp.max(41),
            "raw_gp": m3.gp,
            "age": round4(m3.age_used + 1.0),
            "model_version": "v2_model3_20262027",
            "projections": { "5v5": round6(gsax_per_game), "PP": 0.0, "SH": 0.0, "Other": 0.0 },
            "evo": 0.0,
            "evd": 0.0,
            "pp_raw": 0.0,
            "sh_raw": 0.0,
            "gax": 0.0,
            "gsax": round6(gsax_per_game),
            "rookie": 0.0,
            "ig": 0.0,
            "a1": 0.0,
            "a2": 0.0,
            "qot": Value::Null,
            "qoc": Value::Null,
            "zs": Value::Null,
            "proj_gsax_60": round4(m3.proj_gsax_on_60_t1_p50),
            "proj_gsax_60_p10": round4(m3.proj_gsax_on_60_t1_p10),
            "proj_gsax_60_p90": round4(m3.proj_gsax_on_60_t1_p90),
            "proj_gsax_60_t3": round4(m3.proj_gsax_on_60_t3_p50),
        }));
    }

    out
}

// ── 2. Model 2 Bivariate Poisson Game Scorer (3-Stream, Live Lineups!) ──────

#[derive(Debug, Clone)]
pub struct LineupEval {
    pub bu_ev_pd: f64,
    pub bu_ev_off: f64,
    pub bu_ev_def: f64,
    pub bu_rapm_off: f64,
    pub bu_rapm_def: f64,
    pub bu_gax: f64,
    pub bu_pp: f64,
    pub bu_pk: f64,
    pub bu_pen: f64,
    pub bu_rookie_share: f64,
    pub bu_roster_delta: f64,
    pub bu_goalie_gsax: f64,
    pub bu_goalie_vs_team: f64,
    pub bu_goalie_rookie: f64,
    pub bu_goalie_b2b: f64,
    /// Composite single-number summary (for UI display parity)
    pub composite_strength: f64,
}

/// Extract active skater NHL IDs + starter goalie NHL ID from `lineups_all[team]`.
pub fn extract_lineup_ids(lineups_all: &Value, team: &str) -> (Vec<(i64, String)>, Option<i64>) {
    let t = team.to_uppercase();
    let li = lineups_all.get(&t).unwrap_or(&Value::Null);
    let mut skaters: Vec<(i64, String)> = Vec::new();
    for sec in ["forwards", "defense"] {
        let def_pos = if sec == "defense" { "D" } else { "F" };
        if let Some(arr) = li.get(sec).and_then(|a| a.as_array()) {
            for it in arr {
                if str_value(it.get("unit")).to_uppercase() == "EXT" {
                    continue;
                }
                if let Some(pid) = safe_int(it.get("playerId")).filter(|&id| id > 0) {
                    let pos = str_value(it.get("pos")).to_uppercase();
                    let p2 = if pos.starts_with('D') { "D" } else { def_pos };
                    skaters.push((pid, p2.to_string()));
                }
            }
        }
    }
    let mut goalie: Option<i64> = None;
    if let Some(arr) = li.get("goalies").and_then(|a| a.as_array()) {
        let mut fallback: Option<i64> = None;
        for it in arr {
            let unit = str_value(it.get("unit")).to_uppercase();
            if unit == "EXT" {
                continue;
            }
            if let Some(pid) = safe_int(it.get("playerId")).filter(|&id| id > 0) {
                if unit == "G1" {
                    goalie = Some(pid);
                    break;
                }
                if fallback.is_none() {
                    fallback = Some(pid);
                }
            }
        }
        if goalie.is_none() {
            goalie = fallback;
        }
    }
    (skaters, goalie)
}

/// Extract skater/goalie IDs from GM Mode custom lineup entries `[{"pid": .., "pos": .., "games": ..}]`.
pub fn extract_custom_lineup_ids(entries: &[Value]) -> (Vec<(i64, String)>, Option<i64>) {
    let mut skaters: Vec<(i64, String)> = Vec::new();
    let mut goalie: Option<(i64, i64)> = None; // (pid, games)
    for e in entries {
        let pid = safe_int(e.get("pid").or_else(|| e.get("playerId"))).unwrap_or(0);
        if pid <= 0 {
            continue;
        }
        let pos = str_value(e.get("pos").or_else(|| e.get("position"))).to_uppercase();
        let gp = safe_int(e.get("games")).unwrap_or(0);
        if pos.starts_with('G') {
            if goalie.map(|(_, g)| gp > g).unwrap_or(true) {
                goalie = Some((pid, gp));
            }
        } else {
            let p2 = if pos.starts_with('D') { "D" } else { "F" };
            skaters.push((pid, p2.to_string()));
        }
    }
    (skaters, goalie.map(|(p, _)| p))
}

/// Evaluate Stream 1 (Bottom-Up Active Lineup + Starting Goalie) with exact
/// Model 2 Empirical Bayes shrinkage + **Model 3 NHLe fallback for rookies**!
pub fn evaluate_lineup_v2(
    bundle: &V2Bundle,
    team: &str,
    skaters: &[(i64, String)],
    goalie_pid: Option<i64>,
    goalie_b2b: bool,
    apply_offseason_carry: bool,
) -> LineupEval {
    let params = bundle.m2_params.as_ref();
    let fc = params.map(|p| &p.feat_cfg).cloned().unwrap_or_default();
    let ts = bundle.team_states.get(&team.to_uppercase());

    let (bu_ev_pd, bu_ev_off, bu_ev_def, bu_rapm_off, bu_rapm_def, bu_gax, bu_pp, bu_pk, bu_pen, bu_rookie_share, bu_roster_delta) =
        if skaters.is_empty() {
            if let Some(t) = ts {
                (t.bu_ev_pd_pre, t.bu_ev_off_pre, t.bu_ev_def_pre, t.bu_rapm_off_pre, t.bu_rapm_def_pre,
                 t.bu_gax_pre, t.bu_pp_pre, t.bu_pk_pre, t.bu_pen_pre, t.bu_rookie_share_pre, 0.0)
            } else {
                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            }
        } else {
            let mut evs = Vec::with_capacity(skaters.len());
            let mut pps = Vec::with_capacity(skaters.len());
            let mut pks = Vec::with_capacity(skaters.len());
            let mut ev_o_v = Vec::with_capacity(skaters.len());
            let mut ev_d_v = Vec::with_capacity(skaters.len());
            let mut ro_v = Vec::with_capacity(skaters.len());
            let mut rd_v = Vec::with_capacity(skaters.len());
            let mut gax_v = Vec::with_capacity(skaters.len());
            let mut pp_v = Vec::with_capacity(skaters.len());
            let mut pk_v = Vec::with_capacity(skaters.len());
            let mut pen_v = Vec::with_capacity(skaters.len());
            let mut rk_v = Vec::with_capacity(skaters.len());

            for (pid, pos2) in skaters {
                if let Some(st) = bundle.skater_states.get(pid) {
                    // Only apply offseason carryover if this player's latest state is still from 20252026
                    let sk_carry = if apply_offseason_carry && st.season != "20262027" { fc.skater_season_carry } else { 1.0 };
                    let sk_carry_gax = if apply_offseason_carry && st.season != "20262027" { fc.skater_gax_season_carry } else { 1.0 };
                    let t_ev = st.toi_ev * sk_carry;
                    let e_off = st.ev_off * sk_carry;
                    let e_def = st.ev_def * sk_carry;
                    let t_pp = st.toi_pp * sk_carry;
                    let pp_pd = st.pp_pd * sk_carry;
                    let t_pk = st.toi_pk * sk_carry;
                    let pk_pd = st.pk_pd * sk_carry;
                    let t_all = st.toi_all * sk_carry_gax;
                    let gax = st.gax * sk_carry_gax;
                    let pen = st.pen * sk_carry;
                    let is_rk = if st.career_toi < fc.rookie_toi_threshold { 1.0 } else { 0.0 };
                    let rk_pen = if is_rk > 0.5 { fc.rookie_ev_prior_60 } else { 0.0 };

                    let ev_o60 = (e_off * 60.0 + fc.prior_toi_ev_pd * 0.5 * rk_pen) / (t_ev + fc.prior_toi_ev_pd);
                    let ev_d60 = (e_def * 60.0 + fc.prior_toi_ev_pd * 0.5 * rk_pen) / (t_ev + fc.prior_toi_ev_pd);
                    let pp_60 = (pp_pd * 60.0) / (t_pp + fc.prior_toi_st_pd);
                    let pk_60 = (pk_pd * 60.0) / (t_pk + fc.prior_toi_st_pd);
                    let gax_60 = (gax * 60.0) / (t_all + fc.prior_toi_gax);
                    let pen_60 = (pen * 60.0) / (t_all + fc.prior_toi_pen);
                    let w_r5 = if st.prior_rapm_toi > 0.0 {
                        st.prior_rapm_toi / (st.prior_rapm_toi + 250.0)
                    } else {
                        0.0
                    };

                    evs.push(st.ema_toi_ev.max(1.0));
                    pps.push(st.ema_toi_pp.max(0.05));
                    pks.push(st.ema_toi_pk.max(0.05));
                    ev_o_v.push(ev_o60);
                    ev_d_v.push(ev_d60);
                    ro_v.push(w_r5 * st.prior_rapm_off);
                    rd_v.push(w_r5 * st.prior_rapm_def);
                    gax_v.push(gax_60);
                    pp_v.push(pp_60);
                    pk_v.push(pk_60);
                    pen_v.push(pen_60);
                    rk_v.push(is_rk);
                } else if let Some(m3) = bundle.m3_skaters.get(pid) {
                    // 2026/27 Rookie from NCAA/OHL/WHL/QMJHL/USHL -> Model 3 NHLe prior!
                    let ev_tot = m3.proj_season_pd_60_t1_p50;
                    let (of, df) = if pos2 == "D" { (0.45, 0.55) } else { (0.60, 0.40) };
                    evs.push(if pos2 == "D" { 13.0 } else { 11.0 });
                    pps.push(0.6);
                    pks.push(0.4);
                    ev_o_v.push(ev_tot * of);
                    ev_d_v.push(ev_tot * df);
                    ro_v.push(m3.proj_rapm_net_60_t1_p50 * 0.5);
                    rd_v.push(m3.proj_rapm_net_60_t1_p50 * 0.5);
                    gax_v.push(0.0);
                    pp_v.push(0.0);
                    pk_v.push(0.0);
                    pen_v.push(0.0);
                    rk_v.push(1.0);
                } else {
                    // Unseen European rookie fallback
                    evs.push(if pos2 == "D" { 12.0 } else { 9.5 });
                    pps.push(0.4);
                    pks.push(0.4);
                    ev_o_v.push(fc.rookie_ev_prior_60 * 0.5);
                    ev_d_v.push(fc.rookie_ev_prior_60 * 0.5);
                    ro_v.push(0.0);
                    rd_v.push(0.0);
                    gax_v.push(0.0);
                    pp_v.push(0.0);
                    pk_v.push(0.0);
                    pen_v.push(0.0);
                    rk_v.push(1.0);
                }
            }

            let sum_ev: f64 = evs.iter().sum::<f64>().max(1.0);
            let sum_pp: f64 = pps.iter().sum::<f64>().max(1.0);
            let sum_pk: f64 = pks.iter().sum::<f64>().max(1.0);
            let mut ev_off_s = 0.0;
            let mut ev_def_s = 0.0;
            let mut ro_s = 0.0;
            let mut rd_s = 0.0;
            let mut gax_s = 0.0;
            let mut pp_s = 0.0;
            let mut pk_s = 0.0;
            let mut pen_s = 0.0;
            let mut rk_s = 0.0;
            let mut ev_w_tot = 0.0;
            for i in 0..skaters.len() {
                let ew = (evs[i] * (240.0 / sum_ev)) / 60.0;
                let pw = (pps[i] * (30.0 / sum_pp)) / 60.0;
                let kw = (pks[i] * (24.0 / sum_pk)) / 60.0;
                let tw = ew + pw + kw;
                ev_w_tot += ew;
                ev_off_s += ew * ev_o_v[i];
                ev_def_s += ew * ev_d_v[i];
                ro_s += ew * ro_v[i];
                rd_s += ew * rd_v[i];
                gax_s += tw * gax_v[i];
                pp_s += pw * pp_v[i];
                pk_s += kw * pk_v[i];
                pen_s += tw * pen_v[i];
                rk_s += ew * rk_v[i];
            }
            let cur_str = ev_off_s + ev_def_s + 0.35 * (ro_s + rd_s);
            let avg_str = ts.map(|t| t.team_avg_roster_str_post).unwrap_or(cur_str);
            (
                ev_off_s + ev_def_s,
                ev_off_s,
                ev_def_s,
                ro_s,
                rd_s,
                gax_s,
                pp_s,
                pk_s,
                pen_s,
                rk_s / ev_w_tot.max(1e-6),
                cur_str - avg_str,
            )
        };

    // Goalie Stream 1 evaluation
    let avg_sa = 29.0;
    let avg_g_team = ts.map(|t| t.team_avg_goalie_gsax_post).unwrap_or(0.0);
    let (bu_goalie_gsax, bu_goalie_rookie) = if let Some(gpid) = goalie_pid {
        if let Some(gs) = bundle.goalie_states.get(&gpid) {
            let gk_c = if apply_offseason_carry && gs.season != "20262027" { fc.goalie_season_carry } else { 1.0 };
            let is_rk = if gs.career_sa < fc.goalie_rookie_sa_threshold { 1.0 } else { 0.0 };
            let pr_rate = if is_rk > 0.5 { fc.goalie_rookie_gsax_per_sa } else { 0.0 };
            let sa_eff = gs.sa * gk_c;
            let gsax_eff = gs.gsax_on * gk_c;
            let eb = ((gsax_eff + fc.goalie_prior_sa * pr_rate) / (sa_eff + fc.goalie_prior_sa)) * avg_sa;
            (eb, is_rk)
        } else if let Some(m3g) = bundle.m3_goalies.get(&gpid) {
            (m3g.proj_gsax_on_60_t1_p50, 1.0)
        } else {
            (fc.goalie_rookie_gsax_per_sa * avg_sa, 1.0)
        }
    } else {
        (avg_g_team, 0.0)
    };
    let bu_goalie_vs_team = bu_goalie_gsax - avg_g_team;
    let bu_goalie_b2b = if goalie_b2b { 1.0 } else { 0.0 };

    let composite_strength = bu_ev_pd + 0.35 * (bu_rapm_off + bu_rapm_def) + 0.5 * bu_goalie_gsax;
    LineupEval {
        bu_ev_pd,
        bu_ev_off,
        bu_ev_def,
        bu_rapm_off,
        bu_rapm_def,
        bu_gax,
        bu_pp,
        bu_pk,
        bu_pen,
        bu_rookie_share,
        bu_roster_delta,
        bu_goalie_gsax,
        bu_goalie_vs_team,
        bu_goalie_rookie,
        bu_goalie_b2b,
        composite_strength,
    }
}

#[derive(Debug, Clone)]
pub struct Model2GamePred {
    pub lam_h: f64,
    pub lam_a: f64,
    pub p_reg_h: f64,
    pub p_ot: f64,
    pub p_reg_a: f64,
    pub p_ot_home_cond: f64,
    pub p_win_h: f64,
    pub p_win_a: f64,
    pub p_over_55: f64,
    pub p_pl_h_m15: f64,
    pub exp_pts_h: f64,
    pub exp_pts_a: f64,
    pub elo_h: f64,
    pub elo_a: f64,
    pub grid: [[f64; GRID_DIM]; GRID_DIM],
}

/// Exact 13x13 Bivariate Poisson + Tie/EN Score Grid (mirrors Python `_bivariate_poisson_grid`).
fn bivariate_poisson_grid(lam_h: f64, lam_a: f64, lam3: f64, tau_tie: f64, en_shift: f64) -> [[f64; GRID_DIM]; GRID_DIM] {
    let lf = log_fact_13();
    let lh = lam_h.clamp(0.25, 10.0);
    let la = lam_a.clamp(0.25, 10.0);
    let mut p = [[0.0f64; GRID_DIM]; GRID_DIM];

    if lam3 <= 1e-6 {
        let mut ph = [0.0f64; GRID_DIM];
        let mut pa = [0.0f64; GRID_DIM];
        let lnh = lh.ln();
        let lna = la.ln();
        for k in 0..GRID_DIM {
            let kf = k as f64;
            ph[k] = (kf * lnh - lh - lf[k]).exp();
            pa[k] = (kf * lna - la - lf[k]).exp();
        }
        for h in 0..GRID_DIM {
            for a in 0..GRID_DIM {
                p[h][a] = ph[h] * pa[a];
            }
        }
    } else {
        let l3 = lam3.min(0.70 * lh.min(la));
        let l1 = (lh - l3).max(0.05);
        let l2 = (la - l3).max(0.05);
        let mut p1 = [0.0f64; GRID_DIM];
        let mut p2 = [0.0f64; GRID_DIM];
        let mut p3 = [0.0f64; GRID_DIM];
        for k in 0..GRID_DIM {
            let kf = k as f64;
            p1[k] = (kf * l1.ln() - l1 - lf[k]).exp();
            p2[k] = (kf * l2.ln() - l2 - lf[k]).exp();
            p3[k] = (kf * l3.ln() - l3 - lf[k]).exp();
        }
        for m in 0..GRID_DIM {
            for h in m..GRID_DIM {
                for a in m..GRID_DIM {
                    p[h][a] += p3[m] * p1[h - m] * p2[a - m];
                }
            }
        }
    }

    if en_shift > 1e-6 {
        let s = en_shift.clamp(0.0, 0.45);
        let mut pn = p;
        for a in 0..(GRID_DIM - 2) {
            let sh = s * p[a + 1][a];
            pn[a + 1][a] -= sh;
            pn[a + 2][a] += sh;
            let sa = s * p[a][a + 1];
            pn[a][a + 1] -= sa;
            pn[a][a + 2] += sa;
        }
        p = pn;
    }

    if tau_tie.abs() > 1e-6 {
        let mult = tau_tie.clamp(-0.75, 0.75).exp();
        for i in 0..GRID_DIM {
            p[i][i] *= mult;
        }
    }

    let mut total = 0.0;
    for h in 0..GRID_DIM {
        for a in 0..GRID_DIM {
            p[h][a] = p[h][a].max(1e-15);
            total += p[h][a];
        }
    }
    for h in 0..GRID_DIM {
        for a in 0..GRID_DIM {
            p[h][a] /= total;
        }
    }
    p
}

#[allow(clippy::too_many_arguments)]
pub fn score_matchup_v2(
    bundle: &V2Bundle,
    home_team: &str,
    away_team: &str,
    home_lu: &LineupEval,
    away_lu: &LineupEval,
    home_b2b: bool,
    away_b2b: bool,
    is_playoff: bool,
    apply_offseason_carry: bool,
    home_prev_arena: Option<&str>,
    away_prev_arena: Option<&str>,
) -> Option<Model2GamePred> {
    let mp = bundle.m2_params.as_ref()?;
    let fc = &mp.feat_cfg;
    let ht = home_team.to_uppercase();
    let at = away_team.to_uppercase();

    let th_raw = bundle.team_states.get(&ht);
    let ta_raw = bundle.team_states.get(&at);
    // Apply offseason carry per team ONLY when that team's latest state is still from prior season!
    let ec_for = |r: Option<&TeamStateRow>| -> f64 {
        if apply_offseason_carry && r.map(|t| t.season.as_str()) != Some("20262027") { fc.elo_carry_nhl } else { 1.0 }
    };
    let tc_for = |r: Option<&TeamStateRow>| -> f64 {
        if apply_offseason_carry && r.map(|t| t.season.as_str()) != Some("20262027") { fc.td_carry_nhl } else { 1.0 }
    };

    let elo_h = th_raw.map(|t| 1500.0 + ec_for(th_raw) * (t.elo_post - 1500.0)).unwrap_or(1500.0);
    let elo_a = ta_raw.map(|t| 1500.0 + ec_for(ta_raw) * (t.elo_post - 1500.0)).unwrap_or(1500.0);
    let td = |r: Option<&TeamStateRow>, f: fn(&TeamStateRow) -> f64| r.map(f).unwrap_or(0.0) * tc_for(r);

    // Travel & timezone from previous arena to home arena
    let cur_arena = mp.arenas.get(&ht).copied().unwrap_or((43.0, -79.0, -5.0));
    let (h_km, h_etz) = match home_prev_arena.and_then(|a| mp.arenas.get(&a.to_uppercase())) {
        Some(&(la, lo, tz)) => (haversine_km(la, lo, cur_arena.0, cur_arena.1), (cur_arena.2 - tz).max(0.0)),
        None => (0.0, 0.0),
    };
    let (a_km, a_etz) = match away_prev_arena.and_then(|a| mp.arenas.get(&a.to_uppercase())) {
        Some(&(la, lo, tz)) => (haversine_km(la, lo, cur_arena.0, cur_arena.1), (cur_arena.2 - tz).max(0.0)),
        None => match mp.arenas.get(&at) {
            Some(&(la, lo, tz)) => (haversine_km(la, lo, cur_arena.0, cur_arena.1), (cur_arena.2 - tz).max(0.0)),
            None => (600.0, 0.0),
        },
    };

    let pen_h = td(th_raw, |t| t.td_pen_net_post);
    let pen_a = td(ta_raw, |t| t.td_pen_net_post);
    let pp_h = td(th_raw, |t| t.td_pp_xg60_post);
    let pp_a = td(ta_raw, |t| t.td_pp_xg60_post);
    let pk_h = td(th_raw, |t| t.td_pk_xg60_post);
    let pk_a = td(ta_raw, |t| t.td_pk_xg60_post);
    let exp_pp_h = (0.10 + 0.015 * (pen_h - pen_a)).max(0.03);
    let exp_pp_a = (0.10 + 0.015 * (pen_a - pen_h)).max(0.03);
    let matchup_st_h = exp_pp_h * (pp_h - pk_a) + 0.5 * (home_lu.bu_pp - away_lu.bu_pk);
    let matchup_st_a = exp_pp_a * (pp_a - pk_h) + 0.5 * (away_lu.bu_pp - home_lu.bu_pk);

    let lookup = |col: &str| -> f64 {
        match col {
            "elo_H" => elo_h, "elo_A" => elo_a,
            "td_poss_off_H" => td(th_raw, |t| t.td_poss_off_post), "td_poss_off_A" => td(ta_raw, |t| t.td_poss_off_post),
            "td_poss_def_H" => td(th_raw, |t| t.td_poss_def_post), "td_poss_def_A" => td(ta_raw, |t| t.td_poss_def_post),
            "td_xg_off_H" => td(th_raw, |t| t.td_xg_off_post), "td_xg_off_A" => td(ta_raw, |t| t.td_xg_off_post),
            "td_xg_def_H" => td(th_raw, |t| t.td_xg_def_post), "td_xg_def_A" => td(ta_raw, |t| t.td_xg_def_post),
            "td_ev_xg_off_H" => td(th_raw, |t| t.td_ev_xg_off_post), "td_ev_xg_off_A" => td(ta_raw, |t| t.td_ev_xg_off_post),
            "td_ev_xg_def_H" => td(th_raw, |t| t.td_ev_xg_def_post), "td_ev_xg_def_A" => td(ta_raw, |t| t.td_ev_xg_def_post),
            "td_slot_off_H" => td(th_raw, |t| t.td_slot_off_post), "td_slot_off_A" => td(ta_raw, |t| t.td_slot_off_post),
            "td_slot_def_H" => td(th_raw, |t| t.td_slot_def_post), "td_slot_def_A" => td(ta_raw, |t| t.td_slot_def_post),
            "td_corsi_off_H" => td(th_raw, |t| t.td_corsi_off_post), "td_corsi_off_A" => td(ta_raw, |t| t.td_corsi_off_post),
            "td_corsi_def_H" => td(th_raw, |t| t.td_corsi_def_post), "td_corsi_def_A" => td(ta_raw, |t| t.td_corsi_def_post),
            "td_goals_off_H" => td(th_raw, |t| t.td_goals_off_post), "td_goals_off_A" => td(ta_raw, |t| t.td_goals_off_post),
            "td_goals_def_H" => td(th_raw, |t| t.td_goals_def_post), "td_goals_def_A" => td(ta_raw, |t| t.td_goals_def_post),
            "td_pp_xg60_H" => pp_h, "td_pp_xg60_A" => pp_a,
            "td_pk_xg60_H" => pk_h, "td_pk_xg60_A" => pk_a,
            "td_pen_net_H" => pen_h, "td_pen_net_A" => pen_a,
            "bu_ev_pd_H" => home_lu.bu_ev_pd, "bu_ev_pd_A" => away_lu.bu_ev_pd,
            "bu_ev_off_H" => home_lu.bu_ev_off, "bu_ev_off_A" => away_lu.bu_ev_off,
            "bu_rapm_off_H" => home_lu.bu_rapm_off, "bu_rapm_off_A" => away_lu.bu_rapm_off,
            "bu_rapm_def_H" => home_lu.bu_rapm_def, "bu_rapm_def_A" => away_lu.bu_rapm_def,
            "bu_gax_H" => home_lu.bu_gax, "bu_gax_A" => away_lu.bu_gax,
            "bu_pp_H" => home_lu.bu_pp, "bu_pp_A" => away_lu.bu_pp,
            "bu_pk_H" => home_lu.bu_pk, "bu_pk_A" => away_lu.bu_pk,
            "bu_pen_H" => home_lu.bu_pen, "bu_pen_A" => away_lu.bu_pen,
            "bu_rookie_share_H" => home_lu.bu_rookie_share, "bu_rookie_share_A" => away_lu.bu_rookie_share,
            "bu_roster_delta_H" => home_lu.bu_roster_delta, "bu_roster_delta_A" => away_lu.bu_roster_delta,
            "bu_goalie_gsax_H" => home_lu.bu_goalie_gsax, "bu_goalie_gsax_A" => away_lu.bu_goalie_gsax,
            "bu_goalie_vs_team_H" => home_lu.bu_goalie_vs_team, "bu_goalie_vs_team_A" => away_lu.bu_goalie_vs_team,
            "bu_goalie_rookie_H" => home_lu.bu_goalie_rookie, "bu_goalie_rookie_A" => away_lu.bu_goalie_rookie,
            "bu_goalie_b2b_H" => home_lu.bu_goalie_b2b, "bu_goalie_b2b_A" => away_lu.bu_goalie_b2b,
            "is_b2b_H" => if home_b2b { 1.0 } else { 0.0 }, "is_b2b_A" => if away_b2b { 1.0 } else { 0.0 },
            "is_3in4_H" | "is_3in4_A" | "is_3in3_H" | "is_3in3_A" => 0.0,
            "games_7d_H" => if home_b2b { 3.0 } else { 2.0 }, "games_7d_A" => if away_b2b { 3.0 } else { 2.0 },
            "days_rest_H" => if home_b2b { 1.0 } else { 2.0 }, "days_rest_A" => if away_b2b { 1.0 } else { 2.0 },
            "travel_km_7d_H" => h_km, "travel_km_7d_A" => a_km,
            "eastbound_tz_H" => h_etz, "eastbound_tz_A" => a_etz,
            "road_trip_num_H" => 0.0, "road_trip_num_A" => 1.0,
            "matchup_st_H" => matchup_st_h, "matchup_st_A" => matchup_st_a,
            _ => 0.0,
        }
    };

    let po_f = if is_playoff { 1.0 } else { 0.0 };
    let mut x_h = Vec::with_capacity(3 + mp.spec.len());
    let mut x_a = Vec::with_capacity(3 + mp.spec.len());
    x_h.extend_from_slice(&[1.0, po_f, po_f]);
    x_a.extend_from_slice(&[0.0, po_f, 0.0]);
    for (_, ch, ca) in &mp.spec {
        x_h.push(lookup(ch));
        x_a.push(lookup(ca));
    }

    if x_h.len() != mp.poisson_coef.len() || x_h.len() != mp.scaler_mean.len() {
        return None;
    }

    let mut eta_h = mp.poisson_intercept;
    let mut eta_a = mp.poisson_intercept;
    for i in 0..x_h.len() {
        let sc = mp.scaler_scale[i].max(1e-9);
        eta_h += ((x_h[i] - mp.scaler_mean[i]) / sc) * mp.poisson_coef[i];
        eta_a += ((x_a[i] - mp.scaler_mean[i]) / sc) * mp.poisson_coef[i];
    }
    let cal_h = mp.eta_mean + mp.rate_slope * (eta_h - mp.eta_mean) + mp.rate_intercept_adj;
    let cal_a = mp.eta_mean + mp.rate_slope * (eta_a - mp.eta_mean) + mp.rate_intercept_adj;
    let lam_h = cal_h.exp().clamp(0.35, 9.0);
    let lam_a = cal_a.exp().clamp(0.35, 9.0);

    let ot_has = mp.ot_coef[0].abs() > 1e-12 || mp.ot_coef[1].abs() > 1e-12;
    let p_ot_home_cond = if ot_has {
        expit(mp.ot_intercept + mp.ot_coef[0] * (lam_h - lam_a) + mp.ot_coef[1] * po_f)
    } else {
        mp.ot_fallback_p
    };

    let grid = bivariate_poisson_grid(lam_h, lam_a, mp.lam3, mp.tau_tie, mp.en_shift);
    let mut p_reg_h = 0.0;
    let mut p_ot = 0.0;
    let mut p_reg_a = 0.0;
    let mut p_over_55 = 0.0;
    let mut p_pl_h_m15 = 0.0;
    for h in 0..GRID_DIM {
        for a in 0..GRID_DIM {
            let prob = grid[h][a];
            if h > a {
                p_reg_h += prob;
                if h >= a + 2 {
                    p_pl_h_m15 += prob;
                }
            } else if h < a {
                p_reg_a += prob;
            } else {
                p_ot += prob;
            }
            let fin_tot = h + a + usize::from(h == a);
            if fin_tot >= 6 {
                p_over_55 += prob;
            }
        }
    }

    let p_ot_h = p_ot * p_ot_home_cond;
    let p_ot_a = p_ot * (1.0 - p_ot_home_cond);
    let p_win_h = (p_reg_h + p_ot_h).clamp(1e-6, 1.0 - 1e-6);
    let p_win_a = 1.0 - p_win_h;
    let exp_pts_h = 2.0 * p_reg_h + 2.0 * p_ot_h + 1.0 * p_ot_a;
    let exp_pts_a = 2.0 * p_reg_a + 2.0 * p_ot_a + 1.0 * p_ot_h;

    Some(Model2GamePred {
        lam_h,
        lam_a,
        p_reg_h,
        p_ot,
        p_reg_a,
        p_ot_home_cond,
        p_win_h,
        p_win_a,
        p_over_55,
        p_pl_h_m15,
        exp_pts_h,
        exp_pts_a,
        elo_h,
        elo_a,
        grid,
    })
}

/// Sample one simulated game `(final_g_h, final_g_a, home_won, went_ot)` directly
/// from Model 2's calibrated 13x13 Bivariate Poisson score grid!
pub fn sample_game_from_pred(pred: &Model2GamePred, rng: &mut Mt19937) -> (i32, i32, bool, bool) {
    let u = rng.next_f64();
    let mut acc = 0.0;
    let mut gh = 3usize;
    let mut ga = 2usize;
    'outer: for h in 0..GRID_DIM {
        for a in 0..GRID_DIM {
            acc += pred.grid[h][a];
            if u <= acc {
                gh = h;
                ga = a;
                break 'outer;
            }
        }
    }
    if gh > ga {
        (gh as i32, ga as i32, true, false)
    } else if ga > gh {
        (gh as i32, ga as i32, false, false)
    } else {
        let home_won = rng.next_f64() < pred.p_ot_home_cond;
        if home_won {
            ((gh + 1) as i32, ga as i32, true, true)
        } else {
            (gh as i32, (ga + 1) as i32, false, true)
        }
    }
}

/// Precompute `LineupEval` for every team (supporting optional GM Mode custom lineups).
pub fn build_team_lineup_evals_map(
    bundle: &V2Bundle,
    lineups_all: &Value,
    custom_lineups: Option<&BTreeMap<String, Vec<Value>>>,
    teams: &[String],
    apply_offseason_carry: bool,
) -> HashMap<String, LineupEval> {
    let mut out = HashMap::with_capacity(teams.len());
    for t in teams {
        let up = t.to_uppercase();
        let (skaters, goalie) = match custom_lineups.and_then(|m| m.get(&up)) {
            Some(entries) if !entries.is_empty() => extract_custom_lineup_ids(entries),
            _ => extract_lineup_ids(lineups_all, &up),
        };
        let eval = evaluate_lineup_v2(bundle, &up, &skaters, goalie, false, apply_offseason_carry);
        out.insert(up, eval);
    }
    out
}

/// Apply date-bounded injury replacements onto a custom lineup's `(skaters, goalie)` IDs.
pub fn apply_injuries_to_lineup_ids(
    base_entries: &[Value],
    injuries: &[Value],
    date_iso: &str,
) -> (Vec<(i64, String)>, Option<i64>) {
    let mut skaters: Vec<(i64, String)> = Vec::new();
    let mut goalie: Option<(i64, i64)> = None;
    for e in base_entries {
        let mut pid = safe_int(e.get("pid").or_else(|| e.get("playerId"))).unwrap_or(0);
        if pid <= 0 {
            continue;
        }
        for inj in injuries {
            if safe_int(inj.get("injured_pid")).unwrap_or(0) != pid {
                continue;
            }
            let s = str_value(inj.get("start_date"));
            let en = str_value(inj.get("end_date"));
            if !s.is_empty() && date_iso < s.as_str() {
                continue;
            }
            if !en.is_empty() && date_iso > en.as_str() {
                continue;
            }
            let repl = safe_int(inj.get("replacement_pid")).unwrap_or(0);
            if repl > 0 {
                pid = repl;
            }
            break;
        }
        let pos = str_value(e.get("pos").or_else(|| e.get("position"))).to_uppercase();
        let gp = safe_int(e.get("games")).unwrap_or(0);
        if pos.starts_with('G') {
            if goalie.map(|(_, g)| gp > g).unwrap_or(true) {
                goalie = Some((pid, gp));
            }
        } else {
            let p2 = if pos.starts_with('D') { "D" } else { "F" };
            skaters.push((pid, p2.to_string()));
        }
    }
    (skaters, goalie.map(|(p, _)| p))
}

// ── 3. Per-Game Model 1 Trend Loader (`v2_model1_player_games`) ──────────────

/// Fetch a player's per-game Model 1 history from Moncton Supabase and compute
/// a rolling causal EMA projection curve for `/api/skaters/player-projection-trend/{id}`
/// matching the exact schema expected by `skaters.html` (`renderProjPlayerTrend`).
pub async fn load_player_trend_v2(
    state: &AppState,
    nhl_player_id: i64,
    season: i64,
) -> Option<Value> {
    let sb = state.sb_moncton.as_ref()?;
    let bundle = load_v2_bundle(state).await?;
    let &slq_id = bundle.nhl_to_slq.get(&nhl_player_id)?;

    // Prefer live requested season (e.g. 20262027) first; fall back to 20252026 only if 0 games played yet.
    let mut target_s = season;
    let query_season = |s: i64| {
        let fmap = filters(&[
            ("league", "eq.NHL"),
            ("season", &format!("eq.{s}")),
            ("playerid", &format!("eq.{slq_id}")),
        ]);
        async move {
            sb.read(
                "v2_model1_player_games",
                "gameid,game_date,player,team,position2,toi,event_playdriving,ev_pd,pp_pd,pk_pd,penalties_value,gax,total_value_game,ui_defensive",
                Some(&fmap),
                None,
                Some("game_date.asc,gameid.asc"),
                0,
            )
            .await
            .unwrap_or_default()
        }
    };
    let mut rows = query_season(target_s).await;
    if rows.is_empty() && target_s >= 20262027 {
        target_s = 20252026;
        rows = query_season(target_s).await;
    }
    if rows.is_empty() {
        return None;
    }

    let fv = |r: &Value, k: &str| parse_locale_float(r.get(k)).unwrap_or(0.0);
    let player_name = str_value(rows[0].get("player"));
    let pos2 = str_value(rows[0].get("position2")).to_uppercase();
    let team_abbrev = str_value(rows.last().and_then(|r| r.get("team"))).to_uppercase();

    let mut points: Vec<Value> = Vec::with_capacity(rows.len());
    let mut ema_toi = 0.0f64;
    let mut ema_evo = 0.0f64;
    let mut ema_evd = 0.0f64;
    let mut ema_pp = 0.0f64;
    let mut ema_sh = 0.0f64;
    let mut ema_gax = 0.0f64;
    let decay = 0.95f64;
    let mut weight_sum = 0.0f64;

    for (idx, r) in rows.iter().enumerate() {
        let toi = fv(r, "toi").max(0.0);
        let ev_pd = fv(r, "ev_pd");
        let evd_g = fv(r, "ui_defensive");
        let evo_g = ev_pd - evd_g;
        let pp_g = fv(r, "pp_pd");
        let sh_g = fv(r, "pk_pd");
        let gax_g = fv(r, "gax");
        let perf_tot = evo_g + evd_g + pp_g + sh_g + gax_g;

        weight_sum = weight_sum * decay + 1.0;
        ema_toi = ema_toi * decay + toi;
        ema_evo = ema_evo * decay + evo_g;
        ema_evd = ema_evd * decay + evd_g;
        ema_pp = ema_pp * decay + pp_g;
        ema_sh = ema_sh * decay + sh_g;
        ema_gax = ema_gax * decay + gax_g;

        let avg_toi = (ema_toi / weight_sum.max(1.0)).max(6.0);
        // Empirical Bayes shrinkage denominator (minutes) for rolling projection smoothness
        let denom_pd = ema_toi + 240.0;
        let denom_gax = ema_toi + 1200.0;
        let r_evo = (ema_evo / denom_pd) * avg_toi;
        let r_evd = (ema_evd / denom_pd) * avg_toi;
        let r_pp = (ema_pp / denom_pd) * avg_toi;
        let r_sh = (ema_sh / denom_pd) * avg_toi;
        let r_gax = (ema_gax / denom_gax) * avg_toi;
        let r_tot = r_evo + r_evd + r_pp + r_sh + r_gax;

        let gp = (idx as i64 + 1).min(41);
        points.push(json!({
            "gameNumber": idx + 1,
            "gameId": safe_int(r.get("gameid")),
            "date": str_value(r.get("game_date")),
            "projection": round6(r_tot),
            "performance": round6(perf_tot),
            "components": {
                "evo": round6(r_evo),
                "evd": round6(r_evd),
                "pp": round6(r_pp),
                "sh": round6(r_sh),
                "gax": round6(r_gax),
                "gsax": 0.0,
                "rookie": 0.0,
            },
            "perf_components": {
                "evo": round6(evo_g),
                "evd": round6(evd_g),
                "pp": round6(pp_g),
                "sh": round6(sh_g),
                "gax": round6(gax_g),
                "gsax": 0.0,
                "rookie": 0.0,
            },
            "priorGames": idx,
            "gp": gp,
        }));
    }

    Some(json!({
        "playerId": nhl_player_id,
        "season": season,
        "dataSeason": target_s,
        "name": player_name,
        "position": pos2,
        "team": team_abbrev,
        "points": points,
        "source": "v2_model1_per_game",
    }))
}
