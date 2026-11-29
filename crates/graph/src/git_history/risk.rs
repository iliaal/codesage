//! Query-side risk + coupling over the `git_files` / `git_co_changes` tables.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, LazyLock, Mutex};

use anyhow::{Context, Result};
use codesage_protocol::{
    ClusteredDirectory, CoChangeEntry, CouplingReport, CycleEntry, FileCategory, Handle,
    ImpactRequest, ImpactTarget, RiskAssessment, RiskBatchAssessment, RiskDiffAssessment,
    TopSymbol,
};
use codesage_storage::Database;
use codesage_storage::db::CoChangeRow;

use super::indexer::{
    HISTORY_WINDOW_DAYS, HistoryAnchor, HistoryAnchorSource, history_predates_wall_clock_window,
};
use super::tests_rec::test_sibling_exists;
use crate::impact::{MAX_FRONTIER, WalkCache, impact_analysis_walk_shared};

/// Shared depth for blast radius, test reachability, and their disclosures.
const DEPENDENT_DEPTH: usize = 2;

/// Describes completed checks, not proof of missing tests. The literal depth
/// permits exact-string aliasing; the assertion keeps it aligned with the walk.
const TEST_GAP_NOTE: &str =
    "test gap: no test found by sibling convention, co-change history, or within 2 dependency hops";
const _: () = assert!(
    DEPENDENT_DEPTH == 2,
    "TEST_GAP_NOTE spells the traversal depth literally; update the note text"
);

/// A walk without indexed symbols cannot distinguish a leaf from missing evidence.
const NO_STRUCTURAL_SIGNALS_NOTE: &str = "structural signals unavailable: file has no indexed \
     symbols, so the reverse-dependency walk and the dependency-hop test check could not run \
     (0 dependents means unknown, not zero)";

/// Every cause of a missing `git_files` row, including the history window: a
/// pass measures [`HISTORY_WINDOW_DAYS`] back from HEAD, so a file untouched
/// for longer than that gets no row on any checkout. A `const` so it stays
/// exact-string aliasable in [`ALIASABLE_NOTES`]; the window-qualified variant
/// [`pinned_window_clause`] produces carries a date, is therefore not
/// categorical, and correctly does not alias.
const NO_GIT_HISTORY_NOTE: &str = "no git history for this file (file too new, last commit older \
     than the indexed window, or `codesage git-index` hasn't been run)";

/// Fired when the file has no `git_files` row. The composite still reports
/// its structural terms, but churn (0.32), fix ratio (0.18), and coupling
/// pressure (0.09) were not measured, so the number must not be read as a
/// low-risk verdict. Paired with [`codesage_protocol::RiskAssessment::unscored`].
const UNSCORED_NOTE: &str = "unscored: no indexed git history for this file, so the churn, \
     fix-ratio, and coupling-pressure terms (0.59 of the composite weight) are unmeasured, not \
     zero — the score covers structural signals only, and patch max/mean scores exclude this file";

/// [`UNSCORED_NOTE`] for a path in neither index: nothing at all was
/// measured, so the 0.0 score is a placeholder.
const UNSCORED_NOT_INDEXED_NOTE: &str = "unscored: no signal of any kind was measured for this \
     path, so the 0.0 score is a placeholder, not a low-risk verdict; patch max/mean scores \
     exclude this file";

/// Fired when import-cycle detection errored. The score's cycle term is
/// omitted rather than failing the call, but omission must not read as
/// "not in a cycle".
const CYCLE_SIGNAL_FAILED_NOTE: &str =
    "import-cycle detection failed; cycle membership is unknown and omitted from the score";

/// [`TEST_GAP_NOTE`] variant for files the dependency-hop check could not
/// measure. A `const` so it stays exact-string aliasable in
/// [`ALIASABLE_NOTES`]; patches full of config/data files repeat it heavily.
const TEST_GAP_UNMEASURED_NOTE: &str = "test gap: no test found by sibling convention or \
     co-change history; the dependency-hop check could not run (file has no indexed symbols)";

/// Reserve the three-check claim for a completed dependency walk.
fn test_gap_note(no_symbols: bool, walk_capped: bool) -> String {
    if no_symbols {
        TEST_GAP_UNMEASURED_NOTE.to_string()
    } else if walk_capped {
        format!(
            "test gap: no test found by sibling convention or co-change history; the \
             {DEPENDENT_DEPTH}-hop dependency check was truncated at its traversal cap, so a \
             test beyond the cap may exist"
        )
    } else {
        TEST_GAP_NOTE.to_string()
    }
}

type CycleToken = (u64, u64, i64);
type CycleComponentCache = HashMap<String, (CycleToken, Arc<ImportCycles>)>;

/// Tarjan SCCs over the load-time import graph plus the lazy-only file pairs
/// the cut suppressed: pairs that share a non-trivial SCC once lazy edges are
/// counted, i.e. the ones that would have closed or enlarged a cycle.
pub(crate) struct ImportCycles {
    pub(crate) components: Vec<Vec<String>>,
    pub(crate) suppressed_pairs: Vec<(String, String)>,
    suppressed_by_file: HashMap<String, u32>,
    suppressed_from: HashMap<String, Vec<String>>,
    /// Load-time edges whose endpoints share a non-trivial component, kept so
    /// cycle-break guidance reads the exact edges the SCCs came from without
    /// re-resolving imports per request.
    component_edges: Vec<(String, String)>,
}

impl ImportCycles {
    pub(crate) fn load(db: &Database) -> Result<Self> {
        let pairs =
            crate::import_graph::file_import_pairs(db).with_context(|| "file_import_pairs")?;
        let components = crate::scc::tarjan_scc(&pairs.eager)?;
        let component_edges = {
            let index = component_index(&components);
            pairs
                .eager
                .iter()
                .filter(|(from, to)| {
                    matches!(
                        (index.get(from.as_str()), index.get(to.as_str())),
                        (Some(a), Some(b)) if a == b
                    )
                })
                .cloned()
                .collect()
        };
        let suppressed_pairs = if pairs.lazy_only.is_empty() {
            Vec::new()
        } else {
            // A lazy pair already inside an eager ring is redundant with it;
            // only pairs that join a ring once counted are suppressed edges.
            let eager_component = component_index(&components);
            let mut all = pairs.eager;
            all.extend(pairs.lazy_only.iter().cloned());
            let full = crate::scc::tarjan_scc(&all)?;
            let full_component = component_index(&full);
            pairs
                .lazy_only
                .into_iter()
                .filter(|(from, to)| {
                    let same = |index: &HashMap<&str, usize>| {
                        matches!(
                            (index.get(from.as_str()), index.get(to.as_str())),
                            (Some(a), Some(b)) if a == b
                        )
                    };
                    same(&full_component) && !same(&eager_component)
                })
                .collect()
        };
        let mut suppressed_by_file: HashMap<String, u32> = HashMap::new();
        let mut suppressed_from: HashMap<String, Vec<String>> = HashMap::new();
        for (from, to) in &suppressed_pairs {
            *suppressed_by_file.entry(from.clone()).or_insert(0) += 1;
            *suppressed_by_file.entry(to.clone()).or_insert(0) += 1;
            suppressed_from
                .entry(from.clone())
                .or_default()
                .push(to.clone());
        }
        Ok(Self {
            components,
            suppressed_pairs,
            suppressed_by_file,
            suppressed_from,
            component_edges,
        })
    }

    fn empty() -> Self {
        Self {
            components: Vec::new(),
            suppressed_pairs: Vec::new(),
            suppressed_by_file: HashMap::new(),
            suppressed_from: HashMap::new(),
            component_edges: Vec::new(),
        }
    }

    /// Load-time edges with both endpoints in `members`, one component's files.
    fn edges_within(&self, members: &[&str]) -> Vec<(String, String)> {
        let set: HashSet<&str> = members.iter().copied().collect();
        self.component_edges
            .iter()
            .filter(|(from, to)| set.contains(from.as_str()) && set.contains(to.as_str()))
            .cloned()
            .collect()
    }

    /// Suppressed pairs with either endpoint equal to `file`.
    fn lazy_edges_for(&self, file: &str) -> u32 {
        self.suppressed_by_file.get(file).copied().unwrap_or(0)
    }

    /// Suppressed pairs with at least one endpoint among `members`. A pair with
    /// both endpoints inside would be counted from each side, so it is
    /// subtracted once; none exist today because such a pair already shares
    /// the eager component and is never suppressed.
    fn lazy_edges_touching(&self, members: &[String]) -> u32 {
        let set: HashSet<&str> = members.iter().map(String::as_str).collect();
        let incident: u32 = members.iter().map(|m| self.lazy_edges_for(m)).sum();
        let internal = members
            .iter()
            .filter_map(|m| self.suppressed_from.get(m))
            .flatten()
            .filter(|to| set.contains(to.as_str()))
            .count() as u32;
        incident - internal
    }
}

/// Map each member of a non-trivial component to that component's index.
fn component_index(components: &[Vec<String>]) -> HashMap<&str, usize> {
    let mut index: HashMap<&str, usize> = HashMap::new();
    for (i, component) in components.iter().enumerate().filter(|(_, c)| c.len() >= 2) {
        for file in component {
            index.insert(file.as_str(), i);
        }
    }
    index
}

/// Cycles touching a patch, sharing the SCC result so per-file assessments
/// can disclose `lazy_edges` without recomputing or copying it.
pub(crate) struct PatchCycles {
    pub(crate) entries: Vec<CycleEntry>,
    cycles: Arc<ImportCycles>,
}

impl PatchCycles {
    fn empty() -> Self {
        Self {
            entries: Vec::new(),
            cycles: Arc::new(ImportCycles::empty()),
        }
    }
}

static IMPORT_CYCLE_CACHE: LazyLock<Mutex<CycleComponentCache>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Env knob for the recurrence rank multiplier in `find_coupling`. Set to `0`
/// or `false` to rank by raw weight alone.
pub const COUPLING_RECURRENCE_ENV: &str = "CODESAGE_COUPLING_RECURRENCE";

thread_local! {
    static COMPLETE_POLICY: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

pub(crate) struct CompletePolicy(Option<bool>);

impl CompletePolicy {
    pub(crate) fn enter_current() -> Self {
        Self::enter(recurrence_policy())
    }

    pub(crate) fn enter(recurrence: bool) -> Self {
        Self(COMPLETE_POLICY.replace(Some(recurrence)))
    }
}

impl Drop for CompletePolicy {
    fn drop(&mut self) {
        COMPLETE_POLICY.set(self.0);
    }
}

fn recurrence_policy() -> bool {
    COMPLETE_POLICY
        .get()
        .unwrap_or_else(|| crate::search::env_default_on(COUPLING_RECURRENCE_ENV))
}

/// `count / total` as a probability; 0.0 when the denominator is unknown.
/// The pair count can exceed a stale `git_files` total only on an index
/// whose two tables were written by different passes, so clamp rather than
/// report an impossible value.
fn conditional_probability(count: u32, total: u32) -> f32 {
    if total == 0 {
        0.0
    } else {
        (count as f32 / total as f32).min(1.0)
    }
}

/// Days a pair must keep co-changing before it counts as recurring. Span is
/// the sole criterion: the 90-day window count (`recurrence`) is informational
/// because two commits seconds apart can straddle a fixed grid boundary.
pub(crate) const RECURRING_SPAN_DAYS: u32 =
    (codesage_storage::db::RECURRING_SPAN_SECS / 86_400) as u32;

pub(crate) fn days_between(first: Option<i64>, last: Option<i64>) -> u32 {
    match (first, last) {
        (Some(f), Some(l)) if l > f => ((l - f) / 86_400) as u32,
        _ => 0,
    }
}

/// The span rule every coupling consumer applies: `find_coupling` rows,
/// `assess_risk.top_coupled`, and `recommend_tests.coupled`.
pub(crate) fn is_recurring(span_days: u32) -> bool {
    span_days >= RECURRING_SPAN_DAYS
}

/// Rank multiplier for non-recurring pairs, honoring
/// `CODESAGE_COUPLING_RECURRENCE=0` (raw order) the same way in every
/// consumer.
pub(crate) fn one_off_multiplier_from_env() -> f64 {
    one_off_multiplier(recurrence_policy())
}

pub(crate) fn one_off_multiplier(recurrence_rank: bool) -> f64 {
    if recurrence_rank {
        codesage_storage::db::ONE_OFF_RANK_MULTIPLIER
    } else {
        1.0
    }
}

/// Human-readable observation span. Only pairs meeting the display threshold reach this path.
fn span_phrase(max_span: u32) -> String {
    if max_span == 0 {
        "within a day".to_string()
    } else {
        format!("within {max_span} days")
    }
}

/// Map a storage `CoChangeRow` into the protocol `CoChangeEntry`. Shared by
/// `find_coupling` and `assess_risk`, which read the same co-change rows.
/// `this_commits` is the queried file's `git_files.total_commits`, the
/// denominator of the forward confidence; the row carries the other side's.
fn to_co_change_entry(r: CoChangeRow, this_commits: u32) -> CoChangeEntry {
    let span_days = days_between(r.first_observed_at, r.last_observed_at);
    // `confidence` / `reverse_confidence` are the deprecated spellings of
    // `p_cochange` / `p_reverse`; both carry the same measurement this release.
    let forward = conditional_probability(r.count, this_commits);
    let reverse = conditional_probability(r.count, r.other_commits);
    CoChangeEntry {
        handle: Handle::file(r.file.as_str())
            .map(|h| h.to_string())
            .unwrap_or_default(),
        file: r.file,
        weight: r.weight,
        count: r.count,
        last_observed_at: r.last_observed_at,
        recurrence: r.windows,
        span_days,
        span_known: r.first_observed_at.is_some(),
        confidence: forward,
        reverse_confidence: reverse,
        p_cochange: forward,
        p_reverse: reverse,
        recurring: is_recurring(span_days),
    }
}

/// Rows on a page whose span is unknown: `first_observed_at IS NULL`, written
/// before migration 0017 and not yet baselined by a `--full` pass. Their
/// `span_days` reads 0 and `recurring` false, which is not evidence of a
/// burst.
fn span_unknown_count(rows: &[CoChangeRow]) -> usize {
    rows.iter()
        .filter(|r| r.first_observed_at.is_none())
        .count()
}

/// Wording shared by `find_coupling`, `assess_risk`, and `recommend_tests`
/// when `unknown` displayed pairs (described by `scope`, e.g. "these 5
/// pairs") have no baselined span.
pub(crate) fn span_unknown_note(unknown: usize, scope: &str) -> String {
    format!(
        "span unknown for {unknown} of {scope} (indexed before recurrence tracking); run \
         `codesage git-index --full` to populate it"
    )
}

/// Newest commit timestamp this index holds, the read-side stand-in for the
/// pass's [`HistoryAnchor`]. Read from the co-change span because the query
/// API exposes no `MAX(git_files.last_commit_at)` and the read side holds no
/// repository root to re-resolve HEAD from. `None` when no visible pair
/// carries a timestamp; the regime is then undecidable, and nothing is claimed.
fn newest_indexed_commit(db: &Database) -> Result<Option<i64>> {
    Ok(db.co_change_history_span()?.map(|(_first, last)| last))
}

/// `YYYY-MM-DD` in UTC. Commit epochs are the only timestamps these notes
/// render, and a note pasted into a review has to name something that stays
/// true after printing, which an age does not. Hinnant's civil-from-days; the
/// workspace carries no date crate.
fn utc_date(timestamp: i64) -> String {
    let days = timestamp.div_euclid(86_400);
    // Shift the epoch to 0000-03-01 so leap days land at the end of a cycle.
    let shifted = days + 719_468;
    let era = shifted.div_euclid(146_097);
    let day_of_era = shifted - era * 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let march_month = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * march_month + 2) / 5 + 1;
    let month = if march_month < 10 {
        march_month + 3
    } else {
        march_month - 9
    };
    let year = year_of_era + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}")
}

/// Disclosure for an index whose newest commit a wall-clock history window
/// would exclude. The indexer measures [`HISTORY_WINDOW_DAYS`] back from
/// HEAD's own committer epoch, so a pinned or archived checkout still gets
/// indexed in full; a note reporting thin or absent history on such an index
/// has to name the window, or it reads as a claim about the code instead of
/// about the slice that was scanned. `scope` names what `newest_commit_at` was
/// read from. `None` when the newest commit falls inside a wall-clock window
/// (the ordinary case) or is unknown.
fn pinned_window_clause(
    newest_commit_at: Option<i64>,
    now: i64,
    scope: &str,
    anchor: Option<HistoryAnchor>,
) -> Option<String> {
    let newest = newest_commit_at?;
    if !history_predates_wall_clock_window(newest, now) {
        return None;
    }
    let days = HISTORY_WINDOW_DAYS as i64;
    let provenance = match anchor {
        Some(anchor) => {
            let reference = match anchor.source {
                HistoryAnchorSource::HeadCommit => "HEAD",
                HistoryAnchorSource::WallClock => "the indexing pass's wall clock",
            };
            format!("the indexed window is {}, measured from {reference} at {} (UTC), so this covers the {days} days before {reference}", anchor.window_stamp(), utc_date(anchor.epoch))
        }
        None => "the indexed window provenance is unknown; run `codesage git-index --full` to establish the history window".to_string(),
    };
    Some(format!(
        "newest indexed commit {scope} is {} (UTC), which a wall-clock {days}-day window would \
         exclude; {provenance}",
        utc_date(newest)
    ))
}

/// Qualify `note` with a window clause when one applies, so the cause the note
/// already names keeps its wording instead of being replaced by the window.
fn with_window_clause(note: &str, clause: Option<String>) -> String {
    match clause {
        Some(clause) => format!("{note}; {clause}"),
        None => note.to_string(),
    }
}

/// The window one report is read against: the wall clock its disclosure
/// predicate compares to, and the newest commit the index holds. Probed once
/// per public call, so every file in a batch describes the same window and the
/// co-change aggregate runs once instead of once per unscored file.
#[derive(Debug, Clone, Copy)]
struct IndexWindow {
    now: i64,
    newest_commit_at: Option<i64>,
    anchor: Option<HistoryAnchor>,
}

impl IndexWindow {
    fn probe(db: &Database) -> Result<Self> {
        Ok(Self {
            now: super::bus_factor::unix_now(),
            newest_commit_at: newest_indexed_commit(db)?,
            anchor: HistoryAnchor::indexed(db)?,
        })
    }
}

/// Note for a non-empty page on which no pair is `recurring` and every span
/// is known, decided from what the whole `git_co_changes` table can show.
/// Each probe runs only when the earlier arms did not decide.
fn one_off_page_note(db: &Database, coupled: &[CoChangeEntry]) -> Result<String> {
    let span = span_phrase(coupled.iter().map(|e| e.span_days).max().unwrap_or(0));
    let threshold = RECURRING_SPAN_DAYS;
    // A recurring pair anywhere in the index proves the data is populated:
    // this page is short-burst evidence.
    if db.any_co_change_recurring()? {
        return Ok(format!(
            "every returned pair co-changed only {span}; short-burst evidence (one mass \
             commit or a brief stretch of work), not a recurring pattern"
        ));
    }
    // Rows elsewhere without first_observed_at make the table-wide span read
    // 0, so they must be checked before the span-based arms or the reindex
    // hint is never offered.
    if db.any_co_change_missing_first_observed()? {
        return Ok(format!(
            "every returned pair co-changed {span}, and no baselined pair in the index spans \
             {threshold}+ days; some pairs predate recurrence tracking, so run \
             `codesage git-index --full` to populate it"
        ));
    }
    // Oldest-to-newest pair observation across surviving pairs (not repo
    // history): under the threshold, recurrence could not have been seen yet.
    let history_span_days = db
        .co_change_history_span()?
        .map(|(first, last)| days_between(Some(first), Some(last)));
    Ok(match history_span_days {
        Some(days) if days < threshold => format!(
            "indexed co-change evidence spans only {days} days; recurrence cannot be \
             observed yet, and every returned pair co-changed {span}"
        ),
        _ => format!(
            "no pair in this history spans {threshold}+ days; this project's coupling is \
             short-burst throughout, and every returned pair co-changed {span}"
        ),
    })
}

/// Files named inline by the unscored summary note; the full list stays in
/// `RiskDiffAssessment::unscored_files`, so a wide patch cannot bloat the note.
const UNSCORED_NOTE_SAMPLE: usize = 5;

/// Comma-joined sample of `names`, with a `(+N more)` tail past `cap`.
fn name_sample(names: &[String], cap: usize) -> String {
    let shown: Vec<&str> = names.iter().take(cap).map(String::as_str).collect();
    let more = names.len().saturating_sub(shown.len());
    if more > 0 {
        format!("{} (+{more} more)", shown.join(", "))
    } else {
        shown.join(", ")
    }
}

/// Top-N files that historically co-change with `file_path`, wrapped in a
/// report that explains empty results. See [`CouplingReport`] for the
/// disambiguation an agent needs: was the file never indexed, does it have
/// history but no pair above the co-change threshold, or was the path wrong.
///
/// Rows are ranked by decayed weight, halved for pairs that are not
/// `recurring` (observation span under 30 days, or unknown on a legacy row;
/// [`codesage_storage::db::ONE_OFF_RANK_MULTIPLIER`]), so a pair that kept
/// co-changing over a month or more outranks a one-off mass commit of equal
/// raw weight. `CODESAGE_COUPLING_RECURRENCE=0` restores raw-weight order.
/// The reported `weight` is the raw value in both modes.
pub fn find_coupling(db: &Database, file_path: &str, limit: usize) -> Result<CouplingReport> {
    find_coupling_ranked(db, file_path, limit, recurrence_policy())
}

/// [`find_coupling`] with the recurrence rank multiplier as a parameter
/// instead of an env read, so the two orders are testable side by side.
pub fn find_coupling_ranked(
    db: &Database,
    file_path: &str,
    limit: usize,
    recurrence_rank: bool,
) -> Result<CouplingReport> {
    let git = db.git_file(file_path)?;
    let file_indexed = git.is_some();
    let file_commits = git.as_ref().map(|g| g.total_commits).unwrap_or(0);
    let now = super::bus_factor::unix_now();
    let anchor = HistoryAnchor::indexed(db)?;
    // The file's own newest commit is the specific reference when it has a
    // row; only the pathless arm below has to fall back to the whole index.
    let file_window = || {
        pinned_window_clause(
            git.as_ref().and_then(|g| g.last_commit_at),
            now,
            "touching this file",
            anchor,
        )
    };

    let rows = db.co_changes_for_ranked(file_path, limit, one_off_multiplier(recurrence_rank))?;
    let span_unknown = span_unknown_count(&rows);
    let coupled: Vec<CoChangeEntry> = rows
        .into_iter()
        .map(|r| to_co_change_entry(r, file_commits))
        .collect();

    // Unknown spans cannot support a non-recurrence claim, even on non-empty pages.
    let note = if !coupled.is_empty() {
        if span_unknown > 0 {
            Some(span_unknown_note(
                span_unknown,
                &format!("these {} pairs", coupled.len()),
            ))
        } else if coupled.iter().all(|e| !e.recurring) {
            Some(one_off_page_note(db, &coupled)?)
        } else {
            None
        }
    } else if !file_indexed {
        // No row means no per-file reference, so the whole index answers
        // whether the window is a candidate cause alongside the others.
        Some(with_window_clause(
            "file has no git history (not tracked by git, no commits yet, last commit older \
             than the indexed window, or path shape does not match the index — verify with \
             `codesage status` or `codesage git-index --full`)",
            pinned_window_clause(newest_indexed_commit(db)?, now, "in this index", anchor),
        ))
    } else if file_commits < 3 {
        Some(with_window_clause(
            &format!(
                "file has only {file_commits} tracked commit(s); co-change pairs need a \
                 count of 3+ to be shown (see `codesage git-index --full` to rebaseline)"
            ),
            file_window(),
        ))
    } else {
        Some(with_window_clause(
            &format!(
                "file has {file_commits} commits but no co-change pair crosses the min-count \
                 threshold of 3; indexed co-change evidence is insufficient to infer isolation"
            ),
            file_window(),
        ))
    };

    Ok(CouplingReport {
        found: file_indexed,
        coupled,
        file_indexed,
        file_commits,
        note,
    })
}

/// Composite weight per signal in [`assess_risk`]'s decomposition. Named so
/// the bounds below are machine-checked instead of asserted in prose; the
/// values are the literals the score expression always used.
const CHURN_WEIGHT: f64 = 0.32;
const FIX_RATIO_WEIGHT: f64 = 0.18;
const DEPENDENT_WEIGHT: f64 = 0.09;
const COUPLING_WEIGHT: f64 = 0.09;
const TEST_GAP_WEIGHT: f64 = 0.13;
const CYCLE_WEIGHT: f64 = 0.09;
const TRUST_BOUNDARY_WEIGHT: f64 = 0.10;

/// Max score at or above which `assess_risk_diff` warns.
const MAX_SCORE_WARNING: f64 = 0.50;

/// Weight an unscored file can still accumulate. Churn and fix ratio read
/// `git_files` and measure 0.0 without a row. Coupling pressure reads
/// `git_co_changes`, which only ever gains a row alongside `git_files` because
/// `run_full` and `run_incremental` derive both from the same filtered commit
/// pass, so an unscored file has no visible pair either; that is a producer
/// invariant, not a schema constraint, and it carries the whole margin: with
/// coupling included the bound is exactly [`MAX_SCORE_WARNING`], which the
/// `>=` gate fires on.
const UNSCORED_REACHABLE_WEIGHT: f64 =
    DEPENDENT_WEIGHT + TEST_GAP_WEIGHT + CYCLE_WEIGHT + TRUST_BOUNDARY_WEIGHT;

/// Excluding unscored files from `assess_risk_diff`'s `max_score` /
/// `mean_score` must not be able to silence the max-score warning, or the
/// exclusion would hide a threshold crossing rather than a non-measurement.
/// Retuning a structural weight upward has to fail here, not in review.
const _: () = assert!(
    UNSCORED_REACHABLE_WEIGHT < MAX_SCORE_WARNING,
    "an unmeasured file's remaining weight must stay under the max-score warning gate"
);

/// The seven weights bound the score at 1.0, which every consumer threshold
/// (and the `0.0..=1.0` contract on [`codesage_protocol::RiskAssessment`])
/// reads as a fraction of. Binary f64 cannot land on 1.0 exactly, so the
/// check is a tolerance rather than an equality.
const _: () = assert!(
    CHURN_WEIGHT
        + FIX_RATIO_WEIGHT
        + DEPENDENT_WEIGHT
        + COUPLING_WEIGHT
        + TEST_GAP_WEIGHT
        + CYCLE_WEIGHT
        + TRUST_BOUNDARY_WEIGHT
        > 0.999_999_999
        && CHURN_WEIGHT
            + FIX_RATIO_WEIGHT
            + DEPENDENT_WEIGHT
            + COUPLING_WEIGHT
            + TEST_GAP_WEIGHT
            + CYCLE_WEIGHT
            + TRUST_BOUNDARY_WEIGHT
            < 1.000_000_001,
    "the composite weights must still sum to 1.0 so the score stays a 0..1 fraction"
);

/// Risk score for a single file. Composes:
/// - churn percentile (0..1): [`CHURN_WEIGHT`]
/// - fix ratio (fix_count / total_commits, capped at 1.0): [`FIX_RATIO_WEIGHT`]
/// - dependent file pressure (capped via 20 dependents): [`DEPENDENT_WEIGHT`]
/// - coupled file pressure (capped via 10 coupled): [`COUPLING_WEIGHT`]
/// - test gap (no sibling test, no test among coupled, and no test within
///   `DEPENDENT_DEPTH` reverse-dependency hops): [`TEST_GAP_WEIGHT`]
/// - cycle membership ((cycle_size - 1) / 4, capped at size 5): [`CYCLE_WEIGHT`]
/// - trust boundary count (capped at 5 distinct boundaries): [`TRUST_BOUNDARY_WEIGHT`]
///
/// Includes the signal decomposition; structural signals remain usable without git history.
/// Every field is populated and `verbose` starts true; a caller that wants
/// the trimmed wire shape flips it with [`RiskAssessment::set_verbose`].
///
/// A file with no `git_files` row comes back `unscored: true` with
/// [`UNSCORED_NOTE`]: the three history terms were not measured, so the
/// remaining composite is a partial reading, not a quiet-file verdict.
///
/// The seven weights sum to 1.0, bounding the score.
pub fn assess_risk(db: &Database, file_path: &str) -> Result<RiskAssessment> {
    Ok(assess_risk_with_context(
        db,
        file_path,
        None,
        None,
        MAX_FRONTIER,
        IndexWindow::probe(db)?,
        None,
    )?
    .0)
}

/// State one risk request shares across its files. A single-file request
/// passes `None` and gets its own cache with only the per-file row budget;
/// `assess_risk_diff` and `assess_risk_batch` build one scope for the whole
/// file list.
pub(crate) struct RiskRequestScope<'a> {
    cache: &'a mut WalkCache,
    /// Reference rows the request's symbol resolution may still read; each
    /// file's pass is bounded by the smaller of this and
    /// [`TOP_SYMBOLS_REF_BUDGET`] and charges what it admitted. Only
    /// resolution rows count, so a large dependents walk earlier in the
    /// request does not silently zero the symbol breakdown of every file
    /// after it.
    top_symbols_budget: Option<u64>,
    /// `false` skips the `top_symbols` pass entirely: the composite score
    /// does not read it, so a caller that keeps only `score` pays nothing
    /// for symbol resolution.
    resolve_top_symbols: bool,
}

impl<'a> RiskRequestScope<'a> {
    fn multi_file(cache: &'a mut WalkCache) -> Self {
        Self {
            cache,
            top_symbols_budget: Some(TOP_SYMBOLS_REQUEST_REF_BUDGET),
            resolve_top_symbols: true,
        }
    }

    /// Scope for callers that read only `score`; `top_symbols` comes back
    /// empty without a resolution pass.
    pub(crate) fn score_only(cache: &'a mut WalkCache) -> Self {
        Self {
            cache,
            top_symbols_budget: None,
            resolve_top_symbols: false,
        }
    }
}

/// [`assess_risk`] under a caller-owned scope. With
/// [`RiskRequestScope::score_only`] the assessment carries every signal
/// except `top_symbols`, which is left empty rather than resolved.
pub(crate) fn assess_risk_with_scope(
    db: &Database,
    file_path: &str,
    scope: &mut RiskRequestScope<'_>,
) -> Result<RiskAssessment> {
    Ok(assess_risk_with_context(
        db,
        file_path,
        None,
        None,
        MAX_FRONTIER,
        IndexWindow::probe(db)?,
        Some(scope),
    )?
    .0)
}

/// Returns the assessment plus a `gap_check_partial` flag: `true` when
/// `test_gap` fired but the dependency-hop check either could not run (no
/// indexed symbols) or was truncated (frontier cap). `assess_risk_diff` reads
/// it so the aggregate summary claims only the checks that actually completed.
/// `max_frontier` exists so tests can force the capped path through the real
/// walk without a 512-symbol fixture; production callers pass
/// [`MAX_FRONTIER`].
fn assess_risk_with_context(
    db: &Database,
    file_path: &str,
    precomputed_cycles: Option<&PatchCycles>,
    precomputed_percentiles: Option<&HashMap<String, f64>>,
    max_frontier: usize,
    window: IndexWindow,
    scope: Option<&mut RiskRequestScope<'_>>,
) -> Result<(RiskAssessment, bool)> {
    codesage_protocol::work::checkpoint()?;
    let _python_memo = db.python_memo_scope();
    // One cache serves both the dependents walk and the symbol resolution of
    // this file, so the Rust module table and each (caller, spelling) lookup
    // load once per request rather than once per pass.
    let mut local_cache = WalkCache::default();
    let (cache, top_symbols_budget, resolve_top_symbols): (&mut WalkCache, Option<&mut u64>, bool) =
        match scope {
            Some(shared) => (
                &mut *shared.cache,
                shared.top_symbols_budget.as_mut(),
                shared.resolve_top_symbols,
            ),
            None => (&mut local_cache, None, true),
        };
    let git = db.git_file(file_path)?;
    let structural_found = db
        .file_id_for_path(file_path)
        .with_context(|| format!("checking indexed file existence for risk({file_path})"))?
        .is_some();
    if !structural_found && git.is_none() {
        return Ok((
            RiskAssessment {
                author_concentration: None,
                found: false,
                file: file_path.to_string(),
                score: 0.0,
                unscored: true,
                verbose: true,
                churn_score: 0.0,
                churn_percentile: 0.0,
                fix_ratio: 0.0,
                total_commits: 0,
                fix_count: 0,
                dependent_files: 0,
                coupled_files: 0,
                test_gap: false,
                in_cycle: false,
                cycle_size: 0,
                cycle_files: Vec::new(),
                lazy_edges: 0,
                top_coupled: Vec::new(),
                trust_boundaries: Vec::new(),
                notes: vec![
                    "file is not indexed (path may be wrong, excluded, deleted, or index is stale)"
                        .to_string(),
                    UNSCORED_NOT_INDEXED_NOTE.to_string(),
                ],
                top_symbols: Vec::new(),
            },
            false,
        ));
    }

    let history_source = super::source::indexed_history_source(db)?;
    let churn_score = git.as_ref().map(|g| g.churn_score).unwrap_or(0.0);
    let total_commits = git.as_ref().map(|g| g.total_commits).unwrap_or(0);
    let fix_count = git.as_ref().map(|g| g.fix_count).unwrap_or(0);
    let shallow_without_churn = !history_source.shallow.is_empty() && churn_score == 0.0;
    // A missing map entry means the file has no git_files row, which the
    // per-file query also scores as 0.0.
    let churn_percentile = if history_source.tree_only || shallow_without_churn {
        0.0
    } else {
        match precomputed_percentiles {
            Some(map) => map.get(file_path).copied().unwrap_or(0.0),
            None => db.churn_percentile(file_path)?,
        }
    };
    let fix_ratio = if total_commits > 0 {
        (fix_count as f64 / total_commits as f64).clamp(0.0, 1.0)
    } else {
        0.0
    };

    // Pressure counts raw-ranked pairs; display uses recurrence ranking.
    // Check both pages for tests and disclose any test omitted from display.
    let coupled = db.co_changes_for(file_path, 10)?;
    let coupled_files = coupled.len() as u32;
    let ranked = db.co_changes_for_ranked(file_path, 10, one_off_multiplier_from_env())?;
    let is_test = |file: &str| matches!(FileCategory::classify(file), FileCategory::Test);
    let has_coupled_test = coupled
        .iter()
        .chain(ranked.iter())
        .any(|e| is_test(&e.file));
    let hidden_coupled_tests: Vec<_> = coupled
        .iter()
        .filter(|e| is_test(&e.file) && !ranked.iter().any(|r| r.file == e.file))
        .collect();
    let top_coupled_span_unknown = span_unknown_count(&ranked);
    let top_coupled: Vec<CoChangeEntry> = ranked
        .into_iter()
        .map(|r| to_co_change_entry(r, total_commits))
        .collect();

    // An unfiltered walk supplies both source-file pressure and reachable tests.
    let request = ImpactRequest {
        target: ImpactTarget::File {
            path: file_path.to_string(),
        },
        depth: DEPENDENT_DEPTH,
        source_only: false,
    };
    let outcome =
        impact_analysis_walk_shared(db, &request, max_frontier, None, Some(&mut *cache), false)
            .with_context(|| format!("computing dependent_files for risk({file_path})"))?;
    // No test executes a `TYPE_CHECKING` import, so a test reached through one
    // is re-checked on a walk that skips those rows.
    let runtime_tests = if outcome.type_checking_edges
        && outcome
            .entries
            .iter()
            .any(|e| e.category == FileCategory::Test)
    {
        Some(
            impact_analysis_walk_shared(db, &request, max_frontier, None, Some(&mut *cache), true)
                .with_context(|| format!("computing reachable tests for risk({file_path})"))?
                .entries,
        )
    } else {
        None
    };
    let dependents = outcome.entries;
    let walk_capped = outcome.capped;

    // Without seeds, zero dependents means unmeasured.
    let no_symbols = dependents.is_empty()
        && db
            .symbols_for_file(file_path)
            .with_context(|| format!("checking indexed symbols for risk({file_path})"))?
            .is_empty();

    let dependent_files = dependents
        .iter()
        .filter(|e| e.category == FileCategory::Source)
        .count() as u32;

    // Reachability can find tests for new helpers with no sibling or co-change history.
    let has_sibling_test = test_sibling_exists(db, file_path)
        .with_context(|| format!("checking sibling test for risk({file_path})"))?;
    let dependent_test = runtime_tests
        .as_ref()
        .unwrap_or(&dependents)
        .iter()
        .filter(|e| e.category == FileCategory::Test)
        .min_by_key(|e| e.distance);
    let test_gap = !has_coupled_test && !has_sibling_test && dependent_test.is_none();

    let dep_pressure = (dependent_files as f64 / 20.0).min(1.0);
    let coup_pressure = (coupled_files as f64 / 10.0).min(1.0);
    let test_gap_term = if test_gap { 1.0 } else { 0.0 };

    // Cycle lookup failure must not discard the other risk signals.
    let mut cycle_signal_failed = false;
    let (in_cycle, cycle_size, cycle_files, lazy_edges, cycle_graph) = if let Some(cycles) =
        precomputed_cycles
    {
        let (in_cycle, size, files) = cycle_membership(&cycles.entries, file_path);
        (
            in_cycle,
            size,
            files,
            cycles.cycles.lazy_edges_for(file_path),
            Some(Arc::clone(&cycles.cycles)),
        )
    } else {
        // Every lookup, including the churn read inside the entry, degrades
        // together so a git_files fault cannot discard the other signals.
        let signal = import_cycle_components(db).and_then(|cycles| {
            let entry = cycle_entry_for_file(db, &cycles, file_path)?;
            let lazy = cycles.lazy_edges_for(file_path);
            Ok((entry, lazy, cycles))
        });
        match signal {
            Ok((entry, lazy, cycles)) => {
                let (in_cycle, size, files) = match entry {
                    Some(cycle) => cycle_membership(&[cycle], file_path),
                    None => (false, 0, Vec::new()),
                };
                (in_cycle, size, files, lazy, Some(cycles))
            }
            Err(e) => {
                codesage_protocol::work::checkpoint()?;
                if COMPLETE_POLICY.get().is_some()
                    || e.downcast_ref::<codesage_protocol::work::WorkStopped>()
                        .is_some()
                {
                    return Err(e);
                }
                tracing::warn!(error = %e, file = %file_path, "cycle detection failed; omitting cycle signal from risk score");
                cycle_signal_failed = true;
                (false, 0, Vec::new(), 0, None)
            }
        }
    };
    let cycle_term = if in_cycle {
        (cycle_size.saturating_sub(1) as f64 / 4.0).min(1.0)
    } else {
        0.0
    };

    // Cap boundary pressure so infrastructure glue cannot dominate on this signal alone.
    let trust_boundaries = db
        .trust_boundaries_for_file_path(file_path)
        .with_context(|| format!("loading trust boundaries for risk({file_path})"))?;
    let trust_boundary_term = (trust_boundaries.len() as f64 / 5.0).min(1.0);

    let score = CHURN_WEIGHT * churn_percentile
        + FIX_RATIO_WEIGHT * fix_ratio
        + DEPENDENT_WEIGHT * dep_pressure
        + COUPLING_WEIGHT * coup_pressure
        + TEST_GAP_WEIGHT * test_gap_term
        + CYCLE_WEIGHT * cycle_term
        + TRUST_BOUNDARY_WEIGHT * trust_boundary_term;

    // No git row means the history terms were never measured, not that they
    // measured zero. The flag travels with the score; the notes explain it.
    let unscored = git.is_none();

    let mut notes = history_source.notes();
    if shallow_without_churn && !history_source.tree_only {
        notes.push(super::source::SHALLOW_CHURN_OMITTED_NOTE.to_owned());
    }
    if unscored {
        // This is the note that names the cause, so the window belongs here
        // rather than as a third line beside `UNSCORED_NOTE`. With no row
        // there is no per-file timestamp, so the whole index supplies the
        // reference.
        notes.push(with_window_clause(
            NO_GIT_HISTORY_NOTE,
            pinned_window_clause(
                window.newest_commit_at,
                window.now,
                "in this index",
                window.anchor,
            ),
        ));
        notes.push(UNSCORED_NOTE.to_string());
    }
    if no_symbols {
        notes.push(NO_STRUCTURAL_SIGNALS_NOTE.to_string());
    }
    if walk_capped {
        notes.push(format!(
            "reverse-dependency walk was truncated at its internal frontier cap; \
             {dependent_files} dependents is a lower bound"
        ));
    }
    if cycle_signal_failed {
        notes.push(CYCLE_SIGNAL_FAILED_NOTE.to_string());
    }
    if churn_percentile >= 0.75 {
        notes.push(format!(
            "hotspot: churn percentile {:.0}%",
            churn_percentile * 100.0
        ));
    }
    if fix_ratio >= 0.4 && total_commits >= 5 {
        notes.push(format!(
            "fix-heavy: {fix_count}/{total_commits} commits ({:.0}%) tagged as fixes",
            fix_ratio * 100.0
        ));
    }
    if dependent_files >= 10 {
        notes.push(format!(
            "wide blast radius: {dependent_files} files depend on this (depth-{DEPENDENT_DEPTH})"
        ));
    }
    if coupled_files >= 5 {
        notes.push(format!(
            "high coupling: {coupled_files} files historically change with this"
        ));
    }
    if top_coupled_span_unknown > 0 {
        notes.push(span_unknown_note(
            top_coupled_span_unknown,
            &format!("this file's top {} co-change pairs", top_coupled.len()),
        ));
    }
    if test_gap {
        notes.push(test_gap_note(no_symbols, walk_capped));
    } else if !hidden_coupled_tests.is_empty() && !top_coupled.iter().any(|e| is_test(&e.file)) {
        // Explain tests supporting `test_gap: false` that ranking omitted from display.
        for (unknown, label) in [(false, "one-off"), (true, "span unknown")] {
            let tests: Vec<&str> = hidden_coupled_tests
                .iter()
                .filter(|e| e.first_observed_at.is_none() == unknown)
                .map(|e| e.file.as_str())
                .collect();
            if tests.is_empty() {
                continue;
            }
            let shown = &tests[..tests.len().min(3)];
            let more = tests.len() - shown.len();
            let suffix = if more > 0 {
                format!(" (+{more} more)")
            } else {
                String::new()
            };
            let remedy = if unknown {
                "; indexed before recurrence tracking, run `codesage git-index --full`"
            } else {
                ""
            };
            notes.push(format!(
                "{label} coupled test(s) exist below the ranked `top_coupled` list: {}{suffix}{remedy}",
                shown.join(", ")
            ));
        }
    } else if !has_sibling_test
        && !has_coupled_test
        && let Some(t) = dependent_test
    {
        // A static dependency chain shows reachability, not execution of the changed symbol.
        notes.push(format!(
            "no direct test; test {} reaches this file in {} dependency hop(s)",
            t.file_path, t.distance
        ));
    }
    if in_cycle {
        // Sample up to 5 other members for the rationale line so the note
        // stays short on big cycles; the full list is in `cycle_files`.
        const NOTE_SAMPLE: usize = 5;
        let sample: Vec<&str> = cycle_files
            .iter()
            .take(NOTE_SAMPLE)
            .map(|s| s.as_str())
            .collect();
        let extra = cycle_files.len().saturating_sub(NOTE_SAMPLE);
        let suffix = if extra > 0 {
            format!(" (+{extra} more)")
        } else {
            String::new()
        };
        notes.push(format!(
            "in import cycle of {} files: {}{suffix}",
            cycle_size,
            sample.join(", ")
        ));

        // A ring can be broken at one edge; dense or hub-heavy SCCs need broader decoupling.
        // Restore the current file because `cycle_files` contains only its peers.
        let mut scc: Vec<&str> = cycle_files.iter().map(String::as_str).collect();
        scc.push(file_path);
        let edges = cycle_graph
            .as_ref()
            .map(|cycles| cycles.edges_within(&scc))
            .unwrap_or_default();
        if !edges.is_empty() {
            let mut in_degree: std::collections::HashMap<&str, u32> =
                std::collections::HashMap::new();
            for (_from, to) in &edges {
                *in_degree.entry(to.as_str()).or_insert(0) += 1;
            }
            let max_in_degree = in_degree.values().copied().max().unwrap_or(0);
            let ring_like = max_in_degree <= 2 && edges.len() <= scc.len() + scc.len() / 2;
            if ring_like {
                let weakest = edges
                    .iter()
                    .map(|(from, to)| (db.co_change_weight(from, to).unwrap_or(0.0), from, to))
                    .min_by(|(wa, fa, ta), (wb, fb, tb)| {
                        wa.partial_cmp(wb)
                            .unwrap_or(std::cmp::Ordering::Equal)
                            .then_with(|| fa.cmp(fb))
                            .then_with(|| ta.cmp(tb))
                    });
                if let Some((weight, from, to)) = weakest {
                    if weight > 0.0 {
                        notes.push(format!(
                                "candidate break point: {from} → {to} (lowest co-change weight {weight:.2} among cycle edges)"
                            ));
                    } else {
                        notes.push(format!(
                                "candidate break point: {from} → {to} (these cycle files do not co-change in git history)"
                            ));
                    }
                }
            } else {
                let mut ranked: Vec<(&str, u32)> = in_degree.into_iter().collect();
                ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
                let hubs: Vec<&str> = ranked.iter().take(3).map(|(f, _)| *f).collect();
                notes.push(format!(
                        "cycle is hub-dominated (not a simple ring); cutting one edge won't break it — most-depended-on within the cycle (decoupling targets): {}",
                        hubs.join(", ")
                    ));
            }
        }
    }
    if trust_boundaries.len() >= 3 {
        let names: Vec<&str> = trust_boundaries.iter().map(|b| b.as_str()).collect();
        notes.push(format!(
            "crosses {} trust boundaries ({}) — security review recommended",
            trust_boundaries.len(),
            names.join(", ")
        ));
    }

    let top_symbols = match if resolve_top_symbols {
        compute_top_symbols(
            db,
            file_path,
            in_cycle,
            cycle_size,
            cache,
            top_symbols_budget,
        )
    } else {
        Ok(Vec::new())
    } {
        Ok(v) => v,
        Err(e) => {
            codesage_protocol::work::checkpoint()?;
            if e.downcast_ref::<codesage_protocol::work::WorkStopped>()
                .is_some()
            {
                return Err(e);
            }
            // Missing symbol detail must not discard the file assessment.
            tracing::warn!(error = %e, file = %file_path, "top-symbols computation failed; omitting from risk");
            Vec::new()
        }
    };

    let gap_check_partial = test_gap && (no_symbols || walk_capped);
    // The file's newest commit retains every HEAD-window event, even on old
    // checkouts. Shifting the decay anchor preserves relative author shares.
    let file_author_anchor = git.as_ref().and_then(|g| g.last_commit_at);
    let author_anchor = file_author_anchor.unwrap_or(window.now);
    let anchor_name = if file_author_anchor.is_some() {
        "the newest indexed commit for this file"
    } else {
        "query time (730d@now)"
    };
    let (author_concentration, author_note) =
        super::bus_factor::risk_author_concentration(db, file_path, author_anchor, anchor_name)?;
    notes.push(author_note);

    codesage_protocol::work::checkpoint()?;

    Ok((
        RiskAssessment {
            author_concentration,
            found: true,
            file: file_path.to_string(),
            score,
            unscored,
            verbose: true,
            churn_score,
            churn_percentile,
            fix_ratio,
            total_commits,
            fix_count,
            dependent_files,
            coupled_files,
            test_gap,
            in_cycle,
            cycle_size,
            cycle_files,
            lazy_edges,
            top_coupled,
            trust_boundaries,
            notes,
            top_symbols,
        },
        gap_check_partial,
    ))
}

fn cycle_membership(cycles: &[CycleEntry], file_path: &str) -> (bool, u32, Vec<String>) {
    cycles
        .iter()
        .find(|c| c.members.iter().any(|m| m == file_path))
        .map(|c| {
            let others: Vec<String> = c
                .members
                .iter()
                .filter(|m| m.as_str() != file_path)
                .cloned()
                .collect();
            (true, c.size, others)
        })
        .unwrap_or((false, 0, Vec::new()))
}

/// Bound the per-file symbol breakdown.
const TOP_SYMBOLS_CAP: usize = 5;

/// Symbols whose references get import-aware resolution for one file. The
/// ranking resolves lazily, highest name count first, and stops as soon as the
/// returned rows are all resolved, so this is reached only when a file's
/// leading names keep collapsing under resolution. Measured on this repo's
/// worst file (`crates/graph/src/search.rs`): 3x the returned rows leaves two
/// of five rows `bounded`, 8x leaves none, and the difference costs nothing
/// measurable on a multi-file request. A single pathological name is bounded
/// by [`TOP_SYMBOLS_REF_BUDGET`], which is checked against the name's own
/// count before any row is read and also bounds the pass as a whole.
const TOP_SYMBOLS_RESOLVE_CAP: usize = TOP_SYMBOLS_CAP * 8;

/// Reference rows one file's breakdown may resolve. Charged per same-named
/// group from the name counts, which is what the resolver reads before
/// filtering, and charged *before* the group is hydrated: a group whose
/// counts alone exceed what is left is skipped and emitted `bounded`, and
/// resolution moves on to the next unresolved name.
const TOP_SYMBOLS_REF_BUDGET: u64 = 20_000;

/// Reference rows the files of one `assess_risk_diff` / `assess_risk_batch`
/// request share, so N files read at most this rather than
/// N x [`TOP_SYMBOLS_REF_BUDGET`]: each file gets the smaller of the per-file
/// budget and what is left, charged in request order. Files reached after it
/// is spent keep their name counts and are emitted `bounded`. The bounds are
/// row counts, not wall-clock time, so the breakdown is a function of the
/// index and the file list rather than of machine load.
const TOP_SYMBOLS_REQUEST_REF_BUDGET: u64 = TOP_SYMBOLS_REF_BUDGET * 10;

#[cfg(test)]
thread_local! {
    /// Number of `compute_top_symbols` entries on this thread; tests read it
    /// to prove a request resolves each file once.
    pub(crate) static TOP_SYMBOLS_PASSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// One file symbol during the [`compute_top_symbols`] ranking.
struct SymbolRank {
    line_count: u32,
    /// Test symbols are never ranked, but stay in the vector: a product
    /// callsite that also resolves to a same-named test twin here is shared
    /// evidence, not an attributable count.
    ranked: bool,
    /// Name-based count: the upper bound resolution starts from.
    raw: u32,
    /// Distinct product callsites that resolve to this definition. `None`
    /// until resolved, which is also what makes the emitted row `bounded`.
    resolved: Option<u32>,
    /// A counted callsite resolves to another same-named definition here too.
    shared: bool,
    /// The name's own count outran the remaining row budget, so the group was
    /// never hydrated and stays unresolved for the rest of the pass.
    capped: bool,
}

/// Rank symbols inside `file_path` by the heuristic
/// `ln(1 + line_count) + ref_count + (in_cycle ? 1.0 : 0.0)` and return the
/// top [`TOP_SYMBOLS_CAP`] with a one-line `why`. Cycle membership is a
/// file-level signal: every symbol in a file participating in an import cycle
/// gets the same +1.0 bump without changing intra-file ordering.
///
/// `ref_count` is the import-aware resolved *product* caller count, the same
/// reverse resolution `impact_analysis` and the `find_references` `to` handle
/// use: a callsite counts only when it resolves to this definition under the
/// qualified-spelling, same-file, import-evidence, and visibility rules, and
/// only when the callsite is not itself test code. A same-named definition in
/// another file therefore lends nothing here, and neither does a `#[cfg(test)]`
/// twin in this one, whose callers are test code by construction. Several
/// product definitions of one short name in *this* file can still share a
/// callsite, which the row discloses as `shared`.
///
/// Resolved counts are lower bounds of the true caller set: a spelling the
/// resolver cannot tie to this definition is dropped, and Rust
/// `extern_crate::item` paths from another workspace crate are not resolved
/// yet, so a library symbol called mostly across crates reads low.
///
/// Resolution is lazy: name counts are upper bounds, so once the returned rows
/// are resolved no unresolved symbol can overtake them. A symbol still
/// unresolved when [`TOP_SYMBOLS_RESOLVE_CAP`], [`TOP_SYMBOLS_REF_BUDGET`],
/// or the caller's `request_budget` runs out keeps its name count and is
/// emitted `bounded`; the pass charges the rows it admitted to that budget.
///
/// Empty when the file has no indexed symbols. Not an error.
fn compute_top_symbols(
    db: &codesage_storage::Database,
    file_path: &str,
    in_cycle: bool,
    cycle_size: u32,
    cache: &mut WalkCache,
    request_budget: Option<&mut u64>,
) -> Result<Vec<TopSymbol>> {
    #[cfg(test)]
    TOP_SYMBOLS_PASSES.with(|passes| passes.set(passes.get() + 1));
    let symbols = db
        .symbols_for_file(file_path)
        .with_context(|| format!("loading symbols for top-symbols breakdown of {file_path}"))?;
    if symbols.is_empty() {
        return Ok(Vec::new());
    }

    // Test helpers are hot by construction (every test calls them) and would
    // otherwise name the file's `#[cfg(test)]` module as its risk surface.
    let mut ranks: Vec<SymbolRank> = symbols
        .iter()
        .map(|s| SymbolRank {
            line_count: s.line_end.saturating_sub(s.line_start).saturating_add(1),
            ranked: !s.is_test,
            raw: 0,
            resolved: None,
            shared: false,
            capped: false,
        })
        .collect();
    if ranks.iter().all(|r| !r.ranked) {
        return Ok(Vec::new());
    }

    // One batched name-count query seeds the ranking. Refs match by short name
    // (and tail-name fallback for qualified callsites), the same shape as
    // `find_references`, and an upper bound on what resolution can keep.
    let mut constructors = crate::construction::Constructors::default();
    let reference_names = symbols
        .iter()
        .map(|symbol| constructors.reference_names(db, symbol))
        .collect::<Result<Vec<_>>>()?;
    let mut names: Vec<String> = reference_names.iter().flatten().cloned().collect();
    names.sort_unstable();
    names.dedup();
    let counts = db
        .reference_counts_for_names(&names)
        .with_context(|| format!("counting refs for top-symbols breakdown of {file_path}"))?;
    for (names, r) in reference_names.iter().zip(ranks.iter_mut()) {
        r.raw = names.iter().fold(0_u32, |total, name| {
            total.saturating_add(counts.get(name).copied().unwrap_or(0))
        });
        // Nothing spells the name, so nothing can resolve to it.
        if r.raw == 0 {
            r.resolved = Some(0);
        }
    }

    let cycle_bonus = if in_cycle { 1.0_f64 } else { 0.0 };
    let score = |r: &SymbolRank| {
        (1.0 + r.line_count as f64).ln() + r.resolved.unwrap_or(r.raw) as f64 + cycle_bonus
    };
    // Stable sorting preserves source order for equal scores.
    let rank_order = |ranks: &[SymbolRank]| {
        let mut order: Vec<usize> = (0..ranks.len()).filter(|&i| ranks[i].ranked).collect();
        order.sort_by(|&a, &b| {
            score(&ranks[b])
                .partial_cmp(&score(&ranks[a]))
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| symbols[a].line_start.cmp(&symbols[b].line_start))
        });
        order
    };

    // A callsite spelled with a short name can resolve to any definition of
    // that name in this file, so the whole group resolves together and the
    // overlap between members is what `shared` reports.
    let mut groups: HashMap<&str, Vec<usize>> = HashMap::new();
    for (i, s) in symbols.iter().enumerate() {
        groups.entry(s.name.as_str()).or_default().push(i);
    }

    let allowance = request_budget
        .as_deref()
        .copied()
        .map_or(TOP_SYMBOLS_REF_BUDGET, |left| {
            left.min(TOP_SYMBOLS_REF_BUDGET)
        });
    let mut resolved_symbols = 0usize;
    let mut rows_spent = 0u64;
    loop {
        codesage_protocol::work::checkpoint()?;
        let order = rank_order(&ranks);
        let Some(&next) = order
            .iter()
            .take(TOP_SYMBOLS_CAP)
            .find(|&&i| ranks[i].resolved.is_none() && !ranks[i].capped)
        else {
            break;
        };
        if resolved_symbols >= TOP_SYMBOLS_RESOLVE_CAP {
            break;
        }
        let group = groups
            .get(symbols[next].name.as_str())
            .cloned()
            .unwrap_or_else(|| vec![next]);
        // The budget is charged from the name counts before any row is read:
        // a hub name with more rows than remain is never hydrated, and the
        // pass moves on to names that still fit.
        let group_rows: u64 = group.iter().map(|&i| u64::from(ranks[i].raw)).sum();
        if rows_spent.saturating_add(group_rows) > allowance {
            for &i in &group {
                ranks[i].capped = true;
            }
            continue;
        }
        rows_spent = rows_spent.saturating_add(group_rows);
        let mut resolved_rows = Vec::with_capacity(group.len());
        for &i in &group {
            resolved_rows.push(cache.references(db, &symbols[i])?);
            resolved_symbols += 1;
        }
        if cache.context_capped() {
            break;
        }
        // One callsite is one (file, line) pair, matching how the name counts
        // collapse an import's module and binding on a single line. Test
        // callsites are dropped: they are the blast radius of the file's own
        // `#[cfg(test)]` twin, not of the product definition that shares its
        // name, and no product change propagates through them.
        let mut sites: Vec<HashSet<(&str, u32)>> = Vec::with_capacity(group.len());
        let mut claims: HashMap<(&str, u32), usize> = HashMap::new();
        for rows in &resolved_rows {
            let mut member: HashSet<(&str, u32)> = HashSet::new();
            for r in rows.iter().filter(|r| !r.is_test) {
                member.insert((r.from_file.as_str(), r.line));
            }
            for site in &member {
                *claims.entry(*site).or_insert(0) += 1;
            }
            sites.push(member);
        }
        for (&i, member) in group.iter().zip(&sites) {
            ranks[i].resolved = Some(member.len() as u32);
            ranks[i].shared = member.iter().any(|site| claims[site] > 1);
        }
    }
    if let Some(left) = request_budget {
        *left = left.saturating_sub(rows_spent);
    }

    Ok(rank_order(&ranks)
        .into_iter()
        .take(TOP_SYMBOLS_CAP)
        .map(|i| {
            let sym = &symbols[i];
            let rank = &ranks[i];
            let cycle_clause = if in_cycle {
                format!(", in {cycle_size}-file cycle")
            } else {
                String::new()
            };
            let refs_clause = match rank.resolved {
                Some(n) if rank.shared => {
                    format!("{n} refs (shared across same-named symbols in this file)")
                }
                Some(n) => format!("{n} refs"),
                None => format!("{} refs by name (resolution capped, upper bound)", rank.raw),
            };
            let why = format!(
                "hot: {} lines, {refs_clause}{cycle_clause}",
                rank.line_count
            );
            TopSymbol {
                name: sym.name.clone(),
                line: sym.line_start,
                kind: sym.kind.as_str().to_string(),
                why,
                shared: rank.shared,
                bounded: rank.resolved.is_none(),
            }
        })
        .collect())
}

/// Per-file risk assessments and patch-level rollups for a list of changed
/// files.
///
/// `max_score` / `mean_score` / `max_risk_file` cover only files whose git
/// history was measured. Files without a `git_files` row keep their entry in
/// `files` (with `unscored: true` and a partial structural score) and are
/// named in `unscored_files`, so the aggregate never averages an unmeasured
/// zero into a reassuring number.
pub fn assess_risk_diff(db: &Database, file_paths: &[String]) -> Result<RiskDiffAssessment> {
    Ok(assess_risk_diff_with_walk_cache(db, file_paths, None)?.diff)
}

/// [`assess_risk_diff`] output plus the assessments directory clustering
/// dropped from the wire shape. `omitted` holds the full row for every
/// `ClusteredDirectory::omitted_files` entry, scored under the same request
/// scope as the retained rows, so `review_rehearsal` reads them instead of
/// scoring each clustered-away file again.
pub(crate) struct RiskDiffWithOmitted {
    pub(crate) diff: RiskDiffAssessment,
    pub(crate) omitted: Vec<RiskAssessment>,
    /// What [`assess_risk_batch`] reports for the same paths, built from the
    /// rows this pass scored; present only when the caller asked for it.
    pub(crate) batch: Option<RiskBatchAssessment>,
}

pub(crate) fn assess_risk_diff_with_walk_cache(
    db: &Database,
    file_paths: &[String],
    cache: Option<&mut WalkCache>,
) -> Result<RiskDiffWithOmitted> {
    assess_risk_diff_and_batch(db, file_paths, cache, false)
}

/// [`assess_risk_diff_with_walk_cache`], optionally also returning the
/// per-file report. Both reports score each path the same way, so one pass
/// serves both.
pub(crate) fn assess_risk_diff_and_batch(
    db: &Database,
    file_paths: &[String],
    cache: Option<&mut WalkCache>,
    with_batch: bool,
) -> Result<RiskDiffWithOmitted> {
    if file_paths.is_empty() {
        return Ok(RiskDiffWithOmitted {
            diff: RiskDiffAssessment {
                empty_input: true,
                summary_notes: vec![
                    "No files supplied — pass the patch's file list (e.g. `git diff --name-only`)."
                        .to_string(),
                ],
                ..RiskDiffAssessment::default()
            },
            omitted: Vec::new(),
            batch: with_batch.then(RiskBatchAssessment::default),
        });
    }
    let _python_memo = db.python_memo_scope();

    // Cycles are graph-wide SCCs; compute once for the patch, then reuse the
    // result for per-file scores and the patch-level cycle list.
    let mut cycles_failed = false;
    let patch_cycles = match find_cycles_touching(db, file_paths) {
        Ok(c) => c,
        Err(e) => {
            codesage_protocol::work::checkpoint()?;
            if COMPLETE_POLICY.get().is_some()
                || e.downcast_ref::<codesage_protocol::work::WorkStopped>()
                    .is_some()
            {
                return Err(e);
            }
            tracing::warn!(error = %e, "cycle detection failed; omitting cycles_touching_patch");
            cycles_failed = true;
            PatchCycles::empty()
        }
    };

    // Churn percentiles rank each file against the whole git_files table;
    // one window-function query replaces a full-table aggregate per file.
    let percentiles = db
        .churn_percentiles()
        .context("bulk churn percentiles for risk diff")?;

    let window = IndexWindow::probe(db)?;
    let mut local_cache = WalkCache::default();
    let mut scope = RiskRequestScope::multi_file(cache.unwrap_or(&mut local_cache));
    let assessed: Vec<(RiskAssessment, bool)> = file_paths
        .iter()
        .map(|p| {
            assess_risk_with_context(
                db,
                p,
                Some(&patch_cycles),
                Some(&percentiles),
                MAX_FRONTIER,
                window,
                Some(&mut scope),
            )
        })
        .collect::<Result<Vec<_>>>()?;
    // Partial checks are a subset of test_gap_files.
    let partial_gap_count = assessed.iter().filter(|(_, partial)| *partial).count();
    let mut files: Vec<RiskAssessment> = assessed.into_iter().map(|(a, _)| a).collect();
    if cycles_failed {
        for f in files.iter_mut() {
            f.notes.push(CYCLE_SIGNAL_FAILED_NOTE.to_string());
        }
    }
    let batch = with_batch.then(|| risk_batch_from_scored(files.clone()));

    // Unmeasured scores must not dilute aggregates; retain their rows for
    // structural rollups and rehearsal's per-file gates. For indexer-written
    // data, UNSCORED_REACHABLE_WEIGHT bounds them below the 0.50 warning gate.
    let unscored_files: Vec<String> = files
        .iter()
        .filter(|f| f.unscored)
        .map(|f| f.file.clone())
        .collect();
    let scored: Vec<&RiskAssessment> = files.iter().filter(|f| !f.unscored).collect();
    let scored_file_count = scored.len() as u32;
    let max_score = scored.iter().map(|f| f.score).fold(0.0_f64, f64::max);
    let mean_score = if scored.is_empty() {
        0.0
    } else {
        scored.iter().map(|f| f.score).sum::<f64>() / scored.len() as f64
    };
    let max_risk_file = scored
        .iter()
        .max_by(|a, b| {
            a.score
                .partial_cmp(&b.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|f| f.file.clone());

    let test_gap_files: Vec<String> = files
        .iter()
        .filter(|f| f.test_gap)
        .map(|f| f.file.clone())
        .collect();

    let wide_blast_files: Vec<String> = files
        .iter()
        .filter(|f| f.dependent_files >= 10)
        .map(|f| f.file.clone())
        .collect();

    let fix_heavy_files: Vec<String> = files
        .iter()
        .filter(|f| f.fix_ratio >= 0.4 && f.total_commits >= 5)
        .map(|f| f.file.clone())
        .collect();

    let hotspot_files: Vec<String> = files
        .iter()
        .filter(|f| f.churn_percentile >= 0.75)
        .map(|f| f.file.clone())
        .collect();

    let mut summary_notes = super::source::indexed_history_source(db)?.notes();
    if !hotspot_files.is_empty() {
        summary_notes.push(format!(
            "patch touches {} hotspot file(s)",
            hotspot_files.len()
        ));
    }
    if !fix_heavy_files.is_empty() {
        summary_notes.push(format!(
            "{} file(s) historically fix-heavy",
            fix_heavy_files.len()
        ));
    }
    // The aggregate must distinguish completed, capped, and unavailable hop checks.
    if !test_gap_files.is_empty() {
        let total = test_gap_files.len();
        if partial_gap_count == 0 {
            summary_notes.push(format!(
                "{total} file(s) with no test found by sibling convention, co-change history, \
                 or within {DEPENDENT_DEPTH} dependency hops"
            ));
        } else if partial_gap_count == total {
            summary_notes.push(format!(
                "{total} file(s) with no test found by sibling convention or co-change \
                 history; the {DEPENDENT_DEPTH}-hop dependency check could not be completed \
                 for these files"
            ));
        } else {
            summary_notes.push(format!(
                "{total} file(s) with no test found by sibling convention or co-change \
                 history; the {DEPENDENT_DEPTH}-hop dependency check ran clean for {} of \
                 them and could not be completed for {partial_gap_count}",
                total - partial_gap_count
            ));
        }
    }
    if !wide_blast_files.is_empty() {
        summary_notes.push(format!(
            "{} file(s) have wide blast radius (>=10 dependents)",
            wide_blast_files.len()
        ));
    }
    // Sits directly above the max-score line it qualifies.
    if !unscored_files.is_empty() {
        let total = files.len();
        let listed = name_sample(&unscored_files, UNSCORED_NOTE_SAMPLE);
        if scored_file_count == 0 {
            summary_notes.push(format!(
                "no indexed git history for any of the {total} file(s) in this patch, so \
                 max/mean are 0.00 by convention rather than measurements: {listed} (run \
                 `codesage git-index`)"
            ));
        } else {
            summary_notes.push(format!(
                "{} of {total} file(s) have no indexed git history and are excluded from \
                 max/mean (unmeasured, not low-risk): {listed}",
                unscored_files.len()
            ));
        }
    }
    if max_score >= MAX_SCORE_WARNING {
        summary_notes.push(format!(
            "max risk score {max_score:.2} over {scored_file_count} scored file(s); consider \
             smaller patch and broader test sweep"
        ));
    }

    if cycles_failed {
        summary_notes.push(
            "import-cycle detection failed; cycle signals are omitted from this assessment, \
             not proven absent"
                .to_string(),
        );
    }
    let cycles_touching_patch = patch_cycles.entries;
    if !cycles_touching_patch.is_empty() {
        let biggest = cycles_touching_patch
            .iter()
            .map(|c| c.size)
            .max()
            .unwrap_or(0);
        summary_notes.push(format!(
            "{} import cycle(s) involve patch files (largest: {} files)",
            cycles_touching_patch.len(),
            biggest
        ));
    }

    let (mut files, clustered_directories, omitted) =
        cluster_by_directory(files, DIR_CLUSTER_THRESHOLD);
    for file in &omitted {
        if file
            .notes
            .iter()
            .any(|note| note == super::source::SHALLOW_CHURN_OMITTED_NOTE)
        {
            summary_notes.push(format!(
                "{}: {}",
                file.file,
                super::source::SHALLOW_CHURN_OMITTED_NOTE
            ));
        }
    }

    // Omitted cluster members have no notes; alias only the retained detail.
    let mut all_for_alias: Vec<&mut RiskAssessment> = files.iter_mut().collect();
    let mut clustered_directories = clustered_directories;
    for cd in clustered_directories.iter_mut() {
        for f in cd.top_files.iter_mut() {
            all_for_alias.push(f);
        }
    }
    let legend = alias_categorical_notes_in_place(&mut all_for_alias);

    Ok(RiskDiffWithOmitted {
        diff: RiskDiffAssessment {
            empty_input: false,
            files,
            max_score,
            mean_score,
            max_risk_file,
            unscored_files,
            scored_file_count,
            test_gap_files,
            wide_blast_files,
            fix_heavy_files,
            hotspot_files,
            summary_notes,
            clustered_directories,
            cycles_touching_patch,
            legend,
        },
        omitted,
        batch,
    })
}

/// The per-file report over rows already scored and annotated.
fn risk_batch_from_scored(mut files: Vec<RiskAssessment>) -> RiskBatchAssessment {
    let mut refs: Vec<&mut RiskAssessment> = files.iter_mut().collect();
    let legend = alias_categorical_notes_in_place(&mut refs);
    RiskBatchAssessment { files, legend }
}

/// `assess_risk` over a list of files, returning per-file decomposition
/// without patch-level aggregation. See [`RiskBatchAssessment`] for the
/// design distinction vs [`assess_risk_diff`].
pub fn assess_risk_batch(db: &Database, file_paths: &[String]) -> Result<RiskBatchAssessment> {
    assess_risk_batch_with_detail(db, file_paths, true)
}

pub(crate) fn assess_risk_batch_for_ranking(
    db: &Database,
    file_paths: &[String],
) -> Result<RiskBatchAssessment> {
    assess_risk_batch_with_detail(db, file_paths, false)
}

fn assess_risk_batch_with_detail(
    db: &Database,
    file_paths: &[String],
    resolve_top_symbols: bool,
) -> Result<RiskBatchAssessment> {
    codesage_protocol::work::checkpoint()?;
    if file_paths.is_empty() {
        return Ok(RiskBatchAssessment::default());
    }
    let _python_memo = db.python_memo_scope();
    let mut cycles_failed = false;
    let cycles = match find_cycles_touching(db, file_paths) {
        Ok(c) => c,
        Err(e) => {
            codesage_protocol::work::checkpoint()?;
            if COMPLETE_POLICY.get().is_some()
                || e.downcast_ref::<codesage_protocol::work::WorkStopped>()
                    .is_some()
            {
                return Err(e);
            }
            tracing::warn!(error = %e, "cycle detection failed; omitting batch cycle signal");
            cycles_failed = true;
            PatchCycles::empty()
        }
    };
    let percentiles = db
        .churn_percentiles()
        .context("bulk churn percentiles for risk batch")?;
    let window = IndexWindow::probe(db)?;
    let mut cache = WalkCache::default();
    let mut scope = if resolve_top_symbols {
        RiskRequestScope::multi_file(&mut cache)
    } else {
        RiskRequestScope::score_only(&mut cache)
    };
    let mut files: Vec<RiskAssessment> = file_paths
        .iter()
        .map(|p| {
            assess_risk_with_context(
                db,
                p,
                Some(&cycles),
                Some(&percentiles),
                MAX_FRONTIER,
                window,
                Some(&mut scope),
            )
            .map(|(a, _)| a)
        })
        .collect::<Result<Vec<_>>>()?;
    if cycles_failed {
        for f in files.iter_mut() {
            f.notes.push(CYCLE_SIGNAL_FAILED_NOTE.to_string());
        }
    }
    Ok(risk_batch_from_scored(files))
}

/// Categorical notes eligible for aliasing into a top-level `_legend`.
/// Templated notes (those with formatted percentages, counts, or file
/// lists) are not eligible because they collide across files. Order
/// here is also the deterministic short-code order: the first eligible
/// match gets `T`, next gets `NG`, etc., so output is stable.
const ALIASABLE_NOTES: &[(&str, &str)] = &[
    ("T", TEST_GAP_NOTE),
    ("NG", NO_GIT_HISTORY_NOTE),
    ("NS", NO_STRUCTURAL_SIGNALS_NOTE),
    ("TU", TEST_GAP_UNMEASURED_NOTE),
    ("CF", CYCLE_SIGNAL_FAILED_NOTE),
    ("US", UNSCORED_NOTE),
    ("UI", UNSCORED_NOT_INDEXED_NOTE),
];

/// In-place alias of categorical notes that appear in ≥3 files of the
/// input, returning the resulting short-code → full-string legend.
///
/// Threshold reasoning: the `_legend` entry itself costs ~75-95 bytes;
/// each replaced note saves ~50-90 bytes minus the 3-byte code. Net
/// savings turn positive at 3 occurrences for the longer note, 2 for
/// the shorter. Picking 3 as the floor for both keeps the rule simple
/// and ensures the worst case is still net-positive.
fn alias_categorical_notes_in_place(files: &mut [&mut RiskAssessment]) -> BTreeMap<String, String> {
    let mut legend = BTreeMap::new();
    if files.len() < 3 {
        return legend;
    }
    for (code, full) in ALIASABLE_NOTES {
        let count = files
            .iter()
            .filter(|f| f.notes.iter().any(|n| n == full))
            .count();
        if count < 3 {
            continue;
        }
        legend.insert((*code).to_string(), (*full).to_string());
        for f in files.iter_mut() {
            for note in f.notes.iter_mut() {
                if note == full {
                    *note = (*code).to_string();
                }
            }
        }
    }
    legend
}

/// Find strongly-connected components in the file-level import graph
/// that contain at least one file from `patch_files`. Returns `CycleEntry`
/// rows sorted by (descending size, then alphabetical) for stable output.
///
/// See [`CycleEntry`] docs for the "cycles the patch touches" vs
/// "cycles the patch introduces" distinction. We do not have a
/// pre-patch index to diff against, so this returns both.
fn find_cycles_touching(db: &Database, patch_files: &[String]) -> Result<PatchCycles> {
    let patch: HashSet<&str> = patch_files.iter().map(|s| s.as_str()).collect();
    let cycles = import_cycle_components(db)?;
    let mut out: Vec<CycleEntry> = Vec::new();
    for component in cycles.components.iter() {
        codesage_protocol::work::checkpoint()?;
        // Trivial SCCs (single-node, no self-edge) aren't cycles.
        if component.len() < 2 {
            continue;
        }
        if !component.iter().any(|f| patch.contains(f.as_str())) {
            continue;
        }
        let max_churn_file = pick_max_churn(db, component)?;
        let lazy_edges = cycles.lazy_edges_touching(component);
        let mut members = component.clone();
        members.sort();
        let size = members.len() as u32;
        out.push(CycleEntry {
            members,
            size,
            max_churn_file,
            lazy_edges,
        });
    }
    out.sort_by(|a, b| b.size.cmp(&a.size).then_with(|| a.members.cmp(&b.members)));
    Ok(PatchCycles {
        entries: out,
        cycles,
    })
}

/// Use the same Tarjan SCCs as [`find_cycles_touching`] so single-file and
/// batch assessments agree, including on large graphs.
#[cfg(test)]
fn find_cycle_containing_file(db: &Database, file_path: &str) -> Result<Option<CycleEntry>> {
    let cycles = import_cycle_components(db)?;
    cycle_entry_for_file(db, &cycles, file_path)
}

fn cycle_entry_for_file(
    db: &Database,
    cycles: &ImportCycles,
    file_path: &str,
) -> Result<Option<CycleEntry>> {
    for component in cycles.components.iter() {
        // Trivial SCCs (single-node, no self-edge) aren't cycles, the same
        // rule as `find_cycles_touching`.
        if component.len() < 2 {
            continue;
        }
        if !component.iter().any(|f| f == file_path) {
            continue;
        }
        let mut members = component.clone();
        members.sort();
        let size = members.len() as u32;
        let max_churn_file = pick_max_churn(db, &members)?;
        let lazy_edges = cycles.lazy_edges_touching(&members);
        return Ok(Some(CycleEntry {
            members,
            size,
            max_churn_file,
            lazy_edges,
        }));
    }
    Ok(None)
}

fn import_cycle_components(db: &Database) -> Result<Arc<ImportCycles>> {
    codesage_protocol::work::checkpoint()?;
    let (Some(key), Some(token)) = (db.import_cycle_cache_key(), db.structural_cache_token()?)
    else {
        return Ok(Arc::new(ImportCycles::load(db)?));
    };
    // Package edges also depend on live go.mod boundaries, outside SQLite's
    // structural cache token.
    if db.has_go_package_imports()? {
        return Ok(Arc::new(ImportCycles::load(db)?));
    }
    if let Some((_, cached)) = IMPORT_CYCLE_CACHE
        .lock()
        .expect("import cycle cache lock poisoned")
        .get(&key)
        .filter(|(cached_token, _)| *cached_token == token)
    {
        return Ok(Arc::clone(cached));
    }

    let components = Arc::new(ImportCycles::load(db)?);
    IMPORT_CYCLE_CACHE
        .lock()
        .expect("import cycle cache lock poisoned")
        .insert(key, (token, Arc::clone(&components)));
    Ok(components)
}

/// Highest-churn member as a heuristic refactor candidate, or `None` without measured churn.
fn pick_max_churn(db: &Database, members: &[String]) -> Result<Option<String>> {
    let source = super::source::indexed_history_source(db)?;
    if source.tree_only {
        return Ok(None);
    }
    let mut best: Option<(f64, String)> = None;
    for m in members {
        codesage_protocol::work::checkpoint()?;
        if let Some(row) = db.git_file(m)? {
            if !source.shallow.is_empty() && row.churn_score == 0.0 {
                continue;
            }
            match &best {
                Some((score, _)) if row.churn_score <= *score => {}
                _ => best = Some((row.churn_score, m.clone())),
            }
        }
    }
    Ok(best.map(|(_, f)| f))
}

/// When a patch touches at least this many files in a single directory, the
/// per-file detail for that directory is condensed into a `ClusteredDirectory`
/// entry. Smaller groups retain the flat response shape.
const DIR_CLUSTER_THRESHOLD: usize = 5;

/// Group `files` by their parent directory. Any directory with
/// `>= threshold` entries is collapsed to a `ClusteredDirectory` whose
/// `top_files` keep full detail for the three highest-scoring files and
/// whose `omitted_files` lists the rest by name. Directories below the
/// threshold are returned unchanged in the first tuple element; the third
/// element carries the full assessment of every omitted file, in cluster
/// order, so callers that need per-file detail do not score them again.
fn cluster_by_directory(
    files: Vec<RiskAssessment>,
    threshold: usize,
) -> (
    Vec<RiskAssessment>,
    Vec<ClusteredDirectory>,
    Vec<RiskAssessment>,
) {
    use std::collections::BTreeMap;

    let mut buckets: BTreeMap<String, Vec<RiskAssessment>> = BTreeMap::new();
    for f in files {
        let dir = std::path::Path::new(&f.file)
            .parent()
            .and_then(|p| p.to_str())
            .unwrap_or("")
            .to_string();
        buckets.entry(dir).or_default().push(f);
    }

    let mut kept: Vec<RiskAssessment> = Vec::new();
    let mut clusters: Vec<ClusteredDirectory> = Vec::new();
    let mut omitted: Vec<RiskAssessment> = Vec::new();
    for (dir, mut items) in buckets {
        if items.len() < threshold {
            kept.extend(items);
            continue;
        }
        items.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let count = items.len() as u32;
        let mut items = items.into_iter();
        let top_files: Vec<RiskAssessment> = items.by_ref().take(3).collect();
        let omitted_files: Vec<String> = items
            .map(|f| {
                let file = f.file.clone();
                omitted.push(f);
                file
            })
            .collect();
        clusters.push(ClusteredDirectory {
            handle: Handle::dir(dir.as_str())
                .map(|h| h.to_string())
                .unwrap_or_default(),
            directory: dir,
            count,
            top_files,
            omitted_files,
        });
    }
    (kept, clusters, omitted)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn setup_project() -> (tempfile::TempDir, Database) {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::write(
            root.join("Repository.php"),
            b"<?php\nnamespace App;\nclass Repository {\n  public function find($id) { return null; }\n}\n",
        )
        .unwrap();
        std::fs::write(
            root.join("Controller.php"),
            b"<?php\nnamespace App;\nuse App\\Repository;\nclass Controller {\n  public function show(Repository $r, $id) { return $r->find($id); }\n}\n",
        )
        .unwrap();
        std::fs::write(
            root.join("Service.php"),
            b"<?php\nnamespace App;\nuse App\\Repository;\nclass Service {\n  public function run(Repository $r) { return $r->find(1); }\n}\n",
        )
        .unwrap();
        let db = Database::open_in_memory().unwrap();
        crate::full_index(root, &db, &[], false).unwrap();
        (dir, db)
    }

    const DAY: i64 = 86_400;

    #[test]
    fn constructor_source_limits_keep_top_symbols_bounded_with_a_warm_cache() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join(".codesage")).unwrap();
        std::fs::write(
            dir.path().join("models.js"),
            format!(
                "export class A {{ constructor() {{}} }}\n/*{}*/",
                "x".repeat(1024 * 1024)
            ),
        )
        .unwrap();
        std::fs::write(
            dir.path().join("other.ts"),
            "export class A { constructor() {} }",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("use.js"),
            "import { A } from './models.js';\nfunction run() { new A(); }\n",
        )
        .unwrap();
        let db = Database::open(&dir.path().join(".codesage/index.db")).unwrap();
        crate::full_index(dir.path(), &db, &[], false).unwrap();
        let mut cache = WalkCache::default();
        for _ in 0..2 {
            let ranks = compute_top_symbols(&db, "models.js", false, 0, &mut cache, None).unwrap();
            let constructor = ranks
                .iter()
                .find(|symbol| symbol.name == "constructor")
                .unwrap();
            assert!(constructor.bounded, "{constructor:?}");
            assert!(
                constructor
                    .why
                    .contains("2 refs by name (resolution capped, upper bound)"),
                "{constructor:?}"
            );
            assert!(cache.context_capped());
        }
        assert!(
            cache.stats().0 > 0,
            "second pass must reuse the bounded cache"
        );
    }

    #[test]
    fn constructor_owner_calls_count_and_obey_top_symbol_admission() {
        for calls in [2, TOP_SYMBOLS_REF_BUDGET + 1] {
            let dir = tempfile::tempdir().unwrap();
            std::fs::write(
                dir.path().join("models.py"),
                "class A:\n    def __init__(self): pass\n",
            )
            .unwrap();
            std::fs::write(
                dir.path().join("use.py"),
                format!("from models import A\n{}", "A()\n".repeat(calls as usize)),
            )
            .unwrap();
            let db = Database::open_in_memory().unwrap();
            crate::full_index(dir.path(), &db, &[], false).unwrap();
            let mut cache = WalkCache::default();
            let ranked = compute_top_symbols(&db, "models.py", false, 0, &mut cache, None).unwrap();
            let constructor = ranked
                .iter()
                .find(|symbol| symbol.name == "__init__")
                .unwrap();
            if calls == 2 {
                assert!(!constructor.bounded, "{constructor:?}");
                assert!(constructor.why.contains("2 refs"), "{constructor:?}");
                let warmed =
                    compute_top_symbols(&db, "models.py", false, 0, &mut cache, None).unwrap();
                assert_eq!(
                    serde_json::to_value(ranked).unwrap(),
                    serde_json::to_value(warmed).unwrap()
                );
                let mut spent = 0;
                let bounded =
                    compute_top_symbols(&db, "models.py", false, 0, &mut cache, Some(&mut spent))
                        .unwrap();
                assert!(
                    bounded
                        .iter()
                        .find(|symbol| symbol.name == "__init__")
                        .unwrap()
                        .bounded
                );
            } else {
                assert!(constructor.bounded, "{constructor:?}");
                assert!(
                    constructor
                        .why
                        .contains("refs by name (resolution capped, upper bound)"),
                    "{constructor:?}"
                );
                assert_eq!(
                    cache.stats(),
                    (0, 0, 0),
                    "oversized owner population must not be hydrated"
                );
            }
        }
    }

    #[test]
    fn diff_retains_omitted_cluster_assessments_from_the_same_pass() {
        use codesage_protocol::{FileInfo, Language};
        let db = Database::open_in_memory().unwrap();
        let paths: Vec<String> = (0..6).map(|i| format!("app/Hot/File{i}.php")).collect();
        for (i, path) in paths.iter().enumerate() {
            db.upsert_file(&FileInfo {
                path: path.clone(),
                language: Language::Php,
                content_hash: format!("hot-{path}"),
                is_test: false,
            })
            .unwrap();
            db.upsert_git_file(
                path,
                10.0 * (i + 1) as f64,
                i as u32,
                20,
                Some(1_700_000_000),
            )
            .unwrap();
        }
        TOP_SYMBOLS_PASSES.with(|passes| passes.set(0));
        let mut cache = WalkCache::default();
        let scored = assess_risk_diff_with_walk_cache(&db, &paths, Some(&mut cache)).unwrap();
        assert_eq!(TOP_SYMBOLS_PASSES.with(std::cell::Cell::get), paths.len());
        assert_eq!(scored.diff.clustered_directories.len(), 1);
        let cluster = &scored.diff.clustered_directories[0];
        assert_eq!(cluster.omitted_files.len(), 3);
        assert_eq!(
            scored
                .omitted
                .iter()
                .map(|a| a.file.as_str())
                .collect::<Vec<_>>(),
            cluster
                .omitted_files
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            "omitted assessments follow omitted_files order"
        );
        for a in &scored.omitted {
            assert!(a.found && !a.unscored, "{a:?}");
            assert!(
                cluster.top_files.iter().all(|top| top.score >= a.score),
                "omitted rows rank below every retained row: {a:?}"
            );
            let alone = assess_risk(&db, &a.file).unwrap();
            assert_eq!(alone.score, a.score);
        }
        assert!(scored.diff.files.is_empty());
    }

    #[test]
    fn score_only_scope_skips_symbol_resolution() {
        let (_dir, db) = setup_project();
        db.upsert_git_file("Repository.php", 5.0, 2, 10, Some(1_700_000_000))
            .unwrap();
        let full = assess_risk(&db, "Repository.php").unwrap();
        assert!(!full.top_symbols.is_empty(), "{full:?}");

        TOP_SYMBOLS_PASSES.with(|passes| passes.set(0));
        let mut cache = WalkCache::default();
        let mut scope = RiskRequestScope::score_only(&mut cache);
        let lean = assess_risk_with_scope(&db, "Repository.php", &mut scope).unwrap();
        assert_eq!(TOP_SYMBOLS_PASSES.with(std::cell::Cell::get), 0);
        assert!(lean.top_symbols.is_empty(), "{lean:?}");
        assert_eq!(lean.score, full.score);
        assert_eq!(lean.notes, full.notes);
        assert_eq!(lean.unscored, full.unscored);
    }

    #[test]
    fn ranking_batch_preserves_full_assessments_without_symbol_detail() {
        let (_dir, db) = setup_project();
        db.upsert_git_file("Repository.php", 5.0, 2, 10, Some(1_700_000_000))
            .unwrap();
        let paths = db.all_file_paths().unwrap();
        let mut full = assess_risk_batch(&db, &paths).unwrap();
        assert!(full.files.iter().any(|file| !file.top_symbols.is_empty()));

        TOP_SYMBOLS_PASSES.with(|passes| passes.set(0));
        let lean = assess_risk_batch_for_ranking(&db, &paths).unwrap();
        assert_eq!(TOP_SYMBOLS_PASSES.with(std::cell::Cell::get), 0);
        assert!(lean.files.iter().all(|file| file.top_symbols.is_empty()));
        for file in &mut full.files {
            file.top_symbols.clear();
        }
        assert_eq!(
            serde_json::to_value(lean).unwrap(),
            serde_json::to_value(full).unwrap()
        );
    }

    #[test]
    fn overview_ranking_preserves_both_populations_and_skips_symbol_detail() {
        let (dir, db) = setup_project();
        std::fs::create_dir(dir.path().join("tests")).unwrap();
        std::fs::write(
            dir.path().join("tests/check_repository.php"),
            b"<?php\nnamespace App;\nuse App\\Repository;\nfunction test_find(Repository $r) { return $r->find(1); }\n",
        )
        .unwrap();
        crate::full_index(dir.path(), &db, &[], false).unwrap();
        db.upsert_git_file("Repository.php", 5.0, 2, 10, Some(1_700_000_000))
            .unwrap();
        db.upsert_git_file(
            "tests/check_repository.php",
            100.0,
            8,
            10,
            Some(1_700_000_000),
        )
        .unwrap();
        let _policy = CompletePolicy::enter(false);
        let paths = db.all_file_paths().unwrap();
        let full = assess_risk_batch(&db, &paths).unwrap();
        let mut expected: Vec<_> = full.files.iter().collect();
        expected.sort_by(|a, b| b.score.total_cmp(&a.score));
        let expected_rows = |include_tests: bool, only_tests: bool| {
            expected
                .iter()
                .filter(|row| {
                    let is_test = row.file.starts_with("tests/");
                    (include_tests || !is_test) && (!only_tests || is_test)
                })
                .map(|row| (row.file.as_str(), row.score))
                .collect::<Vec<_>>()
        };
        assert_eq!(expected_rows(true, true).len(), 1);

        for include_tests in [false, true] {
            TOP_SYMBOLS_PASSES.with(|passes| passes.set(0));
            let ranking =
                crate::session::top_risk_ranking_with_options(&db, false, include_tests).unwrap();
            assert_eq!(TOP_SYMBOLS_PASSES.with(std::cell::Cell::get), 0);
            assert_eq!(
                ranking
                    .rows()
                    .iter()
                    .map(|row| (row.file.as_str(), row.score))
                    .collect::<Vec<_>>(),
                expected_rows(include_tests, false),
            );
            assert_eq!(
                ranking
                    .test_rows()
                    .iter()
                    .map(|row| (row.file.as_str(), row.score))
                    .collect::<Vec<_>>(),
                expected_rows(true, true),
            );
            for row in ranking.assessments() {
                let source = full
                    .files
                    .iter()
                    .find(|file| file.file == row.file)
                    .unwrap();
                let notes: Vec<_> = source
                    .notes
                    .iter()
                    .map(|note| full.legend.get(note).unwrap_or(note).clone())
                    .collect();
                assert_eq!(row.notes, notes);
                assert_eq!(row.unscored, source.unscored);
            }
        }
    }

    #[test]
    fn utc_date_renders_civil_dates_across_leap_and_century_rules() {
        assert_eq!(utc_date(0), "1970-01-01");
        assert_eq!(utc_date(1_700_000_000), "2023-11-14");
        // Leap day in a year divisible by 400, and the day after.
        assert_eq!(utc_date(951_782_400), "2000-02-29");
        assert_eq!(utc_date(951_868_800), "2000-03-01");
        // 1900 is not a leap year, so 1900-02-28 is followed by 1900-03-01.
        assert_eq!(utc_date(-2_203_977_600), "1900-02-28");
        assert_eq!(utc_date(-2_203_891_200), "1900-03-01");
        // The last second of a UTC day still renders that day.
        assert_eq!(utc_date(1_699_920_000), "2023-11-14");
        assert_eq!(utc_date(1_700_006_399), "2023-11-14");
    }

    /// The clause has to fire exactly on the regime the anchor exists for, and
    /// stay silent otherwise: a spurious window claim on a current index would
    /// misattribute a genuinely thin history.
    #[test]
    fn pinned_window_clause_names_the_window_only_when_it_would_have_hidden_the_history() {
        let now = 1_700_000_000;
        let window = HISTORY_WINDOW_DAYS as i64 * DAY;
        let anchor = Some(HistoryAnchor {
            epoch: now - window - DAY,
            source: HistoryAnchorSource::HeadCommit,
        });

        let inside =
            pinned_window_clause(Some(now - window + DAY), now, "touching this file", anchor);
        assert!(
            inside.is_none(),
            "a commit inside the wall-clock window is the ordinary case: {inside:?}"
        );
        let unknown = pinned_window_clause(None, now, "in this index", anchor);
        assert!(
            unknown.is_none(),
            "an unknown newest commit must not be reported as pinned: {unknown:?}"
        );

        let outside =
            pinned_window_clause(Some(now - window - DAY), now, "touching this file", anchor)
                .expect("a commit outside the wall-clock window must be disclosed");
        assert!(
            outside.contains("touching this file"),
            "the clause must name its reference: {outside}"
        );
        assert!(
            outside.contains("2021-11-13"),
            "the clause must name the newest indexed commit's date: {outside}"
        );
        assert!(
            outside.contains("730d@HEAD"),
            "the clause must carry the indexer's window stamp: {outside}"
        );
        assert!(
            outside.contains("730 days before HEAD"),
            "the clause must say which slice was scanned: {outside}"
        );
        let wall = pinned_window_clause(
            Some(now - window - DAY),
            now,
            "touching this file",
            Some(HistoryAnchor {
                epoch: now - DAY,
                source: HistoryAnchorSource::WallClock,
            }),
        )
        .unwrap();
        assert!(wall.contains("730d@now"), "{wall}");
        assert!(wall.contains("indexing pass's wall clock"), "{wall}");
        assert!(!wall.contains("730d@HEAD"), "{wall}");
    }

    #[test]
    fn test_gap_note_variants_claim_only_what_ran() {
        let full = test_gap_note(false, false);
        assert_eq!(full, TEST_GAP_NOTE);
        assert!(full.contains("within 2 dependency hops"));

        let capped = test_gap_note(false, true);
        assert!(capped.contains("truncated"), "got {capped:?}");
        assert!(
            !capped.contains("within 2 dependency hops"),
            "a truncated walk must not claim full hop coverage: {capped:?}"
        );

        let no_symbols = test_gap_note(true, false);
        assert!(no_symbols.contains("could not run"), "got {no_symbols:?}");
        assert!(
            !no_symbols.contains("within 2 dependency hops"),
            "a walk that never ran must not claim hop coverage: {no_symbols:?}"
        );
    }

    /// A spent request budget leaves every referenced symbol on its name
    /// count and discloses it; the per-file budget alone resolves them, and
    /// a live budget is charged only the rows the pass admitted.
    #[test]
    fn request_budget_bounds_top_symbols_without_hiding_the_cut() {
        let (_dir, db) = setup_project();
        let mut cache = WalkCache::default();
        let resolved =
            compute_top_symbols(&db, "Repository.php", false, 0, &mut cache, None).unwrap();
        let find = resolved
            .iter()
            .find(|t| t.name == "find")
            .unwrap_or_else(|| panic!("`find` must rank, got {resolved:?}"));
        assert!(
            !find.bounded && find.why.contains("2 refs") && !find.why.contains("by name"),
            "without a request budget the per-file pass resolves: {find:?}"
        );
        let mut live = TOP_SYMBOLS_REQUEST_REF_BUDGET;
        let charged =
            compute_top_symbols(&db, "Repository.php", false, 0, &mut cache, Some(&mut live))
                .unwrap();
        assert_eq!(
            serde_json::to_value(&resolved).unwrap(),
            serde_json::to_value(&charged).unwrap(),
            "a live budget changes nothing but the rows left"
        );
        assert!(
            live < TOP_SYMBOLS_REQUEST_REF_BUDGET,
            "the pass charges the rows it admitted, left {live:?}"
        );

        let mut spent = 0;
        let cut = compute_top_symbols(
            &db,
            "Repository.php",
            false,
            0,
            &mut cache,
            Some(&mut spent),
        )
        .unwrap();
        assert_eq!(spent, 0, "a spent budget cannot go negative");
        let find = cut
            .iter()
            .find(|t| t.name == "find")
            .unwrap_or_else(|| panic!("`find` must still rank, got {cut:?}"));
        assert!(
            find.bounded
                && find
                    .why
                    .contains("refs by name (resolution capped, upper bound)"),
            "a row the request budget cut must say so: {find:?}"
        );
        assert!(
            cut.iter()
                .filter(|t| !t.bounded)
                .all(|t| t.why.contains("0 refs")),
            "only a name nothing spells is resolved without reading rows: {cut:?}"
        );
    }

    /// Two callers exceed an injected frontier cap of one; the walk and disclosure remain real.
    #[test]
    fn capped_walk_emits_lower_bound_and_truncated_gap_notes() {
        let (_dir, db) = setup_project();
        db.upsert_git_file("Repository.php", 1.0, 0, 5, Some(1_700_000_000))
            .unwrap();

        let (r, gap_check_partial) = assess_risk_with_context(
            &db,
            "Repository.php",
            None,
            None,
            1,
            IndexWindow::probe(&db).unwrap(),
            None,
        )
        .unwrap();

        assert!(r.test_gap, "fixture has no tests anywhere");
        assert!(
            gap_check_partial,
            "a capped walk with test_gap must report a partial gap check"
        );
        assert!(
            r.notes
                .iter()
                .any(|n| n.contains("test gap") && n.contains("truncated")),
            "expected the truncated test-gap variant, got {:?}",
            r.notes
        );
        assert!(
            r.notes.iter().any(|n| n.contains("lower bound")),
            "expected the dependent-count lower-bound note, got {:?}",
            r.notes
        );
        assert!(
            !r.notes
                .iter()
                .any(|n| n.contains("within 2 dependency hops")),
            "a truncated walk must not claim a completed hop check, got {:?}",
            r.notes
        );

        let (r_full, partial_full) = assess_risk_with_context(
            &db,
            "Repository.php",
            None,
            None,
            MAX_FRONTIER,
            IndexWindow::probe(&db).unwrap(),
            None,
        )
        .unwrap();
        assert!(!partial_full);
        assert!(
            r_full
                .notes
                .iter()
                .any(|n| n.contains("within 2 dependency hops")),
            "uncapped walk keeps the completed-check note, got {:?}",
            r_full.notes
        );
        assert!(!r_full.notes.iter().any(|n| n.contains("lower bound")));
    }

    #[test]
    fn shared_rehearsal_walks_preserve_risk_cap_and_wider_test_discovery() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::create_dir(root.join("tests")).unwrap();
        std::fs::write(root.join("root.py"), "def anchor():\n    return 1\n").unwrap();
        for i in 0..513 {
            std::fs::write(
                root.join(format!("caller_{i}.py")),
                format!("from root import anchor\ndef hop_{i}():\n    return anchor()\n"),
            )
            .unwrap();
            std::fs::write(
                root.join(format!("tests/test_{i}.py")),
                format!(
                    "from caller_{i} import hop_{i}\ndef test_{i}():\n    assert hop_{i}() == 1\n"
                ),
            )
            .unwrap();
        }
        let db = Database::open_in_memory().unwrap();
        crate::full_index(root, &db, &[], false).unwrap();
        let paths = vec!["root.py".to_string()];
        assert_batch_matches_uncached(
            &db,
            &["root.py".into(), "caller_0.py".into(), "root.py".into()],
        );
        let plain = assess_risk_diff(&db, &paths).unwrap();
        assert!(
            plain.files[0]
                .notes
                .iter()
                .any(|note| note.contains("lower bound"))
        );
        let mut cache = WalkCache::default();
        let shared = assess_risk_diff_with_walk_cache(&db, &paths, Some(&mut cache))
            .unwrap()
            .diff;
        assert_eq!(
            serde_json::to_value(&plain).unwrap(),
            serde_json::to_value(&shared).unwrap()
        );
        for work_budget in [0, 50, usize::MAX] {
            let opts = super::super::tests_rec::ReachabilityOptions {
                work_budget,
                min_input_budget: 0,
                deadline: std::time::Duration::from_secs(60),
                ..Default::default()
            };
            let plain =
                super::super::tests_rec::recommend_tests_with_reachability(&db, &paths, &opts)
                    .unwrap();
            let shared = super::super::tests_rec::recommend_tests_with_walk_cache(
                &db,
                &paths,
                &opts,
                Some(&mut cache),
            )
            .unwrap();
            assert_eq!(
                serde_json::to_value(&plain).unwrap(),
                serde_json::to_value(&shared).unwrap()
            );
            if work_budget == usize::MAX {
                assert_eq!(shared.reachable_total, 513);
                assert!(!shared.reach_walk_capped);
            }
        }
    }

    #[test]
    #[ignore = "requires CODESAGE_WALK_BENCH_DB snapshot and CODESAGE_WALK_BENCH_FILES"]
    fn measure_shared_rehearsal_walks_on_index() {
        let db_path = std::env::var("CODESAGE_WALK_BENCH_DB").unwrap();
        let db = Database::open(std::path::Path::new(&db_path)).unwrap();
        let paths: Vec<String> = std::env::var("CODESAGE_WALK_BENCH_FILES")
            .unwrap()
            .split(',')
            .map(str::to_string)
            .collect();
        let opts = super::super::tests_rec::ReachabilityOptions {
            deadline: std::time::Duration::from_millis(
                std::env::var("CODESAGE_WALK_BENCH_DEADLINE_MS")
                    .map_or(60_000, |value| value.parse().unwrap()),
            ),
            ..Default::default()
        };
        for round in 0..3 {
            let start = std::time::Instant::now();
            let plain_risk = assess_risk_diff(&db, &paths).unwrap();
            let plain_risk_elapsed = start.elapsed();
            let plain_tests =
                super::super::tests_rec::recommend_tests_with_reachability(&db, &paths, &opts)
                    .unwrap();
            let plain_elapsed = start.elapsed();
            let start = std::time::Instant::now();
            let mut cache = WalkCache::default();
            let shared_risk = assess_risk_diff_with_walk_cache(&db, &paths, Some(&mut cache))
                .unwrap()
                .diff;
            let shared_risk_elapsed = start.elapsed();
            let shared_tests = super::super::tests_rec::recommend_tests_with_walk_cache(
                &db,
                &paths,
                &opts,
                Some(&mut cache),
            )
            .unwrap();
            let shared_elapsed = start.elapsed();
            assert_eq!(
                serde_json::to_value(&plain_risk).unwrap(),
                serde_json::to_value(&shared_risk).unwrap()
            );
            let plain_json = serde_json::to_value(&plain_tests).unwrap();
            let shared_json = serde_json::to_value(&shared_tests).unwrap();
            if opts.deadline >= std::time::Duration::from_secs(60) {
                assert_eq!(plain_json, shared_json);
            } else {
                for field in ["primary", "coupled", "unindexed_files", "unsupported_files"] {
                    assert_eq!(plain_json[field], shared_json[field]);
                }
            }
            eprintln!(
                "round={round} separate_ms={} shared_ms={} separate_risk_ms={} shared_risk_ms={} separate_reachable={} shared_reachable={} separate_capped={} shared_capped={} cache={:?}",
                plain_elapsed.as_millis(),
                shared_elapsed.as_millis(),
                plain_risk_elapsed.as_millis(),
                shared_risk_elapsed.as_millis(),
                plain_tests.reachable_total,
                shared_tests.reachable_total,
                plain_tests.reach_walk_capped,
                shared_tests.reach_walk_capped,
                cache.stats(),
            );
        }
    }

    #[test]
    fn batch_scores_bit_identical_to_single_file_path() {
        let (_dir, db) = setup_project();
        // Ties exercise CUME_DIST; the missing Service.php row exercises the zero fallback.
        db.upsert_git_file("Repository.php", 10.0, 4, 8, Some(1_700_000_000))
            .unwrap();
        db.upsert_git_file("Controller.php", 10.0, 1, 8, Some(1_700_000_000))
            .unwrap();
        db.upsert_git_file("other_a.php", 10.0, 0, 5, Some(1_700_000_000))
            .unwrap();
        db.upsert_git_file("other_b.php", 0.5, 0, 2, Some(1_700_000_000))
            .unwrap();

        let files: Vec<String> = [
            "Repository.php",
            "Controller.php",
            "Service.php",
            "other_b.php",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();

        let batch = assess_risk_batch(&db, &files).unwrap();
        assert_eq!(batch.files.len(), files.len());
        for (path, batched) in files.iter().zip(batch.files.iter()) {
            let single = assess_risk(&db, path).unwrap();
            assert_eq!(&single.file, path);
            assert_eq!(&batched.file, path);
            assert_eq!(
                single.score.to_bits(),
                batched.score.to_bits(),
                "{path}: single score {} != batch score {}",
                single.score,
                batched.score
            );
            assert_eq!(
                single.churn_percentile.to_bits(),
                batched.churn_percentile.to_bits(),
                "{path}: single percentile {} != batch percentile {}",
                single.churn_percentile,
                batched.churn_percentile
            );
            assert_eq!(single.in_cycle, batched.in_cycle, "{path}: cycle flag");
            assert_eq!(single.cycle_size, batched.cycle_size, "{path}: cycle size");
        }
    }

    fn assert_batch_matches_uncached(db: &Database, paths: &[String]) -> RiskBatchAssessment {
        let batch = assess_risk_batch(db, paths).unwrap();
        // Both runs probe the wall clock separately, but it reaches the output
        // only through `history_predates_wall_clock_window`, whose answer for
        // a given row flips once per 730 days. Fixtures seed timestamps well
        // clear of that boundary, so the two probes agree.
        let window = IndexWindow::probe(db).unwrap();
        let mut expected: Vec<_> = paths
            .iter()
            .map(|path| {
                assess_risk_with_context(db, path, None, None, MAX_FRONTIER, window, None)
                    .unwrap()
                    .0
            })
            .collect();
        let mut refs: Vec<_> = expected.iter_mut().collect();
        let legend = alias_categorical_notes_in_place(&mut refs);
        assert_eq!(
            serde_json::to_value(&batch).unwrap(),
            serde_json::to_value(RiskBatchAssessment {
                files: expected,
                legend
            })
            .unwrap()
        );
        batch
    }

    #[test]
    fn batch_reuses_walks_without_changing_results_or_retaining_old_edges() {
        let (dir, db) = setup_project();
        let root = dir.path();
        for (path, content) in [
            ("base.py", "def anchor():\n    return 1\n"),
            ("other.py", "def anchor():\n    return 2\n"),
            (
                "caller.py",
                "from base import anchor\ndef caller():\n    return anchor()\n",
            ),
            (
                "lib.rs",
                "mod first; mod second; fn caller() { first::anchor(); }",
            ),
            ("first.rs", "pub fn anchor() {}"),
            ("second.rs", "pub fn anchor() {}"),
        ] {
            std::fs::write(root.join(path), content).unwrap();
        }
        crate::full_index(root, &db, &[], false).unwrap();
        let mut paths = db.all_file_paths().unwrap();
        paths.extend(["base.py".into(), "missing.py".into()]);
        let before = assert_batch_matches_uncached(&db, &paths);
        let base = |batch: &RiskBatchAssessment| {
            batch
                .files
                .iter()
                .find(|file| file.file == "base.py")
                .unwrap()
                .dependent_files
        };
        assert_eq!(base(&before), 1);

        std::fs::write(root.join("caller.py"), "def caller():\n    return 2\n").unwrap();
        db.upsert_git_file("base.py", 10.0, 4, 8, Some(1_700_000_000))
            .unwrap();
        crate::incremental_index(root, &db, &[], false).unwrap();
        let after = assert_batch_matches_uncached(&db, &paths);
        assert_eq!(base(&after), 0);
        let score = |batch: &RiskBatchAssessment| {
            batch
                .files
                .iter()
                .find(|file| file.file == "base.py")
                .unwrap()
                .score
        };
        assert_ne!(score(&before), score(&after));
    }

    #[test]
    #[ignore = "requires CODESAGE_OVERVIEW_BENCH_DB snapshot"]
    fn measure_batch_risk_on_index() {
        let db_path = std::env::var("CODESAGE_OVERVIEW_BENCH_DB").unwrap();
        let db = Database::open(std::path::Path::new(&db_path)).unwrap();
        let paths = db.all_file_paths().unwrap();
        for round in 0..3 {
            let start = std::time::Instant::now();
            let result = assert_batch_matches_uncached(&db, &paths);
            let parity_ms = start.elapsed().as_millis();
            let start = std::time::Instant::now();
            let repeated = assess_risk_batch(&db, &paths).unwrap();
            assert_eq!(
                result
                    .files
                    .iter()
                    .map(|file| file.score)
                    .collect::<Vec<_>>(),
                repeated
                    .files
                    .iter()
                    .map(|file| file.score)
                    .collect::<Vec<_>>()
            );
            eprintln!(
                "round={round} files={} parity_ms={parity_ms} batch_ms={}",
                paths.len(),
                start.elapsed().as_millis()
            );
        }
    }

    #[test]
    fn lazy_pair_inside_an_eager_ring_is_not_a_suppressed_edge() {
        let root = tempfile::tempdir().unwrap();
        for (path, source) in [
            ("a.py", "import c\ndef fa():\n    import b\n    import d\n"),
            ("b.py", "import a\ndef fb():\n    pass\n"),
            ("c.py", "import b\ndef fc():\n    pass\n"),
            ("d.py", "import b\ndef fd():\n    pass\n"),
            ("x.py", "def fx():\n    import y\n"),
            ("y.py", "import x\ndef fy():\n    pass\n"),
        ] {
            std::fs::write(root.path().join(path), source).unwrap();
        }
        let db = Database::open_in_memory().unwrap();
        crate::full_index(root.path(), &db, &[], false).unwrap();

        let cycles = ImportCycles::load(&db).unwrap();
        let mut suppressed = cycles.suppressed_pairs.clone();
        suppressed.sort();
        assert_eq!(
            suppressed,
            vec![
                ("a.py".to_string(), "d.py".to_string()),
                ("x.py".to_string(), "y.py".to_string()),
            ]
        );

        // The ring member touched by the enlarging pair reports it; the
        // redundant a -> b shortcut is invisible everywhere.
        let ring = assess_risk(&db, "a.py").unwrap();
        assert!(ring.in_cycle);
        assert_eq!(ring.cycle_size, 3);
        assert_eq!(ring.lazy_edges, 1);
        let untouched = assess_risk(&db, "c.py").unwrap();
        assert!(untouched.in_cycle);
        assert_eq!(untouched.lazy_edges, 0);
        let json = serde_json::to_value(&untouched).unwrap();
        assert!(json.get("lazy_edges").is_none(), "{json}");
        let entry = cycle_entry_for_file(&db, &cycles, "c.py").unwrap().unwrap();
        assert_eq!(entry.members, vec!["a.py", "b.py", "c.py"]);
        assert_eq!(entry.lazy_edges, 1);
        let spoke = assess_risk(&db, "d.py").unwrap();
        assert!(!spoke.in_cycle);
        assert_eq!(spoke.lazy_edges, 1);

        let dir = tempfile::tempdir().unwrap();
        let report = crate::build_review_rehearsal(dir.path(), &db, &["c.py".to_string()]).unwrap();
        let objection = report
            .objections
            .iter()
            .find(|o| o.category == "import-cycle")
            .expect("ring still objects");
        assert!(
            objection
                .evidence
                .iter()
                .any(|e| e.starts_with("lazy_edges: 1 ")),
            "{objection:?}"
        );

        for file in ["x.py", "y.py"] {
            let open = assess_risk(&db, file).unwrap();
            assert!(!open.in_cycle, "{open:?}");
            assert_eq!(open.lazy_edges, 1, "{open:?}");
        }
    }

    #[test]
    fn cycle_churn_lookup_failure_degrades_instead_of_aborting() {
        use codesage_protocol::{FileInfo, Language, Reference, ReferenceKind, Symbol, SymbolKind};

        let db = Database::open_in_memory().unwrap();
        for path in ["cyc_a.php", "cyc_b.php"] {
            db.upsert_file(&FileInfo {
                path: path.to_string(),
                language: Language::Php,
                content_hash: "hash".to_string(),
                is_test: false,
            })
            .unwrap();
        }
        let ids = |path: &str| db.file_id_for_path(path).unwrap().unwrap();
        let sym = |name: &str, qualified: &str, file: &str| Symbol {
            is_test: false,
            signature: None,
            overloaded: false,
            same_line_overload: false,
            name: name.to_string(),
            qualified_name: qualified.to_string(),
            kind: SymbolKind::Class,
            file_path: file.to_string(),
            line_start: 1,
            line_end: 5,
            col_start: 0,
            col_end: 0,
            rationale: Vec::new(),
            visibility: None,
        };
        db.insert_symbols(
            ids("cyc_a.php"),
            &[sym("CycleA", "App\\CycleA", "cyc_a.php")],
        )
        .unwrap();
        db.insert_symbols(
            ids("cyc_b.php"),
            &[sym("CycleB", "App\\CycleB", "cyc_b.php")],
        )
        .unwrap();
        let imp = |from: &str, to: &str| Reference {
            macro_mask: 0,
            from_line: None,
            is_test: false,
            to: None,
            from_file: from.to_string(),
            from_symbol: None,
            to_name: to.to_string(),
            kind: ReferenceKind::Import,
            line: 1,
            col: 0,
            lazy: false,
            type_checking: false,
        };
        db.insert_references(ids("cyc_a.php"), &[imp("cyc_a.php", "App\\CycleB")])
            .unwrap();
        db.insert_references(ids("cyc_b.php"), &[imp("cyc_b.php", "App\\CycleA")])
            .unwrap();
        db.upsert_git_file("cyc_b.php", 1.0, 0, 1, Some(1_700_000_000))
            .unwrap();
        assert!(assess_risk(&db, "cyc_a.php").unwrap().in_cycle);

        // Only the peer's churn row faults, so the assessed file's own reads
        // succeed and the failure surfaces inside pick_max_churn.
        db.execute_raw_for_tests(
            "CREATE TABLE git_files_backing AS SELECT * FROM git_files;
             DROP TABLE git_files;
             CREATE VIEW git_files AS
             SELECT path,
                    CASE WHEN path = 'cyc_b.php' THEN json_extract('{', '$') ELSE churn_score END
                        AS churn_score,
                    fix_count, total_commits, last_commit_at, indexed_at
             FROM git_files_backing;",
        )
        .unwrap();
        assert!(db.git_file("cyc_b.php").is_err());
        assert!(db.git_file("cyc_a.php").unwrap().is_none());

        let degraded = assess_risk(&db, "cyc_a.php").unwrap();
        assert!(!degraded.in_cycle, "{degraded:?}");
        assert_eq!(degraded.cycle_size, 0);
        assert!(degraded.cycle_files.is_empty());
        assert_eq!(degraded.lazy_edges, 0);
        assert!(
            degraded.notes.iter().any(|n| n == CYCLE_SIGNAL_FAILED_NOTE),
            "{:?}",
            degraded.notes
        );
    }

    #[test]
    fn single_file_cycle_matches_batch_scc_members() {
        use codesage_protocol::{FileInfo, Language, Reference, ReferenceKind, Symbol, SymbolKind};

        let db = Database::open_in_memory().unwrap();
        for path in ["cyc_a.php", "cyc_b.php", "lone.php"] {
            db.upsert_file(&FileInfo {
                path: path.to_string(),
                language: Language::Php,
                content_hash: "hash".to_string(),
                is_test: false,
            })
            .unwrap();
        }
        let sym = |name: &str, qualified: &str, file: &str| Symbol {
            name: name.to_string(),
            qualified_name: qualified.to_string(),
            kind: SymbolKind::Class,
            file_path: file.to_string(),
            line_start: 1,
            line_end: 5,
            col_start: 0,
            col_end: 0,
            rationale: Vec::new(),
            visibility: None,
            is_test: false,
            signature: None,
            overloaded: false,
            same_line_overload: false,
        };
        let ids = |path: &str| db.file_id_for_path(path).unwrap().unwrap();
        db.insert_symbols(
            ids("cyc_a.php"),
            &[sym("CycleA", "App\\CycleA", "cyc_a.php")],
        )
        .unwrap();
        db.insert_symbols(
            ids("cyc_b.php"),
            &[sym("CycleB", "App\\CycleB", "cyc_b.php")],
        )
        .unwrap();
        db.insert_symbols(ids("lone.php"), &[sym("Lone", "App\\Lone", "lone.php")])
            .unwrap();
        let imp = |from: &str, to: &str| Reference {
            macro_mask: 0,
            from_file: from.to_string(),
            from_symbol: None,
            to_name: to.to_string(),
            kind: ReferenceKind::Import,
            line: 1,
            col: 0,
            lazy: false,
            type_checking: false,
            to: None,
            from_line: None,
            is_test: false,
        };
        db.insert_references(ids("cyc_a.php"), &[imp("cyc_a.php", "App\\CycleB")])
            .unwrap();
        db.insert_references(ids("cyc_b.php"), &[imp("cyc_b.php", "App\\CycleA")])
            .unwrap();

        let single = find_cycle_containing_file(&db, "cyc_a.php")
            .unwrap()
            .expect("cyc_a.php is in a 2-cycle");
        assert_eq!(
            single.members,
            vec!["cyc_a.php".to_string(), "cyc_b.php".to_string()]
        );
        assert_eq!(single.size, 2);

        let batch = find_cycles_touching(&db, &["cyc_a.php".to_string(), "lone.php".to_string()])
            .unwrap()
            .entries;
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].members, single.members);
        assert_eq!(batch[0].size, single.size);

        assert!(
            find_cycle_containing_file(&db, "lone.php")
                .unwrap()
                .is_none(),
            "a file outside any cycle reports none"
        );
    }
}
