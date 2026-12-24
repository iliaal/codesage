//! Compose risk, test, drift, feature, and branch evidence into review objections.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;

use anyhow::{Context, Result};

use crate::git_history::{
    ReachabilityOptions, assess_risk_diff_and_batch, reach_cap_clause,
    recommend_tests_with_walk_cache,
};
use crate::impact::WalkCache;

/// Reachable test paths named verbatim in the rehearsal summary; the rest
/// are folded into a "+N more" count (`reachable_total` carries the number).
const REHEARSAL_REACHABLE_NOTE_CAP: usize = 5;
/// Commands quoted verbatim in the rehearsal summary before the rest collapse
/// to a count.
const REHEARSAL_COMMAND_NOTE_CAP: usize = 5;

/// Wall-clock backstop on the rehearsal's reachability walk. The walk's
/// step budget is the bound that is meant to stop it, so the reachable-test
/// list repeats run to run; this fires only when the machine is several times
/// slower than the walk needs. `assess_risk_diff` shares resolved reverse
/// edges with this walk while retaining its narrower frontier.
const REHEARSAL_REACH_DEADLINE: std::time::Duration = std::time::Duration::from_secs(15);
/// Wall-clock backstop on the branch-overlap scan. The ref cap bounds the
/// scan; this only stops Git that hangs or crawls.
const REHEARSAL_BRANCH_OVERLAP_BUDGET: std::time::Duration = std::time::Duration::from_secs(10);
use codesage_protocol::{
    FeatureFileRole, ReviewObjection, ReviewRehearsal, ReviewSeverity, RiskAssessment,
    RiskBatchAssessment, RiskDiffAssessment, TrustBoundary,
};
use codesage_storage::Database;

use crate::drift;

/// A file crossing at least this many trust boundaries warrants a security note
/// (matches the `assess_risk` threshold).
const TRUST_BOUNDARY_THRESHOLD: usize = 3;

/// Hottest symbols to surface per high-risk file.
const HOTSPOT_EVIDENCE_CAP: usize = 3;

/// Count entry directories rather than densely mapped functions as distinct areas.
const SCOPE_SPREAD_THRESHOLD: usize = 4;

/// Cap on per-area evidence lines in the scope-spread objection.
const SCOPE_EVIDENCE_CAP: usize = 10;

pub fn build_review_rehearsal(
    root: &Path,
    db: &Database,
    files: &[String],
) -> Result<ReviewRehearsal> {
    Ok(build_rehearsal(root, db, files, false)?.0)
}

/// The patch-risk, rehearsal, and per-file risk reports for one file set.
pub struct ReviewInputs {
    /// What [`crate::assess_risk_diff`] reports for `files`.
    pub risk_diff: RiskDiffAssessment,
    /// What [`build_review_rehearsal`] reports for `files`.
    pub rehearsal: ReviewRehearsal,
    /// What [`crate::assess_risk_batch`] reports for `files`.
    pub risk_batch: RiskBatchAssessment,
}

/// Build all three reports from the rehearsal's single scoring pass. Each
/// report equals the one its own entry point returns; run separately, the
/// three score every file three times.
pub fn build_review_inputs(root: &Path, db: &Database, files: &[String]) -> Result<ReviewInputs> {
    let (rehearsal, risk) = build_rehearsal(root, db, files, true)?;
    let (risk_diff, risk_batch) = match risk {
        Some(risk) => risk,
        None => (
            crate::assess_risk_diff(db, files)?,
            crate::assess_risk_batch(db, files)?,
        ),
    };
    Ok(ReviewInputs {
        risk_diff,
        rehearsal,
        risk_batch,
    })
}

type RiskReports = (RiskDiffAssessment, RiskBatchAssessment);

fn build_rehearsal(
    root: &Path,
    db: &Database,
    files: &[String],
    with_risk_reports: bool,
) -> Result<(ReviewRehearsal, Option<RiskReports>)> {
    codesage_protocol::work::checkpoint()?;
    if files.is_empty() {
        return Ok((
            ReviewRehearsal {
                files: Vec::new(),
                objections: Vec::new(),
                summary_notes: vec![
                    "No files supplied — pass the patch's file list (e.g. `git diff --name-only`)."
                        .to_string(),
                ],
            },
            None,
        ));
    }

    // The branch comparison waits for Git, the scoring below for the index.
    std::thread::scope(|scope| {
        let overlap = scope.spawn(|| {
            crate::branch_overlap::branch_overlap(root, files, REHEARSAL_BRANCH_OVERLAP_BUDGET)
        });
        rehearse_files(root, db, files, with_risk_reports, || {
            overlap
                .join()
                .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
        })
    })
}

fn rehearse_files(
    root: &Path,
    db: &Database,
    files: &[String],
    with_risk_reports: bool,
    branch_overlap: impl FnOnce() -> codesage_protocol::BranchOverlapReport,
) -> Result<(ReviewRehearsal, Option<RiskReports>)> {
    let mut objections: Vec<ReviewObjection> = Vec::new();

    let report = drift::check_drift(root, db);
    // Commits that touched no indexed file leave every structural signal below
    // intact, so they raise no objection.
    if report.recommends_reindex() {
        objections.push(ReviewObjection {
            severity: ReviewSeverity::Medium,
            category: "stale-index".to_string(),
            title: "Index may be stale; risk and impact signals can be inaccurate".to_string(),
            evidence: vec![
                report.summary(),
                "Re-run `codesage index` before trusting this rehearsal".to_string(),
            ],
            files: Vec::new(),
            counts_floor: false,
        });
    }

    let _python_memo = db.python_memo_scope();
    let mut walk_cache = WalkCache::default();
    let mut scored =
        assess_risk_diff_and_batch(db, files, Some(&mut walk_cache), with_risk_reports)?;
    let risk_batch = scored.batch.take();
    let risk = scored.diff;
    // Clustering keeps wire detail for only three files per directory; the
    // omitted rows were scored in the same pass and are read back here so
    // clustering cannot hide threshold-crossing objections.
    let mut seen_files = BTreeSet::new();
    let detailed_risk: Vec<&codesage_protocol::RiskAssessment> = risk
        .files
        .iter()
        .chain(
            risk.clustered_directories
                .iter()
                .flat_map(|cluster| cluster.top_files.iter()),
        )
        .chain(scored.omitted.iter())
        .filter(|a| seen_files.insert(a.file.as_str()))
        .collect();
    let by_file: HashMap<&str, &codesage_protocol::RiskAssessment> = detailed_risk
        .iter()
        .map(|a| (a.file.as_str(), *a))
        .collect();

    if !risk.unscored_files.is_empty() {
        let mut evidence: Vec<String> = risk.unscored_files.iter().map(|file| {
            match by_file.get(file.as_str()) {
                Some(a) if a.found => format!("{file}: no indexed git history; any available structural signals remain in this rehearsal"),
                _ => format!("{file}: not indexed; no risk signals were measured"),
            }
        }).collect();
        evidence.push("Run `codesage git-index` and re-run the rehearsal; new, excluded, or out-of-window files may still have no history. For unindexed paths, check the path and index configuration and run `codesage index`.".to_string());
        objections.push(ReviewObjection {
            severity: if risk.scored_file_count == 0 {
                ReviewSeverity::Medium
            } else {
                ReviewSeverity::Low
            },
            category: "unscored-risk".to_string(),
            title: format!(
                "{} file(s) have unscored risk: indexed git history is missing",
                risk.unscored_files.len()
            ),
            evidence,
            files: risk.unscored_files.clone(),
            counts_floor: false,
        });
    }

    if !risk.test_gap_files.is_empty() {
        let mut evidence = vec![
            "Advisory: test discovery does not measure runtime coverage or establish whether this patch needs additional tests."
                .to_string(),
        ];
        for file in &risk.test_gap_files {
            if let Some(assessment) = by_file.get(file.as_str()) {
                evidence.extend(assessment.notes.iter().map(|note| {
                    let expanded = risk.legend.get(note).unwrap_or(note);
                    format!("{file}: {expanded}")
                }));
            }
        }
        objections.push(ReviewObjection {
            severity: ReviewSeverity::Medium,
            category: "missing-tests".to_string(),
            title: format!(
                "No tests found for {} changed file(s) by the checks that completed",
                risk.test_gap_files.len()
            ),
            evidence,
            files: risk.test_gap_files.clone(),
            counts_floor: false,
        });
    }

    let mut high: Vec<&codesage_protocol::RiskAssessment> = Vec::new();
    let mut elevated: Vec<&codesage_protocol::RiskAssessment> = Vec::new();
    for &a in &detailed_risk {
        if a.score >= 0.60 {
            high.push(a);
        } else if a.score >= 0.40 {
            elevated.push(a);
        }
    }
    if !high.is_empty() {
        let mut evidence = Vec::new();
        evidence.push(
            "Current-file risk is a review priority, not a judgment of this patch's correctness or test adequacy."
                .to_string(),
        );
        for a in &high {
            evidence.push(risk_score_evidence(a));
            for s in a.top_symbols.iter().take(HOTSPOT_EVIDENCE_CAP) {
                evidence.push(format!(
                    "  hot symbol: {} @ line {} ({})",
                    s.name, s.line, s.why
                ));
            }
        }
        objections.push(ReviewObjection {
            severity: ReviewSeverity::High,
            category: "high-risk-file".to_string(),
            title: format!(
                "{} high-risk file(s) in the patch (score ≥ 0.60){}",
                high.len(),
                unscored_band_qualifier(&high)
            ),
            evidence,
            files: high.iter().map(|a| a.file.clone()).collect(),
            counts_floor: false,
        });
    }
    if !elevated.is_empty() {
        objections.push(ReviewObjection {
            severity: ReviewSeverity::Medium,
            category: "high-risk-file".to_string(),
            title: format!(
                "{} elevated-risk file(s) in the patch (score 0.40–0.60){}",
                elevated.len(),
                unscored_band_qualifier(&elevated)
            ),
            evidence: elevated.iter().map(|a| risk_score_evidence(a)).collect(),
            files: elevated.iter().map(|a| a.file.clone()).collect(),
            counts_floor: false,
        });
    }

    if !risk.wide_blast_files.is_empty() {
        objections.push(ReviewObjection {
            severity: ReviewSeverity::Medium,
            category: "blast-radius".to_string(),
            title: format!(
                "{} file(s) with wide blast radius (≥10 dependents)",
                risk.wide_blast_files.len()
            ),
            evidence: risk
                .wide_blast_files
                .iter()
                .map(|f| match by_file.get(f.as_str()) {
                    Some(a) => format!("{f} ({} dependents)", a.dependent_files),
                    None => f.clone(),
                })
                .collect(),
            files: risk.wide_blast_files.clone(),
            counts_floor: false,
        });
    }

    if !risk.fix_heavy_files.is_empty() {
        objections.push(ReviewObjection {
            severity: ReviewSeverity::Medium,
            category: "fix-prone".to_string(),
            title: format!(
                "{} fix-prone file(s) (history shows repeated fixes)",
                risk.fix_heavy_files.len()
            ),
            evidence: risk
                .fix_heavy_files
                .iter()
                .map(|f| match by_file.get(f.as_str()) {
                    Some(a) => format!(
                        "{f} ({} fixes / {} commits, ratio {:.2})",
                        a.fix_count, a.total_commits, a.fix_ratio
                    ),
                    None => f.clone(),
                })
                .collect(),
            files: risk.fix_heavy_files.clone(),
            counts_floor: false,
        });
    }

    if !risk.hotspot_files.is_empty() {
        objections.push(ReviewObjection {
            severity: ReviewSeverity::Low,
            category: "hotspot".to_string(),
            title: format!(
                "{} churn hotspot(s) (top-quartile change frequency)",
                risk.hotspot_files.len()
            ),
            evidence: vec![format!("hotspot: {}", risk.hotspot_files.join(", "))],
            files: risk.hotspot_files.clone(),
            counts_floor: false,
        });
    }

    for c in &risk.cycles_touching_patch {
        let mut evidence = vec![format!(
            "cycle of {} files: {}",
            c.size,
            c.members.join(" → ")
        )];
        if let Some(target) = &c.max_churn_file {
            evidence.push(format!("best refactor target: {target}"));
        }
        if c.lazy_edges > 0 {
            evidence.push(format!(
                "lazy_edges: {} (lazy import pair(s), function-body, type-only, or Python TYPE_CHECKING, touching this cycle, excluded from cycle detection)",
                c.lazy_edges
            ));
        }
        objections.push(ReviewObjection {
            severity: ReviewSeverity::Medium,
            category: "import-cycle".to_string(),
            title: "Patch touches an import cycle".to_string(),
            evidence,
            files: c.members.clone(),
            counts_floor: false,
        });
    }

    // Query every input directly so clustering cannot omit boundary evidence.
    for f in files {
        codesage_protocol::work::checkpoint()?;
        let tb = db
            .trust_boundaries_for_file_path(f)
            .with_context(|| format!("loading trust boundaries for rehearsal({f})"))?;
        if tb.len() >= TRUST_BOUNDARY_THRESHOLD {
            let names: Vec<&str> = tb.iter().map(TrustBoundary::as_str).collect();
            objections.push(ReviewObjection {
                severity: ReviewSeverity::Medium,
                category: "trust-boundary".to_string(),
                title: format!(
                    "{f} crosses {} trust boundaries — security review recommended",
                    tb.len()
                ),
                evidence: vec![format!("boundaries: {}", names.join(", "))],
                files: vec![f.clone()],
                counts_floor: false,
            });
        }
    }

    let input_set: BTreeSet<&str> = files.iter().map(String::as_str).collect();
    let mut seen_features: BTreeSet<String> = BTreeSet::new();
    let mut area_files: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut orphan_files: Vec<String> = Vec::new();
    for f in files {
        let feats = db
            .features_for_file(f)
            .with_context(|| format!("loading features for rehearsal({f})"))?;
        if feats.is_empty() {
            orphan_files.push(f.clone());
        }
        for feat in &feats {
            codesage_protocol::work::checkpoint()?;
            area_files
                .entry(if feat.source == "php-ext-source-group" {
                    feat.entry_path.clone()
                } else {
                    entry_area(&feat.entry_path)
                })
                .or_default()
                .insert(f.clone());
        }
        for feat in feats {
            codesage_protocol::work::checkpoint()?;
            let core_change = feat.files.iter().any(|r| {
                r.path == *f && matches!(r.role, FeatureFileRole::Entry | FeatureFileRole::Owned)
            });
            if !core_change {
                continue;
            }
            if !seen_features.insert(feat.feature_id.clone()) {
                continue;
            }
            let test_files: Vec<String> = feat
                .files
                .iter()
                .filter(|r| matches!(r.role, FeatureFileRole::Test))
                .map(|r| r.path.clone())
                .collect();
            if test_files.is_empty() {
                continue;
            }
            let touches_test = test_files.iter().any(|t| input_set.contains(t.as_str()));
            if !touches_test {
                objections.push(ReviewObjection {
                    severity: ReviewSeverity::Medium,
                    category: "feature-test-gap".to_string(),
                    title: format!(
                        "Patch changes feature \"{}\" but none of its tests",
                        feat.title
                    ),
                    evidence: vec![format!("feature tests: {}", test_files.join(", "))],
                    files: test_files,
                    counts_floor: false,
                });
            }
        }
    }

    if area_files.len() >= SCOPE_SPREAD_THRESHOLD {
        let mut evidence: Vec<String> = area_files
            .iter()
            .take(SCOPE_EVIDENCE_CAP)
            .map(|(area, fs)| {
                let patch_files = fs.iter().cloned().collect::<Vec<_>>().join(", ");
                format!("{area}/: {patch_files}")
            })
            .collect();
        if area_files.len() > SCOPE_EVIDENCE_CAP {
            evidence.push(format!(
                "… and {} more area(s)",
                area_files.len() - SCOPE_EVIDENCE_CAP
            ));
        }
        if !orphan_files.is_empty() {
            evidence.push(format!(
                "{} file(s) belong to no mapped feature: {}",
                orphan_files.len(),
                orphan_files.join(", ")
            ));
        }
        objections.push(ReviewObjection {
            severity: ReviewSeverity::Low,
            category: "scope-spread".to_string(),
            title: format!(
                "Patch spans {} feature areas — confirm this is one intentional change, not unrelated edits bundled together",
                area_files.len()
            ),
            evidence,
            files: orphan_files,
            counts_floor: false,
        });
    }

    let overlap = branch_overlap();
    if let Some(objection) = crate::branch_overlap::branch_overlap_objection(&overlap) {
        objections.push(objection);
    }

    let removed = crate::removed_definitions::check(root, db, files)?;
    objections.extend(removed.objection);

    objections.sort_by(|a, b| {
        a.severity
            .cmp(&b.severity)
            .then_with(|| a.category.cmp(&b.category))
    });

    let mut summary_notes = build_summary(root, db, files, &risk, &objections, &mut walk_cache)?;
    summary_notes.extend(removed.notes);
    summary_notes.push(crate::branch_overlap::branch_overlap_summary(&overlap));

    let rehearsal = ReviewRehearsal {
        files: files.to_vec(),
        objections,
        summary_notes,
    };
    Ok((rehearsal, risk_batch.map(|batch| (risk, batch))))
}

pub fn build_branch_only_rehearsal(root: &Path, files: &[String]) -> ReviewRehearsal {
    let overlap =
        crate::branch_overlap::branch_overlap(root, files, REHEARSAL_BRANCH_OVERLAP_BUDGET);
    ReviewRehearsal {
        files: files.to_vec(),
        objections: crate::branch_overlap::branch_overlap_objection(&overlap).into_iter().collect(),
        summary_notes: vec![
            "No structural index: risk, test discovery, drift, and feature checks did not run. Run `codesage index` to enable them.".to_string(),
            crate::branch_overlap::branch_overlap_summary(&overlap),
        ],
    }
}

fn risk_score_evidence(assessment: &RiskAssessment) -> String {
    if assessment.unscored {
        format!(
            "{} (partial score {:.2}; unscored: no indexed git history)",
            assessment.file, assessment.score
        )
    } else {
        format!("{} (score {:.2})", assessment.file, assessment.score)
    }
}

fn unscored_band_qualifier(assessments: &[&RiskAssessment]) -> &'static str {
    if assessments.iter().any(|assessment| assessment.unscored) {
        "; includes unscored files with partial scores"
    } else {
        ""
    }
}

fn entry_area(entry_path: &str) -> String {
    std::path::Path::new(entry_path)
        .parent()
        .map(|p| p.to_string_lossy().into_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| ".".to_string())
}

fn build_summary(
    root: &Path,
    db: &Database,
    files: &[String],
    risk: &codesage_protocol::RiskDiffAssessment,
    objections: &[ReviewObjection],
    walk_cache: &mut WalkCache,
) -> Result<Vec<String>> {
    let mut notes = Vec::new();

    let (mut h, mut m, mut l) = (0usize, 0usize, 0usize);
    for o in objections {
        match o.severity {
            ReviewSeverity::High => h += 1,
            ReviewSeverity::Medium => m += 1,
            ReviewSeverity::Low => l += 1,
        }
    }
    if objections.is_empty() {
        notes.push("No predicted review objections for this patch.".to_string());
    } else {
        notes.push(format!(
            "{} objection(s): {h} high, {m} medium, {l} low",
            objections.len()
        ));
    }

    notes.extend(risk.summary_notes.iter().cloned());

    let opts = ReachabilityOptions {
        deadline: REHEARSAL_REACH_DEADLINE,
        project_root: Some(root.to_path_buf()),
        ..ReachabilityOptions::default()
    };
    let tests = recommend_tests_with_walk_cache(db, files, &opts, Some(walk_cache))
        .context("recommending tests for rehearsal summary")?;
    notes.extend(test_notes(&tests));

    Ok(notes)
}

fn test_notes(tests: &codesage_protocol::TestRecommendations) -> Vec<String> {
    let mut notes = Vec::new();
    if !tests.primary.is_empty() {
        notes.push(format!("Run tests: {}", tests.primary.join(", ")));
    } else if !tests.coupled.is_empty() {
        let coupled: Vec<String> = tests.coupled.iter().map(|c| c.file.clone()).collect();
        notes.push(format!("Coupled tests to consider: {}", coupled.join(", ")));
    }
    if !tests.commands.is_empty() {
        let shown: Vec<&str> = tests
            .commands
            .iter()
            .take(REHEARSAL_COMMAND_NOTE_CAP)
            .map(|c| c.command.as_str())
            .collect();
        let more = tests.commands.len().saturating_sub(shown.len());
        let suffix = if more > 0 {
            format!(" (+{more} more)")
        } else {
            String::new()
        };
        notes.push(format!("Test commands: {}{suffix}", shown.join("; ")));
    }
    // Reachability can add tests beyond sibling conventions; disclose incomplete walks.
    let cap_clause = reach_cap_clause(tests)
        .map(|c| format!("; lower bound: {c}"))
        .unwrap_or_default();
    if !tests.reachable.is_empty() {
        let shown: Vec<String> = tests
            .reachable
            .iter()
            .take(REHEARSAL_REACHABLE_NOTE_CAP)
            .map(|e| e.path.clone())
            .collect();
        let more = tests.reachable_total.saturating_sub(shown.len());
        let suffix = if more > 0 {
            format!(" (+{more} more)")
        } else {
            String::new()
        };
        notes.push(format!(
            "Reachable tests (call/import edges): {}{suffix}{cap_clause}",
            shown.join(", ")
        ));
    } else if !cap_clause.is_empty() {
        notes.push(format!("Reachable tests: none resolved{cap_clause}"));
    }
    notes
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::git_history::{TOP_SYMBOLS_PASSES, assess_risk};
    use codesage_protocol::{
        FeatureConfidence, FeatureFileRef, FeatureKind, FeatureRecord, FileInfo, Language,
    };

    #[test]
    fn reachable_note_caps_at_five_and_carries_the_lower_bound_clause() {
        use codesage_protocol::{ReachableTestEntry, TestRecommendations};
        let entry = |i: usize| ReachableTestEntry {
            handle: format!("file:tests/T{i}.php"),
            path: format!("tests/T{i}.php"),
            distance: 1,
            edge_count: 1,
            via: "src/A.php".to_string(),
        };
        let recs = TestRecommendations {
            reachable: (0..7).map(entry).collect(),
            reachable_total: 40,
            reach_walk_capped: true,
            partial_files: vec!["src/A.php".to_string()],
            unindexed_files: vec!["src/New.php".to_string()],
            ..Default::default()
        };
        let notes = test_notes(&recs);
        assert_eq!(notes.len(), 1, "{notes:?}");
        assert_eq!(
            notes[0],
            "Reachable tests (call/import edges): tests/T0.php, tests/T1.php, tests/T2.php, \
             tests/T3.php, tests/T4.php (+35 more); lower bound: cut short: src/A.php; \
             not indexed: src/New.php"
        );

        let complete = TestRecommendations {
            reachable: vec![entry(0)],
            reachable_total: 1,
            ..Default::default()
        };
        assert_eq!(
            test_notes(&complete),
            vec!["Reachable tests (call/import edges): tests/T0.php".to_string()]
        );

        let empty_capped = TestRecommendations {
            reach_walk_capped: true,
            unwalked_files: vec!["src/B.php".to_string()],
            ..Default::default()
        };
        assert_eq!(
            test_notes(&empty_capped),
            vec!["Reachable tests: none resolved; lower bound: not walked: src/B.php".to_string()]
        );
    }

    fn file_ref(path: &str, role: FeatureFileRole) -> FeatureFileRef {
        FeatureFileRef {
            path: path.to_string(),
            role,
            reason: None,
        }
    }

    fn feature(id: &str, entry_path: &str, files: Vec<FeatureFileRef>) -> FeatureRecord {
        FeatureRecord {
            feature_id: id.to_string(),
            title: format!("feature {id}"),
            summary: String::new(),
            kind: FeatureKind::Library,
            source: "test".to_string(),
            confidence: FeatureConfidence::High,
            entry_path: entry_path.to_string(),
            entry_symbol: None,
            entrypoints: Vec::new(),
            entry_route: None,
            entry_command: None,
            test_command: None,
            language: Language::Php,
            tags: Vec::new(),
            trust_boundaries: Vec::new(),
            files: vec![file_ref(entry_path, FeatureFileRole::Entry)]
                .into_iter()
                .chain(files)
                .collect(),
        }
    }

    fn index_rust_file(db: &Database, path: &str) {
        db.upsert_file(&FileInfo {
            path: path.to_string(),
            language: Language::Rust,
            content_hash: format!("test-hash-{path}"),
            is_test: false,
        })
        .unwrap();
    }

    #[test]
    fn unscored_risk_objection_tracks_history_coverage() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open_in_memory().unwrap();
        let paths = vec!["src/first.rs".to_string(), "src/second.rs".to_string()];
        for path in &paths {
            index_rust_file(&db, path);
        }
        for (scored, expected) in [
            (0, Some(ReviewSeverity::Medium)),
            (1, Some(ReviewSeverity::Low)),
            (2, None),
        ] {
            if scored > 0 {
                db.upsert_git_file(&paths[scored - 1], 1.0, 0, 1, Some(1_700_000_000))
                    .unwrap();
            }
            let report = build_review_rehearsal(dir.path(), &db, &paths).unwrap();
            let objections: Vec<_> = report
                .objections
                .iter()
                .filter(|o| o.category == "unscored-risk")
                .collect();
            assert_eq!(
                objections.len(),
                usize::from(expected.is_some()),
                "{report:?}"
            );
            if let Some(severity) = expected {
                assert_eq!(objections[0].severity, severity);
                assert_eq!(objections[0].files, paths[scored..]);
                assert!(
                    objections[0]
                        .evidence
                        .iter()
                        .any(|e| e.contains("codesage git-index"))
                );
                for path in &paths[scored..] {
                    assert!(objections[0].evidence.iter().any(|e| e.contains(path)));
                }
            }
        }
        let empty = build_review_rehearsal(dir.path(), &db, &[]).unwrap();
        assert!(empty.objections.is_empty());
    }

    #[test]
    fn unscored_elevated_risk_preserves_qualified_structural_warnings() {
        let dir = tempfile::tempdir().unwrap();
        for i in 0..25 {
            let imported = if i < 5 { (i + 1) % 5 } else { 0 };
            std::fs::write(
                dir.path().join(format!("File{i}.php")),
                format!("<?php\nnamespace App;\nuse App\\Class{imported};\nclass Class{i} {{}}\n"),
            )
            .unwrap();
        }
        let db = Database::open_in_memory().unwrap();
        crate::full_index(dir.path(), &db, &[], false).unwrap();
        db.replace_file_trust_boundaries(
            db.file_id_for_path("File0.php").unwrap().unwrap(),
            &[
                TrustBoundary::Network,
                TrustBoundary::Filesystem,
                TrustBoundary::Database,
                TrustBoundary::Secrets,
                TrustBoundary::ProcessExec,
            ],
        )
        .unwrap();
        let risk = assess_risk(&db, "File0.php").unwrap();
        assert!(risk.unscored && risk.score >= 0.40, "{risk:?}");
        let report = build_review_rehearsal(dir.path(), &db, &["File0.php".to_string()]).unwrap();
        let band = report
            .objections
            .iter()
            .find(|o| o.category == "high-risk-file")
            .unwrap();
        assert!(band.title.contains("unscored"), "{band:?}");
        assert!(
            band.evidence.iter().any(|e| e.contains("File0.php")
                && e.contains("partial score")
                && e.contains("no indexed git history")),
            "{band:?}"
        );
        for category in [
            "missing-tests",
            "blast-radius",
            "import-cycle",
            "unscored-risk",
        ] {
            assert!(
                report.objections.iter().any(|o| o.category == category),
                "missing {category}: {report:?}"
            );
        }
    }

    #[test]
    fn unscored_objection_includes_clustered_and_unindexed_paths() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open_in_memory().unwrap();
        let mut paths: Vec<_> = (0..7).map(|i| format!("src/new{i}.rs")).collect();
        for path in &paths {
            index_rust_file(&db, path);
        }
        paths.push("absent.rs".to_string());
        let risk = crate::assess_risk_diff(&db, &paths).unwrap();
        assert!(!risk.clustered_directories.is_empty());
        let report = build_review_rehearsal(dir.path(), &db, &paths).unwrap();
        let objection = report
            .objections
            .iter()
            .find(|o| o.category == "unscored-risk")
            .unwrap();
        assert_eq!(objection.severity, ReviewSeverity::Medium);
        assert_eq!(
            objection.files.iter().collect::<BTreeSet<_>>(),
            paths.iter().collect::<BTreeSet<_>>()
        );
        assert!(
            objection
                .evidence
                .iter()
                .any(|e| e == "absent.rs: not indexed; no risk signals were measured")
        );
    }

    #[test]
    fn missing_tests_are_advisory_with_the_actual_check_bounds() {
        use codesage_protocol::{Symbol, SymbolKind};

        for has_symbols in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let db = Database::open_in_memory().unwrap();
            let paths: Vec<String> = (0..3).map(|i| format!("src/payment{i}.rs")).collect();
            for path in &paths {
                index_rust_file(&db, path);
                if has_symbols {
                    db.insert_symbols(
                        db.file_id_for_path(path).unwrap().unwrap(),
                        &[Symbol {
                            name: "pay".to_string(),
                            qualified_name: "pay".to_string(),
                            kind: SymbolKind::Function,
                            file_path: path.to_string(),
                            line_start: 1,
                            line_end: 2,
                            col_start: 0,
                            col_end: 1,
                            rationale: Vec::new(),
                            visibility: None,
                            is_test: false,
                            signature: None,
                            overloaded: false,
                            same_line_overload: false,
                        }],
                    )
                    .unwrap();
                }
            }
            let risk = crate::git_history::assess_risk_diff(&db, &paths).unwrap();
            let alias = if has_symbols { "T" } else { "TU" };
            assert!(risk.legend.contains_key(alias));
            assert!(
                risk.files
                    .iter()
                    .all(|file| file.notes.iter().any(|note| note == alias))
            );
            let report = build_review_rehearsal(dir.path(), &db, &paths).unwrap();
            let gap = report
                .objections
                .iter()
                .find(|o| o.category == "missing-tests")
                .expect("fixture has no discoverable tests");
            assert_eq!(gap.severity, ReviewSeverity::Medium);
            let evidence = gap.evidence.join("\n");
            assert!(
                evidence.contains("does not measure runtime coverage"),
                "{gap:?}"
            );
            for path in &paths {
                let file_evidence = gap
                    .evidence
                    .iter()
                    .filter(|note| note.starts_with(&format!("{path}: ")))
                    .cloned()
                    .collect::<Vec<_>>()
                    .join("\n");
                if has_symbols {
                    assert!(
                        file_evidence.contains("within 2 dependency hops"),
                        "{gap:?}"
                    );
                } else {
                    assert!(file_evidence.contains("could not run"), "{gap:?}");
                }
            }
        }
    }

    #[test]
    fn capped_test_gap_discloses_truncation_in_advisory_evidence() {
        use codesage_protocol::{Reference, ReferenceKind, Symbol, SymbolKind};

        let dir = tempfile::tempdir().unwrap();
        let db = Database::open_in_memory().unwrap();
        let target = "src/payment.rs";
        for i in 0..=crate::impact::MAX_FRONTIER + 1 {
            let path = if i == 0 {
                target.to_string()
            } else {
                format!("src/caller{i}.rs")
            };
            index_rust_file(&db, &path);
            let id = db.file_id_for_path(&path).unwrap().unwrap();
            let name = format!("pay{i}");
            db.insert_symbols(
                id,
                &[Symbol {
                    name: name.clone(),
                    qualified_name: name.clone(),
                    kind: SymbolKind::Function,
                    file_path: path.clone(),
                    line_start: 1,
                    line_end: 3,
                    col_start: 0,
                    col_end: 1,
                    rationale: Vec::new(),
                    visibility: None,
                    is_test: false,
                    signature: None,
                    overloaded: false,
                    same_line_overload: false,
                }],
            )
            .unwrap();
            if i > 0 {
                db.insert_references(
                    id,
                    &[Reference {
                        macro_mask: 0,
                        from_file: path,
                        from_symbol: Some(name),
                        to_name: "pay0".to_string(),
                        kind: ReferenceKind::Call,
                        line: 2,
                        col: 0,
                        lazy: false,
                        type_checking: false,
                        to: None,
                        from_line: None,
                        is_test: false,
                    }],
                )
                .unwrap();
            }
        }
        let risk = assess_risk(&db, target).unwrap();
        assert!(
            risk.notes.iter().any(|note| note.contains("truncated")),
            "{risk:?}"
        );
        let report = build_review_rehearsal(dir.path(), &db, &[target.to_string()]).unwrap();
        let gap = report
            .objections
            .iter()
            .find(|o| o.category == "missing-tests")
            .unwrap();
        assert_eq!(gap.severity, ReviewSeverity::Medium);
        assert!(
            gap.evidence.iter().any(|note| note.contains("truncated")),
            "{gap:?}"
        );
        assert!(
            gap.evidence.iter().any(|note| note.contains("lower bound")),
            "{gap:?}"
        );
    }

    #[test]
    fn high_risk_objection_includes_clustered_top_files() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open_in_memory().unwrap();
        let clustered: Vec<String> = (0..5).map(|i| format!("app/Risk/File{i}.php")).collect();
        let hot_id = db
            .upsert_file(&FileInfo {
                path: "app/Risk/File0.php".to_string(),
                language: Language::Php,
                content_hash: "hot".to_string(),
                is_test: false,
            })
            .unwrap();
        db.replace_file_trust_boundaries(
            hot_id,
            &[
                TrustBoundary::Network,
                TrustBoundary::Filesystem,
                TrustBoundary::Database,
                TrustBoundary::Secrets,
                TrustBoundary::ProcessExec,
            ],
        )
        .unwrap();
        for (i, path) in clustered.iter().enumerate() {
            db.upsert_git_file(
                path,
                if i == 0 { 100.0 } else { 0.1 },
                if i == 0 { 40 } else { 0 },
                if i == 0 { 80 } else { 5 },
                Some(1_700_000_000),
            )
            .unwrap();
        }
        for path in ["cold_a.php", "cold_b.php", "cold_c.php"] {
            db.upsert_git_file(path, 0.05, 0, 5, Some(1_700_000_000))
                .unwrap();
        }

        let risk = crate::git_history::assess_risk_diff(&db, &clustered).unwrap();
        assert!(
            risk.files.iter().all(|a| a.file != "app/Risk/File0.php"),
            "fixture must prove File0 only survives in clustered top_files"
        );
        assert!(
            risk.clustered_directories
                .iter()
                .flat_map(|c| c.top_files.iter())
                .any(|a| a.file == "app/Risk/File0.php" && a.score >= 0.60),
            "fixture should keep a high-risk clustered top file, got {risk:?}"
        );

        let r = build_review_rehearsal(dir.path(), &db, &clustered).unwrap();
        let obj = r
            .objections
            .iter()
            .find(|o| o.category == "high-risk-file" && o.severity == ReviewSeverity::High)
            .unwrap_or_else(|| panic!("expected high-risk-file objection, got {:?}", r.objections));

        assert!(
            obj.files.contains(&"app/Risk/File0.php".to_string()),
            "high-risk objection must include clustered top_files, got {obj:?}"
        );
    }

    #[test]
    fn high_risk_objection_includes_clustered_omitted_files() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open_in_memory().unwrap();
        let clustered: Vec<String> = (0..5).map(|i| format!("app/Hot/File{i}.php")).collect();
        // Identical hot signals, so CUME_DIST ties share percentile 1.0 and
        // every file scores ~0.64 regardless of its rank in the cluster.
        for path in &clustered {
            let id = db
                .upsert_file(&FileInfo {
                    path: path.clone(),
                    language: Language::Php,
                    content_hash: format!("hot-{path}"),
                    is_test: false,
                })
                .unwrap();
            db.replace_file_trust_boundaries(
                id,
                &[
                    TrustBoundary::Network,
                    TrustBoundary::Filesystem,
                    TrustBoundary::Database,
                    TrustBoundary::Secrets,
                    TrustBoundary::ProcessExec,
                ],
            )
            .unwrap();
            db.upsert_git_file(path, 100.0, 40, 80, Some(1_700_000_000))
                .unwrap();
        }
        for path in ["cold_a.php", "cold_b.php", "cold_c.php"] {
            db.upsert_git_file(path, 0.05, 0, 5, Some(1_700_000_000))
                .unwrap();
        }

        let risk = crate::git_history::assess_risk_diff(&db, &clustered).unwrap();
        let omitted: Vec<String> = risk
            .clustered_directories
            .iter()
            .flat_map(|c| c.omitted_files.iter().cloned())
            .collect();
        assert_eq!(
            omitted.len(),
            2,
            "5 files in one directory must demote 2 to omitted_files, got {risk:?}"
        );
        assert!(
            risk.files.iter().all(|a| !omitted.contains(&a.file))
                && risk
                    .clustered_directories
                    .iter()
                    .flat_map(|c| c.top_files.iter())
                    .all(|a| !omitted.contains(&a.file)),
            "fixture must prove omitted files survive nowhere with detail, got {risk:?}"
        );

        // The omitted rows come out of the diff's own pass; the rehearsal
        // must not score them a second time.
        TOP_SYMBOLS_PASSES.with(|passes| passes.set(0));
        let r = build_review_rehearsal(dir.path(), &db, &clustered).unwrap();
        assert_eq!(
            TOP_SYMBOLS_PASSES.with(std::cell::Cell::get),
            clustered.len(),
            "rehearsal must resolve each patch file exactly once, omitted files included"
        );
        let obj = r
            .objections
            .iter()
            .find(|o| o.category == "high-risk-file" && o.severity == ReviewSeverity::High)
            .unwrap_or_else(|| panic!("expected high-risk-file objection, got {:?}", r.objections));

        for path in &clustered {
            assert!(
                obj.files.contains(path),
                "high-risk objection must include omitted {path}, got {obj:?}"
            );
            assert!(
                obj.evidence.iter().any(|e| e.contains(path)),
                "high-risk objection must carry an evidence line for omitted {path}, got {obj:?}"
            );
        }
    }

    #[test]
    fn scope_spread_keys_on_entry_directory_not_feature_id() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open_in_memory().unwrap();
        let changed = "ext/standard/array.c";
        for i in 0..SCOPE_SPREAD_THRESHOLD + 2 {
            db.upsert_feature(&feature(&format!("feat_{i:016x}"), changed, Vec::new()))
                .unwrap();
        }

        let r = build_review_rehearsal(dir.path(), &db, &[changed.to_string()]).unwrap();
        assert!(
            r.objections.iter().all(|o| o.category != "scope-spread"),
            "many feature_ids in ONE entry directory must not read as scatter, got {:?}",
            r.objections
                .iter()
                .map(|o| (&o.category, &o.title))
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn scope_spread_fires_across_distinct_entry_areas() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open_in_memory().unwrap();
        let mut changed: Vec<String> = Vec::new();
        for i in 0..SCOPE_SPREAD_THRESHOLD {
            let entry = format!("area{i}/mod.rs");
            db.upsert_feature(&feature(&format!("feat_area_{i}"), &entry, Vec::new()))
                .unwrap();
            changed.push(entry);
        }

        let r = build_review_rehearsal(dir.path(), &db, &changed).unwrap();
        let obj = r
            .objections
            .iter()
            .find(|o| o.category == "scope-spread")
            .unwrap_or_else(|| {
                panic!(
                    "{SCOPE_SPREAD_THRESHOLD} distinct entry areas must fire scope-spread, got {:?}",
                    r.objections
                        .iter()
                        .map(|o| (&o.category, &o.title))
                        .collect::<Vec<_>>()
                )
            });
        assert_eq!(obj.severity, ReviewSeverity::Low);
        assert!(
            obj.title
                .contains(&format!("{SCOPE_SPREAD_THRESHOLD} feature areas")),
            "title should name the area count, got {:?}",
            obj.title
        );
    }

    #[test]
    fn source_group_directories_remain_distinct_feature_areas() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open_in_memory().unwrap();
        let mut changed = Vec::new();
        for i in 0..SCOPE_SPREAD_THRESHOLD {
            let directory = format!("ext/area{i}");
            let path = format!("{directory}/api.c");
            let mut group = feature(
                &format!("feat_group_{i}"),
                &directory,
                vec![FeatureFileRef {
                    path: path.clone(),
                    role: FeatureFileRole::Owned,
                    reason: None,
                }],
            );
            group.source = "php-ext-source-group".into();
            db.upsert_feature(&group).unwrap();
            changed.push(path);
        }
        let report = build_review_rehearsal(dir.path(), &db, &changed).unwrap();
        let scope = report
            .objections
            .iter()
            .find(|objection| objection.category == "scope-spread")
            .expect("sibling extension directories must not all collapse to ext/");
        assert!(
            scope
                .title
                .contains(&format!("{SCOPE_SPREAD_THRESHOLD} feature areas"))
        );
    }

    #[test]
    fn review_severity_ord_ranks_high_before_medium_before_low() {
        // Derived Ord follows enum declaration order.
        assert!(ReviewSeverity::High < ReviewSeverity::Medium);
        assert!(ReviewSeverity::Medium < ReviewSeverity::Low);
        assert!(ReviewSeverity::High < ReviewSeverity::Low);
    }

    #[test]
    fn objections_are_sorted_high_to_low() {
        // Scenario producing all three severities:
        //   High   high-risk-file (hot history and trust boundaries)
        //   Medium feature-test-gap (feature has a mapped test not in the patch)
        //   Low    scope-spread (>= threshold distinct entry areas)
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open_in_memory().unwrap();
        let mut changed: Vec<String> = Vec::new();
        for i in 0..SCOPE_SPREAD_THRESHOLD {
            let entry = format!("area{i}/mod.rs");
            let tests = vec![file_ref(
                &format!("area{i}/tests/it.rs"),
                FeatureFileRole::Test,
            )];
            index_rust_file(&db, &entry);
            db.upsert_git_file(&entry, 100.0, 40, 80, Some(1_700_000_000))
                .unwrap();
            db.replace_file_trust_boundaries(
                db.file_id_for_path(&entry).unwrap().unwrap(),
                &[
                    TrustBoundary::Network,
                    TrustBoundary::Filesystem,
                    TrustBoundary::Database,
                    TrustBoundary::Secrets,
                    TrustBoundary::ProcessExec,
                ],
            )
            .unwrap();
            db.upsert_feature(&feature(&format!("feat_area_{i}"), &entry, tests))
                .unwrap();
            changed.push(entry);
        }

        let r = build_review_rehearsal(dir.path(), &db, &changed).unwrap();
        let severities: Vec<ReviewSeverity> = r.objections.iter().map(|o| o.severity).collect();
        assert!(
            severities.contains(&ReviewSeverity::High)
                && severities.contains(&ReviewSeverity::Medium)
                && severities.contains(&ReviewSeverity::Low),
            "fixture should produce all three severities, got {severities:?}"
        );
        assert_eq!(
            severities.first(),
            Some(&ReviewSeverity::High),
            "highest severity must lead"
        );
        assert_eq!(
            severities.last(),
            Some(&ReviewSeverity::Low),
            "lowest severity must trail"
        );
        assert!(
            severities.windows(2).all(|w| w[0] <= w[1]),
            "objections must be sorted high → low, got {severities:?}"
        );
    }
}
