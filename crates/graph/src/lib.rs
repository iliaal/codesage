mod blood_names;
pub mod branch_overlap;
mod brief;
mod bundle;
mod call_path;
mod construction;
mod constructor_imports;
mod dependencies;
mod describe;
pub mod drift;
pub mod edit_check;
mod git;
mod git_history;
mod go_modules;
pub mod hook_health;
mod impact;
mod import_graph;
mod index;
mod js_config;
mod lookups;
pub mod overlay;
mod overview;
mod python_bindings;
pub mod receiver;
mod rehearsal;
mod removed_definitions;
pub mod resolver;
mod rust_modules;
mod scc;
mod search;
mod semantic;
mod session;
pub mod session_ledger;
mod similar;
#[doc(hidden)]
pub mod state_file;
mod trace_locate;

pub use brief::build_edit_brief;
pub use bundle::{
    export_context, export_context_for_symbol, export_context_for_target,
    export_context_with_rerank_defaults, feature_bundle, feature_bundle_with_definitions,
};
pub use call_path::trace_call_path;
pub use describe::{DescribeOptions, DescribeParameterError, describe, describe_with_ranking};
pub use git::{git_command, git_worktree_command};
pub use git_history::{
    IndexMode, ReachabilityOptions, abbreviate_paths, assess_risk, assess_risk_batch,
    assess_risk_diff, changed_files_since, feature_touched_since, find_coupling,
    find_coupling_ranked, git_history_index, git_history_index_with_options, history_rebuild,
    history_rebuild_at, recommend_tests, recommend_tests_with_reachability,
};
/// Vocabulary of [`codesage_protocol::HistoryRebuild`] `cause` and `state`.
pub mod history_rebuild_terms {
    pub use crate::git_history::{
        CAUSE_DIVERGED, CAUSE_FIRST_BUILD, CAUSE_FULL, CAUSE_RANGE_TOO_LONG,
        DISCARD_ENVIRONMENT_CHANGED, DISCARD_RECHECK_TIMEOUT, OUTCOME_FAILED, OUTCOME_NO_PROGRESS,
        OUTCOME_PARKED, OUTCOME_PROGRESSING,
    };
}
pub use impact::{impact_analysis, impact_analysis_report};
pub use import_graph::file_import_pairs;
pub use index::{
    STRUCTURAL_INTERPRETATION, full_index, incremental_index, index_files, remove_files,
    remove_files_with_source,
};
pub use lookups::{
    FindSymbolOptions, find_references, find_references_with_budget, find_symbol,
    find_symbol_with_options, list_dependencies, list_dependencies_batch,
};
pub use overview::{
    build_project_overview, build_project_overview_with_options,
    build_project_overview_with_top_risk,
};
pub use rehearsal::{
    ReviewInputs, build_branch_only_rehearsal, build_review_inputs, build_review_rehearsal,
};
pub use resolver::{ResolveOptions, TargetError, require_one, resolve_target};
pub use search::{
    RerankDefaults, RerankFn, search, search_page, search_page_with_rerank_defaults,
    search_with_rerank_defaults,
};
pub use semantic::{
    ArtifactLookup, CachedEmbedder, EmbedderInit, LazyEmbedder, SemanticFingerprint,
    SemanticTableState, StaleSemanticTable, TextEmbedder, require_current_semantic_table,
    resolve_semantic_fingerprint, resolve_semantic_fingerprint_for_artifacts, semantic_full_index,
    semantic_incremental_index, semantic_index_files, semantic_remove_files, semantic_table_state,
    summarize_paths,
};
pub use session::{
    CompleteRiskRanking, IncompleteRiskRanking, build_session_snapshot_with_top_risk,
    persist_session_snapshot, session_end, session_start, top_risk_files,
    top_risk_files_with_options, top_risk_ranking, top_risk_ranking_with_options,
    top_risk_ranking_with_policy,
};
pub use similar::find_similar;
pub use trace_locate::from_trace;
