//! Report unsupported files omitted by discovery and absent from indexing statistics.

use anyhow::Result;
use codesage_parser::discover::survey_coverage;

use crate::{find_project_root, get_exclude_patterns, load_project_config};

pub fn run(json: bool, top: usize) -> Result<()> {
    let root = find_project_root()?;
    let config = load_project_config(&root)?;
    let excludes = get_exclude_patterns(&config);

    let survey = survey_coverage(&root, &excludes)?;

    if json {
        let mut out = survey.clone();
        if top > 0 && out.uncovered_by_extension.len() > top {
            let mut kept: Vec<(String, usize)> = out
                .uncovered_by_extension
                .iter()
                .map(|(k, v)| (k.clone(), *v))
                .collect();
            kept.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            kept.truncate(top);
            out.uncovered_by_extension = kept.into_iter().collect();
        }
        println!("{}", serde_json::to_string_pretty(&out)?);
        return Ok(());
    }

    println!("{}", render_text_report(&survey, top));
    Ok(())
}

fn render_text_report(survey: &codesage_protocol::CoverageSurvey, top: usize) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    let pct = survey.covered_fraction() * 100.0;
    let total = survey.covered_total + survey.uncovered_total + survey.unsupported_paths;
    let _ = writeln!(
        out,
        "Coverage: {}/{} files indexable ({:.1}%)",
        survey.covered_total, total, pct
    );
    let _ = writeln!(out, "Excluded by config:  {}", survey.excluded);
    if survey.gitignored_source > 0 {
        let _ = writeln!(
            out,
            "Gitignored source:  {} (usually intentional)",
            survey.gitignored_source
        );
    }
    if survey.oversized > 0 {
        let _ = writeln!(
            out,
            "Over the size cap:  {} (recognized language, too large to index)",
            survey.oversized
        );
    }
    if survey.unreadable > 0 {
        let _ = writeln!(out, "Unreadable:         {}", survey.unreadable);
    }
    if survey.unsupported_paths > 0 {
        let _ = writeln!(
            out,
            "Unsupported paths:  {} (cannot form valid CodeSage handles)",
            survey.unsupported_paths
        );
    }
    if survey.walk_errors > 0 {
        let _ = writeln!(
            out,
            "\nWARNING: {} directories could not be traversed. The numbers above\ndescribe an incomplete tree.",
            survey.walk_errors
        );
    }

    if !survey.covered_by_language.is_empty() {
        let _ = writeln!(out, "\nIndexable, by language:");
        let mut langs: Vec<_> = survey.covered_by_language.iter().collect();
        langs.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
        for (lang, n) in langs {
            let _ = writeln!(out, "  {n:>7}  {lang}");
        }
    }

    if survey.uncovered_by_extension.is_empty() {
        if survey.unsupported_paths > 0 {
            let _ = writeln!(
                out,
                "\nNo uncovered extensions, but {} file(s) were skipped because their paths cannot form valid handles.",
                survey.unsupported_paths
            );
        } else {
            let _ = writeln!(
                out,
                "\nNothing uncovered: every walked file maps to a supported language."
            );
        }
        return out.trim_end_matches('\n').to_string();
    }

    let mut exts: Vec<_> = survey.uncovered_by_extension.iter().collect();
    exts.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
    let shown = if top == 0 {
        exts.len()
    } else {
        top.min(exts.len())
    };
    let _ = writeln!(out, "\nNOT indexed (no supported language), by extension:");
    for (ext, n) in exts.iter().take(shown) {
        let _ = writeln!(out, "  {n:>7}  {ext}");
    }
    if shown < exts.len() {
        let rest: usize = exts[shown..].iter().map(|(_, n)| **n).sum();
        let _ = writeln!(
            out,
            "  {:>7}  ... {} more extensions (--top 0 for all)",
            rest,
            exts.len() - shown
        );
    }
    let _ = writeln!(
        out,
        "\nNot every line above is a gap: docs, config and binaries are legitimately\nunindexed. What matters is source in a language CodeSage does not parse. For\nany extension listed, a search returns nothing because the file was never\nindexed, not because the code is absent. Extension-to-language mapping lives\nin crates/parser/src/detect.rs."
    );
    out.trim_end_matches('\n').to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_report_discloses_unsupported_paths_and_matches_fraction_denominator() {
        let mut survey = codesage_protocol::CoverageSurvey {
            covered_total: 1,
            uncovered_total: 0,
            unsupported_paths: 2,
            ..Default::default()
        };
        survey.covered_by_language.insert("rust".to_string(), 1);
        let text = render_text_report(&survey, 10);
        assert!(
            text.contains("Coverage: 1/3 files indexable (33.3%)"),
            "{text}"
        );
        assert!(text.contains("Unsupported paths:  2"), "{text}");
        assert!(
            !text.contains("every walked file maps to a supported language"),
            "{text}"
        );
    }
}
