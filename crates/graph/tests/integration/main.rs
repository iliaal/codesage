//! One program for the integration tests of this crate: Cargo links every file
//! directly under `tests/` as its own. A new test file goes in this directory
//! and needs a `mod` line here, or it is never compiled. A file whose tests
//! need their own process (environment variables, working directory, re-running
//! the test program) stays directly under `tests/`.

mod blood_namespace_test;
mod brief_test;
mod bus_factor_test;
mod c_statement_macro_binding_test;
mod cache_invalidation_test;
mod callee_language_test;
mod caller_positions_test;
mod complete_ranking_cycle_test;
mod constructor_binding_test;
mod constructor_import_binding_test;
mod coupling_test;
mod dependencies_test;
mod drift_test;
mod edit_check_test;
mod export_target_test;
mod extensionless_python_test;
mod facade_impact_test;
mod feature_bundle_test;
mod git_history_clone_test;
mod git_history_integration_test;
mod git_history_rename_test;
mod git_history_signature_test;
mod git_history_unicode_test;
mod glob_import_test;
mod go_package_resolution_test;
mod go_receiver_binding_test;
mod handle_test;
mod header_language_test;
mod impact_test;
mod include_roots_test;
mod incremental_coupling_test;
mod index_test;
mod is_test_attribute_test;
mod java_boundaries_test;
mod js_directory_import_test;
mod js_load_modes_test;
mod js_package_imports_test;
mod js_path_alias_test;
mod js_private_method_test;
mod js_workspace_packages_test;
mod lazy_import_cycle_test;
mod path_import_cycle_test;
mod php_qualified_name_test;
mod python_import_binding_test;
mod resolver_test;
mod risk_test;
mod rust_alias_binding_test;
mod rust_depinfo_test;
mod rust_macro_binding_test;
mod rust_receiver_binding_test;
mod rust_resolution_test;
mod rust_workspace_resolution_test;
mod search_definition_test;
mod session_test;
mod signatures_test;
mod similar_test;
mod stat_cache_test;
mod test_commands_fix_test;
mod tests_commands_test;
mod visibility_gate_test;
mod work_control_test;
mod wrapped_name_test;
