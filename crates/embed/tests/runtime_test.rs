#![cfg(target_os = "linux")]

use std::collections::BTreeMap;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

use codesage_embed::model::{init_for_main, init_ort_dylib, ort_environment, ort_runtime_dylib};

const CHILD: &str = "CODESAGE_TEST_RUNTIME_CHILD";
const RUNTIME: &str = "CODESAGE_TEST_RUNTIME_PATH";
const PRELOAD: &str = "CODESAGE_TEST_PRELOAD_ORT";
const REPLACEMENT: &str = "CODESAGE_TEST_REPLACEMENT_ORT";
const BACKUP_HARDLINK: &str = "CODESAGE_TEST_BACKUP_ORT";

fn required_native_runtime() -> PathBuf {
    let runtime = std::env::var_os("CODESAGE_TEST_ORT_DYLIB")
        .expect("set CODESAGE_TEST_ORT_DYLIB to a compatible ONNX Runtime shared library");
    std::fs::canonicalize(runtime).unwrap()
}

fn check_child(loadable: bool) {
    let expected = PathBuf::from(std::env::var_os(RUNTIME).unwrap());
    let before: BTreeMap<_, _> = std::env::vars_os().collect();
    // These public fallbacks must remain safe when the caller already has threads.
    std::thread::spawn(move || {
        assert_eq!(ort_runtime_dylib().unwrap(), Some(expected.clone()));
        if loadable {
            init_ort_dylib().unwrap();
            // Exercise the actual native API, not just path selection or dlopen.
            ort::session::Session::builder(&ort_environment().unwrap()).unwrap();
        } else {
            let error = init_ort_dylib().unwrap_err();
            assert!(format!("{error:#}").contains(expected.to_str().unwrap()));
        }
        init_for_main();
        assert_eq!(ort_runtime_dylib().unwrap(), Some(expected));
        assert_eq!(std::env::vars_os().collect::<BTreeMap<_, _>>(), before);
    })
    .join()
    .unwrap();
}

fn run_children(test: &str, native_runtime: Option<&Path>) {
    let fixture = tempfile::tempdir().unwrap();
    let site = fixture.path().join("site-packages");
    let capi = site.join("onnxruntime/capi");
    let nvidia = site.join("nvidia/cuda_runtime/lib");
    let bin = fixture.path().join("bin");
    std::fs::create_dir_all(&capi).unwrap();
    std::fs::create_dir_all(&nvidia).unwrap();
    std::fs::create_dir_all(&bin).unwrap();
    std::fs::write(nvidia.join("libcudart.so.12"), b"discovery fixture").unwrap();
    let discovered = capi.join("libonnxruntime.so.1.24.0");
    if let Some(runtime) = native_runtime {
        std::os::unix::fs::symlink(runtime, &discovered).unwrap();
    } else {
        std::fs::write(
            &discovered,
            b"invalid runtime: loading must report an error",
        )
        .unwrap();
    }
    let python = bin.join("python3");
    std::fs::write(
        &python,
        "#!/bin/sh\nprintf '%s\\n' \"$CODESAGE_TEST_SITE_PACKAGES\"\n",
    )
    .unwrap();
    std::fs::set_permissions(&python, std::fs::Permissions::from_mode(0o755)).unwrap();

    for configured in [
        Some(discovered.as_os_str()),
        Some(std::ffi::OsStr::new("")),
        None,
    ] {
        let mut command = Command::new(std::env::current_exe().unwrap());
        command.args(["--exact", test, "--nocapture"]);
        if native_runtime.is_some() {
            command.arg("--ignored");
        }
        command
            .env(CHILD, "1")
            .env(RUNTIME, &discovered)
            .env("PATH", &bin)
            .env("CODESAGE_TEST_SITE_PACKAGES", &site)
            .env("CODESAGE_NVIDIA_LIBS", site.join("nvidia"))
            .env(
                "LD_LIBRARY_PATH",
                fixture.path().join("unchanged-loader-path"),
            );
        if let Some(path) = configured {
            command.env("ORT_DYLIB_PATH", path);
        } else {
            command.env_remove("ORT_DYLIB_PATH");
        }
        let output = command.output().unwrap();
        assert!(
            output.status.success(),
            "configured={configured:?}: {}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

#[test]
fn runtime_fallback_preserves_environment_and_reports_load_errors() {
    if std::env::var_os(CHILD).is_some() {
        check_child(false);
        return;
    }
    run_children(
        "runtime_fallback_preserves_environment_and_reports_load_errors",
        None,
    );
}

#[test]
#[ignore = "requires CODESAGE_TEST_ORT_DYLIB pointing to ONNX Runtime >= 1.24"]
fn explicit_and_discovered_runtimes_load_without_environment_writes() {
    if std::env::var_os(CHILD).is_some() {
        check_child(true);
        return;
    }
    let runtime = required_native_runtime();
    run_children(
        "explicit_and_discovered_runtimes_load_without_environment_writes",
        Some(&runtime),
    );
}

#[test]
#[ignore = "requires CODESAGE_TEST_ORT_DYLIB pointing to ONNX Runtime >= 1.24"]
fn relative_ort_dylib_prefers_executable_directory_over_cwd() {
    if let Some(mode) = std::env::var_os(CHILD) {
        match mode.to_string_lossy().as_ref() {
            "exe_wins" | "cwd_explicit_relative" => {
                let expected = PathBuf::from(std::env::var_os(RUNTIME).unwrap());
                assert_eq!(ort_runtime_dylib().unwrap(), Some(expected));
                init_ort_dylib().unwrap();
                ort::session::Session::builder(&ort_environment().unwrap()).unwrap();
            }
            "bare_soname_refuses_cwd" => {
                let runtime_err = ort_runtime_dylib()
                    .expect_err("bare soname missing from exe_dir must not resolve cwd file");
                assert!(
                    format!("{runtime_err:#}").contains("bare soname"),
                    "{runtime_err:#}"
                );
                let init_err = init_ort_dylib()
                    .expect_err("bare soname missing from exe_dir must fail closed");
                assert!(
                    format!("{init_err:#}").contains("bare soname"),
                    "{init_err:#}"
                );
            }
            other => panic!("unexpected child mode: {other}"),
        }
        return;
    }
    let runtime = required_native_runtime();
    let fixture = tempfile::tempdir().unwrap();
    let exe_dir = fixture.path().join("exe_dir");
    let cwd_dir = fixture.path().join("cwd_dir");
    std::fs::create_dir_all(&exe_dir).unwrap();
    std::fs::create_dir_all(&cwd_dir).unwrap();

    let copied_exe = exe_dir.join("runtime_test_bin");
    std::fs::copy(std::env::current_exe().unwrap(), &copied_exe).unwrap();
    std::fs::set_permissions(&copied_exe, std::fs::Permissions::from_mode(0o755)).unwrap();

    let exe_ort = exe_dir.join("rel_ort.so");
    std::os::unix::fs::symlink(&runtime, &exe_ort).unwrap();
    // Place an invalid library under cwd with the same relative name to prove
    // executable-relative precedence matches ort::load_dynamic.
    std::fs::write(cwd_dir.join("rel_ort.so"), b"invalid cwd library").unwrap();
    // Also place a valid library ONLY under cwd to verify explicit `./cwd_only.so`
    // resolves cwd while a bare soname `cwd_only.so` refuses cwd.
    let cwd_only = cwd_dir.join("cwd_only.so");
    std::os::unix::fs::symlink(&runtime, &cwd_only).unwrap();

    for (mode, dylib_env, expected) in [
        (
            "exe_wins",
            "./rel_ort.so",
            Some(exe_dir.join("./rel_ort.so")),
        ),
        ("exe_wins", "rel_ort.so", Some(exe_ort.clone())),
        (
            "cwd_explicit_relative",
            "./cwd_only.so",
            Some(cwd_dir.join("./cwd_only.so")),
        ),
        ("bare_soname_refuses_cwd", "cwd_only.so", None),
    ] {
        let mut cmd = Command::new(&copied_exe);
        cmd.current_dir(&cwd_dir)
            .args([
                "--exact",
                "relative_ort_dylib_prefers_executable_directory_over_cwd",
                "--ignored",
                "--nocapture",
            ])
            .env(CHILD, mode)
            .env("ORT_DYLIB_PATH", dylib_env);
        if let Some(exp) = expected {
            cmd.env(RUNTIME, exp);
        }
        let output = cmd.output().unwrap();
        assert!(
            output.status.success(),
            "mode={mode} ORT_DYLIB_PATH={dylib_env:?} child failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

#[test]
#[ignore = "requires CODESAGE_TEST_ORT_DYLIB pointing to ONNX Runtime >= 1.24"]
fn already_resident_different_ort_library_is_rejected_and_poisons_tracker() {
    if let Some(mode) = std::env::var_os(CHILD) {
        let preload = PathBuf::from(std::env::var_os(PRELOAD).unwrap());
        drop(ort::init_from(&preload).unwrap());
        match mode.to_string_lossy().as_ref() {
            "different_path" => {
                let first_err = init_ort_dylib()
                    .expect_err("init_ort_dylib must reject an already-resident different library");
                assert!(
                    format!("{first_err:#}").contains("failed resident verification"),
                    "{first_err:#}"
                );
                let second_err = init_ort_dylib()
                    .expect_err("tracker must stay permanently poisoned after resident mismatch");
                assert!(
                    format!("{second_err:#}").contains("failed resident verification"),
                    "{second_err:#}"
                );
            }
            "replaced_at_configured_path" => {
                let replacement = PathBuf::from(std::env::var_os(REPLACEMENT).unwrap());
                std::fs::rename(&replacement, &preload).unwrap();
                let err = init_ort_dylib().expect_err(
                    "preflight must reject a runtime replaced at the configured path before init",
                );
                assert!(
                    format!("{err:#}").contains("different inode"),
                    "expected Linux preflight rejection for replaced preloaded path, got: {err:#}"
                );
            }
            "same_path_preloaded" => {
                let err = init_ort_dylib().expect_err(
                    "preflight must reject a runtime already mapped before CodeSage observed load-time identity",
                );
                assert!(
                    format!("{err:#}")
                        .contains("already mapped in /proc/self/maps before initialization"),
                    "expected Linux preflight rejection for preloaded same path, got: {err:#}"
                );
                let retry_err = init_ort_dylib()
                    .expect_err("preloaded runtime at configured path must stay rejected on retry");
                assert!(
                    format!("{retry_err:#}")
                        .contains("already mapped in /proc/self/maps before initialization"),
                    "{retry_err:#}"
                );
                let env_err = ort_environment().expect_err(
                    "ort_environment must reject a runtime already mapped before initialization",
                );
                assert!(
                    format!("{env_err:#}")
                        .contains("already mapped in /proc/self/maps before initialization"),
                    "{env_err:#}"
                );
            }
            other => panic!("unexpected mode: {other}"),
        }
        return;
    }
    let runtime = required_native_runtime();
    for mode in [
        "different_path",
        "replaced_at_configured_path",
        "same_path_preloaded",
    ] {
        let fixture = tempfile::tempdir().unwrap();
        let ort_a = fixture.path().join("ort_a.so");
        let ort_b = fixture.path().join("ort_b.so");
        std::fs::copy(&runtime, &ort_a).unwrap();
        std::fs::copy(&runtime, &ort_b).unwrap();

        let mut cmd = Command::new(std::env::current_exe().unwrap());
        cmd.args([
            "--exact",
            "already_resident_different_ort_library_is_rejected_and_poisons_tracker",
            "--ignored",
            "--nocapture",
        ])
        .env(CHILD, mode)
        .env(PRELOAD, &ort_a);
        if mode == "different_path" {
            cmd.env("ORT_DYLIB_PATH", &ort_b);
        } else if mode == "same_path_preloaded" {
            cmd.env("ORT_DYLIB_PATH", &ort_a);
        } else {
            cmd.env("ORT_DYLIB_PATH", &ort_a).env(REPLACEMENT, &ort_b);
        }
        let output = cmd.output().unwrap();
        assert!(
            output.status.success(),
            "mode={mode} child failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

#[test]
#[ignore = "requires CODESAGE_TEST_ORT_DYLIB pointing to ONNX Runtime >= 1.24"]
fn replaced_or_deleted_resident_ort_mapping_is_rejected_permanently() {
    if let Some(mode) = std::env::var_os(CHILD) {
        let live = PathBuf::from(std::env::var_os(RUNTIME).unwrap());
        init_ort_dylib().unwrap();
        ort::session::Session::builder(&ort_environment().unwrap()).unwrap();
        match mode.to_string_lossy().as_ref() {
            "replace" => {
                let replacement = PathBuf::from(std::env::var_os(REPLACEMENT).unwrap());
                std::fs::rename(&replacement, &live).unwrap();
                let err = init_ort_dylib()
                    .expect_err("byte-identical inode replacement must be rejected");
                assert!(format!("{err:#}").contains("changed inode"), "{err:#}");
                let retry_err = init_ort_dylib()
                    .expect_err("tracker must stay permanently poisoned after replacement");
                assert!(
                    format!("{retry_err:#}").contains("failed resident verification"),
                    "{retry_err:#}"
                );
            }
            "relink_deleted_vma" => {
                // Unlinking the mapped dentry and immediately hard-linking the same inode back
                // keeps identical bytes and (dev, ino) at the path while the mapped VMA dentry
                // in /proc/self/maps becomes "(deleted)".
                let backup = PathBuf::from(std::env::var_os(BACKUP_HARDLINK).unwrap());
                std::fs::remove_file(&live).unwrap();
                std::fs::hard_link(&backup, &live).unwrap();
                let err = init_ort_dylib().expect_err(
                    "unlinked/deleted resident VMA must be rejected via /proc/self/maps",
                );
                assert!(format!("{err:#}").contains("unlinked on disk"), "{err:#}");
                let retry_err = init_ort_dylib().expect_err(
                    "tracker must stay permanently poisoned after deleted-VMA detection",
                );
                assert!(
                    format!("{retry_err:#}").contains("failed resident verification"),
                    "{retry_err:#}"
                );
            }
            "symlink_restore_sticky_poison" => {
                // Unlinking and restoring a symlink alias keeps the mapped target dentry
                // linked (never "(deleted)" in /proc/self/maps) with identical bytes and
                // inode. Both init_ort_dylib() and ort_environment() must still fail on
                // retry solely because the tracker stays permanently poisoned.
                let target = PathBuf::from(std::env::var_os(BACKUP_HARDLINK).unwrap());
                std::fs::remove_file(&live).unwrap();
                let err = init_ort_dylib()
                    .expect_err("removing configured runtime symlink must fail verification");
                assert!(
                    format!("{err:#}").contains("failed resident verification"),
                    "{err:#}"
                );
                std::os::unix::fs::symlink(&target, &live).unwrap();
                let retry_err = init_ort_dylib()
                    .expect_err("restoring runtime symlink must not unpoison tracker");
                assert!(
                    format!("{retry_err:#}").contains("failed resident verification"),
                    "{retry_err:#}"
                );
                let env_err = ort_environment()
                    .expect_err("ort_environment must enforce recorded poison even after env init");
                assert!(
                    format!("{env_err:#}").contains("failed resident verification"),
                    "{env_err:#}"
                );
            }
            other => panic!("unexpected child mode: {other}"),
        }
        return;
    }

    let runtime = required_native_runtime();
    for mode in [
        "replace",
        "relink_deleted_vma",
        "symlink_restore_sticky_poison",
    ] {
        let fixture = tempfile::tempdir().unwrap();
        let live = fixture.path().join("ort_live.so");
        let replacement = fixture.path().join("ort_replacement.so");
        let backup = fixture.path().join("ort_backup.so");
        if mode == "symlink_restore_sticky_poison" {
            std::fs::copy(&runtime, &backup).unwrap();
            std::os::unix::fs::symlink(&backup, &live).unwrap();
        } else {
            std::fs::copy(&runtime, &live).unwrap();
            std::fs::copy(&runtime, &replacement).unwrap();
            std::fs::hard_link(&live, &backup).unwrap();
        }

        let output = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "replaced_or_deleted_resident_ort_mapping_is_rejected_permanently",
                "--ignored",
                "--nocapture",
            ])
            .env(CHILD, mode)
            .env(RUNTIME, &live)
            .env(REPLACEMENT, &replacement)
            .env(BACKUP_HARDLINK, &backup)
            .env("ORT_DYLIB_PATH", &live)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "mode={mode} child failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}
