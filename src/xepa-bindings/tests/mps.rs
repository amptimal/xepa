//! End-to-end answers for small files, independent of the internal model reader.
use std::process::{Command, Output};

fn run(file: &str, options: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_xepa-solve"))
        .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/mps"))
        .arg(file)
        .args(options)
        .output()
        .unwrap()
}

#[test]
fn signed_equality_ranges_and_selected_objective() {
    for (file, expected) in [
        ("range-pos.mps", -8.),
        ("range-neg.mps", 2.),
        ("objname.mps", -5.),
        ("objective-cancellation.mps", 1.),
    ] {
        let output = run(file, &[]);
        let log = String::from_utf8(output.stdout).unwrap();
        assert!(output.status.success(), "{file}: {:?}", output.stderr);
        let value = log
            .lines()
            .find_map(|line| line.strip_prefix("Final: status=Optimal obj="))
            .unwrap_or_else(|| panic!("{file}: {log}"))
            .split_whitespace()
            .next()
            .unwrap();
        assert_eq!(value.parse::<f64>().unwrap(), expected, "{file}");
    }
}

#[test]
fn reject_incomplete_or_nonfinite_input() {
    for (file, reason) in [("truncated.mps", "ENDATA"), ("nonfinite.mps", "NaN")] {
        let output = run(file, &[]);
        assert!(!output.status.success());
        assert!(String::from_utf8_lossy(&output.stderr).contains(reason));
        assert!(!String::from_utf8_lossy(&output.stdout).contains("Optimal"));
    }
}

#[test]
fn lock_never_substitutes_a_fractional_endpoint() {
    for algorithm in ["simplex", "ipm", "pdlp"] {
        let output = run(
            "lock.mps",
            &["--algorithm", algorithm, "--integer-handling", "lock"],
        );
        assert!(output.status.success());
        assert!(String::from_utf8_lossy(&output.stdout).contains("Final: status=Infeasible"));
    }
    assert!(
        !run("lock.mps", &["--integer-handling", "lok"])
            .status
            .success()
    );
}

#[test]
fn reject_extra_or_partial_column_pairs_before_solving() {
    for file in ["extra.mps", "trailing.mps"] {
        let output = run(file, &[]);
        assert!(!output.status.success(), "{file}");
        assert!(String::from_utf8_lossy(&output.stderr).contains("COLUMNS"));
        assert!(!String::from_utf8_lossy(&output.stdout).contains("Optimal"));
    }
}

#[test]
fn pdlp_checks_the_original_row_and_objective() {
    let options = ["--algorithm", "pdlp", "--time-limit", "1"];
    let output = run("row-cancellation.mps", &options);
    assert!(output.status.success());
    assert!(String::from_utf8_lossy(&output.stdout).contains("Status: PrimalInfeasible"));
    let output = run("objective-cancellation.mps", &options);
    assert!(output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stdout)
            .contains("Final: status=Optimal obj=1.000000000000000e0")
    );
}

fn terminal(output: &Output) -> &str {
    let log = std::str::from_utf8(&output.stdout).unwrap();
    let mut lines = log.lines().filter(|s| s.starts_with("Final: "));
    let line = lines.next().expect("missing final status");
    assert!(lines.next().is_none(), "{log}");
    line
}

#[test]
fn fresh_outputs_only_even_on_timeout_or_infeasibility() {
    let dir = tempfile::tempdir().unwrap();
    let x = dir.path().join("solution");
    let b = dir.path().join("basis");
    let paths = [
        "--solution-file",
        x.to_str().unwrap(),
        "--basis-file",
        b.to_str().unwrap(),
    ];
    let timeout = [&paths[..], &["--time-limit", "0"]].concat();
    let expired = run("range-pos.mps", &timeout);
    assert!(expired.status.success());
    assert!(terminal(&expired).contains("status=TimeLimit"));
    assert!(terminal(&expired).ends_with("point_file=false basis_file=false"));
    let infeasible = run("lock.mps", &paths[..2]);
    assert!(infeasible.status.success());
    assert!(terminal(&infeasible).contains("status=Infeasible"));
    assert!(terminal(&infeasible).ends_with("point_file=false basis_file=false"));
    assert!(!x.exists() && !b.exists());
    let duplicate = run("range-pos.mps", &[paths[0], paths[1], paths[2], paths[1]]);
    assert!(!duplicate.status.success());
    assert!(!x.exists());

    let good = run(
        "range-pos.mps",
        &[&paths[..], &["--algorithm", "simplex"]].concat(),
    );
    assert!(good.status.success());
    assert!(terminal(&good).ends_with("point_file=true basis_file=true"));
    let basis = std::fs::read(&b).unwrap();
    for stale in [
        run("lock.mps", &paths[..2]),
        run("range-pos.mps", &timeout),
        run("range-pos.mps", &paths[2..]),
    ] {
        assert!(!stale.status.success());
        assert!(terminal(&stale).contains("status=Error"));
        assert!(String::from_utf8_lossy(&stale.stderr).contains("already exists"));
    }
    assert_eq!(
        std::fs::read_to_string(x)
            .unwrap()
            .trim()
            .parse::<f64>()
            .unwrap(),
        8.
    );
    assert_eq!(std::fs::read(b).unwrap(), basis);
}

#[test]
fn encoded_input_has_an_explicit_diagnostic() {
    let dir = tempfile::tempdir().unwrap();
    let f = dir.path().join("encoded.mps");
    std::fs::write(&f, "NAME encoded\n* comment\n 3 4 6 8\n").unwrap();
    let output = run(f.to_str().unwrap(), &[]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("unsupported EMPS"));
    assert!(terminal(&output).contains("status=Error"));
}
