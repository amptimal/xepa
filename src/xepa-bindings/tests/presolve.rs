use std::process::Command;

#[test]
fn crossover_lifts_a_reduced_lp_to_original_columns() {
    let model = r#"NAME          BASIS
ROWS
 N  cost
 G  one
 G  two
 G  three
 G  copy
 L  cap
COLUMNS
 x cost 1 one 1
 x three 1 copy 2
 x cap 1
 y cost 2 one 1
 y two 1 copy 2
 z cost 3 two 1
 z three 1
RHS
 rhs one 4 two 5
 rhs three 3 copy 6
 rhs cap 8
BOUNDS
 UP b x 10
 UP b y 10
 UP b z 10
ENDATA
"#;
    let dir = std::env::temp_dir().join(format!("xepa-crossover-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    std::fs::write(dir.join("test.mps"), model).unwrap();
    let run = Command::new(env!("CARGO_BIN_EXE_xepa-solve"))
        .current_dir(&dir)
        .args([
            "test.mps",
            "--algorithm",
            "ipm",
            "--crossover",
            "--solution-file",
            "out.sol",
        ])
        .output()
        .unwrap();
    let solution = std::fs::read_to_string(dir.join("out.sol"));
    std::fs::remove_dir_all(dir).unwrap();
    let log = format!(
        "{}{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(
        run.status.success() && log.contains("Final: status=Optimal"),
        "{log}"
    );
    assert!(
        log.contains("5 cons -> 3 vars, 3 cons") && log.contains("Crossover seed"),
        "{log}"
    );
    let x: Vec<f64> = solution
        .unwrap()
        .split_whitespace()
        .map(|v| v.parse().unwrap())
        .collect();
    assert_eq!(x.len(), 3);
    let (x, y, z) = (x[0], x[1], x[2]);
    assert!((x + 2. * y + 3. * z - 13.).abs() < 1e-7);
    assert!(x + y >= 4. - 1e-7 && y + z >= 5. - 1e-7 && x + z >= 3. - 1e-7 && x <= 8. + 1e-7);
}

#[test]
fn direct_simplex_exports_original_basis_after_row_and_column_removal() {
    let dir = std::env::temp_dir().join(format!("xepa-direct-lift-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let model = "NAME reduced\nROWS\n N cost\n E link\n G demand\n G duplicate\nCOLUMNS\n x cost 1 link 1\n x demand 1 duplicate 2\n y cost 3 link 1\n z cost 2 demand 1\n z duplicate 2\nRHS\n r link 3 demand 4\n r duplicate 8\nBOUNDS\n UP b x 2\n UP b y 5\n UP b z 5\nENDATA\n";
    std::fs::write(dir.join("model.mps"), model).unwrap();
    let run = Command::new(env!("CARGO_BIN_EXE_xepa-solve"))
        .current_dir(&dir)
        .args([
            "model.mps",
            "--algorithm",
            "simplex",
            "--solution-file",
            "sol",
            "--basis-file",
            "basis",
        ])
        .output()
        .unwrap();
    let basis = std::fs::read(dir.join("basis"));
    let solution = std::fs::read_to_string(dir.join("sol"));
    std::fs::remove_dir_all(dir).unwrap();
    let text = String::from_utf8_lossy(&run.stdout);
    assert!(
        run.status.success()
            && text.contains("Presolve:")
            && text.contains("Final: status=Optimal")
            && !text.contains("Retried original LP"),
        "{text} {}",
        String::from_utf8_lossy(&run.stderr)
    );
    let basis = basis.unwrap();
    let statuses = basis.strip_prefix(b"XEPA_BASIS_V1 3 3\n").unwrap();
    assert_eq!(statuses.len(), 6);
    assert_eq!(statuses.iter().filter(|&&s| s == 1).count(), 3);
    let x: Vec<f64> = solution
        .unwrap()
        .split_whitespace()
        .map(|v| v.parse().unwrap())
        .collect();
    assert_eq!(x, vec![2., 1., 2.]);
}
