use std::process::Command;
#[test]
fn one_original_space_winner_and_cli_budget() {
    let dir = std::env::temp_dir().join(format!("xepa-race-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let run = |n: &str, crossover: bool| {
        Command::new(env!("CARGO_BIN_EXE_xepa-solve"))
            .current_dir(&dir)
            .args([
                "test.mps",
                "--threads",
                n,
                "--algorithm",
                "both",
                "--solution-file",
                "out.sol",
            ])
            .args(crossover.then_some("--crossover"))
            .args(
                crossover
                    .then_some(["--basis-file", "out.bas"])
                    .into_iter()
                    .flatten(),
            )
            .output()
            .unwrap()
    };
    for (integer, expected) in [(false, 1.5), (true, 2.)] {
        let kind = if integer {
            " LI b x 0\n UI b x 4"
        } else {
            " UP b x 4"
        };
        std::fs::write(dir.join("test.mps"),format!("NAME PORT\nROWS\n N OBJ\n G R1\nCOLUMNS\n x OBJ 1 R1 2000\nRHS\n r R1 3000\nBOUNDS\n{kind}\nENDATA\n")).unwrap();
        assert!(!run("0", false).status.success());
        for n in ["1", "2", "4"] {
            let r = run(n, !integer && n == "2");
            let log = String::from_utf8_lossy(&r.stdout);
            assert!(r.status.success(), "{r:?}");
            assert_eq!(log.matches("Final:").count(), 1, "{log}");
            assert!(log.contains("Final: status=Optimal"), "{log}");
            if !integer && n == "2" {
                let basis = dir.join("out.bas");
                assert!(std::fs::metadata(&basis).unwrap().len() > 0);
                std::fs::remove_file(basis).unwrap();
            }
            let path = dir.join("out.sol");
            let x = std::fs::read_to_string(&path).unwrap();
            assert!(
                (x.trim().parse::<f64>().unwrap() - expected).abs() < 1e-6,
                "{log} {x}"
            );
            std::fs::remove_file(path).unwrap();
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
