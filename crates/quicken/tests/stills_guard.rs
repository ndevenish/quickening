//! External fixtures and setup in docs/quicken-integrate-rotation-plan.md.
#[test]
#[ignore = "needs DIALS, CuNiR and Albion"]
fn stills_guard() {
    assert!(
        std::process::Command::new("python")
            .args([
                "../../tools/rotation/stills.py",
                env!("CARGO_BIN_EXE_quicken"),
                "../../tools/rotation/stills.json",
            ])
            .status()
            .unwrap()
            .success()
    );
}
