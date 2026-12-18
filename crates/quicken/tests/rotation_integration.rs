//! Verify rotation preflight without a DIALS installation or detector images.
use quicken_reflection::{
    refl,
    table::{Column, ReflectionTable, Shoebox},
};
use std::process::Command;

#[test]
fn rotation_preflight() {
    let dir = std::env::temp_dir().join(dx2rs::identifier::new());
    std::fs::create_dir(&dir).unwrap();
    let path = dir.join("refined.refl");
    let mut table = ReflectionTable::new();
    table.insert("id", Column::Int(vec![0])).unwrap();
    refl::write(&path, &[table.clone()]).unwrap();
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_quicken"));
    cmd.current_dir(&dir)
        .arg("integrate")
        .arg(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../dx2rs/tests/data/thaumatin_rotation.expt"
        ))
        .arg("refined.refl")
        .arg("memory_limit=1GiB")
        .env_remove("SLURM_MEM_PER_NODE")
        .env_remove("SLURM_MEM_PER_CPU")
        .env_remove("_CONDOR_JOB_AD")
        .env("QUICKEN_MEMORY_LIMIT", "4MiB");
    let refuse = |cmd: &mut Command| {
        let result = cmd.output().unwrap();
        assert!(!result.status.success());
        assert!(!dir.join("integrated.refl").exists());
        String::from_utf8([result.stdout, result.stderr].concat()).unwrap()
    };
    assert!(refuse(&mut cmd).contains("output.shoeboxes=True"));
    table
        .insert(
            "shoebox",
            Column::Shoebox(vec![Shoebox {
                panel: 0,
                bbox: [0, 1, 0, 1, 0, 1],
                data: vec![1.],
                background: vec![0.],
                mask: vec![1],
            }]),
        )
        .unwrap();
    refl::write(&path, &[table]).unwrap();
    let log = refuse(&mut cmd);
    assert!(
        log.contains("QUICKEN_MEMORY_LIMIT: 4194304 (binding)"),
        "{log}"
    );
    assert!(log.contains("memory_limit: 1073741824"), "{log}");
    assert!(log.contains("rotation needs at least"), "{log}");
    cmd.env("SLURM_MEM_PER_CPU", "1")
        .env("SLURM_CPUS_PER_TASK", "2");
    assert!(refuse(&mut cmd).contains("SLURM_MEM_PER_CPU: 2097152 (binding)"));
    std::fs::write(dir.join("job.ad"), "RequestMemory = 1\n").unwrap();
    cmd.env("_CONDOR_JOB_AD", dir.join("job.ad"));
    assert!(refuse(&mut cmd).contains("HTCondor RequestMemory: 1048576 (binding)"));
    cmd.env("QUICKEN_MEMORY_LIMIT", "typo");
    assert!(refuse(&mut cmd).contains("invalid memory limit"));
    std::fs::remove_dir_all(dir).unwrap();
}
