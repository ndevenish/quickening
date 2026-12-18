//! Memory ceilings for rotation integration. Estimates include resident input,
//! scratch, outputs and allocator overhead, not just the live pixel arrays.
use std::path::Path;
use std::{env, fs};

pub fn parse_limit(s: &str) -> Result<u64, String> {
    let s = s.trim();
    let split = s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len());
    let (number, unit) = s.split_at(split);
    let invalid = || format!("invalid memory limit {s:?}, expected positive bytes or e.g. 2GiB");
    let factor = match unit.trim().to_ascii_lowercase().as_str() {
        "" | "b" => 1,
        "kb" => 1000,
        "mb" => 1_000_000,
        "gb" => 1_000_000_000,
        "tb" => 1_000_000_000_000,
        "kib" => 1 << 10,
        "mib" => 1 << 20,
        "gib" => 1 << 30,
        "tib" => 1 << 40,
        _ => return Err(invalid()),
    };
    number
        .parse::<u64>()
        .ok()
        .and_then(|n| n.checked_mul(factor))
        .filter(|n| *n > 0)
        .ok_or_else(invalid)
}

#[derive(Default, Debug)]
pub struct Budget {
    pub limits: Vec<(String, u64)>,
}

impl Budget {
    fn add(&mut self, label: impl Into<String>, bytes: u64) {
        self.limits.push((label.into(), bytes));
    }

    pub fn available(&self) -> Option<u64> {
        self.limits.iter().map(|(_, bytes)| *bytes).min()
    }

    /// Only consider alternatives with a measured runtime. Break ties by memory.
    pub fn select<'a>(&self, choices: &'a [Schedule]) -> Result<&'a Schedule, String> {
        let limit = self
            .available()
            .ok_or("cannot determine available memory, set QUICKEN_MEMORY_LIMIT")?;
        let floor = choices
            .iter()
            .map(|s| s.peak_bytes)
            .min()
            .ok_or("no measured rotation schedules")?;
        choices.iter()
            .filter(|s| s.peak_bytes <= limit)
            .min_by_key(|s| (s.elapsed, s.peak_bytes))
            .ok_or_else(|| format!(
                "rotation integration requires at least {floor} bytes, limit {limit} bytes ({:?})",
                self.limits
            ))
    }

    pub fn detect(requested: Option<&str>) -> Result<Self, String> {
        let mut out = Self::default();
        if let Some(limit) = requested {
            out.add("memory_limit", parse_limit(limit)?);
        }
        if let Some(limit) = env::var_os("QUICKEN_MEMORY_LIMIT") {
            out.add(
                "QUICKEN_MEMORY_LIMIT",
                parse_limit(limit.to_str().ok_or("QUICKEN_MEMORY_LIMIT is not UTF-8")?)
                    .map_err(|e| format!("QUICKEN_MEMORY_LIMIT: {e}"))?,
            );
        }
        if let Ok(info) = fs::read_to_string("/proc/meminfo")
            && let Some(kb) = info.lines().find_map(|line| {
                line.strip_prefix("MemAvailable:")?
                    .split_whitespace()
                    .next()?
                    .parse::<u64>()
                    .ok()
            })
        {
            out.add("MemAvailable (80%)", kb.saturating_mul(1024) / 5 * 4);
        }
        if let Ok(membership) = fs::read_to_string("/proc/self/cgroup") {
            out.cgroups(Path::new("/sys/fs/cgroup"), &membership);
        }
        if let Ok(value) = env::var("SLURM_MEM_PER_NODE") {
            out.scheduler("SLURM_MEM_PER_NODE", &value, 1)?;
        }
        if let Ok(value) = env::var("SLURM_MEM_PER_CPU") {
            let cpus = env::var("SLURM_CPUS_PER_TASK")
                .ok()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(1);
            out.scheduler("SLURM_MEM_PER_CPU", &value, cpus)?;
        }
        if let Some(path) = env::var_os("_CONDOR_JOB_AD") {
            let ad =
                fs::read_to_string(path).map_err(|e| format!("reading _CONDOR_JOB_AD: {e}"))?;
            for line in ad.lines() {
                if let Some((key, value)) = line.split_once('=')
                    && key.trim().eq_ignore_ascii_case("RequestMemory")
                {
                    out.scheduler("HTCondor RequestMemory", value.trim(), 1)?;
                }
            }
        }
        Ok(out)
    }

    fn scheduler(&mut self, key: &str, value: &str, cpus: u64) -> Result<(), String> {
        let bytes = value
            .parse::<u64>()
            .ok()
            .and_then(|n| n.checked_mul(1 << 20))
            .and_then(|n| n.checked_mul(cpus))
            .ok_or_else(|| format!("invalid {key} memory allocation {value:?}"))?;
        if bytes != 0 {
            self.add(key, bytes);
        }
        Ok(())
    }

    fn cgroups(&mut self, root: &Path, membership: &str) {
        for line in membership.lines() {
            let mut parts = line.splitn(3, ':');
            let (_, Some(controllers), Some(relative)) = (parts.next(), parts.next(), parts.next())
            else {
                continue;
            };
            let (mount, limit, usage) = if controllers.is_empty() {
                (root.to_owned(), "memory.max", "memory.current")
            } else if controllers.split(',').any(|s| s == "memory") {
                (
                    root.join("memory"),
                    "memory.limit_in_bytes",
                    "memory.usage_in_bytes",
                )
            } else {
                continue;
            };
            let leaf = mount.join(relative.trim_start_matches('/'));
            for dir in leaf.ancestors().take_while(|dir| dir.starts_with(&mount)) {
                let read = |file: &str| {
                    fs::read_to_string(dir.join(file))
                        .ok()?
                        .trim()
                        .parse::<u64>()
                        .ok()
                };
                if let Some(cap) = read(limit) {
                    let free = cap.saturating_sub(read(usage).unwrap_or(cap));
                    self.add(
                        format!("{} (80% of {cap} bytes less current use)", dir.display()),
                        free / 5 * 4,
                    );
                }
            }
        }
    }
}

#[derive(Debug)]
pub struct Schedule {
    pub name: &'static str,
    pub elapsed: std::time::Duration,
    pub peak_bytes: u64,
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn limits() {
        assert_eq!(parse_limit("2 GiB").unwrap(), 2 << 30);
        assert_eq!(parse_limit("2GB").unwrap(), 2_000_000_000);
        for invalid in ["", "-1", "0", "1.3", "1garbage", "18446744073709551615TiB"] {
            assert!(parse_limit(invalid).is_err());
        }
    }
    #[test]
    fn nested_limit_and_ranking() {
        let temp = env::temp_dir().join(format!("quicken-cgroup-{}", std::process::id()));
        fs::create_dir_all(temp.join("job/task")).unwrap();
        fs::write(temp.join("job/memory.max"), "1100").unwrap();
        fs::write(temp.join("job/memory.current"), "100").unwrap();
        fs::write(temp.join("job/task/memory.max"), "max").unwrap();
        let mut b = Budget::default();
        b.cgroups(&temp, "0::/job/task");
        fs::remove_dir_all(temp).unwrap();
        assert_eq!(b.available(), Some(800));
        let choice = |name, peak_bytes, ms| Schedule {
            name,
            peak_bytes,
            elapsed: std::time::Duration::from_millis(ms),
        };
        let options = [
            choice("A", 900, 1),
            choice("B", 800, 2),
            choice("C", 300, 2),
        ];
        assert_eq!(b.select(&options).unwrap().name, "C");
        b.add("environment", 299);
        assert!(b.select(&options).unwrap_err().contains("300 bytes"));
    }
}
