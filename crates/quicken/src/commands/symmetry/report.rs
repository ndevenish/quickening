//! Format basis operators and the human-readable symmetry report.
use super::*;
use std::fmt::Write;

pub(super) fn triplet(cb: Operator, rotation: bool) -> String {
    let r = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            if rotation {
                cb[3 * j + i]
            } else {
                cb[3 * i + j]
            }
        })
    });
    let s = quicken_index::symmetry::Op { r, t: [0; 3] }.triplet();
    if rotation {
        s
    } else {
        s.replace('x', "a").replace('y', "b").replace('z', "c")
    }
}

pub(super) fn html(report: &Value) -> String {
    // Labels are generated internally from the frozen group tables.
    let mut page=String::from("<!doctype html><meta charset=utf-8><title>Rotation symmetry</title>
<style>body{font:16px system-ui;max-width:60em;margin:3em auto;color:#142e42}table{border-collapse:collapse;width:100%}td,th{text-align:right;padding:.4em;border-bottom:1px solid #d4e2ea}th:first-child,td:first-child{text-align:left}th{background:#eaf2f6}</style>");
    write!(
        page,
        "<h1>Rotation symmetry</h1><p>Selected Hall symbol <b>{}</b></p>",
        report["space_group_hall_symbol"].as_str().unwrap()
    )
    .unwrap();
    if let Some(d) = report["d_min"].as_f64().filter(|&d| d > 0.) {
        write!(page, "<p>Analysis limit {d:.3} Å</p>").unwrap();
    }
    for (title, key, fields) in [
        (
            "Laue groups",
            "subgroup_scores",
            &[
                "patterson_group",
                "cb_op",
                "likelihood",
                "confidence",
                "max_angular_difference",
            ][..],
        ),
        (
            "Symmetry elements",
            "sym_op_scores",
            &["operator", "n_ref", "cc", "z_cc", "likelihood"],
        ),
        (
            "Screw axes",
            "screw_axes",
            &["axes", "repeat", "present", "absent", "score"],
        ),
        ("Space groups", "space_groups", &["hall", "score"]),
    ] {
        let Some(rows) = report[key].as_array() else {
            continue;
        };
        write!(page, "<h2>{title}</h2><table><tr>").unwrap();
        for field in fields {
            write!(page, "<th>{}</th>", field.replace('_', " ")).unwrap();
        }
        page.push_str("</tr>");
        for row in rows {
            page.push_str("<tr>");
            for &field in fields {
                let value = &row[field];
                let text = if let Some(s) = value.as_str() {
                    s.into()
                } else if value.is_f64() {
                    format!("{:.5}", value.as_f64().unwrap())
                } else {
                    value.to_string()
                };
                write!(page, "<td>{text}</td>").unwrap();
            }
            page.push_str("</tr>");
        }
        page.push_str("</table>");
    }
    page
}
