//! Single- and multi-axis goniometers (dxtbx `Goniometer`, `MultiAxisGoniometer`).

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::geometry::{IDENTITY, Mat3, Vec3, axis_angle, mat_mul};

/// The multi-axis description, as Nexus imports produce.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiAxis {
    /// Axes from the crystal towards the goniometer base.
    pub axes: Vec<Vec3>,
    /// Axis angles in degrees.
    pub angles: Vec<f64>,
    pub names: Vec<String>,
    pub scan_axis: usize,
}

/// A goniometer. For the multi-axis form the single-axis fields are derived exactly as
/// dxtbx `MultiAxisGoniometer::init` does.
#[derive(Debug, Clone, PartialEq)]
pub struct Goniometer {
    pub rotation_axis: Vec3,
    pub fixed_rotation: Mat3,
    pub setting_rotation: Mat3,
    pub multi_axis: Option<MultiAxis>,
    pub setting_rotation_at_scan_points: Vec<Mat3>,
}

impl Goniometer {
    pub fn single_axis(rotation_axis: Vec3) -> Self {
        Goniometer {
            rotation_axis,
            fixed_rotation: IDENTITY,
            setting_rotation: IDENTITY,
            setting_rotation_at_scan_points: Vec::new(),
            multi_axis: None,
        }
    }

    pub fn multi_axis(m: MultiAxis) -> Result<Self, String> {
        if m.axes.is_empty() || m.scan_axis >= m.axes.len() || m.angles.len() != m.axes.len() {
            return Err("inconsistent multi-axis goniometer".into());
        }
        let mut fixed = IDENTITY;
        for i in 0..m.scan_axis {
            fixed = mat_mul(axis_angle(m.axes[i], m.angles[i]), fixed);
        }
        let mut setting = IDENTITY;
        for i in m.scan_axis + 1..m.axes.len() {
            setting = mat_mul(axis_angle(m.axes[i], m.angles[i]), setting);
        }
        Ok(Goniometer {
            rotation_axis: m.axes[m.scan_axis],
            fixed_rotation: fixed,
            setting_rotation: setting,
            multi_axis: Some(m),
            setting_rotation_at_scan_points: Vec::new(),
        })
    }
}

#[derive(Serialize, Deserialize)]
struct Single {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    setting_rotation_at_scan_points: Vec<Mat3>,
    rotation_axis: Vec3,
    fixed_rotation: Mat3,
    setting_rotation: Mat3,
}

#[derive(Serialize, Deserialize)]
struct Multi {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    setting_rotation_at_scan_points: Vec<Mat3>,
    axes: Vec<Vec3>,
    angles: Vec<f64>,
    names: Vec<String>,
    scan_axis: usize,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Either {
    Multi(Multi),
    Single(Single),
}

impl Serialize for Goniometer {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match &self.multi_axis {
            Some(m) => Multi {
                setting_rotation_at_scan_points: self.setting_rotation_at_scan_points.clone(),
                axes: m.axes.clone(),
                angles: m.angles.clone(),
                names: m.names.clone(),
                scan_axis: m.scan_axis,
            }
            .serialize(s),
            None => Single {
                setting_rotation_at_scan_points: self.setting_rotation_at_scan_points.clone(),
                rotation_axis: self.rotation_axis,
                fixed_rotation: self.fixed_rotation,
                setting_rotation: self.setting_rotation,
            }
            .serialize(s),
        }
    }
}

impl<'de> Deserialize<'de> for Goniometer {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        match Either::deserialize(d)? {
            Either::Multi(m) => Goniometer::multi_axis(MultiAxis {
                axes: m.axes,
                angles: m.angles,
                names: m.names,
                scan_axis: m.scan_axis,
            })
            .map(|mut g| {
                g.setting_rotation_at_scan_points = m.setting_rotation_at_scan_points;
                g
            })
            .map_err(serde::de::Error::custom),
            Either::Single(s) => Ok(Goniometer {
                rotation_axis: s.rotation_axis,
                fixed_rotation: s.fixed_rotation,
                setting_rotation: s.setting_rotation,
                multi_axis: None,
                setting_rotation_at_scan_points: s.setting_rotation_at_scan_points,
            }),
        }
    }
}
