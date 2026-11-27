//! The records of `screen`'s `output.overlays` (JSON Lines, docs/spotfinding.md §4).
//! Its JSON Schema ([`crate::schemas`]), of one line, is generated from these types.

use schemars::JsonSchema;
use serde::Serialize;

pub const SCHEMA_ID: &str = crate::schemas::schema_id!("screen", "overlays", "1");

/// What `dataset` records say about coordinates.
pub const COORDINATES: &str = "pixels (fast, slow), pixel i spanning [i, i+1); \
                               bbox [x0, x1, y0, y1] with exclusive upper bounds";

/// A point (fast, slow), px, rounded to 0.01 px.
pub type Point = [f64; 2];

/// One line of `quicken screen output.overlays` (JSON Lines): what `output.images`
/// draws, for another viewer. A `dataset` record comes before each input file's
/// `frame` records. Coordinates are full-resolution pixels (fast, slow), pixel i
/// spanning [i, i+1). New fields may be added without a version bump.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
#[schemars(title = "quicken screen output.overlays record")]
pub enum Record {
    Dataset(Dataset),
    Frame(Frame),
}

/// Before each input file's frames.
#[derive(Debug, Clone, Serialize, JsonSchema)]
pub struct Dataset {
    /// The `$id` of the overlay records' JSON Schema.
    #[serde(rename = "$schema")]
    #[schemars(extend("const" = SCHEMA_ID))]
    pub schema: &'static str,
    /// The data file.
    pub source: String,
    /// The input's 1-based position on the command line; only with several inputs.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file: Option<u32>,
    #[schemars(extend("const" = COORDINATES))]
    pub coordinates: &'static str,
    /// (fast, slow) pixels.
    pub image_size: [usize; 2],
    /// The header beam centre.
    pub beam_centre: Option<Point>,
    pub resolution_rings: Vec<ResolutionRing>,
}

/// Where the detector sees resolution `d`.
#[derive(Debug, Clone, Serialize, JsonSchema)]
pub struct ResolutionRing {
    /// Å.
    pub d: f64,
    /// A closed polyline: the last point joins the first.
    pub points: Vec<Point>,
}

/// One frame, in image order.
#[derive(Debug, Clone, Serialize, JsonSchema)]
pub struct Frame {
    /// The DIALS image number (1-based).
    pub image: u32,
    /// The input's 1-based position on the command line; only with several inputs.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file: Option<u32>,
    /// The annotated image written for this frame (`output.images`), if any.
    pub image_file: Option<String>,
    /// The filtered spots.
    pub spots: Vec<Spot>,
    /// The powder rings found.
    pub rings: Vec<Ring>,
    /// The beam centre fitted to this frame's rings; null without a fit.
    pub beam_centre_fit: Option<BeamCentreFit>,
}

#[derive(Debug, Clone, Serialize, JsonSchema)]
pub struct Spot {
    /// `[x0, x1, y0, y1]`, upper bounds exclusive.
    pub bbox: [u32; 4],
    /// Null when not measurable.
    pub centroid: Option<Point>,
}

#[derive(Debug, Clone, Serialize, JsonSchema)]
pub struct Ring {
    /// The circle's centre: the fitted beam centre, else the header's.
    pub centre: Point,
    /// px.
    pub radius: f64,
    /// Å.
    pub d: f64,
    /// Significance of the detection.
    pub z: f64,
    /// Fraction of the possible sectors (profile) or φ bins (spots) showing it.
    pub coverage: f64,
    pub from_profile: bool,
    pub from_spots: bool,
}

#[derive(Debug, Clone, Serialize, JsonSchema)]
pub struct BeamCentreFit {
    pub centre: Point,
    /// Offset from the header centre (px).
    pub dx: f64,
    pub dy: f64,
    /// Standard error of the offset (px).
    pub sigma: f64,
    /// RMS residual (px) of the observations used.
    pub rms: f64,
    /// Observations used.
    pub n: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schemas::tests::{check, validator};

    #[test]
    fn records_validate() {
        let v = validator("screen", "overlays");
        let dataset = Record::Dataset(Dataset {
            schema: SCHEMA_ID,
            source: "x.nxs".into(),
            file: None,
            coordinates: COORDINATES,
            image_size: [1440, 1440],
            beam_centre: Some([720.0, 723.5]),
            resolution_rings: vec![ResolutionRing {
                d: 3.0,
                points: vec![[1.0, 2.0], [3.0, 4.0]],
            }],
        });
        check(&v, &serde_json::to_value(&dataset).unwrap());
        let frame = Record::Frame(Frame {
            image: 4,
            file: Some(2),
            image_file: None,
            spots: vec![
                Spot {
                    bbox: [1, 3, 5, 9],
                    centroid: Some([2.0, 7.0]),
                },
                Spot {
                    bbox: [1, 3, 5, 9],
                    centroid: None,
                },
            ],
            rings: vec![Ring {
                centre: [720.5, 723.0],
                radius: 300.0,
                d: 3.9,
                z: 12.0,
                coverage: 0.8,
                from_profile: true,
                from_spots: false,
            }],
            beam_centre_fit: Some(BeamCentreFit {
                centre: [720.5, 723.0],
                dx: 0.5,
                dy: -0.5,
                sigma: 0.1,
                rms: 0.3,
                n: 40,
            }),
        });
        let mut f = serde_json::to_value(&frame).unwrap();
        check(&v, &f);
        assert_eq!(f["type"], "frame");
        f["type"] = "dataset".into();
        assert!(!v.is_valid(&f), "a frame is not a dataset");
    }
}
