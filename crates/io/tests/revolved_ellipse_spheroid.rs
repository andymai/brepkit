//! A band of a spheroid between two circles, closed by a plane disc at
//! each end, written as an ellipse turned about its long axis: the band is
//! on the surface of revolution of the whole ellipse, and its seam is a
//! piece of the ellipse written as its own ELLIPSE entity.
//!
//! The whole ellipse sweeps the spheroid twice, once from each side of the
//! axis, with opposite normals, and the band's boundary read on either
//! sheet. The surface now takes only the half of the profile the band's
//! seam runs along, and a seam written as another ELLIPSE entity of the
//! same ellipse counts as running along the profile, as a re-written circle
//! already did.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::Path;

use brepkit_io::step::reader::read_step;
use brepkit_operations::measure::{face_area, solid_volume};
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::explorer::solid_faces;

fn band() -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/spheroid_band_on_revolved_ellipse.step");
    std::fs::read_to_string(path).unwrap()
}

#[test]
fn a_band_on_a_revolved_ellipse_reads_on_one_sheet() {
    assert_reads_as_the_band(&band());
}

/// The seam's own ellipse, its reference direction written aslant to its
/// axis: the major axis is still the same.
#[test]
fn a_seam_whose_ellipse_has_a_slanted_reference_reads_the_same() {
    let square = "#28 = DIRECTION('',(0.0,0.0,-1.0));";
    let step = band();
    assert_eq!(step.matches(square).count(), 1);
    assert_reads_as_the_band(&step.replace(square, "#28 = DIRECTION('',(1.0,0.0,-1.0));"));
}

fn assert_reads_as_the_band(step: &str) {
    let mut topo = Topology::new();
    let solid = read_step(step, &mut topo).unwrap()[0];
    let report = validate_solid(&topo, solid).unwrap();
    assert!(report.is_valid(), "{:?}", report.issues);
    // The spheroid of semi-axes b, b and a between the planes a cos 0.5
    // below its centre and a cos 0.3 above it.
    let (a, b) = (34.0_f64, 19.0_f64);
    let slab = |z: f64| b * b * (z - z.powi(3) / (3.0 * a * a));
    let expected = std::f64::consts::PI * (slab(a * 0.3_f64.cos()) - slab(-a * 0.5_f64.cos()));
    let volume = solid_volume(&topo, solid, 0.01).unwrap();
    assert!(
        (volume - expected).abs() < 1e-4 * expected,
        "volume {volume}, expected {expected}"
    );
    // The band, as a reference kernel measures it: 6637.164.
    let band = solid_faces(&topo, solid)
        .unwrap()
        .into_iter()
        .map(|f| face_area(&topo, f, 0.01).unwrap())
        .fold(0.0, f64::max);
    assert!(
        (band - 6637.164).abs() < 1e-3 * 6637.164,
        "band area {band}"
    );
}
