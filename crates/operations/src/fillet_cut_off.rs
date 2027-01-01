//! Rounds wider than a face beside them, checked against the part.
//!
//! The round itself is built in the blend crate
//! ([`brepkit_blend::fillet_builder::cut_off`]), which reads the part's
//! edges. What no edge tells is looked for here: a bore or a cavity that the
//! round would break into lies across its faces with no edge where it does.

use brepkit_blend::fillet_builder::cut_off;
use brepkit_check::classify::{ClassifyOptions, PointClassification, SolidClassifier};
use brepkit_math::madd::Madd;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::EdgeId;
use brepkit_topology::explorer::face_edges;
use brepkit_topology::face::FaceId;
use brepkit_topology::solid::SolidId;

use crate::OperationsError;
use crate::tessellate::tessellate;
use crate::validate::validate_solid;

/// About how many places are looked at on one face.
const PLACES: f64 = 400.0;

/// How far, for each unit of the radius, a face's mesh may lie off it.
const MESH: f64 = 5e-3;

/// How far, for each unit of the radius, a place on the round may lie out of
/// the part: a mesh's chords cut across the round's sharp ends. What it would
/// break into lies deeper.
const SHALLOW: f64 = 2e-2;

/// Rounds `edges` of `solid` at `radius`, cut off at the faces past one
/// narrower than the round. `None` where they are not such edges, or the
/// result is not sound.
///
/// # Errors
///
/// Topology lookups and failed checks.
pub fn fillet_cut_off(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[EdgeId],
    radius: f64,
) -> Result<Option<SolidId>, OperationsError> {
    let Some((rounded, bands)) = cut_off::round(topo, solid, edges, radius)? else {
        return Ok(None);
    };
    log::debug!("fillet cut off at the faces beyond: built, to be checked");
    if !validate_solid(topo, rounded)?.is_valid() {
        log::debug!("fillet cut off at the faces beyond: not valid");
        return Ok(None);
    }
    // The round runs through the part's material all over.
    let within = |tolerance: f64| ClassifyOptions {
        tolerance,
        ..ClassifyOptions::default()
    };
    let part = SolidClassifier::new(topo, solid)?;
    for band in bands {
        for p in places(topo, band, radius)? {
            // How far out it lies is the slow thing to ask, and seldom asked.
            let outside = PointClassification::Outside;
            if part.classify(p, &within(1e-7))? == outside
                && part.classify(p, &within(SHALLOW * radius))? == outside
            {
                log::debug!("fillet cut off at the faces beyond: outside the part at {p:?}");
                return Ok(None);
            }
        }
    }
    // And each cavity keeps material all round it.
    let data = topo.solid(rounded)?;
    if !data.inner_shells().is_empty() {
        let outer = SolidClassifier::of_faces(topo, topo.shell(data.outer_shell())?.faces())?;
        for &shell in data.inner_shells() {
            for &face in topo.shell(shell)?.faces() {
                let mut spots = places(topo, face, radius)?;
                spots.extend(along_edges(topo, face)?);
                for p in spots {
                    if outer.classify(p, &within(1e-7))? != PointClassification::Inside {
                        log::debug!("fillet cut off at the faces beyond: a cavity reached");
                        return Ok(None);
                    }
                }
            }
        }
    }
    Ok(Some(rounded))
}

/// Places spread evenly over `face`'s mesh: some of its corners, and the
/// middles of its triangles, each cut up by its share of the area.
fn places(topo: &Topology, face: FaceId, radius: f64) -> Result<Vec<Point3>, OperationsError> {
    let mesh = tessellate(topo, face, MESH * radius)?;
    let triangles: Vec<(Point3, Vec3, Vec3)> = mesh
        .indices
        .chunks_exact(3)
        .filter_map(|t| {
            let p = |k: usize| mesh.positions.get(t[k] as usize).copied();
            let (a, b, c) = (p(0)?, p(1)?, p(2)?);
            Some((a, b - a, c - a))
        })
        .collect();
    let area = |(_, b, c): &(Point3, Vec3, Vec3)| b.cross(*c).length();
    let each = triangles.iter().map(area).sum::<f64>() / PLACES;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let every = mesh.positions.len().div_ceil(PLACES as usize).max(1);
    let mut places: Vec<Point3> = mesh.positions.into_iter().step_by(every).collect();
    let mut owed = 0.0;
    for triangle in &triangles {
        // A triangle smaller than a place's share waits for the next ones.
        owed += area(triangle);
        if owed < each || each <= 0.0 {
            continue;
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let parts = (owed / each).sqrt().ceil().min(PLACES) as u32;
        owed = 0.0;
        let (a, b, c) = *triangle;
        let share = |k: u32| (f64::from(k) + 1.0 / 3.0) / f64::from(parts);
        for i in 0..parts {
            places.extend((0..parts - i).map(|j| a + b * share(i) + c * share(j)));
        }
    }
    Ok(places)
}

/// Places along the edges of `face`.
fn along_edges(topo: &Topology, face: FaceId) -> Result<Vec<Point3>, OperationsError> {
    let mut places = Vec::new();
    for edge in face_edges(topo, face)? {
        let data = topo.edge(edge)?;
        let a = topo.vertex(data.start())?.point();
        let b = topo.vertex(data.end())?.point();
        let (t0, t1) = data.curve().domain_with_endpoints(a, b);
        for k in 0..=32_u32 {
            let t = (t1 - t0).madd(f64::from(k) / 32.0, t0);
            places.push(data.curve().evaluate_with_endpoints(t, a, b));
        }
    }
    Ok(places)
}
