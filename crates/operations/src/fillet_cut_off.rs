//! Rounds wider than a face beside them, checked against the part.
//!
//! The round itself is built in the blend crate
//! ([`brepkit_blend::fillet_builder::cut_off`]), which reads the part's
//! edges. What no edge tells is looked for here: a bore or a cavity that the
//! round would break into lies across its faces with no edge where it does.

use std::collections::HashSet;

use brepkit_blend::fillet_builder::cut_off::{self, Rounded};
use brepkit_check::classify::{ClassifyOptions, PointClassification, SolidClassifier};
use brepkit_math::aabb::Aabb3;
use brepkit_math::bvh::Bvh;
use brepkit_math::madd::Madd;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::EdgeId;
use brepkit_topology::explorer::{face_edges, solid_faces};
use brepkit_topology::face::FaceId;
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::VertexId;

use crate::OperationsError;
use crate::copy::copy_solid;
use crate::mesh_boolean::triangles_meet;
use crate::tessellate::{is_watertight, tessellate, tessellate_solid};
use crate::validate::validate_solid;

/// About how many places are looked at on one face.
const PLACES: f64 = 400.0;

/// How far, for each unit of the radius, a face's mesh may lie off it.
const MESH: f64 = 5e-3;

/// The same where two faces' meshes are held against each other: one that
/// runs into the other by less than twice this can go unseen.
const FINE: f64 = 1e-3;

/// The same where the whole solid's mesh is looked at for a gap.
const WHOLE: f64 = 1.5e-3;

/// How far, for each unit of the radius, a place on a face that went whole
/// may lie from what the round takes off: more than its mesh lies off it.
const GONE: f64 = 4e-3;

/// How far, for each unit of the radius, a place on the round may lie out of
/// the part: a mesh's chords cut across the round's sharp ends. What it would
/// break into lies deeper.
const SHALLOW: f64 = 2e-2;

/// Rounds `edges` of `solid` at `radius`, cut off at the faces past one
/// narrower than the round. Gives the solid and the edges rounded, or `None`
/// where they are not such edges or no sound round comes of them.
///
/// # Errors
///
/// Topology lookups and failed checks.
pub fn fillet_cut_off(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[EdgeId],
    radius: f64,
) -> Result<Option<(SolidId, Vec<EdgeId>)>, OperationsError> {
    let rounded = cut_off::round(topo, solid, edges, radius, |topo, rounded| {
        let why = unsound(topo, solid, rounded, radius)?;
        if let Some(why) = why {
            log::debug!("fillet cut off at the faces beyond: {why}");
        }
        Ok::<_, OperationsError>(why.is_none())
    })?;
    let Some(rounded) = rounded else {
        return Ok(None);
    };
    // It is built on the part's own edges where the round leaves them.
    let own = copy_solid(topo, rounded.solid)?;
    Ok(Some((own, rounded.edges)))
}

/// What is wrong with `rounded`, a round of `solid`.
fn unsound(
    topo: &Topology,
    solid: SolidId,
    rounded: &Rounded,
    radius: f64,
) -> Result<Option<&'static str>, OperationsError> {
    if !validate_solid(topo, rounded.solid)?.is_valid() {
        return Ok(Some("not valid"));
    }
    // All of a face that went lay in the corner the round cuts off.
    for &face in &rounded.gone {
        for p in places(topo, face, radius, FINE)? {
            if rounded.leaves(topo, p, GONE * radius)? {
                return Ok(Some("more taken off than the round does"));
            }
        }
    }
    // The round runs through the part's material all over.
    let within = |tolerance: f64| ClassifyOptions {
        tolerance,
        ..ClassifyOptions::default()
    };
    let part = SolidClassifier::new(topo, solid)?;
    for &band in &rounded.bands {
        for p in places(topo, band, radius, MESH)? {
            // How far out it lies is the slow thing to ask, and seldom asked.
            let outside = PointClassification::Outside;
            if part.classify(p, &within(1e-7))? == outside
                && part.classify(p, &within(SHALLOW * radius))? == outside
            {
                return Ok(Some("outside the part"));
            }
        }
    }
    // A bore or a cavity may be narrower than the places lie apart.
    if crosses(topo, rounded, radius)? {
        return Ok(Some("a face of the part runs through the round"));
    }
    // And each cavity keeps material all round it.
    let data = topo.solid(rounded.solid)?;
    if !data.inner_shells().is_empty() {
        let outer = SolidClassifier::of_faces(topo, topo.shell(data.outer_shell())?.faces())?;
        for &shell in data.inner_shells() {
            for &face in topo.shell(shell)?.faces() {
                let mut spots = places(topo, face, radius, MESH)?;
                spots.extend(along_edges(topo, face)?);
                for p in spots {
                    if outer.classify(p, &within(1e-7))? != PointClassification::Inside {
                        return Ok(Some("a cavity reached"));
                    }
                }
            }
        }
    }
    // A solid that validates can still have a gap between two faces.
    let open = |solid: SolidId| -> Result<bool, OperationsError> {
        let mesh = tessellate_solid(topo, solid, WHOLE * radius)?;
        Ok(!is_watertight(&mesh))
    };
    if open(rounded.solid)? && !open(solid)? {
        return Ok(Some("a gap between its faces"));
    }
    Ok(None)
}

/// Whether a face that meets the round nowhere on its outline runs through
/// it, read from their meshes.
fn crosses(topo: &Topology, rounded: &Rounded, radius: f64) -> Result<bool, OperationsError> {
    let corners = |face: FaceId| -> Result<HashSet<VertexId>, OperationsError> {
        let mut corners = HashSet::new();
        for edge in face_edges(topo, face)? {
            let edge = topo.edge(edge)?;
            corners.extend([edge.start(), edge.end()]);
        }
        Ok(corners)
    };
    let mut met = HashSet::new();
    let mut band = Vec::new();
    for &face in &rounded.bands {
        met.extend(corners(face)?);
        band.extend(triangles(topo, face, radius)?);
    }
    let boxed = |t: &[Point3; 3]| Aabb3::from_points(*t);
    let boxes: Vec<(usize, Aabb3)> = band.iter().map(boxed).enumerate().collect();
    let all = Aabb3::from_points(band.iter().flatten().copied());
    let tree = Bvh::build(&boxes);
    for face in solid_faces(topo, rounded.solid)? {
        if !corners(face)?.is_disjoint(&met) {
            continue;
        }
        for t in triangles(topo, face, radius)? {
            let at = boxed(&t);
            if !at.intersects(all) {
                continue;
            }
            if tree
                .query_overlap(&at)
                .into_iter()
                .any(|k| triangles_meet(band[k], t, 1e-9))
            {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// The triangles of `face`'s mesh.
fn triangles(
    topo: &Topology,
    face: FaceId,
    radius: f64,
) -> Result<Vec<[Point3; 3]>, OperationsError> {
    let mesh = tessellate(topo, face, FINE * radius)?;
    let p = |k: u32| mesh.positions.get(k as usize).copied();
    Ok(mesh
        .indices
        .chunks_exact(3)
        .filter_map(|t| Some([p(t[0])?, p(t[1])?, p(t[2])?]))
        .collect())
}

/// Places spread evenly over `face`'s mesh: some of its corners, and the
/// middles of its triangles, each cut up by its share of the area. The mesh
/// lies off the face by up to `off` for each unit of the radius.
fn places(
    topo: &Topology,
    face: FaceId,
    radius: f64,
    off: f64,
) -> Result<Vec<Point3>, OperationsError> {
    let mesh = tessellate(topo, face, off * radius)?;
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
