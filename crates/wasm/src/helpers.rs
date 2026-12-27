//! Shared free functions and constants used across WASM binding modules.

#![allow(
    clippy::missing_errors_doc,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss
)]

use brepkit_math::madd::Madd;
use brepkit_math::mat::Mat4;
use brepkit_math::vec::{Point2, Point3, Vec3};
use brepkit_operations::boolean::BooleanOp;
use brepkit_operations::tessellate;
use brepkit_topology::Topology;
use wasm_bindgen::prelude::*;

use crate::error::WasmError;
use crate::handles::face_id_to_u32;
use crate::shapes::JsMesh;

/// Default tolerance for vertices created by the kernel.
pub const TOL: f64 = 1e-7;

// ── Curves and surfaces from caller data ──────────────────────────

/// The refusal of a curve or surface built from caller data that no
/// evaluation can walk. `NurbsCurve::new` and `NurbsSurface::new` check only
/// counts: knots that fall, a degree past the control points, or weights that
/// are not positive normal floats panic, hang or give a wrong solid when the
/// curve is evaluated.
fn not_evaluable(what: &str) -> WasmError {
    WasmError::InvalidInput {
        reason: format!(
            "{what} has a size, frame, degree, knots, weights or points \
             it cannot be evaluated with"
        ),
    }
}

/// The caller's `degree`, if it is less than the number of control points
/// `points`. No spline has a larger one, and its count of knots, the points
/// and the degree and one more, can pass the largest `usize` of a 32-bit
/// target.
pub fn spline_degree(degree: u64, points: usize, what: &str) -> Result<usize, WasmError> {
    usize::try_from(degree)
        .ok()
        .filter(|&d| d < points)
        .ok_or_else(|| WasmError::InvalidInput {
            reason: format!(
                "{what} has degree {degree} over {points} control points, which it \
                 cannot be evaluated with: the degree must be less than the count"
            ),
        })
}

/// `curve`, if it gives a finite point at each parameter of its domain on
/// the shape its type names.
pub fn well_formed_curve(
    curve: brepkit_topology::edge::EdgeCurve,
    what: &str,
) -> Result<brepkit_topology::edge::EdgeCurve, WasmError> {
    if curve.is_well_formed() {
        Ok(curve)
    } else {
        Err(not_evaluable(what))
    }
}

/// `curve`, if it can be evaluated without reading past its arrays and gives
/// a finite point at each parameter of its domain.
pub fn well_formed_nurbs(
    curve: brepkit_math::nurbs::curve::NurbsCurve,
    what: &str,
) -> Result<brepkit_math::nurbs::curve::NurbsCurve, WasmError> {
    if curve.is_well_formed() {
        Ok(curve)
    } else {
        Err(not_evaluable(what))
    }
}

/// `surface`, if it can be evaluated without reading past its arrays and
/// gives a finite point at each parameter pair of its domain.
pub fn well_formed_nurbs_surface(
    surface: brepkit_math::nurbs::surface::NurbsSurface,
    what: &str,
) -> Result<brepkit_math::nurbs::surface::NurbsSurface, WasmError> {
    if surface.is_well_formed() {
        Ok(surface)
    } else {
        Err(not_evaluable(what))
    }
}

// ── Parsing helpers ───────────────────────────────────────────────

/// Parse flat `[x,y,z, ...]` coordinates into `Vec<Point3>`. Each point
/// must be one [`crate::error::validate_point`] accepts.
pub fn parse_points(coords: &[f64]) -> Result<Vec<Point3>, WasmError> {
    if !coords.len().is_multiple_of(3) {
        return Err(WasmError::InvalidInput {
            reason: format!(
                "coordinate array length must be a multiple of 3, got {}",
                coords.len()
            ),
        });
    }
    let points: Vec<Point3> = coords
        .chunks_exact(3)
        .map(|c| Point3::new(c[0], c[1], c[2]))
        .collect();
    for (i, &p) in points.iter().enumerate() {
        crate::error::validate_point(p, &format!("point {i}"))?;
    }
    Ok(points)
}

/// Parse flat coordinates into a 2D grid of points, `rows` rows of `cols`.
/// The count of coordinates is checked before any is read, and each row is
/// read straight from them, so the grid is held once. Each point must be
/// one [`crate::error::validate_point`] accepts.
pub fn parse_point_grid(
    coords: &[f64],
    rows: usize,
    cols: usize,
) -> Result<Vec<Vec<Point3>>, WasmError> {
    if rows == 0 || cols == 0 {
        return Err(WasmError::InvalidInput {
            reason: format!("rows and cols must be > 0, got {rows}x{cols}"),
        });
    }
    let total = rows
        .checked_mul(cols)
        .ok_or_else(|| WasmError::InvalidInput {
            reason: format!("rows*cols overflow: {rows}*{cols}"),
        })?;
    if total.checked_mul(3) != Some(coords.len()) {
        return Err(WasmError::InvalidInput {
            reason: format!(
                "expected {total} points ({rows}x{cols}), got {} coordinates",
                coords.len()
            ),
        });
    }
    // A collect that can fail keeps no size hint and grows its vector past
    // the count, so each level is sized from the checked dimensions.
    let mut grid = Vec::with_capacity(rows);
    for (i, coords_row) in coords.chunks_exact(3 * cols).enumerate() {
        let mut row = Vec::with_capacity(cols);
        for (j, c) in coords_row.chunks_exact(3).enumerate() {
            let point = Point3::new(c[0], c[1], c[2]);
            if crate::error::validate_point(point, "").is_err() {
                crate::error::validate_point(point, &format!("point {}", i * cols + j))?;
            }
            row.push(point);
        }
        grid.push(row);
    }
    Ok(grid)
}

/// Parse a flat 16-element array into a `Mat4` (row-major).
pub fn parse_mat4(elems: &[f64]) -> Result<Mat4, JsError> {
    if elems.len() != 16 {
        return Err(WasmError::InvalidInput {
            reason: format!("matrix requires 16 elements, got {}", elems.len()),
        }
        .into());
    }
    if let Some(pos) = elems.iter().position(|v| !v.is_finite()) {
        return Err(WasmError::InvalidInput {
            reason: format!("matrix element at index {pos} is not finite"),
        }
        .into());
    }
    let rows = std::array::from_fn(|i| std::array::from_fn(|j| elems[i * 4 + j]));
    Ok(Mat4(rows))
}

/// Convert a `Mat4` to a flat 16-element f64 array for JSON (row-major).
pub fn mat4_to_array(mat: &Mat4) -> Vec<f64> {
    let mut out = Vec::with_capacity(16);
    for row in &mat.0 {
        for &v in row {
            out.push(v);
        }
    }
    out
}

/// Parse a boolean operation string to the enum.
pub fn parse_boolean_op(op: &str) -> Result<BooleanOp, JsError> {
    match op {
        "fuse" | "union" => Ok(BooleanOp::Fuse),
        "cut" | "difference" => Ok(BooleanOp::Cut),
        "intersect" | "intersection" => Ok(BooleanOp::Intersect),
        _ => Err(WasmError::InvalidInput {
            reason: format!("unknown boolean op: {op}"),
        }
        .into()),
    }
}

/// Read `blendSurface` options: `{ continuity: 'g1' | 'g2', weights?: [a, b] }`.
pub fn blend_surface_options(
    args: &serde_json::Value,
) -> Result<brepkit_operations::blend_surface::BlendSurfaceOptions, String> {
    use brepkit_operations::blend_surface::{BlendContinuity, BlendSurfaceOptions};
    let continuity = match args["continuity"].as_str() {
        Some("g1") => BlendContinuity::G1,
        Some("g2") => BlendContinuity::G2,
        other => {
            return Err(format!(
                "a blend's continuity must be 'g1' or 'g2', got {other:?}"
            ));
        }
    };
    let mut options = BlendSurfaceOptions::new(continuity);
    match args.get("weights") {
        None => {}
        Some(serde_json::Value::Array(weights)) => {
            let read: Option<Vec<f64>> = weights.iter().map(serde_json::Value::as_f64).collect();
            let Some(&[a, b]) = read.as_deref() else {
                return Err("a blend's weights must be two numbers".into());
            };
            for w in [a, b] {
                crate::error::validate_size(w, "a blend's weight").map_err(|e| e.to_string())?;
            }
            options.weight_a = a;
            options.weight_b = b;
        }
        Some(_) => return Err("a blend's weights must be two numbers".into()),
    }
    Ok(options)
}

/// Read a `matchSurface` continuity: `'g0' | 'g1' | 'g2'`.
pub fn match_continuity(
    args: &serde_json::Value,
) -> Result<brepkit_operations::blend_surface::MatchContinuity, String> {
    use brepkit_operations::blend_surface::MatchContinuity;
    match args["continuity"].as_str() {
        Some("g0") => Ok(MatchContinuity::G0),
        Some("g1") => Ok(MatchContinuity::G1),
        Some("g2") => Ok(MatchContinuity::G2),
        other => Err(format!(
            "a match's continuity must be 'g0', 'g1' or 'g2', got {other:?}"
        )),
    }
}

/// Extract a required `f64` value from a JSON object.
pub fn get_f64(args: &serde_json::Value, key: &str) -> Result<f64, String> {
    args[key]
        .as_f64()
        .ok_or_else(|| format!("missing or invalid '{key}'"))
}

/// Extract a required `u32` value from a JSON object.
pub fn get_u32(args: &serde_json::Value, key: &str) -> Result<u32, String> {
    args[key]
        .as_u64()
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| format!("missing or invalid '{key}'"))
}

/// Extract an optional `f64` from a JSON object: `default` when the key is
/// absent. A value of any other kind is an error, not the default: taken
/// for no value, it would build another shape than was asked for. That
/// includes `null`, which is how JSON writes NaN and the infinities.
pub fn opt_f64(args: &serde_json::Value, key: &str, default: f64) -> Result<f64, String> {
    match args.get(key) {
        None => Ok(default),
        Some(serde_json::Value::Null) => Err(format!(
            "'{key}' is null, as JSON writes a number that is not finite"
        )),
        Some(value) => value
            .as_f64()
            .ok_or_else(|| format!("'{key}' must be a number, got {value}")),
    }
}

/// Extract an optional `u32` from a JSON object: `default` when the key is
/// absent. A count past `u32::MAX`, below zero, not whole, or `null` is an
/// error, not the default.
pub fn opt_u32(args: &serde_json::Value, key: &str, default: u32) -> Result<u32, String> {
    match args.get(key) {
        None => Ok(default),
        Some(value) => value
            .as_u64()
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| format!("'{key}' must be a count up to {}, got {value}", u32::MAX)),
    }
}

/// Extract an optional array of handles from batch args: empty when the key
/// is absent or null, and checked as [`handles_in`] checks it otherwise.
pub fn opt_handles_in(args: &serde_json::Value, key: &str) -> Result<Vec<u32>, String> {
    if args[key].is_null() {
        Ok(Vec::new())
    } else {
        handles_in(args, key)
    }
}

/// Extract a 4x4 matrix from batch args: sixteen numbers, row by row.
pub fn matrix_in(args: &serde_json::Value, key: &str) -> Result<Vec<f64>, String> {
    let entries = args[key]
        .as_array()
        .ok_or_else(|| format!("missing or invalid '{key}'"))?;
    if entries.len() != 16 {
        return Err(format!(
            "{key} must have 16 elements, got {}",
            entries.len()
        ));
    }
    entries
        .iter()
        .enumerate()
        .map(|(i, v)| {
            v.as_f64()
                .ok_or_else(|| format!("{key}[{i}] is not a number"))
        })
        .collect()
}

/// Extract an array of handles from batch args. Every entry must be one: an
/// entry dropped or wrapped would build a different shape than was asked for.
pub fn handles_in(args: &serde_json::Value, key: &str) -> Result<Vec<u32>, String> {
    args[key]
        .as_array()
        .ok_or_else(|| format!("missing or invalid '{key}' array"))?
        .iter()
        .enumerate()
        .map(|(i, v)| {
            v.as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| format!("{key}[{i}] is not a handle"))
        })
        .collect()
}

/// Extract a `usize` from a JSON value.
pub fn json_usize(val: &serde_json::Value, key: &str) -> Result<usize, JsError> {
    val[key].as_u64().map(|v| v as usize).ok_or_else(|| {
        WasmError::InvalidInput {
            reason: format!("missing or invalid '{key}'"),
        }
        .into()
    })
}

/// Extract an `f64` from a JSON value.
pub fn json_f64(val: &serde_json::Value, key: &str) -> Result<f64, JsError> {
    val[key].as_f64().ok_or_else(|| {
        WasmError::InvalidInput {
            reason: format!("missing or invalid '{key}'"),
        }
        .into()
    })
}

// ── Edge/face helpers ─────────────────────────────────────────────

/// Attempt a fillet, preferring the corrected walking `FilletBuilder` engine
/// and validating output.
///
/// The production WASM dispatch runs [`brepkit_operations::blend_ops::fillet_v2`]
/// (the corrected `FilletBuilder`) first. It produces watertight single-edge
/// fillets, per-contour reconstruction through the canonical boundary
/// registry, ordered-fan junction corners (no over-removal at box corners),
/// and closed periodic bands for circular rims — so a fillet whose neighbour
/// is a prior fillet's NURBS blend face is watertight too (#834). The
/// deprecated flat-bevel [`brepkit_operations::fillet::fillet`] remains only
/// as a last-resort fallback for inputs the walking engine cannot represent.
///
/// The deprecated rolling-ball engine
/// ([`brepkit_operations::fillet::fillet_rolling_ball`]) is NOT part of the
/// production dispatch chain: it stays callable as an explicit reference /
/// diagnostic implementation but is never the WASM default.
///
/// Every candidate is validated as a changed, closed (watertight), outward-
/// oriented solid before being accepted, so a malformed result is rejected in
/// favour of the next engine and, if none qualifies, an error is returned.
/// This guard lets `filter_filletable_edges` be permissive about curved
/// neighbours without ever reporting an unchanged input or returning a
/// degenerate solid.
#[allow(deprecated)]
pub fn try_fillet(
    topo: &mut brepkit_topology::Topology,
    solid_id: brepkit_topology::solid::SolidId,
    edge_ids: &[brepkit_topology::edge::EdgeId],
    radius: f64,
) -> Result<brepkit_topology::solid::SolidId, brepkit_operations::OperationsError> {
    refuse_edges_off_the_outer_shell(topo, solid_id, edge_ids, "filleting")?;
    // Filtering identifies the edges with no angle to round. An edge inside
    // one surface (a seam, or the line between two faces that are parts of
    // one surface) is carrier topology, and a pick of it asks for nothing. A
    // tangent edge between two surfaces is a request that cannot be met, so
    // it fails the whole batch.
    let inside = brepkit_operations::query::edges_in_one_surface(topo, solid_id, edge_ids)?;
    let mut filtered =
        brepkit_operations::query::filter_filletable_edges(topo, solid_id, edge_ids)?;
    let with_an_angle = edge_ids
        .iter()
        .filter(|edge| !inside.contains(&edge.index()))
        .count();
    filtered.retain(|edge| !inside.contains(&edge.index()));
    if filtered.is_empty() {
        return Err(brepkit_operations::OperationsError::InvalidInput {
            reason: "none of the requested edges are filletable".to_owned(),
        });
    }
    if filtered.len() != with_an_angle {
        return Err(brepkit_operations::OperationsError::InvalidInput {
            reason: "some requested edges are not filletable".to_owned(),
        });
    }
    let edges = filtered.as_slice();

    let orientation_deflection = gate_deflection(topo, solid_id, radius)?;
    let is_valid = |topo: &brepkit_topology::Topology, s: brepkit_topology::solid::SolidId| {
        blend_result_holds(topo, s, orientation_deflection)
    };

    // Try engines in preference order; accept the first changed, valid result.
    // The corrected `FilletBuilder` is the production engine; the deprecated
    // flat bevel is the only fallback. `fillet_rolling_ball` is deliberately
    // absent — it remains an explicit reference/diagnostic API only.
    if let Ok(r) = brepkit_operations::blend_ops::fillet_v2(topo, solid_id, edges, radius)
        && r.solid != solid_id
        && !r.is_partial
        && r.failed.is_empty()
        && r.succeeded.len() == edges.len()
        && is_valid(topo, r.solid)
    {
        return Ok(r.solid);
    }
    // An edge ending at a concave corner stops against a tab the walking engine
    // does not build, which a cut takes off exactly.
    if let Ok(Some(s)) =
        brepkit_operations::fillet::concave_end::fillet_concave_ends(topo, solid_id, edges, radius)
        && s != solid_id
        && is_valid(topo, s)
    {
        return Ok(s);
    }
    if let Ok(s) = brepkit_operations::fillet::fillet(topo, solid_id, edges, radius)
        && s != solid_id
        && is_valid(topo, s)
    {
        return Ok(s);
    }

    Err(brepkit_operations::OperationsError::InvalidInput {
        reason: "no fillet engine produced a changed, closed, outward-oriented result".to_owned(),
    })
}

/// Fillet edges as [`try_fillet`] does. If that fails, fillet the edges of
/// the pick that lie between two plane faces.
///
/// An edge that is not on the solid's outer shell fails the call before the
/// second pass, which would drop it.
///
/// # Errors
///
/// Returns an error if the pick names an edge off the outer shell, or if
/// neither pass fillets the edges.
pub fn try_fillet_or_its_planar_edges(
    topo: &mut brepkit_topology::Topology,
    solid_id: brepkit_topology::solid::SolidId,
    edge_ids: &[brepkit_topology::edge::EdgeId],
    radius: f64,
) -> Result<brepkit_topology::solid::SolidId, brepkit_operations::OperationsError> {
    refuse_edges_off_the_outer_shell(topo, solid_id, edge_ids, "filleting")?;
    let error = match try_fillet(topo, solid_id, edge_ids, radius) {
        Ok(solid) => return Ok(solid),
        Err(error) => error,
    };
    let planar_edges = brepkit_operations::query::filter_planar_edges(topo, solid_id, edge_ids)?;
    if planar_edges.is_empty() {
        return Err(error);
    }
    try_fillet(topo, solid_id, &planar_edges, radius)
}

/// Fillet edges each along its radius law, as [`try_fillet`] fillets them at
/// one radius: the walking engine's band is kept when it is a changed,
/// closed, outward-oriented solid, and the planar rebuild, which closes each
/// band's ends with straight chords, is the fallback.
///
/// # Errors
///
/// Returns an error if neither engine fillets the edges, or if each edge
/// lies inside one surface.
pub fn try_fillet_variable(
    topo: &mut brepkit_topology::Topology,
    solid_id: brepkit_topology::solid::SolidId,
    edge_laws: &[(
        brepkit_topology::edge::EdgeId,
        brepkit_operations::fillet::FilletRadiusLaw,
    )],
) -> Result<brepkit_topology::solid::SolidId, brepkit_operations::OperationsError> {
    let edges: Vec<_> = edge_laws.iter().map(|(edge, _)| *edge).collect();
    refuse_edges_off_the_outer_shell(topo, solid_id, &edges, "filleting")?;
    // As in `try_fillet`, an edge inside one surface asks for nothing.
    let inside = brepkit_operations::query::edges_in_one_surface(topo, solid_id, &edges)?;
    let with_an_angle: Vec<_> = edge_laws
        .iter()
        .filter(|(edge, _)| !inside.contains(&edge.index()))
        .cloned()
        .collect();
    if with_an_angle.is_empty() && !edge_laws.is_empty() {
        return Err(brepkit_operations::OperationsError::InvalidInput {
            reason: "none of the requested edges are filletable".to_owned(),
        });
    }
    let edge_laws = with_an_angle.as_slice();
    let widest = edge_laws
        .iter()
        .flat_map(|(_, law)| [0.0, 0.5, 1.0].map(|t| law.evaluate(t)))
        .fold(0.0_f64, f64::max);
    let orientation_deflection = gate_deflection(topo, solid_id, widest)?;
    let laws = edge_laws
        .iter()
        .map(|(edge, law)| (*edge, law.into()))
        .collect();
    if let Ok(r) = brepkit_operations::blend_ops::fillet_v2_variable(topo, solid_id, laws)
        && r.solid != solid_id
        && !r.is_partial
        && r.failed.is_empty()
        && r.succeeded.len() == edge_laws.len()
        && blend_result_holds(topo, r.solid, orientation_deflection)
    {
        return Ok(r.solid);
    }
    let s = brepkit_operations::fillet::fillet_variable(topo, solid_id, edge_laws)?;
    if s != solid_id && blend_result_holds(topo, s, orientation_deflection) {
        return Ok(s);
    }
    Err(brepkit_operations::OperationsError::InvalidInput {
        reason: "no fillet engine produced a changed, closed, outward-oriented result".to_owned(),
    })
}

/// Refuses edges a blend cannot take from `solid`: an edge of another solid,
/// which a planar engine skips while it rebuilds the rest under a new id, so
/// the result reads as done; and an edge of a cavity, which the walking
/// engines refuse and a planar one would drop the same way.
fn refuse_edges_off_the_outer_shell(
    topo: &brepkit_topology::Topology,
    solid_id: brepkit_topology::solid::SolidId,
    edge_ids: &[brepkit_topology::edge::EdgeId],
    blending: &str,
) -> Result<(), brepkit_operations::OperationsError> {
    let on_solid: std::collections::HashSet<_> =
        brepkit_topology::explorer::solid_edges(topo, solid_id)?
            .into_iter()
            .collect();
    if edge_ids.iter().any(|e| !on_solid.contains(e)) {
        return Err(brepkit_operations::OperationsError::InvalidInput {
            reason: "some requested edges are not on the solid".to_owned(),
        });
    }
    let mut on_outer = std::collections::HashSet::new();
    for &face in topo.shell(topo.solid(solid_id)?.outer_shell())?.faces() {
        on_outer.extend(brepkit_topology::explorer::face_edges(topo, face)?);
    }
    if edge_ids.iter().any(|e| !on_outer.contains(e)) {
        return Err(brepkit_operations::OperationsError::InvalidInput {
            reason: format!("{blending} an edge of a cavity is not supported"),
        });
    }
    Ok(())
}

/// Chamfer edges at an equal `distance` on both faces, as [`try_fillet`]
/// fillets them. Tangent chains of lines and arcs are built exactly first,
/// since the walking engine closes a stripe's end at a tangent neighbour with
/// an approximate patch. Past that the walking engine's chamfer is kept when
/// it is a changed, closed, outward-oriented solid, and the planar chamfer,
/// which refuses a solid with curved edges, is the fallback.
///
/// # Errors
///
/// Returns an error if neither engine chamfers the edges, or if each edge
/// lies inside one surface.
pub fn try_chamfer(
    topo: &mut brepkit_topology::Topology,
    solid_id: brepkit_topology::solid::SolidId,
    edge_ids: &[brepkit_topology::edge::EdgeId],
    distance: f64,
) -> Result<brepkit_topology::solid::SolidId, brepkit_operations::OperationsError> {
    refuse_edges_off_the_outer_shell(topo, solid_id, edge_ids, "chamfering")?;
    // An edge inside one surface has no angle to bevel: a seam, where one
    // face meets itself, or the line between two parts of one surface. A
    // pick by position takes a wall's seam with its rim. As in `try_fillet`,
    // such an edge is left out.
    let inside = brepkit_operations::query::edges_in_one_surface(topo, solid_id, edge_ids)?;
    let with_an_angle: Vec<_> = edge_ids
        .iter()
        .copied()
        .filter(|edge| !inside.contains(&edge.index()))
        .collect();
    if with_an_angle.is_empty() && !edge_ids.is_empty() {
        return Err(brepkit_operations::OperationsError::InvalidInput {
            reason: "each requested edge is a seam or lies inside one surface, with no corner \
                     to chamfer"
                .to_owned(),
        });
    }
    let edge_ids = with_an_angle.as_slice();
    let orientation_deflection = gate_deflection(topo, solid_id, distance)?;
    if let Ok(Some(s)) = brepkit_operations::chamfer_chain::chamfer_tangent_chains(
        topo, solid_id, edge_ids, distance,
    ) && blend_result_holds(topo, s, orientation_deflection)
    {
        return Ok(s);
    }
    if let Ok(r) =
        brepkit_operations::blend_ops::chamfer_v2(topo, solid_id, edge_ids, distance, distance)
        && r.solid != solid_id
        && !r.is_partial
        && r.failed.is_empty()
        && r.succeeded.len() == edge_ids.len()
        && blend_result_holds(topo, r.solid, orientation_deflection)
    {
        return Ok(r.solid);
    }
    let s = brepkit_operations::chamfer::chamfer(topo, solid_id, edge_ids, distance)?;
    if s != solid_id && blend_result_holds(topo, s, orientation_deflection) {
        return Ok(s);
    }
    Err(brepkit_operations::OperationsError::InvalidInput {
        reason: "no chamfer engine produced a changed, closed, outward-oriented result".to_owned(),
    })
}

/// The deflection [`blend_result_holds`] reads a blend of `size` on `solid`
/// at: a tenth of the blend, at most 0.1, and at least a thousandth of the
/// solid's least extent up to 0.01, so a small or slender part's curves
/// still mesh within the check's 1%.
fn gate_deflection(
    topo: &brepkit_topology::Topology,
    solid: brepkit_topology::solid::SolidId,
    size: f64,
) -> Result<f64, brepkit_operations::OperationsError> {
    let floor = (1e-3 * least_extent(topo, solid)?).min(0.01);
    Ok((size * 0.1).clamp(floor, 0.1))
}

/// The solid's least extent across the box that best fits points along its
/// edges, a ball face's six farthest points in its own frame, and a NURBS
/// face's control points, so the part reads as thick however it is turned.
fn least_extent(
    topo: &brepkit_topology::Topology,
    solid: brepkit_topology::solid::SolidId,
) -> Result<f64, brepkit_operations::OperationsError> {
    use brepkit_topology::face::FaceSurface;
    const SAMPLES: u32 = 16;
    let mut points = Vec::new();
    for eid in brepkit_topology::explorer::solid_edges(topo, solid)? {
        let edge = topo.edge(eid)?;
        let start = topo.vertex(edge.start())?.point();
        let end = topo.vertex(edge.end())?.point();
        let curve = edge.curve();
        let (t0, t1) = curve.domain_with_endpoints(start, end);
        points.extend((0..=SAMPLES).map(|k| {
            let t = (t1 - t0).madd(f64::from(k) / f64::from(SAMPLES), t0);
            curve.evaluate_with_endpoints(t, start, end)
        }));
    }
    for fid in brepkit_topology::explorer::solid_faces(topo, solid)? {
        match topo.face(fid)?.surface() {
            FaceSurface::Sphere(s) => {
                use std::f64::consts::{FRAC_PI_2, PI};
                points.extend(
                    [(0.0, 0.0), (FRAC_PI_2, 0.0), (PI, 0.0), (-FRAC_PI_2, 0.0)]
                        .into_iter()
                        .chain([(0.0, FRAC_PI_2), (0.0, -FRAC_PI_2)])
                        .map(|(u, v)| s.evaluate(u, v)),
                );
            }
            FaceSurface::Nurbs(n) => points.extend(n.control_points().iter().flatten()),
            FaceSurface::Plane { .. }
            | FaceSurface::Cylinder(_)
            | FaceSurface::Cone(_)
            | FaceSurface::Torus(_) => {}
        }
    }
    if points.is_empty() {
        return Ok(0.0);
    }
    let fit = brepkit_math::obb::Obb3::from_points_slice(&points);
    Ok(2.0 * fit.half_extents.into_iter().fold(f64::INFINITY, f64::min))
}

/// Whether a fillet's or chamfer's result is a solid to keep, its volume
/// read at `orientation_deflection`.
///
/// A candidate is acceptable only if its outer shell is a CLOSED 2-manifold
/// (every edge used by exactly two faces — no free/boundary edges) with
/// opposite effective edge senses on adjacent faces and positive oriented
/// volume. Edge senses alone cannot detect a globally inverted shell, which
/// sends the next boolean through a corrupt mesh fallback.
fn blend_result_holds(
    topo: &brepkit_topology::Topology,
    s: brepkit_topology::solid::SolidId,
    orientation_deflection: f64,
) -> bool {
    let Ok(solid) = topo.solid(s) else {
        return false;
    };
    let shell_id = solid.outer_shell();
    let Ok(shell) = topo.shell(shell_id) else {
        return false;
    };
    if brepkit_topology::validation::validate_shell_closed(shell, topo).is_err()
        || !brepkit_check::validate::shell::check_shell_orientation(topo, shell_id)
            .is_ok_and(|issues| issues.is_empty())
    {
        return false;
    }
    // One mesh gives both readings: its oriented volume, and whether it is
    // watertight.
    let Ok(mesh) = brepkit_operations::tessellate::tessellate_solid_with_tolerance(
        topo,
        s,
        orientation_deflection,
        10.0_f64.to_radians(),
    ) else {
        return false;
    };
    let meshed = brepkit_operations::measure::oriented_mesh_volume(&mesh);
    // A solid whose exact volume and meshed volume disagree is not a
    // consistent B-rep (a second-pass band thrown past its neighbouring
    // blend reads 1010.11 exact and 985.42 meshed); a sound one agrees to
    // the mesh's chord error, far inside 1%.
    // Chord error alone can pass 1% at the coarse deflection (a plain
    // r = 10 cylinder meshes 1.24% short at 0.1), so a disagreement is
    // re-read ten times finer, where a sound solid converges and an
    // inconsistent one does not.
    let agrees = |exact: f64, meshed: f64| (exact - meshed).abs() <= 0.01 * exact.abs();
    meshed > 0.0
        && brepkit_operations::measure::solid_volume(topo, s, orientation_deflection).is_ok_and(
            |exact| {
                agrees(exact, meshed)
                    || brepkit_operations::measure::oriented_solid_volume(
                        topo,
                        s,
                        orientation_deflection * 0.1,
                    )
                    .is_ok_and(|fine| agrees(exact, fine))
            },
        )
        // Closure by edge id is blind to a face that overlays a neighbour or
        // winds against it; the position-quantized view is the mesh, whose
        // directed edges must all pair. A result that fails this is
        // consumed as garbage downstream (a slot cut through it falls back
        // to a mesh), while a clean failure lets the caller keep its input.
        && brepkit_operations::tessellate::boundary_edge_count(&mesh) == 0
}

/// Extract a human-readable message from a `catch_unwind` panic payload.
pub fn panic_message(payload: &Box<dyn std::any::Any + Send>, operation: &str) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        format!("{operation} operation panicked: {s}")
    } else if let Some(s) = payload.downcast_ref::<String>() {
        format!("{operation} operation panicked: {s}")
    } else {
        format!("{operation} operation panicked (unknown cause)")
    }
}

/// Sample a closed periodic curve (period = TAU) into a flat `[x, y, z, ...]` buffer.
///
/// Produces `n` evenly-spaced points in `[0, TAU)` — the endpoint at `TAU` is
/// excluded because it duplicates `t = 0` on periodic curves. Callers that need
/// a closed polyline should append the first point or close the loop in JS.
///
/// Returns an empty buffer if `n == 0`.
pub fn sample_full_period_curve(n: usize, evaluate: impl Fn(f64) -> Point3) -> Vec<f64> {
    if n <= 1 {
        if n == 1 {
            let p = evaluate(0.0);
            return vec![p.x(), p.y(), p.z()];
        }
        return Vec::new();
    }
    let mut result = Vec::with_capacity(n * 3);
    for i in 0..n {
        let t = std::f64::consts::TAU * (i as f64) / (n as f64);
        let p = evaluate(t);
        result.push(p.x());
        result.push(p.y());
        result.push(p.z());
    }
    result
}

/// A loft through `profiles`, closed at `start` and `end` to a point when
/// given. Ruled, a lone profile with a point is lofted to it, and with more
/// profiles each point's piece is fused onto the loft through them, on the
/// profile it ends. Smooth, the rails run on through the profiles to meet
/// at each point.
///
/// # Errors
///
/// Returns an error if there are no profiles, a lone profile has no point,
/// or a loft or the fuse fails.
pub fn loft_with_points(
    topo: &mut Topology,
    profiles: &[brepkit_topology::face::FaceId],
    start: Option<Point3>,
    end: Option<Point3>,
    ruled: bool,
) -> Result<brepkit_topology::solid::SolidId, brepkit_operations::OperationsError> {
    use brepkit_operations::loft::{loft, loft_smooth_with_points, loft_to_point};
    if !ruled {
        return loft_smooth_with_points(topo, profiles, start, end);
    }
    let (Some(&first), Some(&last)) = (profiles.first(), profiles.last()) else {
        return Err(brepkit_operations::OperationsError::InvalidInput {
            reason: "loft needs at least one profile".into(),
        });
    };
    let mut pieces = Vec::new();
    if profiles.len() > 1 {
        pieces.push(loft(topo, profiles)?);
    }
    if let Some(p) = start {
        pieces.push(loft_to_point(topo, first, p)?);
    }
    if let Some(p) = end {
        pieces.push(loft_to_point(topo, last, p)?);
    }
    let mut pieces = pieces.into_iter();
    let Some(mut solid) = pieces.next() else {
        return Err(brepkit_operations::OperationsError::InvalidInput {
            reason: "a loft through one profile needs a start or end point".into(),
        });
    };
    for piece in pieces {
        solid = brepkit_operations::boolean::boolean(
            topo,
            brepkit_operations::boolean::BooleanOp::Fuse,
            solid,
            piece,
        )?;
    }
    Ok(solid)
}

// ── Mesh / tessellation helpers ───────────────────────────────────

/// Build a `TriangleMesh` from flat position/index arrays.
pub fn build_triangle_mesh(
    positions: &[f64],
    indices: &[u32],
) -> Result<tessellate::TriangleMesh, JsError> {
    if !positions.len().is_multiple_of(3) {
        return Err(WasmError::InvalidInput {
            reason: format!(
                "positions length must be a multiple of 3, got {}",
                positions.len()
            ),
        }
        .into());
    }
    let pts: Vec<Point3> = positions
        .chunks_exact(3)
        .map(|c| Point3::new(c[0], c[1], c[2]))
        .collect();
    // Compute normals as zero vectors (mesh_boolean recomputes them)
    let normals = vec![Vec3::new(0.0, 0.0, 0.0); pts.len()];
    Ok(tessellate::TriangleMesh {
        positions: pts,
        normals,
        indices: indices.to_vec(),
    })
}

/// Convert a `TriangleMesh` to `JsMesh`.
pub fn triangle_mesh_to_js(mesh: &tessellate::TriangleMesh) -> JsMesh {
    JsMesh::from(mesh.clone())
}

// ── Classification / serialization ────────────────────────────────

/// Convert a `PointClassification` to a string.
pub fn classify_to_string(c: brepkit_operations::classify::PointClassification) -> String {
    match c {
        brepkit_operations::classify::PointClassification::Inside => "inside".into(),
        brepkit_operations::classify::PointClassification::Outside => "outside".into(),
        brepkit_operations::classify::PointClassification::OnBoundary => "boundary".into(),
    }
}

/// Serialize a `Feature` enum to JSON.
pub fn serialize_feature(
    f: &brepkit_operations::feature_recognition::Feature,
) -> serde_json::Value {
    use brepkit_operations::feature_recognition::Feature;
    match f {
        Feature::Hole { faces, diameter } => serde_json::json!({
            "type": "hole",
            "faces": faces.iter().map(|f| face_id_to_u32(*f)).collect::<Vec<_>>(),
            "diameter": diameter,
        }),
        Feature::Chamfer {
            face,
            adjacent,
            angle,
        } => serde_json::json!({
            "type": "chamfer",
            "face": face_id_to_u32(*face),
            "adjacent": [face_id_to_u32(adjacent.0), face_id_to_u32(adjacent.1)],
            "angle": angle,
        }),
        Feature::FilletLike { face, area } => serde_json::json!({
            "type": "filletLike",
            "face": face_id_to_u32(*face),
            "area": area,
        }),
        Feature::Pocket { floor, walls } => serde_json::json!({
            "type": "pocket",
            "floor": face_id_to_u32(*floor),
            "walls": walls.iter().map(|f| face_id_to_u32(*f)).collect::<Vec<_>>(),
        }),
        Feature::Pattern {
            feature_indices,
            pattern_type,
            count,
            spacing,
        } => serde_json::json!({
            "type": "pattern",
            "featureIndices": feature_indices,
            "patternType": format!("{pattern_type:?}").to_lowercase(),
            "count": count,
            "spacing": spacing,
        }),
    }
}

// ── Sketch constraint parsing ─────────────────────────────────────

/// Parse a sketch constraint from a JSON value.
pub fn parse_sketch_constraint(
    val: &serde_json::Value,
) -> Result<brepkit_operations::sketch::Constraint, JsError> {
    use brepkit_operations::sketch::Constraint;
    let ty = val["type"].as_str().unwrap_or("");
    match ty {
        "coincident" => {
            let p1 = json_usize(val, "p1")?;
            let p2 = json_usize(val, "p2")?;
            Ok(Constraint::Coincident(p1, p2))
        }
        "distance" => {
            let p1 = json_usize(val, "p1")?;
            let p2 = json_usize(val, "p2")?;
            let v = json_f64(val, "value")?;
            Ok(Constraint::Distance(p1, p2, v))
        }
        "fixX" => {
            let p = json_usize(val, "point")?;
            let v = json_f64(val, "value")?;
            Ok(Constraint::FixX(p, v))
        }
        "fixY" => {
            let p = json_usize(val, "point")?;
            let v = json_f64(val, "value")?;
            Ok(Constraint::FixY(p, v))
        }
        "vertical" => {
            let p1 = json_usize(val, "p1")?;
            let p2 = json_usize(val, "p2")?;
            Ok(Constraint::Vertical(p1, p2))
        }
        "horizontal" => {
            let p1 = json_usize(val, "p1")?;
            let p2 = json_usize(val, "p2")?;
            Ok(Constraint::Horizontal(p1, p2))
        }
        "angle" => {
            let p1 = json_usize(val, "p1")?;
            let p2 = json_usize(val, "p2")?;
            // Backward compat: old API was (p1, p2, value) for single-line angle.
            // New API is (p1, p2, p3, p4, value) for angle between two lines.
            // When p3/p4 are absent, default to p1/p2 (zero angle between same line).
            let p3 = val
                .get("p3")
                .and_then(serde_json::Value::as_u64)
                .map_or(p1, |v| v as usize);
            let p4 = val
                .get("p4")
                .and_then(serde_json::Value::as_u64)
                .map_or(p2, |v| v as usize);
            let v = json_f64(val, "value")?;
            Ok(Constraint::Angle(p1, p2, p3, p4, v))
        }
        "perpendicular" => {
            let p1 = json_usize(val, "p1")?;
            let p2 = json_usize(val, "p2")?;
            let p3 = json_usize(val, "p3")?;
            let p4 = json_usize(val, "p4")?;
            Ok(Constraint::Perpendicular(p1, p2, p3, p4))
        }
        "parallel" => {
            let p1 = json_usize(val, "p1")?;
            let p2 = json_usize(val, "p2")?;
            let p3 = json_usize(val, "p3")?;
            let p4 = json_usize(val, "p4")?;
            Ok(Constraint::Parallel(p1, p2, p3, p4))
        }
        _ => Err(WasmError::InvalidInput {
            reason: format!("unknown constraint type: {ty}"),
        }
        .into()),
    }
}

// ── 2D polygon helpers ────────────────────────────────────────────

/// Parse flat `[x,y, ...]` coordinates into `Vec<Point2>`.
pub fn parse_polygon_2d(coords: &[f64]) -> Result<Vec<Point2>, JsError> {
    if !coords.len().is_multiple_of(2) || coords.len() < 6 {
        return Err(WasmError::InvalidInput {
            reason: "polygon needs at least 3 points (6 coordinates)".into(),
        }
        .into());
    }
    for (i, &c) in coords.iter().enumerate() {
        crate::error::validate_size(c, &format!("coordinate {i}"))?;
    }
    Ok(coords
        .chunks_exact(2)
        .map(|c| Point2::new(c[0], c[1]))
        .collect())
}

/// Check if two 2D polygons overlap using vertex containment + edge crossing.
pub fn polygons_overlap_2d(a: &[Point2], b: &[Point2]) -> bool {
    use brepkit_math::predicates::point_in_polygon;

    // Check if any vertex of A is inside B or vice versa.
    for p in a {
        if point_in_polygon(*p, b) {
            return true;
        }
    }
    for p in b {
        if point_in_polygon(*p, a) {
            return true;
        }
    }

    // Check edge crossings.
    for i in 0..a.len() {
        let a1 = a[i];
        let a2 = a[(i + 1) % a.len()];
        for j in 0..b.len() {
            let b1 = b[j];
            let b2 = b[(j + 1) % b.len()];
            if segments_intersect_2d(a1, a2, b1, b2) {
                return true;
            }
        }
    }
    false
}

/// Test if two 2D line segments intersect (proper crossing).
pub fn segments_intersect_2d(a1: Point2, a2: Point2, b1: Point2, b2: Point2) -> bool {
    use brepkit_math::polygon2d::cross_2d;
    let d1 = cross_2d(b1, b2, a1);
    let d2 = cross_2d(b1, b2, a2);
    let d3 = cross_2d(a1, a2, b1);
    let d4 = cross_2d(a1, a2, b2);

    ((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0))
        && ((d3 > 0.0 && d4 < 0.0) || (d3 < 0.0 && d4 > 0.0))
}

#[cfg(test)]
mod fillet_tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use brepkit_math::madd::Madd;

    use std::collections::HashSet;

    use brepkit_topology::Topology;
    use brepkit_topology::edge::EdgeId;
    use brepkit_topology::solid::SolidId;

    use super::{try_chamfer, try_fillet, try_fillet_variable};

    fn solid_edge_ids(topo: &Topology, solid_id: SolidId) -> Vec<EdgeId> {
        let solid = topo.solid(solid_id).expect("solid");
        let shell = topo.shell(solid.outer_shell()).expect("shell");
        let mut seen = HashSet::new();
        let mut edges = Vec::new();
        for &fid in shell.faces() {
            let face = topo.face(fid).expect("face");
            let wire = topo.wire(face.outer_wire()).expect("wire");
            for oe in wire.edges() {
                if seen.insert(oe.edge().index()) {
                    edges.push(oe.edge());
                }
            }
        }
        edges
    }

    fn solid_topology_fingerprint(topo: &Topology, solid_id: SolidId) -> Vec<String> {
        let shell = topo
            .shell(topo.solid(solid_id).expect("solid").outer_shell())
            .expect("shell");
        shell
            .faces()
            .iter()
            .map(|&face_id| {
                let face = topo.face(face_id).expect("face");
                let wires = std::iter::once(face.outer_wire())
                    .chain(face.inner_wires().iter().copied())
                    .map(|wire_id| {
                        topo.wire(wire_id)
                            .expect("wire")
                            .edges()
                            .iter()
                            .map(|edge| format!("{}:{}", edge.edge().index(), edge.is_forward()))
                            .collect::<Vec<_>>()
                            .join(",")
                    })
                    .collect::<Vec<_>>()
                    .join(";");
                format!(
                    "{}:{}:{wires}",
                    face.surface().type_tag(),
                    face.is_reversed()
                )
            })
            .collect()
    }

    // gh #2432: a blend rolled each failed trim back from a copy of the whole
    // topology, and looked through every wire in it for the users of an edge
    // that it split, so its time grew with the shapes that it did not touch
    // (27 times as long for this fillet among 20,000 other boxes, 12 times
    // for this chamfer). The least of five runs keeps the ratio steady on a
    // busy machine.
    #[test]
    fn a_blend_costs_the_same_among_other_shapes() {
        type Blend = fn(&mut Topology, SolidId, &[EdgeId]) -> SolidId;
        const BATCH: usize = 8;
        let fillet: Blend = |topo, solid, edges| try_fillet(topo, solid, edges, 1.0).unwrap();
        let chamfer: Blend = |topo, solid, edges| try_chamfer(topo, solid, edges, 1.0).unwrap();
        // A chamfer takes well under a millisecond, so one slow pass of a
        // shared CI runner can move a single sample past the bound. Each
        // sample times a batch of blends, and the two topologies take their
        // samples in turn so a slow spell reaches both.
        let measure = |topo: &mut Topology, blend: Blend| {
            let boxes: Vec<(SolidId, Vec<EdgeId>)> = (0..BATCH)
                .map(|_| {
                    let solid =
                        brepkit_operations::primitives::make_box(topo, 20.0, 20.0, 20.0).unwrap();
                    (solid, solid_edge_ids(topo, solid))
                })
                .collect();
            let mut made = Vec::with_capacity(BATCH);
            let start = std::time::Instant::now();
            for (solid, edges) in &boxes {
                let before = (topo.num_edges(), topo.num_wires(), topo.num_faces());
                blend(topo, *solid, edges);
                made.push((
                    topo.num_edges() - before.0,
                    topo.num_wires() - before.1,
                    topo.num_faces() - before.2,
                ));
            }
            (start.elapsed().as_secs_f64(), made)
        };
        for (name, blend) in [("fillet", fillet), ("chamfer", chamfer)] {
            let mut alone = Topology::new();
            let mut crowded = Topology::new();
            for _ in 0..20_000 {
                brepkit_operations::primitives::make_box(&mut crowded, 10.0, 10.0, 10.0).unwrap();
            }
            let (mut time_alone, mut time_crowded) = (f64::INFINITY, f64::INFINITY);
            for _ in 0..5 {
                let (t, made_alone) = measure(&mut alone, blend);
                time_alone = time_alone.min(t);
                let (t, made_crowded) = measure(&mut crowded, blend);
                time_crowded = time_crowded.min(t);
                assert_eq!(
                    made_alone, made_crowded,
                    "{name}: the entities a blend makes must not depend on the other shapes"
                );
            }
            assert!(
                time_crowded < 3.0 * time_alone,
                "{name}: {time_crowded:.6} s among 20,000 other boxes, {time_alone:.6} s alone \
                 (each for {BATCH} blends)"
            );
        }
    }

    // The wasm `fillet` binding (and its batch sibling) route through
    // `try_fillet`. Filleting all 12 box edges must return the exact corrected
    // `FilletBuilder` topology and remove only the rounded slivers (volume
    // ≈975.6 for a 10³ box at r=1), not regress to the builder's historical
    // corner over-removal.
    #[test]
    fn try_fillet_all_box_edges_no_corner_over_removal() {
        let mut topo = Topology::new();
        let cube = brepkit_operations::primitives::make_box(&mut topo, 10.0, 10.0, 10.0).unwrap();
        let edges = solid_edge_ids(&topo, cube);
        assert_eq!(edges.len(), 12, "box should have 12 edges");

        let result = try_fillet(&mut topo, cube, &edges, 1.0).expect("all-edges fillet");
        let vol = brepkit_operations::measure::solid_volume(&topo, result, 0.01).unwrap();
        assert!(
            vol > 970.0 && vol < 1000.0,
            "filleted box volume should be ≈975.6, got {vol}"
        );
        let production_fingerprint = solid_topology_fingerprint(&topo, result);
        let mut direct_topo = Topology::new();
        let direct_cube =
            brepkit_operations::primitives::make_box(&mut direct_topo, 10.0, 10.0, 10.0).unwrap();
        let direct_edges = solid_edge_ids(&direct_topo, direct_cube);
        let direct = brepkit_operations::blend_ops::fillet_v2(
            &mut direct_topo,
            direct_cube,
            &direct_edges,
            1.0,
        )
        .expect("direct FilletBuilder result");
        assert_eq!(
            production_fingerprint,
            solid_topology_fingerprint(&direct_topo, direct.solid),
            "production dispatch must publish the corrected FilletBuilder result directly"
        );
    }

    // gh #967: filleting a plain cylinder's circular rim used to remove ~37%
    // of the volume. The corrected builder now rounds both rims into exact
    // quarter-torus bands, and the production validator accepts only the
    // watertight result (≈6275.7, a ~0.12% rim round) — never the corrupt
    // ~3978 rolling-ball result.
    #[test]
    fn try_fillet_cylinder_rim_rounds_not_corrupts() {
        use brepkit_topology::face::FaceSurface;

        let mut topo = Topology::new();
        let cyl = brepkit_operations::primitives::make_cylinder(&mut topo, 10.0, 20.0).unwrap();
        let raw = brepkit_operations::measure::solid_volume(&topo, cyl, 0.01).unwrap();
        let edges = solid_edge_ids(&topo, cyl);

        let result = try_fillet(&mut topo, cyl, &edges, 0.5).expect("rim fillet");
        let vol = brepkit_operations::measure::solid_volume(&topo, result, 0.01).unwrap();

        // A tiny rim round — well under 1% removed, never the −37% corruption.
        assert!(
            vol < raw && vol > raw * 0.99,
            "cylinder rim fillet should round (~{:.0}), got {vol} vs raw {raw}",
            raw * 0.999
        );
        let sh = topo
            .shell(topo.solid(result).unwrap().outer_shell())
            .unwrap();
        let torus_count = sh
            .faces()
            .iter()
            .filter(|&&fid| matches!(topo.face(fid).unwrap().surface(), FaceSurface::Torus(_)))
            .count();
        assert_eq!(torus_count, 2, "both rims round into toroidal bands");
        assert!(
            brepkit_operations::validate::validate_solid(&topo, result)
                .unwrap()
                .is_valid(),
            "rounded rim solid must be watertight"
        );
    }

    // An obround prism whose ends are single half circles, its profile wound
    // as brepjs winds it: one straight bottom edge alone takes off its prism,
    // flat at both tangent arcs, and the whole bottom loop its ring, through
    // the same path the binding takes.
    #[test]
    fn try_chamfer_follows_an_obrounds_tangent_edges() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::vec::{Point3, Vec3};
        use brepkit_topology::edge::{Edge, EdgeCurve};
        use brepkit_topology::face::{Face, FaceSurface};
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        use std::f64::consts::PI;

        let obround = |topo: &mut Topology| {
            let mut p = |x, y| topo.add_vertex(Vertex::new(Point3::new(x, y, 0.0), 1e-7));
            let (a, b, c, d) = (p(0.0, -8.0), p(0.0, 8.0), p(40.0, 8.0), p(40.0, -8.0));
            let arc = |cx| {
                let down = Vec3::new(0.0, 0.0, -1.0);
                EdgeCurve::Circle(Circle3D::new(Point3::new(cx, 0.0, 0.0), down, 8.0).unwrap())
            };
            let sides = [
                (a, b, arc(0.0)),
                (b, c, EdgeCurve::Line),
                (c, d, arc(40.0)),
                (d, a, EdgeCurve::Line),
            ];
            let edges = sides
                .into_iter()
                .map(|(s, e, curve)| OrientedEdge::new(topo.add_edge(Edge::new(s, e, curve)), true))
                .collect();
            let wire = topo.add_wire(Wire::new(edges, true).unwrap());
            let plane = FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, -1.0),
                d: 0.0,
            };
            let face = topo.add_face(Face::new(wire, vec![], plane));
            let up = Vec3::new(0.0, 0.0, 1.0);
            brepkit_operations::extrude::extrude(topo, face, up, 10.0).unwrap()
        };
        let plain = (640.0 + 64.0 * PI) * 10.0;

        let mut topo = Topology::new();
        let solid = obround(&mut topo);
        let at_z0 = |topo: &Topology, e| {
            let edge = topo.edge(e).unwrap();
            [edge.start(), edge.end()]
                .iter()
                .all(|&v| topo.vertex(v).unwrap().point().z().abs() < 1e-9)
        };
        let loop_edges: Vec<_> = solid_edge_ids(&topo, solid)
            .into_iter()
            .filter(|&e| at_z0(&topo, e))
            .collect();
        let line = *loop_edges
            .iter()
            .find(|&&e| matches!(topo.edge(e).unwrap().curve(), EdgeCurve::Line))
            .unwrap();

        let one = try_chamfer(&mut topo, solid, &[line], 1.0).unwrap();
        let volume = brepkit_operations::measure::solid_volume(&topo, one, 0.001).unwrap();
        assert!((volume - (plain - 20.0)).abs() < 1e-6, "{volume}");

        let ring = try_chamfer(&mut topo, solid, &loop_edges, 1.0).unwrap();
        let volume = brepkit_operations::measure::solid_volume(&topo, ring, 0.001).unwrap();
        let removed = 40.0 + PI * (8.0 - 1.0 / 3.0);
        assert!((volume - (plain - removed)).abs() < 1e-6, "{volume}");
    }

    // An L bracket whose inside edge is filleted at 5, then two outer corner
    // edges chamfered by 3: the chamfers take two 3 x 3 triangles 8 tall,
    // 72 in all, from the filleted solid, as from the bare L.
    #[test]
    fn try_chamfer_cuts_a_filleted_bracket() {
        use brepkit_math::mat::Mat4;
        use brepkit_math::vec::Point3;
        use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};

        let near = |topo: &Topology, s, p: Point3| {
            solid_edge_ids(topo, s)
                .into_iter()
                .min_by(|&a, &b| {
                    let reach = |e| {
                        let edge = topo.edge(e).unwrap();
                        let (x, y) = (
                            topo.vertex(edge.start()).unwrap().point(),
                            topo.vertex(edge.end()).unwrap().point(),
                        );
                        (Point3::new(
                            f64::midpoint(x.x(), y.x()),
                            f64::midpoint(x.y(), y.y()),
                            f64::midpoint(x.z(), y.z()),
                        ) - p)
                            .length()
                    };
                    reach(a).total_cmp(&reach(b))
                })
                .unwrap()
        };
        for fillet_first in [true, false] {
            let mut topo = Topology::new();
            let base =
                brepkit_operations::primitives::make_box(&mut topo, 80.0, 50.0, 8.0).unwrap();
            let wall =
                brepkit_operations::primitives::make_box(&mut topo, 80.0, 8.0, 42.0).unwrap();
            brepkit_operations::transform::transform_solid(
                &mut topo,
                wall,
                &Mat4::translation(0.0, 42.0, 8.0),
            )
            .unwrap();
            let simplify = BooleanOptions {
                unify_faces: true,
                ..Default::default()
            };
            let mut solid =
                boolean_with_options(&mut topo, BooleanOp::Fuse, base, wall, simplify).unwrap();
            if fillet_first {
                let inside = near(&topo, solid, Point3::new(40.0, 42.0, 8.0));
                solid = try_fillet(&mut topo, solid, &[inside], 5.0).unwrap();
                assert!(
                    brepkit_topology::explorer::solid_faces(&topo, solid)
                        .unwrap()
                        .iter()
                        .any(|&f| !topo.face(f).unwrap().surface().is_planar()),
                    "the fillet should leave a round, not a bevel"
                );
            }
            let before = brepkit_operations::measure::solid_volume(&topo, solid, 0.01).unwrap();
            let corners = [
                near(&topo, solid, Point3::new(80.0, 0.0, 4.0)),
                near(&topo, solid, Point3::new(0.0, 0.0, 4.0)),
            ];
            let cut = try_chamfer(&mut topo, solid, &corners, 3.0).unwrap();
            let after = brepkit_operations::measure::solid_volume(&topo, cut, 0.01).unwrap();
            assert!(
                (before - after - 72.0).abs() < 1e-3 * 72.0,
                "fillet first {fillet_first}: {before} became {after}"
            );
            assert!(
                brepkit_operations::validate::validate_solid(&topo, cut)
                    .unwrap()
                    .is_valid()
            );
        }
    }

    /// A 10 cube less a 3 cube cavity at `corner`, and its top edge along
    /// x at y = 0.
    fn hollow_block(
        topo: &mut Topology,
        corner: (f64, f64, f64),
    ) -> (SolidId, brepkit_topology::edge::EdgeId) {
        use brepkit_operations::boolean::{BooleanOp, boolean};

        let block = brepkit_operations::primitives::make_box(topo, 10.0, 10.0, 10.0).unwrap();
        let cube = brepkit_operations::primitives::make_box(topo, 3.0, 3.0, 3.0).unwrap();
        brepkit_operations::transform::transform_solid(
            topo,
            cube,
            &brepkit_math::mat::Mat4::translation(corner.0, corner.1, corner.2),
        )
        .unwrap();
        let hollow = boolean(topo, BooleanOp::Cut, block, cube).unwrap();
        let edge = solid_edge_ids(topo, hollow)
            .into_iter()
            .find(|&e| {
                let edge = topo.edge(e).unwrap();
                [edge.start(), edge.end()].iter().all(|&v| {
                    let p = topo.vertex(v).unwrap().point();
                    p.y().abs() < 1e-9 && (p.z() - 10.0).abs() < 1e-9
                })
            })
            .unwrap();
        (hollow, edge)
    }

    /// The largest distance from a NURBS face of `solid` to the points along its
    /// edges, read at eight interior samples per edge. `None` for a face whose
    /// surface does not project a point.
    fn nurbs_edge_gap(
        topo: &brepkit_topology::Topology,
        solid: brepkit_topology::solid::SolidId,
    ) -> Option<f64> {
        use brepkit_topology::face::FaceSurface;
        let mut widest = 0.0_f64;
        for face_id in brepkit_topology::explorer::solid_faces(topo, solid).ok()? {
            let face = topo.face(face_id).ok()?;
            let surface = face.surface();
            if !matches!(surface, FaceSurface::Nurbs(_)) {
                continue;
            }
            for edge_id in brepkit_topology::explorer::face_edges(topo, face_id).ok()? {
                let edge = topo.edge(edge_id).ok()?;
                let a = topo.vertex(edge.start()).ok()?.point();
                let b = topo.vertex(edge.end()).ok()?.point();
                let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
                for k in 1..8 {
                    let p = edge.curve().evaluate_with_endpoints(
                        (t1 - t0).madd(f64::from(k) / 8.0, t0),
                        a,
                        b,
                    );
                    let (u, v) = surface.project_point(p)?;
                    widest = widest.max((surface.evaluate(u, v)? - p).length());
                }
            }
        }
        Some(widest)
    }

    /// A box's top front edge, 40 long, filleted along a radius running 2
    /// to 5 straight or along a smooth step, and along a constant 2 given as
    /// a law: each is a round inside the box, its band ending in arcs on the
    /// end faces and holding its edges, and the solid loses
    /// `(1 − π/4) ∫ r²` along the edge.
    #[test]
    fn try_fillet_variable_rounds_an_edge() {
        use brepkit_operations::fillet::FilletRadiusLaw;
        use std::f64::consts::FRAC_PI_4;

        // Simpson's rule over the step's square, a polynomial of degree six.
        let stepped = |t: f64| 3.0_f64.madd(t * t * 2.0_f64.madd(-t, 3.0), 2.0).powi(2);
        let steps = 600;
        let simpson: f64 = (0..=steps)
            .map(|k| {
                let weight = if k == 0 || k == steps {
                    1.0
                } else if k % 2 == 1 {
                    4.0
                } else {
                    2.0
                };
                weight * stepped(f64::from(k) / f64::from(steps))
            })
            .sum::<f64>()
            / (3.0 * f64::from(steps));
        for (law, removed) in [
            (
                FilletRadiusLaw::Linear {
                    start: 2.0,
                    end: 5.0,
                },
                (1.0 - FRAC_PI_4) * 40.0 * (4.0 + 10.0 + 25.0) / 3.0,
            ),
            (
                FilletRadiusLaw::SCurve {
                    start: 2.0,
                    end: 5.0,
                },
                (1.0 - FRAC_PI_4) * 40.0 * simpson,
            ),
            (
                FilletRadiusLaw::Constant(2.0),
                (1.0 - FRAC_PI_4) * 4.0 * 40.0,
            ),
        ] {
            let mut topo = Topology::new();
            let block =
                brepkit_operations::primitives::make_box(&mut topo, 40.0, 30.0, 20.0).unwrap();
            let edge = solid_edge_ids(&topo, block)
                .into_iter()
                .find(|&e| {
                    let edge = topo.edge(e).unwrap();
                    [edge.start(), edge.end()].iter().all(|&v| {
                        let p = topo.vertex(v).unwrap().point();
                        p.y().abs() < 1e-9 && (p.z() - 20.0).abs() < 1e-9
                    })
                })
                .unwrap();
            let rounded = try_fillet_variable(&mut topo, block, &[(edge, law.clone())]).unwrap();
            assert!(
                brepkit_operations::validate::validate_solid(&topo, rounded)
                    .unwrap()
                    .is_valid()
            );
            let arcs = solid_edge_ids(&topo, rounded)
                .into_iter()
                .filter(|&e| {
                    matches!(
                        topo.edge(e).unwrap().curve(),
                        brepkit_topology::edge::EdgeCurve::Circle(_)
                    )
                })
                .count();
            assert_eq!(arcs, 2, "{law:?}");
            let gap = nurbs_edge_gap(&topo, rounded).unwrap();
            assert!(gap < 1e-6, "{law:?}: an edge {gap} off its band");
            let bounds = brepkit_operations::measure::solid_bounding_box(&topo, rounded).unwrap();
            assert!(
                bounds.min.y() > -1e-9 && bounds.max.z() < 20.0 + 1e-9,
                "{bounds:?}"
            );
            let volume = brepkit_operations::measure::solid_volume(&topo, rounded, 0.01).unwrap();
            let expected = 24000.0 - removed;
            assert!(
                (volume - expected).abs() < 1e-2 * removed,
                "{law:?}: volume {volume}, expected {expected}"
            );
        }
    }

    /// A fillet along a law is refused an edge of another box, alone or
    /// with one of its own, and an edge of its cavity: a planar rebuild
    /// would skip them and still return a new solid.
    #[test]
    fn try_fillet_variable_refuses_edges_it_cannot_round() {
        use brepkit_operations::fillet::FilletRadiusLaw;
        let law = FilletRadiusLaw::Linear {
            start: 1.0,
            end: 2.0,
        };
        let mut topo = Topology::new();
        let (hollow, edge) = hollow_block(&mut topo, (3.5, 3.5, 3.5));
        let other = brepkit_operations::primitives::make_box(&mut topo, 10.0, 10.0, 10.0).unwrap();
        let foreign = solid_edge_ids(&topo, other)[0];
        let mut cavity_edges = Vec::new();
        for &shell in topo.solid(hollow).unwrap().inner_shells() {
            for &face in topo.shell(shell).unwrap().faces() {
                cavity_edges.extend(brepkit_topology::explorer::face_edges(&topo, face).unwrap());
            }
        }
        for edges in [vec![foreign], vec![edge, foreign], vec![cavity_edges[0]]] {
            let laws: Vec<_> = edges.iter().map(|&e| (e, law.clone())).collect();
            assert!(
                try_fillet_variable(&mut topo, hollow, &laws).is_err(),
                "{edges:?}"
            );
        }
    }

    /// A rod's top rim filleted along a law, with the seam of its wall in the
    /// pick, loses the ring the rim's round takes alone. The line where a
    /// round runs out on a block's face has no angle to round, and a pick
    /// with it is refused.
    #[test]
    fn try_fillet_variable_passes_over_a_seam_and_refuses_a_smooth_edge() {
        use brepkit_operations::fillet::FilletRadiusLaw;
        use brepkit_operations::measure::solid_volume;
        use std::f64::consts::{FRAC_PI_4, PI};

        let law = FilletRadiusLaw::Constant(1.0);
        let mut topo = Topology::new();
        let rod = brepkit_operations::primitives::make_cylinder(&mut topo, 3.0, 10.0).unwrap();
        let laws: Vec<_> = solid_edge_ids(&topo, rod)
            .into_iter()
            .map(|e| (e, law.clone()))
            .collect();
        assert_eq!(laws.len(), 3, "two rims and the seam");
        let rounded = try_fillet_variable(&mut topo, rod, &laws).unwrap();
        let volume = solid_volume(&topo, rounded, 0.001).unwrap();
        let off_wall = (10.0 - 3.0 * PI) / (12.0 - 3.0 * PI);
        let ring = (1.0 - FRAC_PI_4) * 2.0 * PI * (3.0 - off_wall);
        let expected = PI * 90.0 - 2.0 * ring;
        assert!((volume - expected).abs() < 1e-6, "{volume}, {expected}");

        let block = brepkit_operations::primitives::make_box(&mut topo, 20.0, 20.0, 10.0).unwrap();
        let upright = |topo: &Topology, solid, x: f64, y: f64| {
            solid_edge_ids(topo, solid)
                .into_iter()
                .find(|&e| {
                    let edge = topo.edge(e).unwrap();
                    [edge.start(), edge.end()].iter().all(|&v| {
                        let p = topo.vertex(v).unwrap().point();
                        (p.x() - x).hypot(p.y() - y) < 1e-6
                    })
                })
                .unwrap()
        };
        let corner = upright(&topo, block, 0.0, 0.0);
        let block = try_fillet(&mut topo, block, &[corner], 3.0).unwrap();
        let sharp = upright(&topo, block, 20.0, 20.0);
        let smooth = upright(&topo, block, 3.0, 0.0);
        try_fillet_variable(&mut topo, block, &[(sharp, law.clone())]).unwrap();
        for edges in [vec![smooth], vec![sharp, smooth]] {
            let laws: Vec<_> = edges.iter().map(|&e| (e, law.clone())).collect();
            assert!(
                try_fillet_variable(&mut topo, block, &laws).is_err(),
                "{edges:?}"
            );
        }
    }

    /// A wall in two planes that differ by a few millionths of a radian, as an
    /// imported part can hold, has no angle to round where they meet: a pick
    /// with that edge is refused, and a wall bent by a degree is rounded.
    #[test]
    fn try_fillet_variable_refuses_a_crease_too_slight_to_round() {
        use brepkit_math::vec::{Point3, Vec3};
        use brepkit_operations::extrude::extrude;
        use brepkit_operations::fillet::FilletRadiusLaw;
        use brepkit_operations::measure::solid_volume;
        use brepkit_topology::builder::{make_planar_face_from_wire, make_polygon_wire};

        let law = FilletRadiusLaw::Constant(0.5);
        for (bend, rounds) in [
            (2e-6_f64, false),
            (-2e-6, false),
            (1e-4, false),
            (-1e-4, false),
            (0.02, true),
            (-0.02, true),
        ] {
            let mut topo = Topology::new();
            let outline = [
                (0.0, 0.0),
                (10.0, 0.0),
                (20.0, 10.0 * bend),
                (20.0, 20.0),
                (0.0, 20.0),
            ]
            .map(|(x, y)| Point3::new(x, y, 0.0));
            let base = make_polygon_wire(&mut topo, &outline, 1e-7).unwrap();
            let base = make_planar_face_from_wire(&mut topo, base).unwrap();
            let solid = extrude(&mut topo, base, Vec3::new(0.0, 0.0, 1.0), 10.0).unwrap();
            let upright = |x: f64, y: f64| {
                solid_edge_ids(&topo, solid)
                    .into_iter()
                    .find(|&e| {
                        let edge = topo.edge(e).unwrap();
                        [edge.start(), edge.end()].iter().all(|&v| {
                            let p = topo.vertex(v).unwrap().point();
                            (p.x() - x).hypot(p.y() - y) < 1e-6
                        })
                    })
                    .unwrap()
            };
            let laws = [(20.0, 20.0), (10.0, 0.0)].map(|(x, y)| (upright(x, y), law.clone()));
            let before = solid_volume(&topo, solid, 0.001).unwrap();
            let rounded = try_fillet_variable(&mut topo, solid, &laws);
            assert_eq!(rounded.is_ok(), rounds, "bent by {bend}");
            let sharp = try_fillet_variable(&mut topo, solid, &laws[..1]).unwrap();
            for solid in rounded.into_iter().chain([sharp]) {
                let took = before - solid_volume(&topo, solid, 0.001).unwrap();
                let round = (1.0 - std::f64::consts::FRAC_PI_4) * 0.25 * 10.0;
                assert!((took - round).abs() < 1e-4, "bent by {bend}: took {took}");
            }
        }
    }

    /// An upright edge of two boxes fused into an L, rounded along a law with
    /// a line of the pick where their tops meet in one plane: the round ends
    /// in arcs, as it does alone. That line alone is refused.
    #[test]
    fn try_fillet_variable_keeps_a_rounds_arcs_with_a_flat_seam_in_the_pick() {
        use brepkit_operations::boolean::{BooleanOp, boolean};
        use brepkit_operations::fillet::FilletRadiusLaw;
        use brepkit_operations::primitives::make_box;

        let law = FilletRadiusLaw::Linear {
            start: 0.5,
            end: 1.0,
        };
        let mut topo = Topology::new();
        let a = make_box(&mut topo, 10.0, 4.0, 3.0).unwrap();
        let b = make_box(&mut topo, 4.0, 10.0, 3.0).unwrap();
        let l = boolean(&mut topo, BooleanOp::Fuse, a, b).unwrap();
        let along = |ends: [[f64; 3]; 2]| {
            solid_edge_ids(&topo, l)
                .into_iter()
                .find(|&e| {
                    let edge = topo.edge(e).unwrap();
                    [edge.start(), edge.end()].iter().all(|&v| {
                        let p = topo.vertex(v).unwrap().point();
                        ends.iter()
                            .any(|q| (p.x() - q[0]).hypot(p.y() - q[1]).hypot(p.z() - q[2]) < 1e-6)
                    })
                })
                .unwrap()
        };
        let sharp = along([[10.0, 0.0, 0.0], [10.0, 0.0, 3.0]]);
        let seam = along([[4.0, 0.0, 3.0], [4.0, 4.0, 3.0]]);
        for picks in [vec![sharp], vec![sharp, seam]] {
            let laws: Vec<_> = picks.iter().map(|&e| (e, law.clone())).collect();
            let rounded = try_fillet_variable(&mut topo, l, &laws).unwrap();
            let arcs = solid_edge_ids(&topo, rounded)
                .into_iter()
                .filter(|&e| {
                    matches!(
                        topo.edge(e).unwrap().curve(),
                        brepkit_topology::edge::EdgeCurve::Circle(_)
                    )
                })
                .count();
            assert_eq!(arcs, 2, "{picks:?}");
        }
        assert!(try_fillet_variable(&mut topo, l, &[(seam, law)]).is_err());
    }

    /// A chamfer of a hollow block keeps a cavity of its own: moving the
    /// result leaves the input's cavity where it was. A chamfer that would
    /// open a cavity 0.05 behind the front face is refused.
    #[test]
    fn try_chamfer_keeps_a_cavity_of_its_own() {
        let mut topo = Topology::new();
        let (hollow, edge) = hollow_block(&mut topo, (3.5, 3.5, 3.5));
        let cut = try_chamfer(&mut topo, hollow, &[edge], 1.0).unwrap();
        let volume = brepkit_operations::measure::solid_volume(&topo, cut, 0.01).unwrap();
        assert!((volume - (1000.0 - 27.0 - 5.0)).abs() < 1e-6, "{volume}");
        let input_cavity = topo.solid(hollow).unwrap().inner_shells()[0];
        assert_ne!(topo.solid(cut).unwrap().inner_shells(), &[input_cavity]);
        brepkit_operations::transform::transform_solid(
            &mut topo,
            cut,
            &brepkit_math::mat::Mat4::translation(0.0, 0.0, 100.0),
        )
        .unwrap();
        for &face in topo.shell(input_cavity).unwrap().faces() {
            for v in brepkit_topology::explorer::face_vertices(&topo, face).unwrap() {
                let z = topo.vertex(v).unwrap().point().z();
                assert!(
                    (3.5 - 1e-9..=6.5 + 1e-9).contains(&z),
                    "input cavity at z {z}"
                );
            }
        }

        let mut topo = Topology::new();
        let (near, edge) = hollow_block(&mut topo, (3.5, 0.05, 6.5));
        assert!(try_chamfer(&mut topo, near, &[edge], 1.0).is_err());
    }

    /// A chamfer naming an edge of a hollow block's cavity, alone or with an
    /// outer edge, is refused rather than chamfering the outer edge and
    /// dropping the cavity's.
    #[test]
    fn try_chamfer_refuses_a_cavitys_edge() {
        let mut topo = Topology::new();
        let (hollow, edge) = hollow_block(&mut topo, (3.5, 3.5, 3.5));
        let cavity = topo.solid(hollow).unwrap().inner_shells()[0];
        let cavity_face = topo.shell(cavity).unwrap().faces()[0];
        let cavity_edge = brepkit_topology::explorer::face_edges(&topo, cavity_face).unwrap()[0];
        assert!(try_chamfer(&mut topo, hollow, &[edge, cavity_edge], 0.5).is_err());
        assert!(try_chamfer(&mut topo, hollow, &[cavity_edge], 0.5).is_err());
        assert!(try_chamfer(&mut topo, hollow, &[edge], 0.5).is_ok());
    }

    /// A chamfer naming an edge of another solid is refused rather than
    /// chamfering the rest.
    #[test]
    fn try_chamfer_refuses_an_edge_off_the_solid() {
        let mut topo = Topology::new();
        let a = brepkit_operations::primitives::make_box(&mut topo, 10.0, 10.0, 10.0).unwrap();
        let b = brepkit_operations::primitives::make_box(&mut topo, 10.0, 10.0, 10.0).unwrap();
        let edges = [solid_edge_ids(&topo, a)[0], solid_edge_ids(&topo, b)[0]];
        assert!(try_chamfer(&mut topo, a, &edges, 1.0).is_err());
    }

    /// A 0.002 chamfer round the top rim of a cylinder of radius 0.01 and
    /// height 0.03 is kept: its curves mesh finely enough for the check.
    #[test]
    fn try_chamfer_keeps_a_small_cylinders_rim_chamfer() {
        let mut topo = Topology::new();
        let cyl = brepkit_operations::primitives::make_cylinder(&mut topo, 0.01, 0.03).unwrap();
        let rim = solid_edge_ids(&topo, cyl)
            .into_iter()
            .find(|&e| {
                let edge = topo.edge(e).unwrap();
                matches!(edge.curve(), brepkit_topology::edge::EdgeCurve::Circle(c)
                    if c.center().z() > 0.02)
            })
            .unwrap();
        let cut = try_chamfer(&mut topo, cyl, &[rim], 0.002).unwrap();
        let volume = brepkit_operations::measure::solid_volume(&topo, cut, 1e-5).unwrap();
        let full = std::f64::consts::PI * 1e-4 * 0.03;
        assert!(volume < full && volume > 0.97 * full, "{volume} of {full}");
    }

    /// A 0.002 chamfer round the top rim of a cylinder of radius 0.01 and
    /// height 100 is kept: the part is long, but its curves are small.
    #[test]
    fn try_chamfer_keeps_a_slender_cylinders_rim_chamfer() {
        let mut topo = Topology::new();
        let cyl = brepkit_operations::primitives::make_cylinder(&mut topo, 0.01, 100.0).unwrap();
        let rim = solid_edge_ids(&topo, cyl)
            .into_iter()
            .find(|&e| {
                let edge = topo.edge(e).unwrap();
                matches!(edge.curve(), brepkit_topology::edge::EdgeCurve::Circle(c)
                    if c.center().z() > 50.0)
            })
            .unwrap();
        let cut = try_chamfer(&mut topo, cyl, &[rim], 0.002).unwrap();
        let volume = brepkit_operations::measure::solid_volume(&topo, cut, 1e-5).unwrap();
        let full = std::f64::consts::PI * 1e-4 * 100.0;
        assert!(volume < full && volume > 0.999 * full, "{volume} of {full}");
    }

    /// The same cylinder turned to run along the cube's diagonal, its top
    /// rim chamfered alike, is kept too, though its axis-aligned box is some
    /// 58 across every way: the gate reads the part's thickness across the
    /// box that fits it, which turning leaves alone.
    #[test]
    fn try_chamfer_keeps_a_turned_slender_cylinders_rim_chamfer() {
        let mut topo = Topology::new();
        let cyl = brepkit_operations::primitives::make_cylinder(&mut topo, 0.01, 100.0).unwrap();
        let tilt = (1.0_f64 / 2.0_f64.sqrt()).atan();
        let turn = brepkit_math::mat::Mat4::rotation_x(-tilt)
            * brepkit_math::mat::Mat4::rotation_y(std::f64::consts::FRAC_PI_4);
        brepkit_operations::transform::transform_solid(&mut topo, cyl, &turn).unwrap();
        let rim = solid_edge_ids(&topo, cyl)
            .into_iter()
            .find(|&e| {
                let edge = topo.edge(e).unwrap();
                matches!(edge.curve(), brepkit_topology::edge::EdgeCurve::Circle(c)
                    if c.center().z() > 30.0)
            })
            .unwrap();
        let cut = try_chamfer(&mut topo, cyl, &[rim], 0.002).unwrap();
        let volume = brepkit_operations::measure::solid_volume(&topo, cut, 1e-5).unwrap();
        let full = std::f64::consts::PI * 1e-4 * 100.0;
        assert!(volume < full && volume > 0.999 * full, "{volume} of {full}");
    }

    /// A chamfer of 2e-5 on a box of side 1e-4 is kept: its volume of about
    /// 1e-12 is small only at that scale.
    #[test]
    fn try_chamfer_keeps_a_small_parts_chamfer() {
        let mut topo = Topology::new();
        let b = brepkit_operations::primitives::make_box(&mut topo, 1e-4, 1e-4, 1e-4).unwrap();
        let edge = solid_edge_ids(&topo, b)[0];
        let cut = try_chamfer(&mut topo, b, &[edge], 2e-5).unwrap();
        let volume = brepkit_operations::measure::solid_volume(&topo, cut, 1e-6).unwrap();
        let expected = 1e-12 - 0.5 * 2e-5 * 2e-5 * 1e-4;
        assert!((volume - expected).abs() < 1e-3 * expected, "{volume}");
    }

    // The issue's pen L: the walking engine cannot close an edge's end at a
    // concave corner, and the cut path can.
    #[test]
    fn try_fillet_rounds_an_edge_ending_at_a_concave_corner() {
        use brepkit_math::vec::{Point3, Vec3};
        use brepkit_topology::edge::{Edge, EdgeCurve};
        use brepkit_topology::face::{Face, FaceSurface};
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::{OrientedEdge, Wire};

        let mut topo = Topology::new();
        let outline = [
            (0.0, 0.0),
            (60.0, 0.0),
            (60.0, 8.0),
            (8.0, 8.0),
            (8.0, 40.0),
            (0.0, 40.0),
        ];
        let vertices: Vec<_> = outline
            .iter()
            .map(|&(x, y)| topo.add_vertex(Vertex::new(Point3::new(x, y, 0.0), 1e-7)))
            .collect();
        let edges: Vec<_> = (0..vertices.len())
            .map(|i| {
                let next = vertices[(i + 1) % vertices.len()];
                OrientedEdge::new(
                    topo.add_edge(Edge::new(vertices[i], next, EdgeCurve::Line)),
                    true,
                )
            })
            .collect();
        let wire = topo.add_wire(Wire::new(edges, true).unwrap());
        let face = topo.add_face(Face::new(
            wire,
            Vec::new(),
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: 0.0,
            },
        ));
        let pen =
            brepkit_operations::extrude::extrude(&mut topo, face, Vec3::new(0.0, 0.0, 1.0), 20.0)
                .unwrap();
        let edge: Vec<EdgeId> = solid_edge_ids(&topo, pen)
            .into_iter()
            .filter(|&e| {
                let data = topo.edge(e).unwrap();
                let (p, q) = (
                    topo.vertex(data.start()).unwrap().point(),
                    topo.vertex(data.end()).unwrap().point(),
                );
                let at = |u: Point3, x: f64, y: f64| {
                    (u.x() - x).abs() < 1e-9 && (u.y() - y).abs() < 1e-9 && u.z().abs() < 1e-9
                };
                (at(p, 8.0, 8.0) && at(q, 8.0, 40.0)) || (at(q, 8.0, 8.0) && at(p, 8.0, 40.0))
            })
            .collect();
        assert_eq!(edge.len(), 1);

        let result = try_fillet(&mut topo, pen, &edge, 0.5).expect("a round to the concave corner");
        let volume = brepkit_operations::measure::solid_volume(&topo, result, 0.001).unwrap();
        let truth = 736.0 * 20.0 - (1.0 - std::f64::consts::FRAC_PI_4) * 0.25 * 32.0;
        assert!((volume - truth).abs() < 1e-6 * truth, "{volume} vs {truth}");
    }

    // A wide rim's chord error alone reads past 1% at the gate's coarse
    // deflection (a plain r = 10 cylinder meshes 1.24% short at 0.1); the
    // exact round must not be rejected for it.
    #[test]
    fn try_fillet_accepts_a_wide_cylinders_rim_round() {
        use std::f64::consts::PI;

        let mut topo = Topology::new();
        let cyl = brepkit_operations::primitives::make_cylinder(&mut topo, 10.0, 20.0).unwrap();
        let top: Vec<EdgeId> = solid_edge_ids(&topo, cyl)
            .into_iter()
            .filter(|&e| {
                let edge = topo.edge(e).unwrap();
                matches!(edge.curve(), brepkit_topology::edge::EdgeCurve::Circle(_))
                    && (topo.vertex(edge.start()).unwrap().point().z() - 20.0).abs() < 1e-9
            })
            .collect();
        assert_eq!(top.len(), 1);

        let result = try_fillet(&mut topo, cyl, &top, 2.0).expect("rim fillet");
        let vol = brepkit_operations::measure::solid_volume(&topo, result, 0.001).unwrap();
        let section = (1.0 - PI / 4.0) * 4.0;
        let centroid = 2.0 * 3.0f64.madd(-PI, 10.0) / (3.0 * (4.0 - PI));
        let truth = PI * 100.0 * 20.0 - 2.0 * PI * (10.0 - centroid) * section;
        assert!((vol - truth).abs() < 1e-6 * truth, "{vol} vs {truth}");
    }

    #[test]
    fn try_fillet_second_pass_does_not_break_solid() {
        // #813: a second fillet whose target edge borders the first fillet's
        // curved blend face must not produce a self-intersecting solid — the
        // volume grew past the base to 1000.30 before the fix; such edges are
        // now rejected unless the result remains valid. Checked over *every*
        // result edge so the guard does not rely on a particular edge ordering.
        let mut topo = Topology::new();
        let cube = brepkit_operations::primitives::make_box(&mut topo, 10.0, 10.0, 10.0).unwrap();
        let edges = solid_edge_ids(&topo, cube);
        let first = try_fillet(&mut topo, cube, &[edges[0], edges[1]], 1.0).expect("first fillet");

        // The scenario under test only exists if the first fillet produced
        // curved blend faces for the later edges to border. Constant-radius
        // planar supports use exact analytic surfaces; walking cases use NURBS.
        let sd = topo.solid(first).expect("solid");
        let sh = topo.shell(sd.outer_shell()).expect("shell");
        let has_blend = sh
            .faces()
            .iter()
            .any(|&fid| topo.face(fid).is_ok_and(|f| !f.surface().is_planar()));
        assert!(has_blend, "first fillet should create curved blend faces");

        // Filleting any filter-eligible single result edge must either return a
        // consistently oriented manifold that does not inflate past the
        // original box (the #813 bug grew it to 1000.30), or report that no
        // engine could construct one. Tangent result edges fail earlier.
        let r_edges = solid_edge_ids(&topo, first);
        let before = brepkit_operations::measure::solid_volume(&topo, first, 0.05).unwrap();
        let mut attempted = 0usize;
        for &e in &r_edges {
            if brepkit_operations::query::filter_filletable_edges(&topo, first, &[e])
                .expect("filter second-pass edge")
                .is_empty()
            {
                continue;
            }
            attempted += 1;
            let mut t = topo.clone();
            match try_fillet(&mut t, first, &[e], 0.5) {
                Ok(s) => {
                    let v2 = brepkit_operations::measure::solid_volume(&t, s, 0.05).unwrap();
                    assert!(
                        (v2 - before).abs() > 1e-6,
                        "second fillet on edge {} reported success and changed nothing",
                        e.index()
                    );
                    assert!(
                        v2 <= 1000.0 + 0.1,
                        "second fillet on edge {} inflated past the box: second={v2:.2}",
                        e.index()
                    );
                    let ssd = t.solid(s).expect("result solid");
                    let ssh = t.shell(ssd.outer_shell()).expect("shell");
                    brepkit_topology::validation::validate_shell_manifold(ssh, &t)
                        .expect("second fillet result must remain a manifold solid");
                }
                Err(error) => {
                    assert!(
                        error.to_string().contains(
                            "no fillet engine produced a changed, closed, outward-oriented result"
                        ),
                        "unexpected second-fillet error: {error}"
                    );
                }
            }
        }
        assert!(attempted > 0, "fixture should retain filter-eligible edges");
    }

    #[test]
    fn try_fillet_nurbs_blend_neighbor_is_watertight() {
        use std::collections::HashMap;

        use brepkit_topology::validation::{validate_shell_closed, validate_shell_manifold};

        // #834 via the consumer path: a single fillet creates a NURBS blend
        // face; `try_fillet` on a non-tangent edge bordering it must round it
        // into a valid watertight manifold (rather than skip it as before).
        let mut topo = Topology::new();
        let cube = brepkit_operations::primitives::make_box(&mut topo, 10.0, 10.0, 10.0).unwrap();
        let edges = solid_edge_ids(&topo, cube);
        let first = try_fillet(&mut topo, cube, &[edges[0]], 1.0).expect("first fillet");
        {
            let sh = topo
                .shell(topo.solid(first).unwrap().outer_shell())
                .unwrap();
            validate_shell_closed(sh, &topo).expect("first fillet should be watertight");
        }

        let blend_faces: HashSet<usize> = {
            let sh = topo
                .shell(topo.solid(first).unwrap().outer_shell())
                .unwrap();
            sh.faces()
                .iter()
                .filter(|&&f| !topo.face(f).unwrap().surface().is_planar())
                .map(|f| f.index())
                .collect()
        };
        assert!(
            !blend_faces.is_empty(),
            "first fillet must create a blend face"
        );

        let mut ef: HashMap<usize, HashSet<usize>> = HashMap::new();
        {
            let sh = topo
                .shell(topo.solid(first).unwrap().outer_shell())
                .unwrap();
            for &fid in sh.faces() {
                for oe in topo
                    .wire(topo.face(fid).unwrap().outer_wire())
                    .unwrap()
                    .edges()
                {
                    ef.entry(oe.edge().index()).or_default().insert(fid.index());
                }
            }
        }

        let r_edges = solid_edge_ids(&topo, first);
        let filletable: HashSet<usize> =
            brepkit_operations::query::filter_filletable_edges(&topo, first, &r_edges)
                .unwrap()
                .iter()
                .map(|e| e.index())
                .collect();
        let target = r_edges
            .iter()
            .copied()
            .find(|e| {
                filletable.contains(&e.index())
                    && ef
                        .get(&e.index())
                        .is_some_and(|fs| fs.iter().any(|f| blend_faces.contains(f)))
            })
            .expect("a filletable edge bordering the NURBS blend face");

        let result = try_fillet(&mut topo, first, &[target], 0.5).expect("second fillet");
        assert_ne!(
            result, first,
            "the NURBS-blend-adjacent edge should be filleted, not skipped"
        );
        let sh = topo
            .shell(topo.solid(result).unwrap().outer_shell())
            .unwrap();
        validate_shell_manifold(sh, &topo).expect("second fillet must be manifold");
        validate_shell_closed(sh, &topo)
            .expect("second fillet on a NURBS-blend-adjacent edge must be watertight");
    }

    /// A snap clip's ring: a barrel along x with its bore, and a slot cut
    /// down from the top to the bore's axis. The barrel's and the bore's
    /// walls are each two faces that meet along the cylinder's old seam.
    fn snap_clip_ring(topo: &mut Topology) -> SolidId {
        use brepkit_math::mat::Mat4;
        use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
        use brepkit_operations::primitives::{make_box, make_cylinder};
        use brepkit_operations::transform::transform_solid;

        // The bindings' booleans do not merge the parts of one surface.
        let exact = BooleanOptions {
            mesh_fallback: false,
            unify_faces: false,
            ..BooleanOptions::default()
        };
        let along_x = Mat4::rotation_y(std::f64::consts::FRAC_PI_2);
        let barrel = make_cylinder(topo, SNAP_CLIP_BORE + 2.4, 12.0).expect("barrel");
        transform_solid(
            topo,
            barrel,
            &(Mat4::translation(-6.0, 0.0, 13.4) * along_x),
        )
        .expect("place barrel");
        let bore = make_cylinder(topo, SNAP_CLIP_BORE, 14.0).expect("bore");
        transform_solid(topo, bore, &(Mat4::translation(-7.0, 0.0, 13.4) * along_x))
            .expect("place bore");
        let bored = boolean_with_options(topo, BooleanOp::Cut, barrel, bore, exact)
            .expect("bore the barrel");
        let slot = make_box(topo, 14.0, 2.0 * SNAP_CLIP_SLOT, 20.8).expect("slot");
        transform_solid(topo, slot, &Mat4::translation(-7.0, -SNAP_CLIP_SLOT, 13.4))
            .expect("place slot");
        boolean_with_options(topo, BooleanOp::Cut, bored, slot, exact).expect("open the ring")
    }

    const SNAP_CLIP_BORE: f64 = 8.0;
    const SNAP_CLIP_SLOT: f64 = 4.96;

    /// The edges of the ring that run along x at the bore's radius from its
    /// axis: the two lips of the slot, and the line between the two halves of
    /// the bore's wall.
    fn edges_along_the_bore(topo: &Topology, solid: SolidId) -> Vec<EdgeId> {
        solid_edge_ids(topo, solid)
            .into_iter()
            .filter(|&e| {
                let edge = topo.edge(e).expect("edge");
                let a = topo.vertex(edge.start()).expect("start").point();
                let b = topo.vertex(edge.end()).expect("end").point();
                let d = b - a;
                let r = a.y().hypot(a.z() - 13.4);
                d.x().abs() > 1.0
                    && d.y().abs() < 1e-9
                    && d.z().abs() < 1e-9
                    && (r - SNAP_CLIP_BORE).abs() < 1e-6
            })
            .collect()
    }

    /// The volume that a round of radius `rho` takes off the two lips, where
    /// the slot's flat walls meet the bore: the corner between the wall, the
    /// bore's circle and the round's arc, over the ring's length.
    fn snap_clip_lip_volume(rho: f64) -> f64 {
        let (big, c) = (SNAP_CLIP_BORE, SNAP_CLIP_SLOT);
        let corner = (c, (big * big - c * c).sqrt());
        let centre = (c + rho, ((big + rho).powi(2) - (c + rho).powi(2)).sqrt());
        let on_wall = (c, centre.1);
        let scale = big / (big + rho);
        let on_bore = (centre.0 * scale, centre.1 * scale);
        let ring = [corner, on_wall, centre, on_bore];
        let shoelace: f64 = (0..4)
            .map(|i| {
                let (p, q) = (ring[i], ring[(i + 1) % 4]);
                p.0 * q.1 - q.0 * p.1
            })
            .sum();
        let turn_on_bore = (corner.0 * on_bore.1 - corner.1 * on_bore.0)
            .atan2(corner.0 * on_bore.0 + corner.1 * on_bore.1)
            .abs();
        let bore_segment = 0.5 * big * big * (turn_on_bore - turn_on_bore.sin());
        let to_wall = (on_wall.0 - centre.0, on_wall.1 - centre.1);
        let to_bore = (on_bore.0 - centre.0, on_bore.1 - centre.1);
        let turn_of_round = (to_wall.0 * to_bore.1 - to_wall.1 * to_bore.0)
            .atan2(to_wall.0 * to_bore.0 + to_wall.1 * to_bore.1)
            .abs();
        let area = 0.5 * shoelace.abs() - bore_segment - 0.5 * rho * rho * turn_of_round;
        2.0 * 12.0 * area
    }

    #[test]
    fn try_fillet_passes_over_the_line_between_two_halves_of_a_wall() {
        use brepkit_math::mat::Mat4;
        use brepkit_operations::measure::solid_volume;
        use brepkit_operations::transform::transform_solid;
        use brepkit_operations::validate::validate_solid;

        let poses = [
            ("as made", Mat4::identity()),
            (
                "turned",
                Mat4::translation(3.0, -2.0, 5.0) * Mat4::rotation_z(0.7) * Mat4::rotation_x(-0.4),
            ),
            (
                "mirrored",
                Mat4::scale(1.0, -1.0, 1.0) * Mat4::rotation_y(1.1),
            ),
        ];
        let rho = 1.44;
        for (pose, matrix) in poses {
            let mut topo = Topology::new();
            let ring = snap_clip_ring(&mut topo);
            let picked = edges_along_the_bore(&topo, ring);
            assert_eq!(picked.len(), 3, "{pose}: two lips and the wall's line");
            let lips = brepkit_operations::query::filter_filletable_edges(&topo, ring, &picked)
                .expect("filter");
            assert_eq!(lips.len(), 2, "{pose}: the wall's line has no angle");
            transform_solid(&mut topo, ring, &matrix).expect("pose");
            let before = solid_volume(&topo, ring, 0.001).expect("volume");

            let rounded = try_fillet(&mut topo, ring, &picked, rho);
            assert!(rounded.is_ok(), "{pose}: {rounded:?}");
            let rounded = rounded.expect("checked");
            let report = validate_solid(&topo, rounded).expect("validate");
            assert!(report.is_valid(), "{pose}: {report:?}");
            let after = solid_volume(&topo, rounded, 0.001).expect("volume");
            let taken = snap_clip_lip_volume(rho);
            assert!(
                (before - after - taken).abs() < 1e-6,
                "{pose}: the rounds take {} where {taken} is right",
                before - after
            );

            let lips_only = try_fillet(&mut topo, ring, &lips, rho).expect("lips only");
            let same = solid_volume(&topo, lips_only, 0.001).expect("volume");
            assert!(
                (after - same).abs() < 1e-9,
                "{pose}: {after} against {same}"
            );
        }
    }

    #[test]
    fn try_fillet_refuses_only_the_line_between_two_halves_of_a_wall() {
        let mut topo = Topology::new();
        let ring = snap_clip_ring(&mut topo);
        let picked = edges_along_the_bore(&topo, ring);
        let lips = brepkit_operations::query::filter_filletable_edges(&topo, ring, &picked)
            .expect("filter");
        let line: Vec<EdgeId> = picked
            .iter()
            .copied()
            .filter(|e| !lips.contains(e))
            .collect();
        assert_eq!(line.len(), 1);
        let error = try_fillet(&mut topo, ring, &line, 1.44)
            .expect_err("a pick with no angle must not report the input solid as success");
        assert!(
            error
                .to_string()
                .contains("none of the requested edges are filletable"),
            "unexpected error: {error}"
        );
    }

    /// The ring as the brepjs `conduit-snap-clip` example gives it to its
    /// fillet, with the three edges that its edge finder picks.
    #[cfg(feature = "io")]
    #[test]
    fn try_fillet_rounds_the_lips_of_a_captured_snap_clip() {
        let bytes = include_bytes!("../../io/tests/data/snapclip_ring.bin");
        let mut topo = Topology::new();
        let ring = brepkit_io::arena_io::deserialize_solid(bytes, &mut topo).expect("fixture");
        let picked = edges_along_the_bore(&topo, ring);
        assert_eq!(picked.len(), 3);
        let before = brepkit_operations::measure::solid_volume(&topo, ring, 0.001).expect("volume");
        let rounded = try_fillet(&mut topo, ring, &picked, 1.44).expect("round the lips");
        let after =
            brepkit_operations::measure::solid_volume(&topo, rounded, 0.001).expect("volume");
        let taken = snap_clip_lip_volume(1.44);
        assert!(
            (before - after - taken).abs() < 1e-6,
            "the rounds take {} where {taken} is right",
            before - after
        );
    }

    /// `pick` chamfered by `d` through `try_chamfer` and through the chain
    /// engine on a copy: the binding takes the chain engine's exact result,
    /// valid and changed. Returns its volume.
    fn try_chamfer_matches_the_chain_engine(
        topo: &mut Topology,
        solid: SolidId,
        pick: &[EdgeId],
        d: f64,
    ) -> f64 {
        use brepkit_operations::measure::solid_volume;
        let before = solid_volume(topo, solid, 0.001).expect("volume");
        let chained =
            brepkit_operations::chamfer_chain::chamfer_tangent_chains(topo, solid, pick, d)
                .expect("chain engine")
                .expect("the chain engine takes the pick");
        let exact = solid_volume(topo, chained, 0.001).expect("volume");
        let cut = try_chamfer(topo, solid, pick, d).expect("chamfer");
        assert!(
            brepkit_operations::validate::validate_solid(topo, cut)
                .expect("validate")
                .is_valid()
        );
        let after = solid_volume(topo, cut, 0.001).expect("volume");
        assert!(after < before - 1e-3, "the chamfer took nothing");
        assert!(
            (after - exact).abs() < 1e-9 * before,
            "try_chamfer gave {after} where the chain engine gives {exact}"
        );
        after
    }

    /// The brepjs `panel-fuse-holder` example's cap: a disc with a slot
    /// across its top, its top rim and the four edges where the slot's ends
    /// meet the disc's wall chamfered by 0.6.
    #[test]
    fn try_chamfer_takes_a_slotted_caps_rim_and_slot_ends() {
        use brepkit_math::mat::Mat4;
        use brepkit_topology::edge::EdgeCurve;

        let mut topo = Topology::new();
        let disc =
            brepkit_operations::primitives::make_cylinder(&mut topo, 9.4, 3.0).expect("disc");
        let slot =
            brepkit_operations::primitives::make_box(&mut topo, 30.0, 1.6, 2.0).expect("slot");
        brepkit_operations::transform::transform_solid(
            &mut topo,
            slot,
            &Mat4::translation(-15.0, -0.8, 2.0),
        )
        .expect("place");
        let cap = brepkit_operations::boolean::boolean(
            &mut topo,
            brepkit_operations::boolean::BooleanOp::Cut,
            disc,
            slot,
        )
        .expect("cut");
        let pick: Vec<EdgeId> = solid_edge_ids(&topo, cap)
            .into_iter()
            .filter(|&e| {
                let edge = topo.edge(e).expect("edge");
                let a = topo.vertex(edge.start()).expect("vertex").point();
                let b = topo.vertex(edge.end()).expect("vertex").point();
                match edge.curve() {
                    EdgeCurve::Circle(_) => a.z() > 2.999 && b.z() > 2.999,
                    EdgeCurve::Line => {
                        a.x().hypot(a.y()) > 9.39
                            && b.x().hypot(b.y()) > 9.39
                            && (a.z() - b.z()).abs() > 0.5
                            && a.z().min(b.z()) > 1.999
                    }
                    EdgeCurve::Ellipse(_) | EdgeCurve::NurbsCurve(_) => false,
                }
            })
            .collect();
        assert_eq!(pick.len(), 8);
        try_chamfer_matches_the_chain_engine(&mut topo, cap, &pick, 0.6);
    }

    /// The brepjs `pocket-watch` example's bridge plate, its top outline of
    /// lines and arcs chamfered by 0.1.
    #[cfg(feature = "io")]
    #[test]
    fn try_chamfer_takes_a_captured_plates_top_outline() {
        let bytes = include_bytes!("../../io/tests/data/pocket_watch_bridge.bin");
        let mut topo = Topology::new();
        let plate = brepkit_io::arena_io::deserialize_solid(bytes, &mut topo).expect("fixture");
        let outline: Vec<EdgeId> = solid_edge_ids(&topo, plate)
            .into_iter()
            .filter(|&e| {
                let edge = topo.edge(e).expect("edge");
                [edge.start(), edge.end()]
                    .iter()
                    .all(|&v| (topo.vertex(v).expect("vertex").point().z() - 3.15).abs() < 1e-9)
            })
            .collect();
        assert_eq!(outline.len(), 13);
        try_chamfer_matches_the_chain_engine(&mut topo, plate, &outline, 0.1);
    }

    #[test]
    fn try_chamfer_passes_over_a_cylinders_seam() {
        use brepkit_operations::measure::solid_volume;

        let mut topo = Topology::new();
        let rod = brepkit_operations::primitives::make_cylinder(&mut topo, 3.0, 10.0).expect("rod");
        let all = solid_edge_ids(&topo, rod);
        assert_eq!(all.len(), 3, "two rims and the seam");
        let seam: Vec<EdgeId> = all
            .iter()
            .copied()
            .filter(|&e| {
                brepkit_operations::query::edge_lies_in_one_surface(&topo, rod, e).expect("query")
            })
            .collect();
        assert_eq!(seam.len(), 1);

        let bevelled = try_chamfer(&mut topo, rod, &all, 0.5).expect("chamfer the rims");
        // Each rim loses a ring of triangle section 0.5 by 0.5 at a centroid
        // radius of 3 - 0.5 / 3.
        let ring = std::f64::consts::TAU * (3.0 - 0.5 / 3.0) * 0.125;
        let exact = std::f64::consts::PI * 90.0 - 2.0 * ring;
        let volume = solid_volume(&topo, bevelled, 0.001).expect("volume");
        assert!((volume - exact).abs() < 1e-6, "{volume} against {exact}");

        let error = try_chamfer(&mut topo, rod, &seam, 0.5)
            .expect_err("a pick with no angle must not report the input solid as success");
        assert!(
            error.to_string().contains("lies inside one surface"),
            "unexpected error: {error}"
        );
    }

    /// A fillet naming the seam of a round cavity with an outer edge is
    /// refused: the seam is carrier topology only on the outer shell.
    #[test]
    fn try_fillet_refuses_a_cavitys_seam() {
        use brepkit_operations::boolean::{BooleanOp, boolean};

        let mut topo = Topology::new();
        let block = brepkit_operations::primitives::make_box(&mut topo, 10.0, 10.0, 10.0).unwrap();
        let rod = brepkit_operations::primitives::make_cylinder(&mut topo, 1.0, 3.0).unwrap();
        brepkit_operations::transform::transform_solid(
            &mut topo,
            rod,
            &brepkit_math::mat::Mat4::translation(5.0, 5.0, 3.5),
        )
        .unwrap();
        let hollow = boolean(&mut topo, BooleanOp::Cut, block, rod).unwrap();
        let cavity = topo.solid(hollow).unwrap().inner_shells()[0];
        let mut cavity_edges = Vec::new();
        for &face in topo.shell(cavity).unwrap().faces() {
            cavity_edges.extend(brepkit_topology::explorer::face_edges(&topo, face).unwrap());
        }
        let seams =
            brepkit_operations::query::edges_in_one_surface(&topo, hollow, &cavity_edges).unwrap();
        let seam = cavity_edges
            .iter()
            .copied()
            .find(|e| seams.contains(&e.index()))
            .expect("the cavity's wall has a seam");
        let outer = solid_edge_ids(&topo, hollow)[0];

        let error = try_fillet(&mut topo, hollow, &[outer, seam], 1.0)
            .expect_err("a cavity's edge must fail the batch");
        assert!(
            error.to_string().contains("an edge of a cavity"),
            "unexpected error: {error}"
        );
        let error = super::try_fillet_or_its_planar_edges(&mut topo, hollow, &[outer, seam], 1.0)
            .expect_err("the second pass must not drop a cavity's edge");
        assert!(
            error.to_string().contains("an edge of a cavity"),
            "unexpected error: {error}"
        );
        assert!(try_fillet(&mut topo, hollow, &[outer], 1.0).is_ok());
    }

    #[test]
    fn try_fillet_rejects_unchanged_batch() {
        let mut topo = Topology::new();
        let cube = brepkit_operations::primitives::make_box(&mut topo, 10.0, 10.0, 10.0).unwrap();
        let edges = solid_edge_ids(&topo, cube);
        let first = try_fillet(&mut topo, cube, &[edges[0], edges[1]], 1.0).expect("first fillet");
        let result_edges = solid_edge_ids(&topo, first);
        let supported: HashSet<_> =
            brepkit_operations::query::filter_filletable_edges(&topo, first, &result_edges)
                .expect("filter result edges")
                .iter()
                .map(|edge| edge.index())
                .collect();
        let unsupported: Vec<_> = result_edges
            .iter()
            .copied()
            .filter(|edge| !supported.contains(&edge.index()))
            .collect();
        assert!(
            !unsupported.is_empty(),
            "first fillet should create tangent contact edges"
        );

        let supported_edge = result_edges
            .iter()
            .copied()
            .find(|edge| supported.contains(&edge.index()))
            .expect("first fillet should leave a supported edge");
        let mixed = [supported_edge, unsupported[0]];
        let mixed_error = try_fillet(&mut topo, first, &mixed, 0.5)
            .expect_err("a mixed batch must not publish a filleted subset");
        assert!(
            mixed_error
                .to_string()
                .contains("some requested edges are not filletable"),
            "unexpected error: {mixed_error}"
        );

        let error = try_fillet(&mut topo, first, &unsupported, 0.5)
            .expect_err("an unchanged batch must not report the input solid as success");
        assert!(
            error
                .to_string()
                .contains("none of the requested edges are filletable"),
            "unexpected error: {error}"
        );
    }

    /// A slab 4 thick whose outline is an 8 by 5 ellipse's B-spline with its
    /// end control point pushed out by 0.4, so the outline meets itself at a
    /// tip, and its wall one B-spline face ruled up from it with a seam at
    /// the tip. Its lid's rim, and the solid.
    fn slab_with_a_tip(topo: &mut Topology) -> (SolidId, EdgeId) {
        use brepkit_math::curves::Ellipse3D;
        use brepkit_math::nurbs::curve::NurbsCurve;
        use brepkit_math::nurbs::surface::NurbsSurface;
        use brepkit_math::vec::{Point3, Vec3};
        use brepkit_topology::edge::{Edge, EdgeCurve};
        use brepkit_topology::face::{Face, FaceSurface};
        use brepkit_topology::shell::Shell;
        use brepkit_topology::solid::Solid;
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::{OrientedEdge, Wire};

        let ellipse = Ellipse3D::new(
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            8.0,
            5.0,
        )
        .unwrap();
        let spline =
            brepkit_geometry::convert::ellipse_to_nurbs(&ellipse, 0.0, std::f64::consts::TAU)
                .unwrap();
        let mut points = spline.control_points().to_vec();
        let last = points.len() - 1;
        let out = (points[0] - Point3::new(0.0, 0.0, 0.0))
            .normalize()
            .unwrap()
            * 0.4;
        for index in [0, last] {
            points[index] = points[index] + out;
        }
        let up = Vec3::new(0.0, 0.0, 4.0);
        let curve = |points: Vec<Point3>| {
            NurbsCurve::new(
                spline.degree(),
                spline.knots().to_vec(),
                points,
                spline.weights().to_vec(),
            )
            .unwrap()
        };
        let lifted = curve(points.iter().map(|&p| p + up).collect());
        let outline = curve(points.clone());
        let wall_surface = NurbsSurface::new(
            spline.degree(),
            1,
            spline.knots().to_vec(),
            vec![0.0, 0.0, 1.0, 1.0],
            points.iter().map(|&p| vec![p, p + up]).collect(),
            spline.weights().iter().map(|&w| vec![w, w]).collect(),
        )
        .unwrap();
        let vb = topo.add_vertex(Vertex::new(points[0], 1e-7));
        let vt = topo.add_vertex(Vertex::new(points[0] + up, 1e-7));
        let bottom = topo.add_edge(Edge::new(vb, vb, EdgeCurve::NurbsCurve(outline)));
        let top = topo.add_edge(Edge::new(vt, vt, EdgeCurve::NurbsCurve(lifted)));
        let seam = topo.add_edge(Edge::new(vb, vt, EdgeCurve::Line));
        let mut wire = |edges: &[(EdgeId, bool)]| {
            let edges = edges
                .iter()
                .map(|&(e, forward)| OrientedEdge::new(e, forward))
                .collect();
            topo.add_wire(Wire::new(edges, true).unwrap())
        };
        let wall_wire = wire(&[(bottom, true), (seam, true), (top, false), (seam, false)]);
        let floor_wire = wire(&[(bottom, false)]);
        let lid_wire = wire(&[(top, true)]);
        let wall = topo.add_face(Face::new(
            wall_wire,
            vec![],
            FaceSurface::Nurbs(wall_surface),
        ));
        let floor = topo.add_face(Face::new(
            floor_wire,
            vec![],
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, -1.0),
                d: 0.0,
            },
        ));
        let lid = topo.add_face(Face::new(
            lid_wire,
            vec![],
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: 4.0,
            },
        ));
        let shell = topo.add_shell(Shell::new(vec![wall, floor, lid]).unwrap());
        (topo.add_solid(Solid::new(shell, vec![])), top)
    }

    /// The walking engine rounds a rim whose outline meets itself at a tip as
    /// two halves; the default fillet keeps that round, as a round of the
    /// one rim picked.
    #[test]
    fn try_fillet_keeps_the_round_of_a_rim_made_in_two_halves() {
        let mut topo = Topology::new();
        let (slab, rim) = slab_with_a_tip(&mut topo);
        let before = brepkit_operations::measure::solid_volume(&topo, slab, 1e-3).unwrap();
        let result = try_fillet(&mut topo, slab, &[rim], 0.5).expect("rim fillet");
        let faces = brepkit_topology::explorer::solid_faces(&topo, result).unwrap();
        assert_eq!(
            faces.len(),
            6,
            "the floor, the lid, the wall in two, and the round in two"
        );
        assert_eq!(
            faces
                .iter()
                .filter(|&&f| matches!(
                    topo.face(f).unwrap().surface(),
                    brepkit_topology::face::FaceSurface::Nurbs(_)
                ))
                .count(),
            4
        );
        let lost = before - brepkit_operations::measure::solid_volume(&topo, result, 1e-3).unwrap();
        // The round's section, r^2 (1 - pi / 4), along the outline, about 41
        // long, takes off about 2.2; a flat bevel would take off 5.
        assert!((1.9..2.5).contains(&lost), "{lost}");
    }
}

#[cfg(test)]
mod loft_point_tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    fn square(topo: &mut Topology, half: f64, z: f64) -> brepkit_topology::face::FaceId {
        let p = |x: f64, y: f64| Point3::new(x, y, z);
        let wire = brepkit_topology::builder::make_polygon_wire(
            topo,
            &[
                p(-half, -half),
                p(half, -half),
                p(half, half),
                p(-half, half),
            ],
            1e-7,
        )
        .unwrap();
        brepkit_topology::builder::make_face_from_wire(topo, wire).unwrap()
    }

    /// A 40 square lofted to a point 30 above it is a pyramid of 5 faces,
    /// 8 edges and 5 vertices holding 16000, with no cap at its tip.
    #[test]
    fn a_square_and_an_end_point_loft_to_a_pyramid() {
        let mut topo = Topology::new();
        let base = square(&mut topo, 20.0, 0.0);
        let solid = loft_with_points(
            &mut topo,
            &[base],
            None,
            Some(Point3::new(0.0, 0.0, 30.0)),
            true,
        )
        .unwrap();
        assert_eq!(
            brepkit_topology::explorer::solid_entity_counts(&topo, solid).unwrap(),
            (5, 8, 5)
        );
        let volume = brepkit_operations::measure::solid_volume(&topo, solid, 1e-3).unwrap();
        assert!((volume - 16000.0).abs() < 1e-6, "{volume}");
    }

    /// Squares of 40 at z = 0 and 20 at z = 20, lofted on to a point at
    /// z = 40, make one pyramid of 40 by 40 holding 40³/3: the frustum and
    /// the tip fuse along the smaller square.
    #[test]
    fn profiles_and_an_end_point_fuse_to_one_solid() {
        let mut topo = Topology::new();
        let bottom = square(&mut topo, 20.0, 0.0);
        let top = square(&mut topo, 10.0, 20.0);
        let solid = loft_with_points(
            &mut topo,
            &[bottom, top],
            None,
            Some(Point3::new(0.0, 0.0, 40.0)),
            true,
        )
        .unwrap();
        let report = brepkit_operations::validate::validate_solid(&topo, solid).unwrap();
        assert!(report.is_valid(), "{:?}", report.issues);
        let volume = brepkit_operations::measure::solid_volume(&topo, solid, 1e-3).unwrap();
        assert!((volume - 64000.0 / 3.0).abs() < 1e-6, "{volume}");
    }

    fn check_smooth(
        topo: &Topology,
        solid: brepkit_topology::solid::SolidId,
        counts: (usize, usize, usize),
        exact: f64,
    ) {
        assert_eq!(
            brepkit_topology::explorer::solid_entity_counts(topo, solid).unwrap(),
            counts
        );
        let report = brepkit_operations::validate::validate_solid(topo, solid).unwrap();
        assert!(report.is_valid(), "{:?}", report.issues);
        // The signed volume sums an open mesh as readily as a closed one.
        for deflection in [0.01, 0.001] {
            let mesh = tessellate::tessellate_solid(topo, solid, deflection).unwrap();
            assert_eq!(
                (
                    tessellate::boundary_edge_count(&mesh),
                    tessellate::non_manifold_edge_count(&mesh)
                ),
                (0, 0),
                "open or branching mesh at {deflection}"
            );
        }
        let volume = brepkit_operations::measure::oriented_solid_volume(topo, solid, 1e-3).unwrap();
        assert!((volume - exact).abs() < 1e-3 * exact, "{volume} of {exact}");
    }

    /// Smooth through squares of 40 at z = 0 and 30 at z = 25 on to a point
    /// at z = 40 (or the same mirrored, from a point at z = 0), each rail is
    /// one quadratic: equal chords put the middle square at t = 1/2, so the
    /// half-width is 20 (1 - t²) at height 60t - 20t². The four sides run
    /// unbroken from the end square to the point and hold 121600 / 3, where
    /// a frustum and a pyramid would hold 106000 / 3.
    #[test]
    fn smooth_profiles_run_on_smoothly_to_a_point() {
        for from_start in [false, true] {
            let mut topo = Topology::new();
            let (profiles, point) = if from_start {
                (
                    [square(&mut topo, 15.0, 15.0), square(&mut topo, 20.0, 40.0)],
                    Point3::new(0.0, 0.0, 0.0),
                )
            } else {
                (
                    [square(&mut topo, 20.0, 0.0), square(&mut topo, 15.0, 25.0)],
                    Point3::new(0.0, 0.0, 40.0),
                )
            };
            let solid = loft_with_points(
                &mut topo,
                &profiles,
                from_start.then_some(point),
                (!from_start).then_some(point),
                false,
            )
            .unwrap();
            check_smooth(&topo, solid, (5, 8, 5), 121_600.0 / 3.0);
        }
    }

    /// A 40 square at z = 0 lofted smoothly from a point at z = -20 to one
    /// at z = 20 has rails of half-width 80t (1 - t) at height 40t - 20:
    /// four sides meeting at both points, holding 512000 / 15 where two
    /// pyramids would hold 64000 / 3.
    #[test]
    fn a_profile_between_two_points_lofts_smoothly() {
        let mut topo = Topology::new();
        let middle = square(&mut topo, 20.0, 0.0);
        let solid = loft_with_points(
            &mut topo,
            &[middle],
            Some(Point3::new(0.0, 0.0, -20.0)),
            Some(Point3::new(0.0, 0.0, 20.0)),
            false,
        )
        .unwrap();
        check_smooth(&topo, solid, (4, 4, 2), 512_000.0 / 15.0);
    }
}

/// The solid `shell` bounds, refused unless every edge of the shell bounds
/// exactly two of its faces: an open shell encloses nothing, and a volume
/// measured off it is not a solid's.
///
/// # Errors
///
/// Returns [`WasmError::InvalidInput`] naming the shell's free or
/// non-manifold edges, or an error from a bad topology reference.
pub fn solid_from_closed_shell(
    topo: &mut Topology,
    shell: brepkit_topology::shell::ShellId,
) -> Result<brepkit_topology::solid::SolidId, WasmError> {
    let issues = brepkit_check::validate::shell::check_shell_closed(topo, shell)
        .map_err(brepkit_operations::OperationsError::from)?;
    if !issues.is_empty() {
        let found: Vec<&str> = issues.iter().map(|i| i.description.as_str()).collect();
        return Err(WasmError::InvalidInput {
            reason: format!("a solid needs a closed shell: {}", found.join("; ")),
        });
    }
    Ok(topo.add_solid(brepkit_topology::solid::Solid::new(shell, vec![])))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    /// A box's and a cylinder's own shells make solids, the cylinder's seam
    /// bounding its wall on both sides; three of the box's faces do not.
    #[test]
    fn only_a_closed_shell_makes_a_solid() {
        let mut topo = Topology::new();
        for solid in [
            brepkit_operations::primitives::make_box(&mut topo, 10.0, 20.0, 30.0).unwrap(),
            brepkit_operations::primitives::make_cylinder(&mut topo, 5.0, 10.0).unwrap(),
        ] {
            let shell = topo.solid(solid).unwrap().outer_shell();
            assert!(solid_from_closed_shell(&mut topo, shell).is_ok());
        }
        let block = brepkit_operations::primitives::make_box(&mut topo, 10.0, 20.0, 30.0).unwrap();
        let faces = brepkit_topology::explorer::solid_faces(&topo, block).unwrap();
        let open =
            topo.add_shell(brepkit_topology::shell::Shell::new(faces[..3].to_vec()).unwrap());
        assert!(matches!(
            solid_from_closed_shell(&mut topo, open),
            Err(WasmError::InvalidInput { .. })
        ));
    }

    /// The grids two points and 100 points wide at the most rows an LSPIA
    /// surface fit's cells allow: the parser's own grid holds exactly the
    /// rows and points it reads, the cells that fit counts for its grid. A
    /// collect that could fail grew the rows to 262,144 and each row of two
    /// to four points, 3.6e6 cells against the 2.1e6 counted. The points of
    /// a curve fit are read by a collect that cannot fail, which keeps its
    /// size.
    #[test]
    fn a_parsed_grid_holds_exactly_its_rows_and_points() {
        let line: Vec<f64> = (0..300_000).map(f64::from).collect();
        let points = parse_points(&line).unwrap();
        assert_eq!(points.capacity(), 100_000);
        for (rows, cols) in [(232_993, 2), (13_437, 100)] {
            let coords: Vec<f64> = (0..rows * cols)
                .flat_map(|k| [(k / cols) as f64, (k % cols) as f64, 0.5])
                .collect();
            let grid = parse_point_grid(&coords, rows, cols).unwrap();
            let wide = grid.iter().map(Vec::capacity).max().unwrap();
            assert_eq!((grid.capacity(), wide), (rows, cols), "{rows} by {cols}");
            let held =
                grid.capacity() * 3 + grid.iter().map(|row| 3 * row.capacity()).sum::<usize>();
            assert_eq!(held, rows * (3 * cols + 3), "{rows} by {cols}");
        }
    }
}
