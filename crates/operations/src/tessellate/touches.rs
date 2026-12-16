//! Plane faces whose boundary runs a hair beside itself: the points where the
//! triangulation breaks their chords, shared with the faces across them.

use std::collections::VecDeque;

use brepkit_math::det_hash::{DetHashMap, DetHashSet, WordHashSet};
use brepkit_math::madd::Madd;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::face::{FaceId, FaceSurface};

use super::planar::project_by_normal;

/// How far beside a chord, in parts of its length, the triangulation still
/// breaks it at a point. A hair over its own millionth, so that no point it
/// takes is missed by rounding.
const BAND: f64 = 1e-6 * (1.0 + 1e-6);
/// The part of a chord at each end where the triangulation breaks it at
/// nothing, a hair under its own millionth. The far corners of a sliver of a
/// face lie there.
const ENDS: f64 = 1e-6 * (1.0 - 1e-6);
/// The triangulation breaks a chord once at points this near along it.
const ONE_PLACE: f64 = 1e-8;

/// Gives each edge of a plane face the points of that face at which the
/// triangulation breaks the edge's chords.
///
/// A hole can touch the side of its face at a point that is no vertex of the
/// side, or stop a hair short of it. The triangulation runs a chord through
/// each vertex within a millionth of the chord's length of it, so this face
/// alone broke the side there, and the mesh opened along it. The edges' lists
/// are shared: with the point in the side's own, the face across takes it too,
/// and is read again with it.
pub(super) fn share_points_on_chords<'a>(
    topo: &Topology,
    faces: &[FaceId],
    faces_of_edge: impl Fn(usize) -> &'a [FaceId],
    edge_global_indices: &mut DetHashMap<usize, Vec<u32>>,
    positions: &[Point3],
) -> Result<(), crate::OperationsError> {
    let mut queue: VecDeque<FaceId> = faces.iter().copied().collect();
    let mut waiting: DetHashSet<usize> = faces.iter().map(|f| f.index()).collect();
    let mut edges: Vec<usize> = Vec::new();
    let mut points = PointGrid::default();
    while let Some(face_id) = queue.pop_front() {
        waiting.remove(&face_id.index());
        let face = topo.face(face_id)?;
        let FaceSurface::Plane { normal, .. } = face.surface() else {
            continue;
        };
        edges.clear();
        for &wire_id in std::iter::once(&face.outer_wire()).chain(face.inner_wires()) {
            edges.extend(topo.wire(wire_id)?.edges().iter().map(|e| e.edge().index()));
        }
        edges.sort_unstable();
        edges.dedup();
        points.lay_out(
            edges
                .iter()
                .filter_map(|e| edge_global_indices.get(e))
                .flatten()
                .map(|&id| flat(positions, *normal, id)),
        );
        // A triangle is meshed as it is, however thin.
        if points.len() <= 3 && face.inner_wires().is_empty() {
            continue;
        }
        for &edge in &edges {
            let Some(ids) = edge_global_indices.get(&edge) else {
                continue;
            };
            let Some(broken) = broken_at(ids, &points, |id| flat(positions, *normal, id)) else {
                continue;
            };
            edge_global_indices.insert(edge, broken);
            for &across in faces_of_edge(edge) {
                if across != face_id && waiting.insert(across.index()) {
                    queue.push_back(across);
                }
            }
        }
    }
    Ok(())
}

/// A mesh point in its face's plane, as the triangulation reads it.
type Flat = (f64, f64, u32);

fn flat(positions: &[Point3], normal: Vec3, id: u32) -> Flat {
    let p = project_by_normal(positions[id as usize], normal);
    (p.x(), p.y(), id)
}

/// The chords of `ids` broken at each of `points` as the triangulation breaks
/// them: each at all the points within its band, then each part by its own.
/// `None` where they stay as they are.
fn broken_at(ids: &[u32], points: &PointGrid, flat: impl Fn(u32) -> Flat) -> Option<Vec<u32>> {
    let mut held: Option<WordHashSet<u32>> = None;
    let mut broken: Vec<u32> = Vec::new();
    let mut parts: Vec<(u32, u32)> = Vec::new();
    let mut found: Vec<(f64, u32)> = Vec::new();
    for (k, pair) in ids.windows(2).enumerate() {
        parts.push((pair[0], pair[1]));
        while let Some((from, to)) = parts.pop() {
            let (a, b) = (flat(from), flat(to));
            let (dx, dy) = (b.0 - a.0, b.1 - a.1);
            let len2 = dx.madd(dx, dy * dy);
            found.clear();
            points.each_beside((a.0, a.1), (b.0, b.1), BAND * len2.sqrt(), |(x, y, id)| {
                let (rx, ry) = (x - a.0, y - a.1);
                // As products with the chord, so that no point off it costs a
                // division.
                if rx.madd(dy, -(ry * dx)).abs() >= BAND * len2 {
                    return;
                }
                let along = rx.madd(dx, ry * dy);
                if along > ENDS * len2 && along < (1.0 - ENDS) * len2 {
                    found.push((along / len2, id));
                }
            });
            if !found.is_empty() {
                let held = held.get_or_insert_with(|| ids.iter().copied().collect());
                found.retain(|&(_, id)| !held.contains(&id));
                found.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                found.dedup_by(|next, kept| next.0 - kept.0 < ONE_PLACE);
                held.extend(found.iter().map(|&(_, id)| id));
            }
            if found.is_empty() {
                if !broken.is_empty() {
                    broken.push(to);
                }
                continue;
            }
            if broken.is_empty() {
                broken.extend_from_slice(&ids[..=k]);
            }
            let mut end = to;
            for &(_, id) in found.iter().rev() {
                parts.push((id, end));
                end = id;
            }
            parts.push((from, end));
        }
    }
    (!broken.is_empty()).then_some(broken)
}

/// A face's mesh points by cells of its plane, about one point to a cell, so
/// that a chord reads only those in the cells it passes.
#[derive(Default)]
struct PointGrid {
    /// The points in the order of their cells.
    points: Vec<Flat>,
    /// Where each cell's points start in `points`, and where the last ends.
    starts: Vec<usize>,
    low: (f64, f64),
    cell: f64,
    columns: usize,
    rows: usize,
}

impl PointGrid {
    /// Below this many points a chord reads them all.
    const LEAST: usize = 32;

    fn len(&self) -> usize {
        self.points.len()
    }

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    fn lay_out(&mut self, points: impl Iterator<Item = Flat>) {
        self.points.clear();
        self.points.extend(points);
        self.points.sort_unstable_by_key(|p| p.2);
        self.points.dedup_by_key(|p| p.2);
        let n = self.points.len();
        (self.columns, self.rows, self.cell) = (1, 1, 1.0);
        self.starts.clear();
        self.starts.extend([0, n]);
        if n < Self::LEAST {
            return;
        }
        let (mut low, mut high) = (
            (f64::INFINITY, f64::INFINITY),
            (f64::NEG_INFINITY, f64::NEG_INFINITY),
        );
        for &(x, y, _) in &self.points {
            low = (low.0.min(x), low.1.min(y));
            high = (high.0.max(x), high.1.max(y));
        }
        let (wide, tall) = (high.0 - low.0, high.1 - low.1);
        let cell = (wide * tall / n as f64)
            .sqrt()
            .max(wide.max(tall) / n as f64);
        if !(cell > 0.0 && cell.is_finite()) {
            return;
        }
        (self.low, self.cell) = (low, cell);
        self.columns = (wide / cell) as usize + 1;
        self.rows = (tall / cell) as usize + 1;
        let mut placed: Vec<(usize, Flat)> = self
            .points
            .iter()
            .map(|&p| (self.column(p.0) * self.rows + self.row(p.1), p))
            .collect();
        placed.sort_by_key(|&(at, _)| at);
        self.starts.clear();
        self.starts.resize(self.columns * self.rows + 1, 0);
        for &(at, _) in &placed {
            self.starts[at + 1] += 1;
        }
        for at in 1..self.starts.len() {
            self.starts[at] += self.starts[at - 1];
        }
        self.points.clear();
        self.points.extend(placed.into_iter().map(|(_, p)| p));
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn column(&self, x: f64) -> usize {
        (((x - self.low.0) / self.cell).max(0.0) as usize).min(self.columns - 1)
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn row(&self, y: f64) -> usize {
        (((y - self.low.1) / self.cell).max(0.0) as usize).min(self.rows - 1)
    }

    /// Calls `read` with each point within `reach` of the chord from `a` to
    /// `b`, and with others near it.
    #[allow(clippy::cast_precision_loss)]
    fn each_beside(&self, a: (f64, f64), b: (f64, f64), reach: f64, mut read: impl FnMut(Flat)) {
        if self.starts.len() == 2 {
            self.points.iter().copied().for_each(&mut read);
            return;
        }
        // A part of a cell more, for the rounding of the cells' own bounds.
        let pad = 1e-6_f64.madd(self.cell, reach);
        let (a, b) = if a.0 <= b.0 { (a, b) } else { (b, a) };
        let rise = (b.1 - a.1) / (b.0 - a.0);
        let height = |x: f64| {
            if rise.is_finite() {
                (x.clamp(a.0, b.0) - a.0).madd(rise, a.1)
            } else {
                a.1
            }
        };
        let (first, last) = (self.column(a.0 - pad), self.column(b.0 + pad));
        for column in first..=last {
            let left = (column as f64).madd(self.cell, self.low.0);
            let (from, to) = if rise.is_finite() {
                (height(left - pad), height(left + self.cell + pad))
            } else {
                (a.1, b.1)
            };
            let rows = (self.row(from.min(to) - pad), self.row(from.max(to) + pad));
            let cells = (column * self.rows + rows.0, column * self.rows + rows.1);
            self.points[self.starts[cells.0]..self.starts[cells.1 + 1]]
                .iter()
                .copied()
                .for_each(&mut read);
        }
    }
}
