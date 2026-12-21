//! Plane faces whose boundary runs a hair beside itself: vertices on their
//! chords that keep the triangulation from bending them, shared with the faces
//! across them.

use std::collections::VecDeque;

use brepkit_math::det_hash::{DetHashMap, DetHashSet};
use brepkit_math::madd::Madd;
use brepkit_math::tolerance::Tolerance;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::face::{FaceId, FaceSurface};

use super::planar::project_by_normal;
use super::{MERGE_GRID, PointPool, TriangleMesh, check_count, check_total, point_merge_key};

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

/// Gives each edge of a plane face a vertex wherever the triangulation would
/// break one of the edge's chords.
///
/// A hole can touch the side of its face at a point that is no vertex of the
/// side, or stop a hair short of it. The triangulation bends a chord to each
/// vertex within a millionth of the chord's length of it, so this face alone
/// broke the side there, and the mesh opened along it. The side takes the
/// point itself where the two are one within tolerance, else a vertex at the
/// point's foot on the chord: the point then lies beside an end of both parts,
/// and the triangulation leaves them straight. The edges' lists are shared, so
/// the face across takes the vertex too, and is read again with it.
///
/// # Errors
///
/// Returns [`crate::OperationsError::TooManySamples`] if the sides of holes
/// that lie along each other would take more vertices than one edge or one face
/// may hold: each side takes a vertex beside each point of all the others.
pub(super) fn share_points_on_chords<'a>(
    topo: &Topology,
    faces: &[FaceId],
    faces_of_edge: impl Fn(usize) -> &'a [FaceId],
    edge_global_indices: &mut DetHashMap<usize, Vec<u32>>,
    mesh: &mut TriangleMesh,
    pool: &mut PointPool,
    deflection: f64,
) -> Result<(), crate::OperationsError> {
    let held = mesh.positions.len();
    let mut queue: VecDeque<FaceId> = faces.iter().copied().collect();
    let mut waiting: DetHashSet<usize> = faces.iter().map(|f| f.index()).collect();
    let mut edges: Vec<usize> = Vec::new();
    let mut points = PointTree::default();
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
                .map(|&id| flat(&mesh.positions, *normal, id)),
        );
        // A triangle is meshed as it is, however thin.
        if points.len() <= 3 && face.inner_wires().is_empty() {
            continue;
        }
        for &edge in &edges {
            let Some(ids) = edge_global_indices.get(&edge) else {
                continue;
            };
            let Some(broken) = broken_at(ids, &points, *normal, mesh, pool, |along_edge, all| {
                check_count("an edge beside other sides", along_edge, deflection)?;
                check_total(
                    "the sides beside each other",
                    (all - held) as u64,
                    deflection,
                )
            })?
            else {
                continue;
            };
            edge_global_indices.insert(edge, broken);
            // This face too: the new vertices can lie beside its other edges.
            for &reread in faces_of_edge(edge) {
                if waiting.insert(reread.index()) {
                    queue.push_back(reread);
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

/// The chords of `ids` with a vertex wherever the triangulation would break
/// them: each beside all the points within its band, then each part by its
/// own. `None` where they stay as they are. Before each new vertex, `check` is
/// asked whether the chords may hold so many and the mesh so many.
fn broken_at(
    ids: &[u32],
    points: &PointTree,
    normal: Vec3,
    mesh: &mut TriangleMesh,
    pool: &mut PointPool,
    check: impl Fn(usize, usize) -> Result<(), crate::OperationsError>,
) -> Result<Option<Vec<u32>>, crate::OperationsError> {
    let mut broken: Vec<u32> = Vec::new();
    let mut parts: Vec<(u32, u32)> = Vec::new();
    // Each point within the band: how far along the chord its foot lies, how
    // far beside the chord it lies, and its id.
    let mut found: Vec<(f64, f64, u32)> = Vec::new();
    for (k, pair) in ids.windows(2).enumerate() {
        parts.push((pair[0], pair[1]));
        while let Some((from, to)) = parts.pop() {
            let (a, b) = (
                flat(&mesh.positions, normal, from),
                flat(&mesh.positions, normal, to),
            );
            let (dx, dy) = (b.0 - a.0, b.1 - a.1);
            let len2 = dx.madd(dx, dy * dy);
            found.clear();
            points.each_beside((a.0, a.1), (b.0, b.1), BAND * len2.sqrt(), |(x, y, id)| {
                let (rx, ry) = (x - a.0, y - a.1);
                // As products with the chord, so that no point off it costs a
                // division.
                let off = rx.madd(dy, -(ry * dx)).abs();
                if off >= BAND * len2 {
                    return;
                }
                let along = rx.madd(dx, ry * dy);
                if along > ENDS * len2 && along < (1.0 - ENDS) * len2 {
                    found.push((along / len2, off, id));
                }
            });
            found.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.2.cmp(&b.2)));
            let mut stops: Vec<u32> = Vec::new();
            for place in found.chunk_by(|a, b| b.0 - a.0 < ONE_PLACE) {
                let Some(&nearest) = place.iter().min_by(|a, b| a.1.total_cmp(&b.1)) else {
                    continue;
                };
                // The edge with this vertex: what lies before the chord, the
                // vertices on it, its end, and all that follows.
                let before = if broken.is_empty() {
                    k + 1
                } else {
                    broken.len()
                };
                let after = 1 + parts.len() + (ids.len() - k - 2);
                check(before + stops.len() + 1 + after, mesh.positions.len() + 1)?;
                let stop = vertex_at((from, to), nearest, mesh, pool);
                if stop != from && stop != to && stops.last() != Some(&stop) {
                    stops.push(stop);
                }
            }
            if stops.is_empty() {
                if !broken.is_empty() {
                    broken.push(to);
                }
                continue;
            }
            if broken.is_empty() {
                broken.extend_from_slice(&ids[..=k]);
            }
            let mut end = to;
            for &id in stops.iter().rev() {
                parts.push((id, end));
                end = id;
            }
            parts.push((from, end));
        }
    }
    Ok((!broken.is_empty()).then_some(broken))
}

/// The vertex that keeps the chord between two mesh points straight beside the
/// point `id`: the point itself where it lies on the chord within tolerance,
/// else the one at `along`, its foot.
fn vertex_at(
    (from, to): (u32, u32),
    (along, _, id): (f64, f64, u32),
    mesh: &mut TriangleMesh,
    pool: &mut PointPool,
) -> u32 {
    let (a, b) = (mesh.positions[from as usize], mesh.positions[to as usize]);
    let foot = a + (b - a) * along;
    if (mesh.positions[id as usize] - foot).length() <= Tolerance::new().linear {
        return id;
    }
    *pool
        .entry(point_merge_key(foot, MERGE_GRID))
        .or_insert_with(|| {
            #[allow(clippy::cast_possible_truncation)]
            let new = mesh.positions.len() as u32;
            mesh.positions.push(foot);
            mesh.normals.push(Vec3::new(0.0, 0.0, 0.0));
            new
        })
}

/// A face's mesh points in boxes of its plane, each box's points halved
/// between two smaller ones, so that a chord reads only those it runs by,
/// however the points crowd.
#[derive(Default)]
struct PointTree {
    points: Vec<Flat>,
    /// The box of each run of points, a run's halves at `2n + 1` and `2n + 2`.
    boxes: Vec<(Corner, Corner)>,
}

type Corner = (f64, f64);

impl PointTree {
    /// A run of no more points than this is read whole.
    const RUN: usize = 16;

    fn len(&self) -> usize {
        self.points.len()
    }

    fn lay_out(&mut self, points: impl Iterator<Item = Flat>) {
        self.points.clear();
        self.points.extend(points);
        self.points.sort_unstable_by_key(|p| p.2);
        self.points.dedup_by_key(|p| p.2);
        self.boxes.clear();
        Self::halve(&mut self.points, 0, &mut self.boxes);
    }

    fn halve(run: &mut [Flat], at: usize, boxes: &mut Vec<(Corner, Corner)>) {
        let mut low = (f64::INFINITY, f64::INFINITY);
        let mut high = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        for &(x, y, _) in run.iter() {
            low = (low.0.min(x), low.1.min(y));
            high = (high.0.max(x), high.1.max(y));
        }
        if boxes.len() <= at {
            boxes.resize(at + 1, (low, high));
        }
        boxes[at] = (low, high);
        if run.len() <= Self::RUN {
            return;
        }
        let half = run.len() / 2;
        if high.0 - low.0 > high.1 - low.1 {
            run.select_nth_unstable_by(half, |a, b| a.0.total_cmp(&b.0));
        } else {
            run.select_nth_unstable_by(half, |a, b| a.1.total_cmp(&b.1));
        }
        let (first, second) = run.split_at_mut(half);
        Self::halve(first, 2 * at + 1, boxes);
        Self::halve(second, 2 * at + 2, boxes);
    }

    /// Calls `read` with each point within `reach` of the chord from `a` to
    /// `b`, and with others near it.
    fn each_beside(&self, a: Corner, b: Corner, reach: f64, mut read: impl FnMut(Flat)) {
        if self.points.len() <= Self::RUN {
            self.points.iter().copied().for_each(read);
            return;
        }
        // Twice over, for the rounding of the boxes' distances.
        let reach = 2.0 * reach;
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let len = dx.hypot(dy);
        let mut runs = vec![(0, 0, self.points.len())];
        while let Some((at, from, to)) = runs.pop() {
            let (low, high) = self.boxes[at];
            let half = (0.5 * (high.0 - low.0), 0.5 * (high.1 - low.1));
            let (x, y) = (low.0 + half.0, low.1 + half.1);
            let beside = 0.5f64.madd(dx.abs(), half.0) + reach;
            let above = 0.5f64.madd(dy.abs(), half.1) + reach;
            let off = (x - a.0).madd(dy, -((y - a.1) * dx)).abs();
            if (0.5f64.madd(-dx, x) - a.0).abs() > beside
                || (0.5f64.madd(-dy, y) - a.1).abs() > above
                || off > half.0.madd(dy.abs(), half.1 * dx.abs()) + reach * len
            {
                continue;
            }
            if to - from <= Self::RUN {
                self.points[from..to].iter().copied().for_each(&mut read);
                continue;
            }
            let middle = from + (to - from) / 2;
            runs.push((2 * at + 1, from, middle));
            runs.push((2 * at + 2, middle, to));
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    /// `count` points round a circle of radius `radius` about `(9, 11)`, and
    /// the corners of a square of side 20.
    fn hole_in_a_square(count: u32, radius: f64) -> Vec<Flat> {
        let mut points: Vec<Flat> = (0..count)
            .map(|id| {
                let turn = f64::from(id) / f64::from(count) * std::f64::consts::TAU;
                let (sin, cos) = turn.sin_cos();
                (radius.madd(cos, 9.0), radius.madd(sin, 11.0), id)
            })
            .collect();
        for (corner, at) in (count..).zip([(0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (0.0, 20.0)]) {
            points.push((at.0, at.1, corner));
        }
        points
    }

    #[test]
    fn a_tiny_crowded_hole_costs_its_chords_few_reads() {
        let points = hole_in_a_square(10_000, 1e-3);
        let mut tree = PointTree::default();
        tree.lay_out(points.iter().copied());
        let mut reads = 0;
        for pair in points[..10_000].windows(2) {
            let (a, b) = ((pair[0].0, pair[0].1), (pair[1].0, pair[1].1));
            tree.each_beside(a, b, 1e-6 * (b.0 - a.0).hypot(b.1 - a.1), |_| reads += 1);
        }
        assert!(reads < 100 * 10_000, "{reads} reads");
    }

    /// A long side beside a hundred points, each a micron off it: the chord
    /// takes a vertex at each one's foot, and none past what it may hold. The
    /// edge's other vertices, one before the side and one after, count too.
    #[test]
    fn a_chord_takes_no_more_vertices_than_it_may_hold() {
        let refused = || crate::OperationsError::InvalidInput {
            reason: "past the limit".into(),
        };
        for (along_edge, in_all, holds) in [
            (200, 200, true),
            (104, 100, true),
            (103, 200, false),
            (200, 99, false),
        ] {
            let mut mesh = TriangleMesh::default();
            mesh.positions.push(Point3::new(0.0, 0.0, 0.0));
            mesh.positions.push(Point3::new(101.0, 0.0, 0.0));
            for k in 1..=100 {
                mesh.positions.push(Point3::new(f64::from(k), 1e-6, 0.0));
            }
            mesh.positions.push(Point3::new(0.0, -50.0, 0.0));
            mesh.positions.push(Point3::new(101.0, -50.0, 0.0));
            mesh.normals = vec![Vec3::new(0.0, 0.0, 0.0); mesh.positions.len()];
            let held = mesh.positions.len();
            let up = Vec3::new(0.0, 0.0, 1.0);
            let mut points = PointTree::default();
            points.lay_out((0..104).map(|id| flat(&mesh.positions, up, id)));
            let mut pool = PointPool::default();
            let check = |edge: usize, all: usize| {
                if edge <= along_edge && all - held <= in_all {
                    Ok(())
                } else {
                    Err(refused())
                }
            };
            let broken = broken_at(&[102, 0, 1, 103], &points, up, &mut mesh, &mut pool, check);
            let added = mesh.positions.len() - held;
            if holds {
                assert_eq!(broken.unwrap().unwrap().len(), 104);
                assert_eq!(added, 100);
            } else {
                assert!(broken.is_err());
                assert!(added < 100, "{added}");
            }
        }
    }

    #[test]
    fn a_chord_reads_every_point_beside_it() {
        let points = hole_in_a_square(300, 4.0);
        let mut tree = PointTree::default();
        tree.lay_out(points.iter().copied());
        assert_eq!(tree.len(), points.len());
        for (from, to) in [
            (0, 150),
            (20, 110),
            (75, 225),
            (300, 302),
            (301, 40),
            (299, 0),
        ] {
            let (a, b) = (points[from], points[to]);
            let (dx, dy) = (b.0 - a.0, b.1 - a.1);
            let len = dx.hypot(dy);
            for reach in [1e-6, 0.05, 1.0] {
                let mut read: DetHashSet<u32> = DetHashSet::default();
                tree.each_beside((a.0, a.1), (b.0, b.1), reach, |p| {
                    read.insert(p.2);
                });
                for &(x, y, id) in &points {
                    let off = (x - a.0).madd(dy, -((y - a.1) * dx)).abs() / len;
                    let along = (x - a.0).madd(dx, (y - a.1) * dy) / (len * len);
                    if off <= reach && (0.0..=1.0).contains(&along) {
                        assert!(read.contains(&id), "{from} to {to}: {id} at {reach}");
                    }
                }
            }
        }
    }
}
