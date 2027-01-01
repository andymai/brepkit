// Walking engine infrastructure — used progressively as more blend paths are wired up.
#![allow(dead_code)]
//! Spine: ordered edge chain with arc-length parameterization.
//!
//! A spine represents the guideline along which a fillet or chamfer is
//! computed. It may consist of multiple edges forming a G1-continuous chain.

use std::cell::Cell;

use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::EdgeId;
use brepkit_topology::vertex::VertexId;

use crate::BlendError;

thread_local! {
    /// Whether a corner a file stores off its faces by its digits is taken as
    /// it is: a round between two planes ends where its edge is drawn to, and
    /// a contact ends on a corner's edge only to rounding.
    static AS_DRAWN: Cell<bool> = const { Cell::new(false) };
    /// Whether an allowance was made for such a corner.
    static ALLOWED: Cell<bool> = const { Cell::new(false) };
}

/// Runs `build` with an allowance for corners a file stores off their faces by
/// its digits, or with such corners taken as they are if `as_drawn`. Tells as
/// well whether an allowance was made.
pub fn with_ends<T>(as_drawn: bool, build: impl FnOnce() -> T) -> (T, bool) {
    struct Back(bool, bool);
    impl Drop for Back {
        fn drop(&mut self) {
            AS_DRAWN.set(self.0);
            ALLOWED.set(self.1);
        }
    }
    let _back = Back(AS_DRAWN.replace(as_drawn), ALLOWED.replace(false));
    let built = build();
    (built, ALLOWED.get())
}

/// Notes that an allowance was made for a corner, for [`with_ends`].
pub(crate) fn note_allowance() {
    ALLOWED.set(true);
}

/// Whether corners are taken as they are drawn, see [`with_ends`].
pub(crate) fn as_drawn() -> bool {
    AS_DRAWN.get()
}

/// An ordered chain of edges forming the fillet guideline.
#[derive(Debug, Clone)]
pub struct Spine {
    /// Ordered edge IDs in the chain.
    edges: Vec<EdgeId>,
    /// Whether each edge is traversed from its stored start to end.
    directions: Vec<bool>,
    /// Cumulative arc-length at each edge boundary.
    /// `params[0] = 0`, `params[i]` = cumulative length through edge `i-1`.
    params: Vec<f64>,
    /// Total arc length of the spine.
    length: f64,
    /// Whether the chain forms a closed loop.
    is_closed: bool,
    /// Whether no other blend that keeps to its edge ends where this one
    /// starts, and where it ends.
    on_faces: [bool; 2],
}

/// Samples per curved edge when its length is summed from chords.
const LENGTH_SAMPLES: u32 = 256;

/// The length of an edge along its curve: a line's chord, a circular arc's
/// exactly, any other curve's as the sum of short chords. Measured by its
/// chord, a closed edge (one vertex at both ends) was zero long, so a
/// closed B-spline rim had no spine to walk.
fn edge_length(topo: &Topology, edge_id: EdgeId) -> Result<f64, BlendError> {
    use brepkit_topology::edge::EdgeCurve;
    let edge = topo.edge(edge_id)?;
    let p_start = topo.vertex(edge.start())?.point();
    let p_end = topo.vertex(edge.end())?.point();
    let curve = edge.curve();
    let (t0, t1) = curve.domain_with_endpoints(p_start, p_end);
    Ok(match curve {
        EdgeCurve::Line => (p_end - p_start).length(),
        EdgeCurve::Circle(c) => c.radius() * (t1 - t0).abs(),
        EdgeCurve::Ellipse(_) | EdgeCurve::NurbsCurve(_) => {
            let mut length = 0.0;
            let mut prev = curve.evaluate_with_endpoints(t0, p_start, p_end);
            for k in 1..=LENGTH_SAMPLES {
                let t = t0 + (t1 - t0) * f64::from(k) / f64::from(LENGTH_SAMPLES);
                let p = curve.evaluate_with_endpoints(t, p_start, p_end);
                length += (p - prev).length();
                prev = p;
            }
            length
        }
    })
}

impl Spine {
    /// Build a spine from a single edge.
    ///
    /// # Errors
    /// Returns `BlendError` if the edge or its vertices cannot be found.
    pub fn from_single_edge(topo: &Topology, edge_id: EdgeId) -> Result<Self, BlendError> {
        let length = edge_length(topo, edge_id)?;

        Ok(Self {
            edges: vec![edge_id],
            directions: vec![true],
            params: vec![0.0, length],
            length,
            is_closed: topo.edge(edge_id)?.start() == topo.edge(edge_id)?.end(),
            on_faces: [false; 2],
        })
    }

    /// Build a spine from an ordered chain of edges.
    ///
    /// Edges must be G1-continuous (verified by caller). Stored edge
    /// orientation is normalized to the chain direction without changing the
    /// durable edge IDs exposed by [`Self::edges`].
    ///
    /// # Errors
    /// Returns `BlendError` if any edge or vertex cannot be found.
    pub fn from_chain(topo: &Topology, edges: Vec<EdgeId>) -> Result<Self, BlendError> {
        if edges.is_empty() {
            return Err(BlendError::PlanningFailure {
                reason: "cannot build an empty spine".to_owned(),
            });
        }
        let mut directions = vec![true; edges.len()];
        if edges.len() > 1 {
            let first = topo.edge(edges[0])?;
            let next = topo.edge(edges[1])?;
            if first.end() != next.start()
                && first.end() != next.end()
                && (first.start() == next.start() || first.start() == next.end())
            {
                directions[0] = false;
            }
        }
        for i in 1..edges.len() {
            let previous = topo.edge(edges[i - 1])?;
            let previous_end = if directions[i - 1] {
                previous.end()
            } else {
                previous.start()
            };
            let edge = topo.edge(edges[i])?;
            directions[i] = if edge.start() == previous_end {
                true
            } else {
                edge.end() != previous_end
            };
        }

        let mut params = Vec::with_capacity(edges.len() + 1);
        params.push(0.0);
        let mut cumulative = 0.0;
        for &eid in &edges {
            cumulative += edge_length(topo, eid)?;
            params.push(cumulative);
        }
        let first = topo.edge(edges[0])?;
        let last = topo.edge(edges[edges.len() - 1])?;
        let first_start = if directions[0] {
            first.start()
        } else {
            first.end()
        };
        let last_end = if directions[edges.len() - 1] {
            last.end()
        } else {
            last.start()
        };

        Ok(Self {
            edges,
            directions,
            params,
            length: cumulative,
            is_closed: first_start == last_end,
            on_faces: [false; 2],
        })
    }

    /// Notes that no other blend that keeps to its edge ends at `vertex`, an
    /// end of this one: it may be moved there on to the line its faces meet in.
    pub(crate) fn ends_on_faces_at(
        &mut self,
        topo: &Topology,
        vertex: VertexId,
    ) -> Result<(), BlendError> {
        let ends = [(0, true), (self.edges.len() - 1, false)];
        for (at, (k, first)) in ends.into_iter().enumerate() {
            let edge = topo.edge(self.edges[k])?;
            let end = if self.directions[k] == first {
                edge.start()
            } else {
                edge.end()
            };
            self.on_faces[at] |= end == vertex;
        }
        Ok(())
    }

    /// Whether this blend's start, and its end, may be moved on to the line
    /// its faces meet in.
    #[must_use]
    pub(crate) fn on_faces(&self) -> [bool; 2] {
        if as_drawn() {
            [false; 2]
        } else {
            self.on_faces
        }
    }

    /// Total arc length.
    #[must_use]
    pub fn length(&self) -> f64 {
        self.length
    }

    /// Number of edges in the chain.
    #[must_use]
    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    /// Whether the spine forms a closed loop.
    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.is_closed
    }

    /// The edges in order.
    #[must_use]
    pub fn edges(&self) -> &[EdgeId] {
        &self.edges
    }

    /// Whether each edge, in [`Self::edges`]' order, runs from its stored
    /// start to its end along the chain.
    #[must_use]
    pub fn directions(&self) -> &[bool] {
        &self.directions
    }

    /// Map a global spine parameter `s in [0, length]` to `(edge_index, local_t in [0,1])`.
    #[must_use]
    pub fn locate(&self, s: f64) -> (usize, f64) {
        let s_clamped = s.clamp(0.0, self.length);
        for i in 0..self.edges.len() {
            let s0 = self.params[i];
            let s1 = self.params[i + 1];
            if s_clamped <= s1 || i == self.edges.len() - 1 {
                let edge_len = s1 - s0;
                let t = if edge_len > f64::EPSILON {
                    (s_clamped - s0) / edge_len
                } else {
                    0.0
                };
                return (i, t.clamp(0.0, 1.0));
            }
        }
        (self.edges.len() - 1, 1.0)
    }

    /// Evaluate the 3D point on the spine at global parameter `s`.
    ///
    /// For `Line` edges this is linear interpolation. For `Circle`, `Ellipse`,
    /// and `NurbsCurve` edges, the actual curve geometry is evaluated.
    ///
    /// # Errors
    /// Returns `BlendError` if topology lookups fail.
    pub fn evaluate(&self, topo: &Topology, s: f64) -> Result<Point3, BlendError> {
        let (idx, local_t) = self.locate(s);
        let edge = topo.edge(self.edges[idx])?;
        let p_start = topo.vertex(edge.start())?.point();
        let p_end = topo.vertex(edge.end())?.point();
        let curve = edge.curve();
        let (t0, t1) = curve.domain_with_endpoints(p_start, p_end);
        let t = if self.directions[idx] {
            local_t
        } else {
            1.0 - local_t
        };
        Ok(curve.evaluate_with_endpoints(t0 + (t1 - t0) * t, p_start, p_end))
    }
    /// Evaluate the tangent direction on the spine at global parameter `s`.
    ///
    /// Returns the unit tangent, or a fallback Z-axis if the edge is degenerate.
    /// For curved edges, evaluates the actual curve tangent.
    ///
    /// # Errors
    /// Returns `BlendError` if topology lookups fail.
    pub fn tangent(&self, topo: &Topology, s: f64) -> Result<Vec3, BlendError> {
        let (idx, local_t) = self.locate(s);
        let edge = topo.edge(self.edges[idx])?;
        let p_start = topo.vertex(edge.start())?.point();
        let p_end = topo.vertex(edge.end())?.point();
        let curve = edge.curve();
        let (t0, t1) = curve.domain_with_endpoints(p_start, p_end);
        let t = if self.directions[idx] {
            local_t
        } else {
            1.0 - local_t
        };
        let mut tan = curve.tangent_with_endpoints(t0 + (t1 - t0) * t, p_start, p_end);
        // A domain running down (an edge stored against its curve) traverses
        // the curve backward, so its tangent is the derivative's opposite.
        if self.directions[idx] == (t1 < t0) {
            tan = -tan;
        }
        Ok(tan.normalize().unwrap_or(Vec3::new(0.0, 0.0, 1.0)))
    }
}
#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use brepkit_topology::Topology;
    use brepkit_topology::edge::{Edge, EdgeCurve};
    use brepkit_topology::vertex::Vertex;

    /// An edge's length runs along its curve, not across its chord: a whole
    /// circle has one vertex at both ends, and an arc is longer than its chord.
    #[test]
    fn a_curved_edges_length_runs_along_it() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::vec::{Point3, Vec3};

        let mut topo = Topology::new();
        let circle =
            Circle3D::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 2.0).unwrap();
        let (a, b) = (
            circle.evaluate(0.0),
            circle.evaluate(std::f64::consts::FRAC_PI_2),
        );
        let va = topo.add_vertex(Vertex::new(a, 1e-7));
        let vb = topo.add_vertex(Vertex::new(b, 1e-7));
        let arc = topo.add_edge(Edge::new(va, vb, EdgeCurve::Circle(circle.clone())));
        let whole = topo.add_edge(Edge::new(va, va, EdgeCurve::Circle(circle)));
        let quarter = edge_length(&topo, arc).unwrap();
        assert!((quarter - std::f64::consts::PI).abs() < 1e-9, "{quarter}");
        let full = edge_length(&topo, whole).unwrap();
        assert!((full - 4.0 * std::f64::consts::PI).abs() < 1e-9, "{full}");
    }

    fn make_line_edge(topo: &mut Topology, a: Point3, b: Point3) -> EdgeId {
        let v0 = topo.add_vertex(Vertex::new(a, 1e-7));
        let v1 = topo.add_vertex(Vertex::new(b, 1e-7));
        topo.add_edge(Edge::new(v0, v1, EdgeCurve::Line))
    }

    #[test]
    fn single_edge_spine_length() {
        let mut topo = Topology::new();
        let eid = make_line_edge(
            &mut topo,
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(10.0, 0.0, 0.0),
        );
        let spine = Spine::from_single_edge(&topo, eid).unwrap();
        assert!((spine.length() - 10.0).abs() < 1e-10);
        assert_eq!(spine.edge_count(), 1);
        assert!(!spine.is_closed());
    }

    #[test]
    fn locate_maps_parameter_correctly() {
        let mut topo = Topology::new();
        let eid = make_line_edge(
            &mut topo,
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(10.0, 0.0, 0.0),
        );
        let spine = Spine::from_single_edge(&topo, eid).unwrap();
        let (idx, t) = spine.locate(5.0);
        assert_eq!(idx, 0);
        assert!((t - 0.5).abs() < 1e-10);
    }

    #[test]
    fn evaluate_midpoint() {
        let mut topo = Topology::new();
        let eid = make_line_edge(
            &mut topo,
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(10.0, 0.0, 0.0),
        );
        let spine = Spine::from_single_edge(&topo, eid).unwrap();
        let mid = spine.evaluate(&topo, 5.0).unwrap();
        assert!((mid - Point3::new(5.0, 0.0, 0.0)).length() < 1e-10);
    }
    #[test]
    fn chain_normalizes_stored_edge_orientation() {
        let mut topo = Topology::new();
        let v0 = topo.add_vertex(Vertex::new(Point3::new(0.0, 0.0, 0.0), 1e-7));
        let v1 = topo.add_vertex(Vertex::new(Point3::new(1.0, 0.0, 0.0), 1e-7));
        let v2 = topo.add_vertex(Vertex::new(Point3::new(2.0, 0.0, 0.0), 1e-7));
        let first = topo.add_edge(Edge::new(v1, v0, EdgeCurve::Line));
        let second = topo.add_edge(Edge::new(v1, v2, EdgeCurve::Line));
        let spine = Spine::from_chain(&topo, vec![first, second]).unwrap();
        assert_eq!(spine.edge_count(), 2);
        assert!(
            (spine.evaluate(&topo, 0.0).unwrap() - Point3::new(0.0, 0.0, 0.0)).length() < 1e-10
        );
        assert!(
            (spine.evaluate(&topo, 2.0).unwrap() - Point3::new(2.0, 0.0, 0.0)).length() < 1e-10
        );
        assert!(!spine.is_closed());
    }

    #[test]
    fn one_self_loop_spine_is_periodic() {
        let mut topo = Topology::new();
        let vertex = topo.add_vertex(Vertex::new(Point3::new(0.0, 0.0, 0.0), 1e-7));
        let edge = topo.add_edge(Edge::new(vertex, vertex, EdgeCurve::Line));
        let spine = Spine::from_chain(&topo, vec![edge]).unwrap();
        assert!(spine.is_closed());
    }

    /// A whole NURBS edge stored against its curve runs from the curve's end
    /// to its start: its tangent along the spine points that way too.
    #[test]
    fn a_reversed_whole_nurbs_edge_tangent_follows_its_traversal() {
        use brepkit_math::nurbs::curve::NurbsCurve;
        let mut topo = Topology::new();
        let curve = NurbsCurve::new(
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(5.0, 0.0, 0.0),
                Point3::new(10.0, 0.0, 0.0),
            ],
            vec![1.0, 1.0, 1.0],
        )
        .unwrap();
        let start = topo.add_vertex(Vertex::new(Point3::new(10.0, 0.0, 0.0), 1e-7));
        let end = topo.add_vertex(Vertex::new(Point3::new(0.0, 0.0, 0.0), 1e-7));
        let eid = topo.add_edge(Edge::new(start, end, EdgeCurve::NurbsCurve(curve)));
        let spine = Spine::from_single_edge(&topo, eid).unwrap();
        assert!(
            (spine.evaluate(&topo, 0.0).unwrap() - Point3::new(10.0, 0.0, 0.0)).length() < 1e-9
        );
        for s in [0.0, 0.5 * spine.length(), spine.length()] {
            let tangent = spine.tangent(&topo, s).unwrap();
            assert!(
                (tangent - Vec3::new(-1.0, 0.0, 0.0)).length() < 1e-9,
                "{tangent:?}"
            );
        }
    }
}
