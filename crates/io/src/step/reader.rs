//! STEP AP203 file reader.
//!
//! Parses ISO 10303-21 (STEP Part 21) files and reconstructs B-Rep
//! topology. Supports the entity types produced by our STEP writer:
//! `MANIFOLD_SOLID_BREP`, `CLOSED_SHELL`, `ADVANCED_FACE`, `PLANE`,
//! `EDGE_CURVE`, `LINE`, `CARTESIAN_POINT`, `DIRECTION`, etc.

use brepkit_math::madd::Madd;
use std::collections::HashMap;

use brepkit_math::frame::Frame3;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve};
use brepkit_topology::face::{Face, FaceSurface};
use brepkit_topology::shell::Shell;
use brepkit_topology::solid::{Solid, SolidId};
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

use crate::IoError;

/// Read a STEP file and reconstruct topology.
///
/// Returns the list of solid IDs created in the topology: one per
/// `MANIFOLD_SOLID_BREP` or `BREP_WITH_VOIDS`, and one per shell of a
/// surface model (`SHELL_BASED_SURFACE_MODEL` or `FACE_BASED_SURFACE_MODEL`),
/// whose shell may be open. Geometry comes out in millimetres whatever length
/// unit the file uses, and placed where its assembly puts it: a shape the
/// assembly places several times comes out once per placement.
///
/// # Errors
///
/// Returns [`IoError`] if:
/// - The file is not valid STEP Part 21
/// - Required entities are missing or malformed
/// - Entity references cannot be resolved
pub fn read_step(input: &str, topo: &mut Topology) -> Result<Vec<SolidId>, IoError> {
    let entities = parse_step_entities(input)?;
    let header = input.find("DATA;").map_or(input, |end| &input[..end]);
    let own_export = header.contains(super::EXPORT_DESCRIPTION);
    let legacy_bounds = own_export && !header.contains(super::ISO_FACE_BOUNDS);
    let mut builder = StepBuilder::new(topo, &entities, legacy_bounds);
    builder.legacy_cones = own_export && !header.contains(super::ISO_CONE_ANGLES);
    builder.unstated_senses = own_export
        && !entities
            .values()
            .any(|e| e.entity_type == "EDGE_CURVE" && runs_against(&e.attrs));
    builder.build_all_solids()
}

/// The records that are shapes in their own right.
const SHAPE_ITEMS: [&str; 4] = [
    "MANIFOLD_SOLID_BREP",
    "BREP_WITH_VOIDS",
    "SHELL_BASED_SURFACE_MODEL",
    "FACE_BASED_SURFACE_MODEL",
];

// ── Parsing ─────────────────────────────────────────────────────────

/// A parsed STEP entity: `#id = TYPE(attrs)`.
#[derive(Debug)]
pub(super) struct StepEntity {
    pub(super) entity_type: String,
    pub(super) attrs: String,
}

/// Parse all entity instances from the DATA section.
fn parse_step_entities(input: &str) -> Result<HashMap<u64, StepEntity>, IoError> {
    let mut entities = HashMap::new();

    let data_start = input.find("DATA;").ok_or_else(|| IoError::ParseError {
        reason: "no DATA section found".to_string(),
    })?;
    let data_end = input[data_start..]
        .find("ENDSEC;")
        .ok_or_else(|| IoError::ParseError {
            reason: "no ENDSEC after DATA".to_string(),
        })?;

    let data_section = &input[data_start + 5..data_start + data_end];
    let joined = data_section.replace(['\n', '\r'], " ");

    for statement in joined.split(';') {
        let stmt = statement.trim();
        if stmt.is_empty() {
            continue;
        }

        if let Some(eq_pos) = stmt.find('=') {
            let id_part = stmt[..eq_pos].trim();
            let rest = stmt[eq_pos + 1..].trim();

            if let Some(id) = parse_entity_id(id_part)
                && let Some(paren_pos) = rest.find('(')
            {
                let entity_type = rest[..paren_pos].trim().to_uppercase();
                // Attrs = everything after the entity opening paren.
                // E.g., for `TYPE('', (1.0, 2.0))`, attrs = `'', (1.0, 2.0))`
                let attrs = rest[paren_pos + 1..].trim();

                entities.insert(
                    id,
                    StepEntity {
                        entity_type,
                        attrs: attrs.to_string(),
                    },
                );
            }
        }
    }

    Ok(entities)
}

/// Parse `#123` into `123`.
fn parse_entity_id(s: &str) -> Option<u64> {
    let trimmed = s.trim();
    trimmed.strip_prefix('#')?.parse().ok()
}

// ── Building ────────────────────────────────────────────────────────

/// Reconstructs topology from parsed STEP entities.
struct StepBuilder<'a> {
    topo: &'a mut Topology,
    entities: &'a HashMap<u64, StepEntity>,
    vertex_cache: HashMap<u64, brepkit_topology::vertex::VertexId>,
    edge_cache: HashMap<u64, brepkit_topology::edge::EdgeId>,
    /// The vertex a face's vertex loop names, such as a cone's apex.
    vertex_loops: HashMap<brepkit_topology::face::FaceId, brepkit_topology::vertex::VertexId>,
    /// A brepkit export with no edge that says it runs against its curve.
    /// Those before 4.2.3 wrote an edge stored back along its curve as running
    /// forward along it; a later one holds no such edge.
    unstated_senses: bool,
    /// The loops that each edge is in, read when first asked for.
    edge_loops: std::cell::OnceCell<HashMap<u64, Vec<u64>>>,
    /// The B-spline edges of each loop asked for.
    loop_splines: std::cell::RefCell<HashMap<u64, std::rc::Rc<Vec<SplineEdge>>>>,
    /// An earlier brepkit export: its bounds already run about the surface's
    /// normal.
    legacy_bounds: bool,
    /// An earlier brepkit export: its cones sit at their apex with the angle
    /// from the plane across the axis.
    legacy_cones: bool,
    /// Millimetres per unit of the shape being built.
    unit: f64,
    /// The length uncertainty the file states for the shape being built, in
    /// the file's unit, or zero.
    uncertainty: f64,
    /// Each vertex a B-spline edge's curve was cut and run onto, with its
    /// point and the foot of the widest such gap on the curve the file
    /// gives, in the file's unit.
    run_onto: HashMap<brepkit_topology::vertex::VertexId, (Point3, Point3)>,
}

/// A hole of a face read as lunes: its loop and the arc round the closed
/// direction it covers, as angles `lo..hi` with `lo` in `[0, TAU)`.
type PoleClosedHole = (brepkit_topology::wire::WireId, f64, f64);

/// Each edge's uses: the face, and the way the edge runs there, read with the
/// face's own reversal.
type EdgeUses =
    HashMap<brepkit_topology::edge::EdgeId, Vec<(brepkit_topology::face::FaceId, bool)>>;

impl<'a> StepBuilder<'a> {
    fn new(
        topo: &'a mut Topology,
        entities: &'a HashMap<u64, StepEntity>,
        legacy_bounds: bool,
    ) -> Self {
        Self {
            topo,
            entities,
            vertex_cache: HashMap::new(),
            edge_cache: HashMap::new(),
            vertex_loops: HashMap::new(),
            unstated_senses: false,
            edge_loops: std::cell::OnceCell::new(),
            loop_splines: std::cell::RefCell::default(),
            legacy_bounds,
            legacy_cones: false,
            unit: 1.0,
            uncertainty: 0.0,
            run_onto: HashMap::new(),
        }
    }

    fn build_all_solids(&mut self) -> Result<Vec<SolidId>, IoError> {
        let placements = super::assembly::Placements::new(self.entities);
        let mut shape_ids: Vec<u64> = self
            .entities
            .iter()
            .filter(|(_, e)| SHAPE_ITEMS.contains(&e.entity_type.as_str()))
            .map(|(&id, _)| id)
            .collect();
        shape_ids.sort_unstable();

        let mut solid_ids = Vec::new();
        let mut placed = super::assembly::MAX_INSTANCES;
        let mut placed_size = super::assembly::MAX_PLACED_SIZE;
        for shape_id in shape_ids {
            let instances = placements.instances(shape_id, &mut placed)?;
            self.unit = placements.unit_of(shape_id);
            self.uncertainty = placements.uncertainty_of(shape_id);
            let built = match self.get_entity(shape_id)?.entity_type.as_str() {
                "MANIFOLD_SOLID_BREP" | "BREP_WITH_VOIDS" => vec![self.build_solid(shape_id)?],
                // A sheet the reader cannot build costs the file's solids
                // nothing.
                _ => match self.build_surface_model(shape_id) {
                    Ok(built) => built,
                    Err(e) => {
                        log::warn!("STEP surface model #{shape_id} skipped: {e}");
                        continue;
                    }
                },
            };
            // Every copy is paid for before the first is made.
            let mut size = 0_usize;
            for &solid in &built {
                size = size.saturating_add(super::assembly::size_of(self.topo, solid)?);
            }
            super::assembly::spend(&mut placed_size, size.saturating_mul(instances.len()))?;
            super::assembly::spend(
                &mut placed,
                (built.len().saturating_sub(1)).saturating_mul(instances.len()),
            )?;
            for solid in built {
                let gaps = self.gaps_in(solid)?;
                // Copies come off the solid before it moves to its own
                // placement, the last one.
                for (k, placement) in instances.iter().enumerate() {
                    let instance = if k + 1 < instances.len() {
                        brepkit_operations::copy::copy_solid(self.topo, solid)?
                    } else {
                        solid
                    };
                    // Found before the placement: a mirror runs wires the
                    // other way, which changes the vertices' places. Their
                    // ids it keeps.
                    let mut placed_gaps = self.gaps_on(instance, &gaps)?;
                    if !super::assembly::is_identity(placement) {
                        check_placed_vertices(self.topo, instance, placement)?;
                        brepkit_operations::transform::transform_solid(
                            self.topo, instance, placement,
                        )?;
                        check_placed_geometry(self.topo, instance)?;
                        for (_, foot) in &mut placed_gaps {
                            *foot = placement.mul_point(*foot);
                        }
                    }
                    solid_ids.push((instance, placed_gaps));
                }
            }
        }
        super::settle_tolerances(self.topo, &solid_ids)?;
        Ok(solid_ids.into_iter().map(|(solid, _)| solid).collect())
    }

    /// The vertices of `instance`, a copy of a solid not yet placed, at the
    /// places `gaps` names, each with its foot.
    fn gaps_on(
        &self,
        instance: SolidId,
        gaps: &[(usize, Point3)],
    ) -> Result<Vec<(brepkit_topology::vertex::VertexId, Point3)>, IoError> {
        if gaps.is_empty() {
            return Ok(Vec::new());
        }
        let vertices = brepkit_topology::explorer::solid_vertices(self.topo, instance)?;
        Ok(gaps
            .iter()
            .filter_map(|&(k, foot)| vertices.get(k).map(|&v| (v, foot)))
            .collect())
    }

    /// The vertices of `solid` that a B-spline edge's curve was run onto,
    /// each as its place in `solid_vertices`, which a copy keeps, and its
    /// foot on the curve the file gives.
    fn gaps_in(&self, solid: SolidId) -> Result<Vec<(usize, Point3)>, IoError> {
        if self.run_onto.is_empty() {
            return Ok(Vec::new());
        }
        Ok(
            brepkit_topology::explorer::solid_vertices(self.topo, solid)?
                .into_iter()
                .enumerate()
                .filter_map(|(k, v)| self.run_onto.get(&v).map(|&(_, foot)| (k, foot)))
                .collect(),
        )
    }

    /// The shells of a surface model, each as a solid of that one shell:
    /// `SHELL_BASED_SURFACE_MODEL('', (shell, ...))`, its shells open or
    /// closed, or `FACE_BASED_SURFACE_MODEL('', (connected_face_set, ...))`.
    fn build_surface_model(&mut self, model_ref: u64) -> Result<Vec<SolidId>, IoError> {
        let attrs = self.get_entity(model_ref)?.attrs.clone();
        let mut solids = Vec::new();
        for shell_ref in parse_list_refs(&attrs) {
            let shell = self.get_entity(shell_ref)?;
            // ORIENTED_OPEN_SHELL('', *, shell, orientation), or its closed
            // kin: a false orientation turns every face of the shell over.
            let (shell_ref, flip) = if matches!(
                shell.entity_type.as_str(),
                "ORIENTED_OPEN_SHELL" | "ORIENTED_CLOSED_SHELL"
            ) {
                let tail = shell.attrs.trim_end_matches(')').trim();
                let flip = tail.ends_with(".F.") || tail.ends_with(".FALSE.");
                let inner = parse_refs(&shell.attrs).first().copied().ok_or_else(|| {
                    IoError::ParseError {
                        reason: format!("oriented shell #{shell_ref} missing its shell"),
                    }
                })?;
                (inner, flip)
            } else {
                (shell_ref, false)
            };
            let shell_id = self.build_shell(shell_ref, flip)?;
            solids.push(self.topo.add_solid(Solid::new(shell_id, Vec::new())));
        }
        Ok(solids)
    }

    fn build_solid(&mut self, brep_id: u64) -> Result<SolidId, IoError> {
        let attrs = self.get_entity(brep_id)?.attrs.clone();
        let refs = parse_refs(&attrs);
        // MANIFOLD_SOLID_BREP('name', #shell) or BREP_WITH_VOIDS('name',
        // #shell, (#void, ...)): the outer shell is the first #ref.
        let shell_ref = refs.first().copied().ok_or_else(|| IoError::ParseError {
            reason: format!("solid #{brep_id} missing shell reference"),
        })?;

        let shell_id = self.build_shell(shell_ref, false)?;
        let mut voids = Vec::new();
        if self.get_entity(brep_id)?.entity_type == "BREP_WITH_VOIDS" {
            for void_ref in parse_list_refs(&attrs) {
                // ORIENTED_CLOSED_SHELL('name', *, #closed_shell, orientation):
                // a false orientation turns every face of the shell over.
                let void = self.get_entity(void_ref)?;
                let (void_type, void_attrs) = (void.entity_type.clone(), void.attrs.clone());
                let (closed_ref, flip) = if void_type == "ORIENTED_CLOSED_SHELL" {
                    let tail = void_attrs.trim_end_matches(')').trim();
                    let closed = parse_refs(&void_attrs).first().copied().ok_or_else(|| {
                        IoError::ParseError {
                            reason: format!("ORIENTED_CLOSED_SHELL #{void_ref} missing shell"),
                        }
                    })?;
                    (closed, tail.ends_with(".F.") || tail.ends_with(".FALSE."))
                } else {
                    (void_ref, false)
                };
                voids.push(self.build_shell(closed_ref, flip)?);
            }
        }
        let solid_id = self.topo.add_solid(Solid::new(shell_id, voids));
        Ok(solid_id)
    }

    /// `flip` turns every face over (a void's shell under a false
    /// orientation).
    fn build_shell(
        &mut self,
        shell_ref: u64,
        flip: bool,
    ) -> Result<brepkit_topology::shell::ShellId, IoError> {
        let attrs = self.get_entity(shell_ref)?.attrs.clone();
        let face_refs = parse_list_refs(&attrs);
        // Each shell gets vertices and edges of its own: shells become
        // separate solids, and a solid placed in an assembly is moved in
        // place, which would carry a shared vertex along twice.
        self.vertex_cache.clear();
        self.edge_cache.clear();

        let mut face_ids = Vec::new();
        for face_ref in face_refs {
            if let Some(halves) = self.build_whole_sphere(face_ref, flip)? {
                face_ids.extend(halves);
                continue;
            }
            if let Some(lunes) = self.build_pole_closed_face(face_ref, flip)? {
                face_ids.extend(lunes);
                continue;
            }
            let face_id = self.build_face(face_ref, flip)?;
            face_ids.push(face_id);
        }
        // A face whose rims bound it alone tells its way round, and no longer
        // once it has a seam.
        let seamed = self.curved_faces_with_a_seam(&face_ids)?;
        brepkit_operations::heal::close_seams(self.topo, &face_ids, &self.vertex_loops)?;
        self.wind_seamed_loops_with_neighbours(&face_ids, &seamed)?;

        let shell = Shell::new(face_ids).map_err(|e| IoError::ParseError {
            reason: format!("failed to build shell from STEP: {e}"),
        })?;
        let shell_id = self.topo.add_shell(shell);
        Ok(shell_id)
    }

    /// The curved faces of `faces` whose outline runs an edge both ways.
    fn curved_faces_with_a_seam(
        &self,
        faces: &[brepkit_topology::face::FaceId],
    ) -> Result<Vec<brepkit_topology::face::FaceId>, IoError> {
        let mut seamed = Vec::new();
        for &face in faces {
            let f = self.topo.face(face)?;
            if matches!(f.surface(), FaceSurface::Plane { .. }) {
                continue;
            }
            let mut ways = HashMap::new();
            let both_ways = self.topo.wire(f.outer_wire())?.edges().iter().any(|oe| {
                let forward = oe.is_forward();
                ways.insert(oe.edge(), forward)
                    .is_some_and(|before| before != forward)
            });
            if both_ways {
                seamed.push(face);
            }
        }
        Ok(seamed)
    }

    /// Turns the loops of a curved face whose outline runs a seam both ways
    /// (one of `seamed`) where every edge it shares with another face runs
    /// the same way in both: such a loop closes either way round, and some
    /// writers flag its bound reversed where the loop already runs as the
    /// face needs (a fan's torus round between a disc and a wall, its bound
    /// `.F.`, read with the disc's rim and the wall's rim each used the same
    /// way by both faces).
    ///
    /// Only a neighbour whose own way round is known tells: a plane, whose
    /// loops read theirs from the plane, a face without a seam, or a seamed
    /// one read before. A rod's wall between two such rounds waits for them.
    /// Where seamed faces meet no such neighbour, one of them is read from its
    /// own surface and tells the others. A face that agrees with any neighbour
    /// it reads is left as it is.
    fn wind_seamed_loops_with_neighbours(
        &mut self,
        faces: &[brepkit_topology::face::FaceId],
        seamed: &[brepkit_topology::face::FaceId],
    ) -> Result<(), IoError> {
        if seamed.is_empty() {
            return Ok(());
        }
        let mut uses = EdgeUses::new();
        for &face in faces {
            let reversed = self.topo.face(face)?.is_reversed();
            for wire in self.wires_of(face)? {
                for oe in self.topo.wire(wire)?.edges() {
                    uses.entry(oe.edge())
                        .or_default()
                        .push((face, oe.is_forward() != reversed));
                }
            }
        }
        let mut unread: std::collections::HashSet<_> = seamed.iter().copied().collect();
        loop {
            let mut read_one = true;
            while read_one {
                read_one = false;
                for &face in seamed {
                    if unread.contains(&face)
                        && self.wind_with_neighbours(face, &mut uses, &unread)?
                    {
                        unread.remove(&face);
                        read_one = true;
                    }
                }
            }
            let mut first = None;
            for &face in seamed {
                if unread.contains(&face)
                    && let Some(way) = self.outline_runs_with_its_surface(face)?
                {
                    first = Some((face, way));
                    break;
                }
            }
            let Some((face, way)) = first else {
                return Ok(());
            };
            if !way {
                self.turn_loops(face, &mut uses)?;
            }
            unread.remove(&face);
        }
    }

    /// Whether the outline of `face` runs counter-clockwise about its
    /// surface's normal, read in the surface's own parameters: the seam says
    /// which part of the surface the outline goes round. `None` for a surface
    /// that is not analytic, and for an outline that does not close there (it
    /// runs through a cone's apex or a sphere's pole).
    fn outline_runs_with_its_surface(
        &self,
        face: brepkit_topology::face::FaceId,
    ) -> Result<Option<bool>, IoError> {
        use std::f64::consts::{FRAC_PI_2, TAU};
        const SAMPLES: u32 = 16;
        let f = self.topo.face(face)?;
        let surface = f.surface();
        let tube = match surface {
            FaceSurface::Cylinder(_) | FaceSurface::Cone(_) | FaceSurface::Sphere(_) => false,
            FaceSurface::Torus(_) => true,
            FaceSurface::Plane { .. } | FaceSurface::Nurbs(_) => return Ok(None),
        };
        let ball = matches!(surface, FaceSurface::Sphere(_));
        let near = |x: f64, last: f64| x - TAU * ((x - last) / TAU).round();
        let mut path: Vec<(f64, f64)> = Vec::new();
        for oe in self.topo.wire(f.outer_wire())?.edges() {
            let edge = self.topo.edge(oe.edge())?;
            let start = self.topo.vertex(edge.start())?.point();
            let end = self.topo.vertex(edge.end())?.point();
            let (t0, t1) = edge.curve().domain_with_endpoints(start, end);
            for k in 0..=SAMPLES {
                let k = if oe.is_forward() { k } else { SAMPLES - k };
                let t = (t1 - t0).madd(f64::from(k) / f64::from(SAMPLES), t0);
                let p = edge.curve().evaluate_with_endpoints(t, start, end);
                let Some((u, v)) = surface.project_point(p) else {
                    return Ok(None);
                };
                // At a pole the outline passes from one copy of the seam to
                // the other, a whole turn on, which the path does not show: a
                // ball's outline round a hole on its seam and up and down to
                // both poles closes about the hole, not about the ball.
                if ball && FRAC_PI_2 - v.abs() < 1e-6 {
                    return Ok(None);
                }
                path.push(match path.last() {
                    Some(&(lu, lv)) => (near(u, lu), if tube { near(v, lv) } else { v }),
                    None => (u, v),
                });
            }
        }
        let (Some(&(u0, v0)), Some(&(u1, v1))) = (path.first(), path.last()) else {
            return Ok(None);
        };
        if (u1 - u0).abs() > 1e-3 || (v1 - v0).abs() > 1e-3 * (1.0 + v0.abs()) {
            return Ok(None);
        }
        let area: f64 = path
            .windows(2)
            .map(|w| (w[0].0 - u0).madd(w[1].1 - v0, -(w[1].0 - u0) * (w[0].1 - v0)))
            .sum();
        let (Some(du), Some(dv)) = (surface.partial_u(u0, v0), surface.partial_v(u0, v0)) else {
            return Ok(None);
        };
        let way = area * du.cross(dv).dot(surface.normal(u0, v0));
        Ok((way != 0.0).then_some(way > 0.0))
    }

    fn wires_of(
        &self,
        face: brepkit_topology::face::FaceId,
    ) -> Result<Vec<brepkit_topology::wire::WireId>, IoError> {
        let f = self.topo.face(face)?;
        Ok(std::iter::once(f.outer_wire())
            .chain(f.inner_wires().iter().copied())
            .collect())
    }

    /// Turns the loops of `face` where each edge it shares with a face not in
    /// `unread` runs the same way in both. `false` when it shares none.
    fn wind_with_neighbours(
        &mut self,
        face: brepkit_topology::face::FaceId,
        uses: &mut EdgeUses,
        unread: &std::collections::HashSet<brepkit_topology::face::FaceId>,
    ) -> Result<bool, IoError> {
        let (mut same, mut opposite) = (0_usize, 0_usize);
        for wire in self.wires_of(face)? {
            for oe in self.topo.wire(wire)?.edges() {
                let Some(&[(fa, sa), (fb, sb)]) = uses.get(&oe.edge()).map(Vec::as_slice) else {
                    continue;
                };
                if fa == fb || unread.contains(if fa == face { &fb } else { &fa }) {
                    continue;
                }
                if sa == sb {
                    same += 1;
                } else {
                    opposite += 1;
                }
            }
        }
        if same > 0 && opposite == 0 {
            self.turn_loops(face, uses)?;
        }
        Ok(same + opposite > 0)
    }

    /// Runs every loop of `face` the other way round.
    fn turn_loops(
        &mut self,
        face: brepkit_topology::face::FaceId,
        uses: &mut EdgeUses,
    ) -> Result<(), IoError> {
        let wires = self.wires_of(face)?;
        let mut own = std::collections::HashSet::new();
        let mut turned = Vec::with_capacity(wires.len());
        for &wire in &wires {
            own.extend(self.topo.wire(wire)?.edges().iter().map(OrientedEdge::edge));
            let edges: Vec<OrientedEdge> = self
                .topo
                .wire(wire)?
                .edges()
                .iter()
                .rev()
                .map(|oe| OrientedEdge::new(oe.edge(), !oe.is_forward()))
                .collect();
            let rewound = Wire::new(edges, true).map_err(|e| IoError::ParseError {
                reason: format!("rewinding a seamed loop: {e}"),
            })?;
            turned.push(self.topo.add_wire(rewound));
        }
        let face_mut = self.topo.face_mut(face)?;
        face_mut.set_outer_wire(turned[0]);
        *face_mut.inner_wires_mut() = turned[1..].to_vec();
        // The turned face's uses now oppose its neighbours'.
        for edge in own {
            for (f, sense) in uses.get_mut(&edge).into_iter().flatten() {
                if *f == face {
                    *sense = !*sense;
                }
            }
        }
        Ok(())
    }

    /// A whole sphere written as one face bounded only by a VERTEX_LOOP (a
    /// point on it, as some writers write a ball) has no edge to bound a
    /// face with. It reads as `make_sphere` builds one: two hemispheres
    /// meeting along one circle edge round the equator about the sphere's
    /// axis. `None` for any other face.
    fn build_whole_sphere(
        &mut self,
        face_ref: u64,
        flip: bool,
    ) -> Result<Option<[brepkit_topology::face::FaceId; 2]>, IoError> {
        let attrs = self.get_entity(face_ref)?.attrs.clone();
        let list_refs = parse_list_refs(&attrs);
        let [bound_ref] = list_refs[..] else {
            return Ok(None);
        };
        let Some(&loop_ref) = parse_refs(&self.get_entity(bound_ref)?.attrs.clone()).first() else {
            return Ok(None);
        };
        if self.get_entity(loop_ref)?.entity_type != "VERTEX_LOOP" {
            return Ok(None);
        }
        let Some(&surface_ref) = parse_refs(&attrs).iter().rev().find(|r| **r != bound_ref) else {
            return Ok(None);
        };
        // A ball can also be written as a rational B-spline surface closing
        // up to a pole at each end; it reads as the sphere it is. Its normal
        // may point in, which turns the face's own flag around.
        let (sphere, inward) = match self.build_surface(surface_ref)? {
            // A whole ball has no rim for a frame to fit; it is split about
            // `+Z`, as brepkit builds a ball.
            FaceSurface::Sphere(sphere) => (
                Self::default_sphere(sphere.center(), sphere.radius())?,
                false,
            ),
            FaceSurface::Nurbs(n) => match nurbs_as_sphere(&n) {
                Some((sphere, outward)) => (sphere, !outward),
                None => return Ok(None),
            },
            _ => return Ok(None),
        };
        let orient_tail = attrs.trim_end_matches(')').trim();
        let face_reversed =
            (orient_tail.ends_with(".F.") || orient_tail.ends_with(".FALSE.")) != inward;

        let (c, r) = (sphere.center(), sphere.radius());
        let x = sphere.x_axis();
        let equator = brepkit_math::curves::Circle3D::new_with_ref(c, sphere.z_axis(), r, x)
            .map_err(|e| IoError::ParseError {
                reason: format!("ADVANCED_FACE #{face_ref}: {e}"),
            })?;
        let vertex = self.topo.add_vertex(Vertex::new(c + x * r, 1e-7));
        let edge = self
            .topo
            .add_edge(Edge::new(vertex, vertex, EdgeCurve::Circle(equator)));
        // Each loop runs counterclockwise about the outward normal: round
        // the axis it bounds the upper half, the other way the lower.
        let loops = [
            vec![OrientedEdge::new(edge, true)],
            vec![OrientedEdge::new(edge, false)],
        ];
        let mut halves = Vec::with_capacity(2);
        for oriented in loops {
            let wire = Wire::new(oriented, true).map_err(|e| IoError::ParseError {
                reason: format!("ADVANCED_FACE #{face_ref}: {e}"),
            })?;
            let wire = self.topo.add_wire(wire);
            let surface = FaceSurface::Sphere(sphere.clone());
            halves.push(if face_reversed == flip {
                self.topo.add_face(Face::new(wire, Vec::new(), surface))
            } else {
                self.topo
                    .add_face(Face::new_reversed(wire, Vec::new(), surface))
            });
        }
        Ok(Some([halves[0], halves[1]]))
    }

    /// A face bounded only by vertex loops on a B-spline surface that closes
    /// round one direction and collapses to a pole at each end of the other
    /// (a ball or a lemon written as one face) has no edge to bound it. It
    /// reads as the lunes brepkit's revolve builds: the surface cut along
    /// meridians where it is only C0 (knots raised to full multiplicity), each
    /// piece a face between two meridian edges from pole to pole. The face
    /// may also have edge loops that do not wind round the closed direction
    /// (a ball with a cap cut off beside its axis): with a vertex loop at a
    /// pole the face holds both poles, so each such loop is a hole, carried
    /// by the lune it lies in, the meridians moved off it. `None` for any
    /// other face.
    #[allow(clippy::too_many_lines)]
    fn build_pole_closed_face(
        &mut self,
        face_ref: u64,
        flip: bool,
    ) -> Result<Option<Vec<brepkit_topology::face::FaceId>>, IoError> {
        use brepkit_math::nurbs::curve::NurbsCurve;
        use brepkit_math::nurbs::surface::NurbsSurface;

        let attrs = self.get_entity(face_ref)?.attrs.clone();
        let list_refs = parse_list_refs(&attrs);
        if list_refs.is_empty() {
            return Ok(None);
        }
        // Edge loops are holes the lunes carry: (bound, loop).
        let mut hole_loops = Vec::new();
        for &bound_ref in &list_refs {
            let Some(&loop_ref) = parse_refs(&self.get_entity(bound_ref)?.attrs.clone()).first()
            else {
                return Ok(None);
            };
            match self.get_entity(loop_ref)?.entity_type.as_str() {
                "VERTEX_LOOP" => {}
                "EDGE_LOOP" => hole_loops.push((bound_ref, loop_ref)),
                _ => return Ok(None),
            }
        }
        if hole_loops.len() == list_refs.len() {
            return Ok(None);
        }
        let list_set: std::collections::HashSet<u64> = list_refs.iter().copied().collect();
        let Some(&surface_ref) = parse_refs(&attrs)
            .iter()
            .rev()
            .find(|r| !list_set.contains(r))
        else {
            return Ok(None);
        };
        let FaceSurface::Nurbs(surface) = self.build_surface(surface_ref)? else {
            return Ok(None);
        };

        // Poles at both ends of u and closed round v; else the same with u
        // and v swapped, which turns the surface's normal round.
        let grid = |n: &NurbsSurface| -> bool {
            let cps = n.control_points();
            let (Some(first), Some(last)) = (cps.first(), cps.last()) else {
                return false;
            };
            if first.is_empty() || last.is_empty() {
                return false;
            }
            let scale = cps
                .iter()
                .flatten()
                .map(|p| (*p - first[0]).length())
                .fold(0.0_f64, f64::max)
                .max(1e-300);
            let pole =
                |row: &Vec<Point3>| row.iter().all(|p| (*p - row[0]).length() <= 1e-9 * scale);
            let (v0, v1) = n.domain_v();
            let (u0, u1) = n.domain_u();
            let closed = (0..=8).all(|k| {
                let u = (u1 - u0).madd(f64::from(k) / 8.0, u0);
                (n.evaluate(u, v0) - n.evaluate(u, v1)).length() <= 1e-9 * scale
            });
            pole(first) && pole(last) && closed
        };
        let transpose = |n: &NurbsSurface| -> Option<NurbsSurface> {
            let cps = n.control_points();
            let ws = n.weights();
            let cols = cps.first()?.len();
            let t_cps = (0..cols)
                .map(|j| cps.iter().map(|row| row[j]).collect())
                .collect();
            let t_ws = (0..cols)
                .map(|j| ws.iter().map(|row| row[j]).collect())
                .collect();
            NurbsSurface::new(
                n.degree_v(),
                n.degree_u(),
                n.knots_v().to_vec(),
                n.knots_u().to_vec(),
                t_cps,
                t_ws,
            )
            .ok()
        };
        let (mut n, swapped) = if grid(&surface) {
            (surface, false)
        } else {
            match transpose(&surface) {
                Some(t) if grid(&t) => (t, true),
                _ => return Ok(None),
            }
        };

        let orient_tail = attrs.trim_end_matches(')').trim();
        let file_reversed = orient_tail.ends_with(".F.") || orient_tail.ends_with(".FALSE.");
        let face_reversed = file_reversed != swapped;

        // Split values round v: its ends and its interior knots, or its
        // middle when it has none, each raised to multiplicity p.
        let p = n.degree_v();
        let (v0, v1) = n.domain_v();
        if v1 <= v0 {
            return Ok(None);
        }
        // Each hole, a loop that does not wind round v (the face holds both
        // poles, as the vertex loop says), and the arc round v it covers.
        let Some(holes) = self.pole_closed_holes(&n, &hole_loops, file_reversed != swapped)? else {
            return Ok(None);
        };
        let angle = |v: f64| std::f64::consts::TAU * (v - v0) / (v1 - v0);
        let covered = |v: f64| {
            let a = angle(v);
            holes.iter().any(|&(_, lo, hi)| {
                let margin = 1e-2;
                (a - (lo - margin)).rem_euclid(std::f64::consts::TAU) <= hi - lo + 2.0 * margin
            })
        };
        if covered(v0) {
            return Ok(None);
        }
        // Relative to the domain: a file's knots can all lie within 1e-12.
        let eps = 1e-12 * (v1 - v0);
        let mut splits = vec![v0];
        for &k in n.knots_v() {
            if k > v0 + eps
                && k < v1 - eps
                && splits.last().is_none_or(|&l| k > l + eps)
                && !covered(k)
            {
                splits.push(k);
            }
        }
        if splits.len() < 2 {
            // The free value farthest round from v0.
            let far = (1..64)
                .map(|k| (v1 - v0).madd(f64::from(k) / 64.0, v0))
                .filter(|&v| !covered(v))
                .min_by(|a, b| {
                    let mid = 0.5 * (v0 + v1);
                    (a - mid).abs().total_cmp(&(b - mid).abs())
                });
            let Some(far) = far else {
                return Ok(None);
            };
            splits.push(far);
        }
        splits.push(v1);
        let run = |n: &NurbsSurface, v: f64| -> (usize, usize) {
            let kv = n.knots_v();
            let s = kv
                .iter()
                .position(|&k| (k - v).abs() <= eps)
                .unwrap_or(kv.len());
            let m = kv[s.min(kv.len())..]
                .iter()
                .take_while(|&&k| (k - v).abs() <= eps)
                .count();
            (s, m)
        };
        for &v in &splits {
            let (_, m) = run(&n, v);
            if m < p {
                n = brepkit_math::nurbs::knot_ops::surface_knot_insert_v(&n, v, p - m).map_err(
                    |e| IoError::ParseError {
                        reason: format!("ADVANCED_FACE #{face_ref}: {e}"),
                    },
                )?;
            }
        }
        // The control column through a split value: where the knot repeats
        // p + 1 times (a clamped end) the surface has two, the right limit
        // starting a piece and the left limit ending one; at p they agree.
        let column = |n: &NurbsSurface, v: f64| -> usize {
            let (s, m) = run(n, v);
            (s + m).saturating_sub(p + 1)
        };
        let column_end = |n: &NurbsSurface, v: f64| -> usize { run(n, v).0.saturating_sub(1) };
        let (cps, ws) = (n.control_points().to_vec(), n.weights().to_vec());
        let meridian = |j: usize| -> Option<NurbsCurve> {
            if cps.iter().any(|row| row.len() <= j) {
                return None;
            }
            NurbsCurve::new(
                n.degree_u(),
                n.knots_u().to_vec(),
                cps.iter().map(|row| row[j]).collect(),
                ws.iter().map(|row| row[j]).collect(),
            )
            .ok()
        };
        let (u0, u1) = n.domain_u();
        let pole_a = self.topo.add_vertex(Vertex::new(n.evaluate(u0, v0), 1e-7));
        let pole_b = self.topo.add_vertex(Vertex::new(n.evaluate(u1, v0), 1e-7));
        // One meridian edge per split, the last (v1) being the first (v0).
        let mut edges = Vec::with_capacity(splits.len() - 1);
        for &v in &splits[..splits.len() - 1] {
            let Some(curve) = meridian(column(&n, v)) else {
                return Ok(None);
            };
            edges.push(
                self.topo
                    .add_edge(Edge::new(pole_a, pole_b, EdgeCurve::NurbsCurve(curve))),
            );
        }
        let mut lunes = Vec::with_capacity(edges.len());
        for k in 0..edges.len() {
            let (a, b) = (splits[k], splits[k + 1]);
            let (ca, cb) = (column(&n, a), column_end(&n, b));
            if ca >= cb || cps.iter().any(|row| row.len() <= cb) {
                return Ok(None);
            }
            let mut knots = vec![a; p + 1];
            knots.extend(
                n.knots_v()
                    .iter()
                    .copied()
                    .filter(|&kv| kv > a + eps && kv < b - eps),
            );
            knots.extend(std::iter::repeat_n(b, p + 1));
            let piece = NurbsSurface::new(
                n.degree_u(),
                p,
                n.knots_u().to_vec(),
                knots,
                cps.iter().map(|row| row[ca..=cb].to_vec()).collect(),
                ws.iter().map(|row| row[ca..=cb].to_vec()).collect(),
            )
            .map_err(|e| IoError::ParseError {
                reason: format!("ADVANCED_FACE #{face_ref}: {e}"),
            })?;
            // Up one meridian and down the next runs counterclockwise in
            // (u, v), about the surface's normal.
            let wire = Wire::new(
                vec![
                    OrientedEdge::new(edges[k], true),
                    OrientedEdge::new(edges[(k + 1) % edges.len()], false),
                ],
                true,
            )
            .map_err(|e| IoError::ParseError {
                reason: format!("ADVANCED_FACE #{face_ref}: {e}"),
            })?;
            let wire = self.topo.add_wire(wire);
            let surface = FaceSurface::Nurbs(piece);
            let inner: Vec<_> = holes
                .iter()
                .filter(|&&(_, lo, hi)| {
                    let mid = 0.5 * (lo + hi);
                    mid > angle(a) && mid < angle(b)
                })
                .map(|&(wire, _, _)| wire)
                .collect();
            lunes.push(if face_reversed == flip {
                self.topo.add_face(Face::new(wire, inner, surface))
            } else {
                self.topo.add_face(Face::new_reversed(wire, inner, surface))
            });
        }
        Ok(Some(lunes))
    }

    /// The holes of a face [`Self::build_pole_closed_face`] cuts into
    /// lunes: each edge loop built about the surface's normal (`turned`
    /// when the surface's u and v were swapped or the face is reversed) and
    /// the arc round `n`'s closed v it covers, as angles `lo..hi` with `lo`
    /// in `[0, TAU)`. `None` when a loop winds round v (it is a rim, not a
    /// hole) or does not project.
    fn pole_closed_holes(
        &mut self,
        n: &brepkit_math::nurbs::surface::NurbsSurface,
        loops: &[(u64, u64)],
        turned: bool,
    ) -> Result<Option<Vec<PoleClosedHole>>, IoError> {
        use brepkit_math::nurbs::projection::project_point_to_surface;
        use std::f64::consts::{PI, TAU};

        let (v0, v1) = n.domain_v();
        let mut holes = Vec::with_capacity(loops.len());
        for &(bound_ref, loop_ref) in loops {
            let bound_tail = self.get_entity(bound_ref)?.attrs.clone();
            let bound_tail = bound_tail.trim_end_matches(')').trim();
            let bound_reversed = bound_tail.ends_with(".F.") || bound_tail.ends_with(".FALSE.");
            let reverse = (!self.legacy_bounds && bound_reversed) != turned;
            let wire = self.build_edge_loop(loop_ref, reverse)?;
            let mut angles = Vec::new();
            for oe in self.topo.wire(wire)?.edges() {
                let e = self.topo.edge(oe.edge())?;
                let (a, b) = (
                    self.topo.vertex(e.start())?.point(),
                    self.topo.vertex(e.end())?.point(),
                );
                let (t0, t1) = e.curve().domain_with_endpoints(a, b);
                for k in 0..32 {
                    let t = (t1 - t0).madd(f64::from(k) / 32.0, t0);
                    let p = e.curve().evaluate_with_endpoints(t, a, b);
                    let Ok(proj) = project_point_to_surface(n, p, 1e-9) else {
                        return Ok(None);
                    };
                    angles.push((TAU * (proj.v - v0) / (v1 - v0)).rem_euclid(TAU));
                }
            }
            if angles.len() < 3 {
                return Ok(None);
            }
            let turn: f64 = (0..angles.len())
                .map(|i| (angles[(i + 1) % angles.len()] - angles[i] + PI).rem_euclid(TAU) - PI)
                .sum();
            if turn.abs() > PI {
                return Ok(None);
            }
            // The loop covers all but the widest gap between its angles.
            angles.sort_by(f64::total_cmp);
            let (mut gap, mut after) = (TAU + angles[0] - angles[angles.len() - 1], angles[0]);
            for w in angles.windows(2) {
                if w[1] - w[0] > gap {
                    gap = w[1] - w[0];
                    after = w[1];
                }
            }
            holes.push((wire, after, after + TAU - gap));
        }
        Ok(Some(holes))
    }

    #[allow(clippy::too_many_lines)]
    fn build_face(
        &mut self,
        face_ref: u64,
        flip: bool,
    ) -> Result<brepkit_topology::face::FaceId, IoError> {
        let attrs = self.get_entity(face_ref)?.attrs.clone();
        // Check for reversed face orientation (.F. flag at end of ADVANCED_FACE).
        let orient_tail = attrs.trim_end_matches(')').trim();
        let face_reversed = orient_tail.ends_with(".F.") || orient_tail.ends_with(".FALSE.");
        let all_refs = parse_refs(&attrs);
        let list_refs = parse_list_refs(&attrs);

        // Surface ref is the last #ref that's not in the bounds list.
        let list_set: std::collections::HashSet<u64> = list_refs.iter().copied().collect();
        let surface_ref = all_refs
            .iter()
            .rev()
            .find(|r| !list_set.contains(r))
            .copied()
            .ok_or_else(|| IoError::ParseError {
                reason: format!("ADVANCED_FACE #{face_ref} missing surface reference"),
            })?;

        let (surface, inverted) = match self.get_entity(surface_ref)?.entity_type.as_str() {
            "SURFACE_OF_LINEAR_EXTRUSION" => self.read_extrusion(surface_ref)?,
            "SURFACE_OF_REVOLUTION" => {
                let (surface, inverted) = self.read_revolution(surface_ref, face_ref)?;
                (Extrusion::Surface(surface), inverted)
            }
            _ => (Extrusion::Surface(self.build_surface(surface_ref)?), false),
        };

        // A plane reads as brepkit builds one: its normal outward and the
        // face unreversed, its loops wound about that normal. A face turned
        // against its plane instead takes the plane flipped; the reversed
        // flag is kept for surfaces that cannot flip (a bore's cylinder).
        let turned = (face_reversed != inverted) != flip;
        let absorb = turned && matches!(surface, Extrusion::Surface(FaceSurface::Plane { .. }));

        let mut outer_wire = None;
        let mut inner_wires = Vec::new();
        let mut loop_vertex = None;

        for &bound_ref in &list_refs {
            let bound_entity = self.get_entity(bound_ref)?;
            let is_outer = bound_entity.entity_type == "FACE_OUTER_BOUND";
            let bound_attrs = bound_entity.attrs.clone();
            let bound_refs = parse_refs(&bound_attrs);
            let bound_tail = bound_attrs.trim_end_matches(')').trim();
            let bound_reversed = bound_tail.ends_with(".F.") || bound_tail.ends_with(".FALSE.");
            // A bound runs about the face's normal (reversed when its flag is
            // false); brepkit stores every loop about the surface's normal.
            let reverse =
                ((!self.legacy_bounds && bound_reversed != face_reversed) != inverted) != absorb;

            if let Some(&loop_ref) = bound_refs.first() {
                // A vertex loop bounds no area: it marks a point the face
                // closes up to, such as a cone's apex.
                if self.get_entity(loop_ref)?.entity_type == "VERTEX_LOOP" {
                    let attrs = self.get_entity(loop_ref)?.attrs.clone();
                    let vertex_ref = ref_after_name(&attrs).ok_or_else(|| IoError::ParseError {
                        reason: format!("VERTEX_LOOP #{loop_ref} missing its vertex"),
                    })?;
                    loop_vertex = Some(self.build_vertex_point(vertex_ref)?);
                    continue;
                }
                let wire_id = self.build_edge_loop(loop_ref, reverse)?;
                if is_outer && outer_wire.is_none() {
                    outer_wire = Some(wire_id);
                } else {
                    inner_wires.push(wire_id);
                }
            }
        }

        // FACE_OUTER_BOUND is optional (ISO 10303-42), and some writers
        // write every loop as a plain FACE_BOUND, the hole first. A planar
        // face's outer loop encloses the others, so it is the one of largest
        // area, read exactly: a sampled outline can rank a thin washer's hole
        // above its rim. On a curved face the outline is the one loop that
        // runs a seam both ways (a hole never crosses its surface's seam): a
        // tapered peg's cone with a cross hole, the hole written first, read
        // the hole as its outline. Other faces fall back to the first bound.
        let outer = outer_wire.or_else(|| {
            if inner_wires.is_empty() {
                return None;
            }
            let mut first = 0;
            if !matches!(&surface, Extrusion::Surface(FaceSurface::Plane { .. }))
                && inner_wires.len() > 1
            {
                let seamed: Vec<usize> = inner_wires
                    .iter()
                    .enumerate()
                    .filter(|&(_, &wire)| {
                        self.topo.wire(wire).is_ok_and(|w| {
                            let edges = w.edges();
                            edges.iter().enumerate().any(|(i, a)| {
                                edges[i + 1..].iter().any(|b| {
                                    a.edge() == b.edge() && a.is_forward() != b.is_forward()
                                })
                            })
                        })
                    })
                    .map(|(i, _)| i)
                    .collect();
                if let [only] = seamed[..] {
                    first = only;
                }
            }
            if let Extrusion::Surface(FaceSurface::Plane { normal, .. }) = &surface
                && inner_wires.len() > 1
                && let Ok(frame) = Frame3::from_normal(Point3::new(0.0, 0.0, 0.0), *normal)
            {
                // Ranked only when every loop's area reads: a loop that cannot
                // be measured may be the rim.
                let areas: Option<Vec<f64>> = inner_wires
                    .iter()
                    .map(|&wire| {
                        brepkit_topology::planar::wire_area_2d(self.topo, wire, frame.x, frame.y)
                            .ok()
                            .flatten()
                            .map(f64::abs)
                    })
                    .collect();
                if let Some(areas) = areas {
                    let mut best = f64::NEG_INFINITY;
                    for (i, &area) in areas.iter().enumerate() {
                        if area > best {
                            best = area;
                            first = i;
                        }
                    }
                }
            }
            Some(inner_wires.remove(first))
        });

        let outer = outer.ok_or_else(|| IoError::ParseError {
            reason: format!("ADVANCED_FACE #{face_ref} has no bounds"),
        })?;

        let surface = match surface {
            Extrusion::Surface(surface) => surface,
            Extrusion::Spline(curve, along) => {
                self.swept_face_surface(&curve, along, outer, &inner_wires, surface_ref)?
            }
            Extrusion::Conic(conic, along) => {
                let curve = self
                    .conic_cover(&conic, along, outer, &inner_wires)
                    .and_then(|(t0, t1)| conic_arc_nurbs(&conic, t0, t1).ok())
                    .ok_or_else(|| IoError::ParseError {
                        reason: format!(
                            "SURFACE_OF_LINEAR_EXTRUSION #{surface_ref}: face has no extent"
                        ),
                    })?;
                self.swept_face_surface(&curve, along, outer, &inner_wires, surface_ref)?
            }
        };

        // A face with holes keeps the file's frame only where its circles fit
        // it.
        let surface = match surface {
            FaceSurface::Sphere(sphere) if !inner_wires.is_empty() => {
                FaceSurface::Sphere(self.holed_sphere_frame(sphere, outer, &inner_wires)?)
            }
            surface => surface,
        };
        // A cap written as its rim and a seam run out to a pole and back reads
        // as one written with a vertex loop at that pole: the rim alone.
        let (outer, cap_pole) = match (&surface, loop_vertex) {
            (FaceSurface::Sphere(sphere), None) if inner_wires.is_empty() => {
                match self.cap_rim_and_spur(sphere, outer)? {
                    Some((rim, pole)) => (rim, Some(pole)),
                    None => (outer, None),
                }
            }
            _ => (outer, None),
        };
        let surface = match (surface, loop_vertex.or(cap_pole)) {
            (FaceSurface::Sphere(sphere), Some(pole)) if inner_wires.is_empty() => {
                FaceSurface::Sphere(self.sphere_about_cap(sphere, outer, pole)?)
            }
            (FaceSurface::Sphere(sphere), None) if inner_wires.is_empty() => {
                FaceSurface::Sphere(self.open_sphere_frame(sphere, outer)?)
            }
            (surface, _) => surface,
        };
        // A swept or revolved surface, and a sphere put on a new frame, are
        // built here and not by `build_surface`.
        let surface = evaluable_surface(surface, surface_ref)?;

        // Turning a face over flips its normal, not the side of its surface
        // its loops wind about.
        let face_id = if let (true, FaceSurface::Plane { normal, d }) = (absorb, &surface) {
            let plane = FaceSurface::Plane {
                normal: -*normal,
                d: -*d,
            };
            self.topo.add_face(Face::new(outer, inner_wires, plane))
        } else if !turned {
            self.topo.add_face(Face::new(outer, inner_wires, surface))
        } else {
            self.topo
                .add_face(Face::new_reversed(outer, inner_wires, surface))
        };
        if let Some(vertex) = loop_vertex {
            self.vertex_loops.insert(face_id, vertex);
        }
        Ok(face_id)
    }

    /// A sphere face with holes keeps the file's frame when its circles fit
    /// it: each a latitude (about the frame's axis) or a meridian (through
    /// its poles). Otherwise it takes a frame its circles fit (see
    /// [`Self::fitted_sphere_frame`]): in a frame its holes cross at
    /// random, a seam the wire runs both ways (from a rim to the pole) can
    /// cross a hole a later boolean cuts, which neither the face splitter
    /// nor the mesher takes, and the result's dome is written wrong.
    fn holed_sphere_frame(
        &self,
        sphere: brepkit_math::surfaces::SphericalSurface,
        outer: brepkit_topology::wire::WireId,
        inner: &[brepkit_topology::wire::WireId],
    ) -> Result<brepkit_math::surfaces::SphericalSurface, IoError> {
        let wires: Vec<_> = std::iter::once(outer)
            .chain(inner.iter().copied())
            .collect();
        match self.circles_in_frame(&sphere, &wires)? {
            Some(circles) if circles > 0 => Ok(sphere),
            _ => self.fitted_sphere_frame(&sphere, &wires),
        }
    }

    /// A sphere face with no holes and no pole of its own (no cap) keeps the
    /// file's frame unless one of its circles does not fit it. Otherwise it
    /// takes a frame its circles fit (see [`Self::fitted_sphere_frame`]). A
    /// band whose rims are not latitudes of its frame can hold the frame's
    /// poles, its seam running through one, and the mesher leaves gaps in
    /// it.
    fn open_sphere_frame(
        &self,
        sphere: brepkit_math::surfaces::SphericalSurface,
        outer: brepkit_topology::wire::WireId,
    ) -> Result<brepkit_math::surfaces::SphericalSurface, IoError> {
        match self.circles_in_frame(&sphere, &[outer])? {
            Some(_) => Ok(sphere),
            None => self.fitted_sphere_frame(&sphere, &[outer]),
        }
    }

    /// The default frame about `+Z` when the circles of `wires` fit it, else
    /// the frame about the axis of their first circle off the sphere's
    /// centre (a rim) when they fit that, else the default frame.
    fn fitted_sphere_frame(
        &self,
        sphere: &brepkit_math::surfaces::SphericalSurface,
        wires: &[brepkit_topology::wire::WireId],
    ) -> Result<brepkit_math::surfaces::SphericalSurface, IoError> {
        let (center, radius) = (sphere.center(), sphere.radius());
        let default = Self::default_sphere(center, radius)?;
        if self.circles_in_frame(&default, wires)?.is_some() {
            return Ok(default);
        }
        let mut rim_axis = None;
        'wires: for &wire in wires {
            for oe in self.topo.wire(wire)?.edges() {
                if let EdgeCurve::Circle(circle) = self.topo.edge(oe.edge())?.curve()
                    && (circle.center() - center).length() > 1e-6 * radius
                {
                    rim_axis = Some(circle.normal());
                    break 'wires;
                }
            }
        }
        if let Some(axis) = rim_axis
            && let Ok(framed) =
                brepkit_math::surfaces::SphericalSurface::with_axis(center, radius, axis)
            && self.circles_in_frame(&framed, wires)?.is_some()
        {
            return Ok(framed);
        }
        Ok(default)
    }

    /// The count of circles in `wires`, when each is a latitude of the
    /// sphere's frame (about its axis) or a meridian (through its poles).
    /// `None` when a circle is neither.
    fn circles_in_frame(
        &self,
        sphere: &brepkit_math::surfaces::SphericalSurface,
        wires: &[brepkit_topology::wire::WireId],
    ) -> Result<Option<usize>, IoError> {
        let (center, axis) = (sphere.center(), sphere.z_axis());
        let tol = 1e-6 * sphere.radius();
        let mut circles = 0_usize;
        for &wire in wires {
            for oe in self.topo.wire(wire)?.edges() {
                let EdgeCurve::Circle(circle) = self.topo.edge(oe.edge())?.curve() else {
                    continue;
                };
                let (n, off) = (circle.normal(), circle.center() - center);
                let latitude = n.cross(axis).length() <= 1e-6 && off.cross(axis).length() <= tol;
                let meridian = n.dot(axis).abs() <= 1e-6 && off.length() <= tol;
                if !(latitude || meridian) {
                    return Ok(None);
                }
                circles += 1;
            }
        }
        Ok(Some(circles))
    }

    fn default_sphere(
        center: Point3,
        radius: f64,
    ) -> Result<brepkit_math::surfaces::SphericalSurface, IoError> {
        brepkit_math::surfaces::SphericalSurface::new(center, radius).map_err(|e| {
            IoError::ParseError {
                reason: format!("sphere: {e}"),
            }
        })
    }

    /// A loop of one closed circle and one edge run out from its vertex and
    /// back (a cap's seam, written up to a pole of the frame the file chose):
    /// the loop of the circle alone, and the spur's far end. The spur bounds
    /// no area, and off the frame brepkit gives the sphere it is no seam.
    /// `None` too for a rim that is a latitude of the file's frame.
    fn cap_rim_and_spur(
        &mut self,
        sphere: &brepkit_math::surfaces::SphericalSurface,
        outer: brepkit_topology::wire::WireId,
    ) -> Result<
        Option<(
            brepkit_topology::wire::WireId,
            brepkit_topology::vertex::VertexId,
        )>,
        IoError,
    > {
        let edges = self.topo.wire(outer)?.edges().to_vec();
        if edges.len() != 3 {
            return Ok(None);
        }
        for k in 0..3 {
            let rim = edges[k];
            let (a, b) = (edges[(k + 1) % 3], edges[(k + 2) % 3]);
            if a.edge() != b.edge() || a.is_forward() == b.is_forward() || rim.edge() == a.edge() {
                continue;
            }
            let rim_edge = self.topo.edge(rim.edge())?;
            let EdgeCurve::Circle(circle) = rim_edge.curve() else {
                continue;
            };
            if rim_edge.start() != rim_edge.end() {
                continue;
            }
            // A rim that is a latitude of the file's frame already lies on
            // the grid, its seam on the frame's own: the cap reads as written.
            if circle.normal().cross(sphere.z_axis()).length() <= 1e-9 {
                return Ok(None);
            }
            let at = rim_edge.start();
            let spur = self.topo.edge(a.edge())?;
            let pole = match (spur.start() == at, spur.end() == at) {
                (true, false) => spur.end(),
                (false, true) => spur.start(),
                _ => continue,
            };
            let wire = Wire::new(vec![rim], true).map_err(|e| IoError::ParseError {
                reason: format!("sphere cap rim: {e}"),
            })?;
            return Ok(Some((self.topo.add_wire(wire), pole)));
        }
        Ok(None)
    }

    /// A sphere face bounded by one circle and a vertex loop is the cap on
    /// the vertex's side of the circle: a ball cut by a tilted plane, written
    /// with the sphere's pole as its vertex. Seen from the sphere's own axis
    /// the circle winds no pole, and its loop alone encloses the smaller cap,
    /// which the meshers took. About the circle's axis, pointing to the
    /// vertex's side, the face is the cap round that pole, under a latitude.
    fn sphere_about_cap(
        &self,
        sphere: brepkit_math::surfaces::SphericalSurface,
        outer: brepkit_topology::wire::WireId,
        pole: brepkit_topology::vertex::VertexId,
    ) -> Result<brepkit_math::surfaces::SphericalSurface, IoError> {
        let [oe] = self.topo.wire(outer)?.edges() else {
            return Ok(sphere);
        };
        let edge = self.topo.edge(oe.edge())?;
        let EdgeCurve::Circle(circle) = edge.curve() else {
            return Ok(sphere);
        };
        if edge.start() != edge.end() {
            return Ok(sphere);
        }
        let side = circle
            .normal()
            .dot(self.topo.vertex(pole)?.point() - circle.center());
        if side.abs() <= 1e-6 * sphere.radius() {
            return Ok(sphere);
        }
        let axis = if side > 0.0 {
            circle.normal()
        } else {
            -circle.normal()
        };
        Ok(brepkit_math::surfaces::SphericalSurface::with_axis(
            sphere.center(),
            sphere.radius(),
            axis,
        )
        .unwrap_or(sphere))
    }

    /// The surface `#surface_ref` names. The file can hold any numbers, so a
    /// surface that cannot give a finite point at each parameter pair of its
    /// domain is refused.
    fn build_surface(&self, surface_ref: u64) -> Result<FaceSurface, IoError> {
        evaluable_surface(self.surface_geometry(surface_ref)?, surface_ref)
    }

    fn surface_geometry(&self, surface_ref: u64) -> Result<FaceSurface, IoError> {
        let entity = self.get_entity(surface_ref)?;
        let entity_type = entity.entity_type.clone();
        let attrs = entity.attrs.clone();

        match entity_type.as_str() {
            "PLANE" => {
                let refs = parse_refs(&attrs);
                let axis_ref = refs.first().copied().ok_or_else(|| IoError::ParseError {
                    reason: format!("PLANE #{surface_ref} missing axis reference"),
                })?;
                let (origin, normal, _ref_dir) = self.build_axis2_placement(axis_ref)?;
                let d = normal.dot(Vec3::new(origin.x(), origin.y(), origin.z()));
                Ok(FaceSurface::Plane { normal, d })
            }
            "CYLINDRICAL_SURFACE" => {
                let refs = parse_refs(&attrs);
                let floats = parse_floats(&attrs);
                let axis_ref = refs.first().copied().ok_or_else(|| IoError::ParseError {
                    reason: format!("CYLINDRICAL_SURFACE #{surface_ref} missing axis"),
                })?;
                let radius = floats.first().copied().ok_or_else(|| IoError::ParseError {
                    reason: format!("CYLINDRICAL_SURFACE #{surface_ref} missing radius"),
                })?;
                let (origin, axis, _ref_dir) = self.build_axis2_placement(axis_ref)?;
                let cyl = brepkit_math::surfaces::CylindricalSurface::new(origin, axis, radius)
                    .map_err(|e| IoError::ParseError {
                        reason: format!("CYLINDRICAL_SURFACE #{surface_ref}: {e}"),
                    })?;
                Ok(FaceSurface::Cylinder(cyl))
            }
            "CONICAL_SURFACE" => {
                let refs = parse_refs(&attrs);
                let floats = parse_floats(&attrs);
                let axis_ref = refs.first().copied().ok_or_else(|| IoError::ParseError {
                    reason: format!("CONICAL_SURFACE #{surface_ref} missing axis"),
                })?;
                // CONICAL_SURFACE('', #position, radius, semi_angle): the
                // radius is the cone's at the position, and the semi-angle runs
                // from the axis, so the apex lies `radius / tan(semi_angle)`
                // back along it; a negative semi-angle opens the cone against
                // the axis. brepkit measures a cone's angle from the plane
                // across its axis, which points the way the cone opens.
                let (Some(&radius), Some(&semi_angle)) = (floats.first(), floats.last()) else {
                    return Err(IoError::ParseError {
                        reason: format!(
                            "CONICAL_SURFACE #{surface_ref} needs a radius and an angle"
                        ),
                    });
                };
                let (position, axis, _ref_dir) = self.build_axis2_placement(axis_ref)?;
                let axis = axis.normalize().map_err(|e| IoError::ParseError {
                    reason: format!("CONICAL_SURFACE #{surface_ref}: {e}"),
                })?;
                let (apex, axis, half_angle) = if self.legacy_cones {
                    (position, axis, semi_angle)
                } else {
                    let (axis, semi_angle) = if semi_angle < 0.0 {
                        (axis * -1.0, -semi_angle)
                    } else {
                        (axis, semi_angle)
                    };
                    (
                        position - axis * (radius / semi_angle.tan()),
                        axis,
                        std::f64::consts::FRAC_PI_2 - semi_angle,
                    )
                };
                let cone = brepkit_math::surfaces::ConicalSurface::new(apex, axis, half_angle)
                    .map_err(|e| IoError::ParseError {
                        reason: format!("CONICAL_SURFACE #{surface_ref}: {e}"),
                    })?;
                Ok(FaceSurface::Cone(cone))
            }
            "SPHERICAL_SURFACE" => {
                let refs = parse_refs(&attrs);
                let floats = parse_floats(&attrs);
                let axis_ref = refs.first().copied().ok_or_else(|| IoError::ParseError {
                    reason: format!("SPHERICAL_SURFACE #{surface_ref} missing axis"),
                })?;
                let radius = floats.first().copied().ok_or_else(|| IoError::ParseError {
                    reason: format!("SPHERICAL_SURFACE #{surface_ref} missing radius"),
                })?;
                // The file's frame: its latitude circles and meridian seams
                // then lie on the (u, v) grid, however the sphere is turned.
                let (center, axis, ref_dir) = self.build_axis2_placement(axis_ref)?;
                let sphere = brepkit_math::surfaces::SphericalSurface::with_axis_and_ref_dir(
                    center, radius, axis, ref_dir,
                )
                .or_else(|_| brepkit_math::surfaces::SphericalSurface::new(center, radius))
                .map_err(|e| IoError::ParseError {
                    reason: format!("SPHERICAL_SURFACE #{surface_ref}: {e}"),
                })?;
                Ok(FaceSurface::Sphere(sphere))
            }
            "TOROIDAL_SURFACE" => {
                let refs = parse_refs(&attrs);
                let floats = parse_floats(&attrs);
                let axis_ref = refs.first().copied().ok_or_else(|| IoError::ParseError {
                    reason: format!("TOROIDAL_SURFACE #{surface_ref} missing axis"),
                })?;
                let major_r = floats.first().copied().ok_or_else(|| IoError::ParseError {
                    reason: format!("TOROIDAL_SURFACE #{surface_ref} missing major_radius"),
                })?;
                let minor_r = floats.get(1).copied().ok_or_else(|| IoError::ParseError {
                    reason: format!("TOROIDAL_SURFACE #{surface_ref} missing minor_radius"),
                })?;
                let (center, axis, ref_dir) = self.build_axis2_placement(axis_ref)?;
                let torus = brepkit_math::surfaces::ToroidalSurface::with_axis_and_ref_dir(
                    center, major_r, minor_r, axis, ref_dir,
                )
                .map_err(|e| IoError::ParseError {
                    reason: format!("TOROIDAL_SURFACE #{surface_ref}: {e}"),
                })?;
                Ok(FaceSurface::Torus(torus))
            }
            "B_SPLINE_SURFACE_WITH_KNOTS" | "BOUNDED_SURFACE" | "B_SPLINE_SURFACE" => {
                self.build_bspline_surface(surface_ref, &attrs, None)
            }
            _ if entity_type.is_empty() || attrs.contains("B_SPLINE_SURFACE_WITH_KNOTS") => {
                let (combined, rational) =
                    composite_bspline_parts(&attrs, "B_SPLINE_SURFACE", surface_ref)?;
                self.build_bspline_surface(surface_ref, &combined, rational)
            }
            _ => Err(IoError::UnsupportedEntity {
                entity: entity_type,
            }),
        }
    }

    fn build_edge_loop(
        &mut self,
        loop_ref: u64,
        reverse: bool,
    ) -> Result<brepkit_topology::wire::WireId, IoError> {
        let attrs = self.get_entity(loop_ref)?.attrs.clone();
        let oe_refs = parse_list_refs(&attrs);

        let mut oriented_edges = Vec::new();
        for oe_ref in oe_refs {
            let oe = self.build_oriented_edge(oe_ref)?;
            oriented_edges.push(oe);
        }
        if reverse {
            oriented_edges.reverse();
            for oe in &mut oriented_edges {
                *oe = OrientedEdge::new(oe.edge(), !oe.is_forward());
            }
        }

        let wire = Wire::new(oriented_edges, true).map_err(|e| IoError::ParseError {
            reason: format!("failed to create wire from edge loop #{loop_ref}: {e}"),
        })?;
        let wire_id = self.topo.add_wire(wire);
        Ok(wire_id)
    }

    fn build_oriented_edge(&mut self, oe_ref: u64) -> Result<OrientedEdge, IoError> {
        let attrs = self.get_entity(oe_ref)?.attrs.clone();
        let refs = parse_refs(&attrs);
        let forward = attrs.contains(".T.");

        let edge_curve_ref = refs.last().copied().ok_or_else(|| IoError::ParseError {
            reason: format!("ORIENTED_EDGE #{oe_ref} missing edge curve reference"),
        })?;

        let edge_id = self.build_edge_curve(edge_curve_ref)?;
        Ok(OrientedEdge::new(edge_id, forward))
    }

    fn build_edge_curve(&mut self, ec_ref: u64) -> Result<brepkit_topology::edge::EdgeId, IoError> {
        if let Some(&cached) = self.edge_cache.get(&ec_ref) {
            return Ok(cached);
        }

        let attrs = self.get_entity(ec_ref)?.attrs.clone();
        let refs = parse_refs(&attrs);
        if refs.len() < 3 {
            return Err(IoError::ParseError {
                reason: format!("EDGE_CURVE #{ec_ref} needs at least 3 references"),
            });
        }

        let start_vp = self.build_vertex_point(refs[0])?;
        let end_vp = self.build_vertex_point(refs[1])?;

        let curve = if let Some(arc) = self.open_conic_arc(refs[2], start_vp, end_vp)? {
            arc
        } else {
            let mut curve = self.build_curve_geometry(refs[2])?;
            // `same_sense = .F.` runs the edge from its start vertex to its
            // end against the curve's own direction; every consumer reads an
            // edge's curve as running start to end.
            if runs_against(&attrs) {
                curve = curve.reversed().map_err(|e| IoError::ParseError {
                    reason: format!("EDGE_CURVE #{ec_ref}: {e}"),
                })?;
            }
            curve
        };
        let curve = match curve {
            EdgeCurve::NurbsCurve(n) => {
                let n =
                    self.cut_from_closure(ec_ref, n, start_vp, end_vp)
                        .map_err(|e| match e {
                            IoError::ParseError { reason } => IoError::ParseError {
                                reason: format!("EDGE_CURVE #{ec_ref}: {reason}"),
                            },
                            other => other,
                        })?;
                EdgeCurve::NurbsCurve(self.trimmed_to_vertices_off_it(n, start_vp, end_vp)?)
            }
            other => other,
        };
        if let EdgeCurve::NurbsCurve(n) = &curve {
            self.cover_end_gaps_within_uncertainty(n, start_vp, end_vp)?;
        }

        let edge_id = self.topo.add_edge(Edge::new(start_vp, end_vp, curve));
        brepkit_operations::heal::anchor_circle(self.topo, edge_id)?;

        self.edge_cache.insert(ec_ref, edge_id);
        Ok(edge_id)
    }

    /// A B-spline edge running from one of its closed curve's points round
    /// to the curve's closure, from the closure on, or across it: the curve
    /// cut to that run. The edge runs its curve from start to end
    /// (`same_sense` read already), so an edge ending at the closure runs on
    /// to the curve's end, one starting there from the curve's start, and one
    /// whose end comes before its start on the curve runs across the closure.
    /// Left whole, its span would be read from its vertices, which a closed
    /// curve's closure leaves two ways to take, and the shorter one is not
    /// always the edge's (a wall's top edge running round the far side of a
    /// slot cut into the wall read as running across the slot); an edge across
    /// the closure read as running back over the rest of the curve. A closed
    /// edge runs once round from its vertex, so its curve is started there. A
    /// curve that is not closed, or that the edge runs along between its ends,
    /// is left as it is. An old brepkit export leaves out that an edge runs
    /// against its curve: an edge up to the closure, or on from it, that would
    /// run over another edge of its loop runs the other way round.
    fn cut_from_closure(
        &self,
        ec_ref: u64,
        curve: brepkit_math::nurbs::NurbsCurve,
        start: brepkit_topology::vertex::VertexId,
        end: brepkit_topology::vertex::VertexId,
    ) -> Result<brepkit_math::nurbs::NurbsCurve, IoError> {
        use brepkit_math::nurbs::knot_ops::{closed_curve_span, curve_split};
        use brepkit_math::nurbs::projection::project_point_to_curve;
        use brepkit_math::traits::ParametricCurve;
        let (d0, d1) = ParametricCurve::domain(&curve);
        let (first, last) = (curve.evaluate(d0), curve.evaluate(d1));
        let size = curve
            .control_points()
            .iter()
            .map(|&p| (p - first).length())
            .fold(0.0, f64::max);
        // Where the curve closes: its two ends one point, to the digits a
        // file holds (1.1e-6 apart on a rim 17 across, in one file).
        if (first - last).length() > (1e-6 * size).max(self.weld_band()) {
            return Ok(curve);
        }
        let (p0, p1) = (
            self.topo.vertex(start)?.point(),
            self.topo.vertex(end)?.point(),
        );
        // A closed edge's vertices are no distance apart: the curve's size
        // stands for it.
        let span = if start == end {
            size
        } else {
            (p1 - p0).length()
        };
        let weld = (1e-6 * span).max(1e-7);
        let off_closure = |p: Point3| (p - first).length().min((p - last).length());
        let at_closure = |p: Point3| off_closure(p) <= weld;
        // Vertices this near the curve for the distance between them lie on
        // it in the order of their feet. In the weld band, that is so for a
        // gap up to a tenth of the distance.
        let allowed = self.gap_allowed(span).max(self.weld_band().min(0.1 * span));
        let reach = if at_closure(p0) || at_closure(p1) {
            weld.max(allowed)
        } else {
            allowed
        };
        let slack = (1e-9 * (d1 - d0)).max(super::SAME_KNOT);
        // Where a vertex lies on the curve, the closure read as its start;
        // `None` for one farther off than `reach`. One at a knot but for its
        // rounding reads there: a cut beside the knot leaves a span so short
        // that the writer takes its two knots for one. A knot this near can
        // still lie far along the curve, and then the foot stays.
        let foot = |p: Point3| {
            if at_closure(p) {
                return Some(d0);
            }
            let hit = project_point_to_curve(&curve, p, 1e-12).ok()?;
            let off = |k: &f64| (k - hit.parameter).abs();
            let beside =
                |k: &f64| off(k) <= slack && (curve.evaluate(*k) - hit.point).length() <= weld;
            let knots = curve.knots().iter().copied().filter(beside);
            let at = knots
                .min_by(|a, b| off(a).total_cmp(&off(b)))
                .unwrap_or(hit.parameter);
            (hit.distance <= reach).then_some(if at > d0 && at < d1 { at } else { d0 })
        };
        let (Some(mut from), Some(mut to)) = (foot(p0), foot(p1)) else {
            return Ok(curve);
        };
        // Beside the closure, a stated sense gives one run for either reading
        // of a vertex off the curve. Without it, only the closure tells that
        // the edge has two ways to take.
        if self.unstated_senses && start != end && from > d0 && to > d0 {
            let closes = |p: Point3, at: f64| stands_for_closure(&curve, p, at);
            let read = match (closes(p0, from), closes(p1, to)) {
                (true, false) => Some((d0, to)),
                (false, true) => Some((from, d0)),
                _ => None,
            };
            if let Some(read) = read
                && let at = read.0.max(read.1)
                && self.runs_back(ec_ref, &curve, at, read.0 > d0).is_some()
            {
                (from, to) = read;
            }
        }
        let (clear_start, clear_end) = (from > d0, to > d0);
        if !clear_start && !clear_end {
            return Ok(curve);
        }
        if clear_start && clear_end {
            let left_whole = if start == end {
                // Its vertex off the curve can stand for the closure as well
                // as for the foot beside it.
                stands_for_closure(&curve, p0, from)
            } else {
                // The kernel stores an edge back along a closed curve only as
                // the shorter way round.
                from <= to || (self.unstated_senses && from - to <= 0.5 * (d1 - d0))
            };
            if left_whole && from > to {
                return Ok(turned_round(curve));
            }
            if left_whole {
                return Ok(curve);
            }
            return closed_curve_span(&curve, from, to).map_err(|e| IoError::ParseError {
                reason: format!("an edge across the start of its closed curve: {e}"),
            });
        }
        // Ending at the closure: the run from the other vertex on to the
        // curve's end. Starting there: from the curve's start to it.
        let at = from.max(to);
        let Ok((before, after)) = curve_split(&curve, at) else {
            return Ok(curve);
        };
        let back = self.runs_back(ec_ref, &curve, at, clear_start) == Some(true);
        let piece = if clear_start == back { before } else { after };
        Ok(if back { turned_round(piece) } else { piece })
    }

    /// Whether the edge `ec_ref` of a file whose senses are not stated, which
    /// runs from `at` to its closed curve's end (`to_the_end`), or from the
    /// curve's start to `at`, runs the other way round: it would run over
    /// another edge of its loop on one of the two ways, and takes the other.
    /// `None` where its loop does not tell. An edge of the loop that cannot be
    /// read tells nothing, and is no error here.
    fn runs_back(
        &self,
        ec_ref: u64,
        curve: &brepkit_math::nurbs::NurbsCurve,
        at: f64,
        to_the_end: bool,
    ) -> Option<bool> {
        if !self.unstated_senses {
            return None;
        }
        let near = 2.0 * brepkit_math::tolerance::Tolerance::new().linear;
        let place = place_of(curve);
        let (mut over, mut over_other) = (false, false);
        for &loop_ref in self.loops_of(ec_ref) {
            let splines = self.splines_of_loop(loop_ref);
            let first = splines.partition_point(|s| place_of(&s.curve) < place - near);
            let same_place = |s: &&SplineEdge| place_of(&s.curve) <= place + near;
            for beside in splines[first..].iter().take_while(same_place) {
                if beside.edge == ec_ref {
                    continue;
                }
                let Some((lo, hi)) = self.run_along(beside, curve) else {
                    continue;
                };
                let run = |a: f64, b: f64| is_a_run(curve, a, b, self.weld_band());
                let (before, after) = (run(lo, at.min(hi)), run(at.max(lo), hi));
                over |= if to_the_end { after } else { before };
                over_other |= if to_the_end { before } else { after };
            }
        }
        (over != over_other).then_some(over)
    }

    /// The loops that the edge `ec_ref` is in, each once.
    fn loops_of(&self, ec_ref: u64) -> &[u64] {
        let loops = self.edge_loops.get_or_init(|| {
            let mut loops: HashMap<u64, Vec<u64>> = HashMap::new();
            for (&loop_ref, entity) in self.entities {
                if entity.entity_type == "EDGE_LOOP" {
                    for edge in self.edges_of_loop(loop_ref) {
                        loops.entry(edge).or_default().push(loop_ref);
                    }
                }
            }
            loops
        });
        loops.get(&ec_ref).map_or(&[], Vec::as_slice)
    }

    /// The edges of a loop that can be read, each once.
    fn edges_of_loop(&self, loop_ref: u64) -> std::collections::BTreeSet<u64> {
        let uses = self
            .get_entity(loop_ref)
            .map(|entity| parse_list_refs(&entity.attrs))
            .unwrap_or_default();
        uses.into_iter()
            .filter_map(|use_ref| parse_refs(&self.get_entity(use_ref).ok()?.attrs).pop())
            .collect()
    }

    /// The B-spline edges of a loop that can be read, each once, by their places.
    fn splines_of_loop(&self, loop_ref: u64) -> std::rc::Rc<Vec<SplineEdge>> {
        if let Some(found) = self.loop_splines.borrow().get(&loop_ref) {
            return found.clone();
        }
        let spline = |edge: u64| {
            let refs = parse_refs(&self.get_entity(edge).ok()?.attrs);
            let &[start, end, curve] = refs.as_slice() else {
                return None;
            };
            let EdgeCurve::NurbsCurve(curve) = self.build_curve_geometry(curve).ok()? else {
                return None;
            };
            Some(SplineEdge {
                edge,
                vertices: [start, end],
                curve,
            })
        };
        let edges = self.edges_of_loop(loop_ref).into_iter();
        let mut found: Vec<_> = edges.filter_map(spline).collect();
        found.sort_by(|a, b| place_of(&a.curve).total_cmp(&place_of(&b.curve)));
        let found = std::rc::Rc::new(found);
        self.loop_splines
            .borrow_mut()
            .insert(loop_ref, found.clone());
        found
    }

    /// The parameters that an edge runs between on `curve`, which is closed.
    /// `None` where the edge has another curve, or a vertex that does not tell
    /// which way it runs: one where the curve closes, or both such that it
    /// runs back the longer way.
    fn run_along(
        &self,
        edge: &SplineEdge,
        curve: &brepkit_math::nurbs::NurbsCurve,
    ) -> Option<(f64, f64)> {
        use brepkit_math::nurbs::projection::project_point_to_curve;
        use brepkit_math::traits::ParametricCurve;
        if !same_curve(&edge.curve, curve) {
            return None;
        }
        let (d0, d1) = ParametricCurve::domain(curve);
        let run = |a: f64, b: f64| is_a_run(curve, a, b, self.weld_band());
        let mut at = [0.0; 2];
        for (at, vertex) in at.iter_mut().zip(edge.vertices) {
            let &point = parse_refs(&self.get_entity(vertex).ok()?.attrs).first()?;
            let point = self.build_cartesian_point(point).ok()?;
            *at = project_point_to_curve(curve, point, 1e-12).ok()?.parameter;
            if !run(d0, *at) || !run(*at, d1) || stands_for_closure(curve, point, *at) {
                return None;
            }
        }
        let [from, to] = at;
        let back_the_longer_way = from - to > 0.5 * (d1 - d0);
        (!back_the_longer_way).then(|| (from.min(to), from.max(to)))
    }

    /// The band an edge's vertices weld to its curve in, 1e-5 mm, in the
    /// file's unit.
    fn weld_band(&self) -> f64 {
        const WELD_BAND: f64 = 1e-5;
        if self.unit.is_finite() && self.unit > 0.0 {
            WELD_BAND / self.unit
        } else {
            WELD_BAND
        }
    }

    /// How far a vertex may stand off its B-spline edge's curve and still
    /// bound the edge there, for vertices `span` apart: a thousandth of that.
    /// A gap the file's own uncertainty covers is the writer's rounding
    /// however short the edge (a 0.07 edge with its vertex 5.6e-4 off its
    /// curve, in a file stating 1e-3), up to a hundredth of the edge.
    fn gap_allowed(&self, span: f64) -> f64 {
        (1e-3 * span).max(self.uncertainty.min(1e-2 * span))
    }

    /// A B-spline edge's curve cut to the part between its vertices, where a
    /// vertex lies off the curve, as writers leave them within their own
    /// tolerance of it (5e-3 off a degree-8 spline 100 long, in one file).
    /// An edge reads its span from vertices within a weld band of its curve;
    /// a vertex farther off left the edge spanning its whole curve, its
    /// start 11 units from its vertex. Each vertex off the curve takes the
    /// gap as its tolerance: the vertex and its foot on the curve are kept,
    /// the foot placed with the solid, for `settle_tolerances`. A curve that both
    /// vertices lie on, a gap over a thousandth of the distance between the
    /// vertices (or over the file's stated uncertainty, up to a hundredth of
    /// that distance), and vertices that do not run along the curve from
    /// start to end are left as they are.
    /// The weld band is in millimetres, the edge in the file's unit.
    fn trimmed_to_vertices_off_it(
        &mut self,
        curve: brepkit_math::nurbs::NurbsCurve,
        start: brepkit_topology::vertex::VertexId,
        end: brepkit_topology::vertex::VertexId,
    ) -> Result<brepkit_math::nurbs::NurbsCurve, IoError> {
        use brepkit_math::nurbs::knot_ops::curve_split;
        use brepkit_math::nurbs::projection::project_point_to_curve;
        use brepkit_math::traits::ParametricCurve;
        let band = self.weld_band();
        let (p0, p1) = (
            self.topo.vertex(start)?.point(),
            self.topo.vertex(end)?.point(),
        );
        let span = (p1 - p0).length();
        if start == end || span <= f64::EPSILON {
            return Ok(curve);
        }
        let (Ok(h0), Ok(h1)) = (
            project_point_to_curve(&curve, p0, 1e-12),
            project_point_to_curve(&curve, p1, 1e-12),
        ) else {
            return Ok(curve);
        };
        let (gap0, gap1) = (h0.distance, h1.distance);
        if gap0.max(gap1) <= band || gap0.max(gap1) > self.gap_allowed(span) {
            return Ok(curve);
        }
        let (d0, d1) = ParametricCurve::domain(&curve);
        let (u0, u1) = (h0.parameter, h1.parameter);
        let slack = 1e-9 * (d1 - d0);
        if u1 - u0 <= slack {
            return Ok(curve);
        }
        // An end beside the curve's own end is left as it is, its gap read
        // into its vertex's tolerance by the heal (`step_curve_end_gaps`); only
        // an end the vertex leaves inside the curve is cut and run onto it.
        let (cut0, cut1) = (u0 > d0 + slack, u1 < d1 - slack);
        if !cut0 && !cut1 {
            return Ok(curve);
        }
        let mut cut = curve.clone();
        if cut0 {
            match curve_split(&cut, u0) {
                Ok((_, after)) => cut = after,
                Err(_) => return Ok(curve),
            }
        }
        if cut1 {
            match curve_split(&cut, u1) {
                Ok((before, _)) => cut = before,
                Err(_) => return Ok(curve),
            }
        }
        // The cut ends at the vertices' feet, a gap off them; its end control
        // points moved onto the vertices, the curve passes through them, so a
        // piece a boolean splits off it (which keeps the whole curve) reads
        // its span from them. The curve moves by the gap near its ends, which
        // each vertex takes as its tolerance.
        let mut points = cut.control_points().to_vec();
        let (Some(&first), Some(&last)) = (points.first(), points.last()) else {
            return Ok(curve);
        };
        let (e0, e1) = ParametricCurve::domain(&cut);
        let (c0, c1) = (cut.evaluate(e0), cut.evaluate(e1));
        if (c0 - first).length() > 1e-9 || (c1 - last).length() > 1e-9 {
            return Ok(curve);
        }
        let n = points.len();
        if cut0 {
            points[0] = p0;
        }
        if cut1 {
            points[n - 1] = p1;
        }
        let Ok(snapped) = brepkit_math::nurbs::NurbsCurve::new(
            cut.degree(),
            cut.knots().to_vec(),
            points,
            cut.weights().to_vec(),
        ) else {
            return Ok(curve);
        };
        for (v, point, (gap, foot), cut) in [
            (start, p0, (gap0, h0.point), cut0),
            (end, p1, (gap1, h1.point), cut1),
        ] {
            if cut && gap > band {
                let vertex = self.topo.vertex_mut(v)?;
                let tolerance = vertex.tolerance().max(1e-7 + gap * (1.0 + 1e-6));
                vertex.set_tolerance(tolerance);
                let wider = self
                    .run_onto
                    .get(&v)
                    .is_none_or(|&(p, f)| (p - f).length() < gap);
                if wider {
                    self.run_onto.insert(v, (point, foot));
                }
            }
        }
        Ok(snapped)
    }

    /// Covers each gap between a B-spline edge's vertex and its curve's end
    /// that the file's stated length uncertainty holds, as a cut end's gap
    /// is covered: the vertex and the curve's end are kept for
    /// `settle_tolerances`. An edge no longer than that uncertainty can stand
    /// off its curve at both ends by nearly its own length (a 1.3e-3 edge
    /// 1.27e-3 off its curve, in a file stating 2e-3), which no rule read
    /// off the edge itself takes for the writer's rounding.
    fn cover_end_gaps_within_uncertainty(
        &mut self,
        curve: &brepkit_math::nurbs::NurbsCurve,
        start: brepkit_topology::vertex::VertexId,
        end: brepkit_topology::vertex::VertexId,
    ) -> Result<(), IoError> {
        use brepkit_math::traits::ParametricCurve;
        if self.uncertainty <= 0.0 {
            return Ok(());
        }
        let band = self.weld_band();
        let (d0, d1) = ParametricCurve::domain(curve);
        for (v, at) in [(start, d0), (end, d1)] {
            let point = self.topo.vertex(v)?.point();
            let foot = curve.evaluate(at);
            let gap = (point - foot).length();
            if gap <= band || gap > self.uncertainty {
                continue;
            }
            let wider = self
                .run_onto
                .get(&v)
                .is_none_or(|&(p, f)| (p - f).length() < gap);
            if wider {
                self.run_onto.insert(v, (point, foot));
            }
        }
        Ok(())
    }

    /// The arc of an edge whose curve is a hyperbola or a parabola, from
    /// its start vertex to its end, as the exact rational quadratic
    /// B-spline; `None` for any other curve.
    ///
    /// These curves run without end, so an edge holds only the arc between
    /// its vertices, read off the curve where each vertex lies (a
    /// hyperbola's `sinh t`, a parabola's `t`, along the placement's second
    /// axis). Running from start to end, the arc needs no `same_sense`. The
    /// placement's reference direction is squared to its axis and made unit,
    /// as for an ellipse, and an edge whose vertex lies off its curve (on a
    /// hyperbola's other branch) is refused.
    fn open_conic_arc(
        &self,
        curve_ref: u64,
        start: brepkit_topology::vertex::VertexId,
        end: brepkit_topology::vertex::VertexId,
    ) -> Result<Option<EdgeCurve>, IoError> {
        let plain = self.plain_curve_ref(curve_ref)?;
        let entity = self.get_entity(plain)?;
        let kind = entity.entity_type.clone();
        if kind != "HYPERBOLA" && kind != "PARABOLA" {
            return Ok(None);
        }
        let attrs = entity.attrs.clone();
        let bad = |what: &str| IoError::ParseError {
            reason: format!("{kind} #{plain}: {what}"),
        };
        let axis_ref = parse_refs(&attrs)
            .first()
            .copied()
            .ok_or_else(|| bad("missing axis reference"))?;
        let floats = parse_floats(&attrs);
        let (centre, normal, ref_dir) = self.build_axis2_placement(axis_ref)?;
        let frame = Frame3::from_normal_and_ref(centre, normal, ref_dir)
            .map_err(|e| bad(&e.to_string()))?;
        let (x, y) = (frame.x, frame.y);
        let p0 = self.topo.vertex(start)?.point();
        let p1 = self.topo.vertex(end)?.point();
        let along = |p: Point3| (p - centre).dot(y);
        let band = 1e-6 * (p0 - centre).length().max((p1 - centre).length()).max(1.0);
        let on_curve = |at: &dyn Fn(f64) -> Point3, t0: f64, t1: f64| {
            if (at(t0) - p0).length() > band || (at(t1) - p1).length() > band {
                Err(bad("a vertex of its edge lies off the curve"))
            } else {
                Ok(())
            }
        };
        let curve = if kind == "HYPERBOLA" {
            let (a, b) = match floats.as_slice() {
                [a, b, ..] if *a > 0.0 && *b > 0.0 && a.is_finite() && b.is_finite() => (*a, *b),
                _ => return Err(bad("needs two positive semi-axes")),
            };
            let at = |t: f64| centre + x * (a * t.cosh()) + y * (b * t.sinh());
            let (t0, t1) = ((along(p0) / b).asinh(), (along(p1) / b).asinh());
            on_curve(&at, t0, t1)?;
            hyperbola_arc_nurbs(centre, x * a, y * b, t0, t1, &at)
        } else {
            let f = match floats.as_slice() {
                [f, ..] if *f > 0.0 && f.is_finite() => *f,
                _ => return Err(bad("needs a positive focal distance")),
            };
            let at = |t: f64| centre + x * (f * t * t) + y * (2.0 * f * t);
            let (t0, t1) = (along(p0) / (2.0 * f), along(p1) / (2.0 * f));
            on_curve(&at, t0, t1)?;
            let mid = at(0.5 * (t0 + t1));
            let (q0, q2) = (at(t0), at(t1));
            let q1 = Point3::new(
                2.0 * mid.x() - 0.5 * (q0.x() + q2.x()),
                2.0 * mid.y() - 0.5 * (q0.y() + q2.y()),
                2.0 * mid.z() - 0.5 * (q0.z() + q2.z()),
            );
            brepkit_math::nurbs::NurbsCurve::new(
                2,
                vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
                vec![q0, q1, q2],
                vec![1.0; 3],
            )
        }
        .map_err(|e| bad(&e.to_string()))?;
        evaluable_curve(EdgeCurve::NurbsCurve(curve), plain).map(Some)
    }

    /// The curve `#curve_ref` names. The file can hold any numbers, so a
    /// curve that cannot give a finite point at each parameter of its domain
    /// is refused.
    fn build_curve_geometry(&self, curve_ref: u64) -> Result<EdgeCurve, IoError> {
        evaluable_curve(self.curve_geometry(curve_ref)?, curve_ref)
    }

    /// Build the curve geometry for an edge from a curve entity reference.
    ///
    /// Dispatches on the entity type: LINE, CIRCLE, ELLIPSE,
    /// `B_SPLINE_CURVE_WITH_KNOTS`, and a curve on surfaces (simple or complex
    /// record) through its 3D curve.
    fn curve_geometry(&self, curve_ref: u64) -> Result<EdgeCurve, IoError> {
        let entity = self.get_entity(curve_ref)?;
        let entity_type = entity.entity_type.clone();
        let attrs = entity.attrs.clone();

        // In a complex record the name belongs to another component, so the
        // curve on surfaces' own attributes start at its 3D curve.
        if entity_type.is_empty() && curve_on_surfaces_component(&attrs).is_some() {
            return self.build_curve_geometry(self.plain_curve_ref(curve_ref)?);
        }

        match entity_type.as_str() {
            "LINE" => Ok(EdgeCurve::Line),
            "CIRCLE" => {
                let refs = parse_refs(&attrs);
                let floats = parse_floats(&attrs);
                let axis_ref = refs.first().copied().ok_or_else(|| IoError::ParseError {
                    reason: format!("CIRCLE #{curve_ref} missing axis reference"),
                })?;
                let radius = floats.first().copied().ok_or_else(|| IoError::ParseError {
                    reason: format!("CIRCLE #{curve_ref} missing radius"),
                })?;
                let (center, normal, _u_axis) = self.build_axis2_placement(axis_ref)?;
                let circle =
                    brepkit_math::curves::Circle3D::new(center, normal, radius).map_err(|e| {
                        IoError::ParseError {
                            reason: format!("CIRCLE #{curve_ref}: {e}"),
                        }
                    })?;
                Ok(EdgeCurve::Circle(circle))
            }
            "ELLIPSE" => {
                let refs = parse_refs(&attrs);
                let floats = parse_floats(&attrs);
                let axis_ref = refs.first().copied().ok_or_else(|| IoError::ParseError {
                    reason: format!("ELLIPSE #{curve_ref} missing axis reference"),
                })?;
                if floats.len() < 2 {
                    return Err(IoError::ParseError {
                        reason: format!("ELLIPSE #{curve_ref} needs semi_major and semi_minor"),
                    });
                }
                let (center, normal, u_axis) = self.build_axis2_placement(axis_ref)?;
                // An ellipse is not rotationally symmetric about its normal:
                // which direction carries the semi-major extent is part of its
                // shape, not just a parametrization label, so the placement's
                // reference direction has to be honoured. The CIRCLE branch
                // above can discard it because a circle has no preferred
                // direction.
                let ellipse = brepkit_math::curves::Ellipse3D::new_with_ref(
                    center, normal, floats[0], floats[1], u_axis,
                )
                .map_err(|e| IoError::ParseError {
                    reason: format!("ELLIPSE #{curve_ref}: {e}"),
                })?;
                Ok(EdgeCurve::Ellipse(ellipse))
            }
            "B_SPLINE_CURVE_WITH_KNOTS" => self.build_bspline_curve(curve_ref, &attrs, None),
            kind if CURVES_ON_SURFACES.contains(&kind) => {
                self.build_curve_geometry(self.plain_curve_ref(curve_ref)?)
            }
            _ if entity_type.is_empty() || attrs.contains("B_SPLINE_CURVE_WITH_KNOTS") => {
                let (combined, rational) =
                    composite_bspline_parts(&attrs, "B_SPLINE_CURVE", curve_ref)?;
                self.build_bspline_curve(curve_ref, &combined, rational)
            }
            _ => Err(IoError::UnsupportedEntity {
                entity: format!("{entity_type} (curve #{curve_ref})"),
            }),
        }
    }

    /// The plain curve under `curve_ref`. A curve on surfaces lists its 3D
    /// curve, then that curve's images on the faces it bounds, and only the
    /// 3D curve matters here; a chain of them is followed to its end, and a
    /// reference cycle is an error. Any other curve is its own plain curve.
    fn plain_curve_ref(&self, curve_ref: u64) -> Result<u64, IoError> {
        let mut visited = std::collections::HashSet::new();
        let mut at = curve_ref;
        loop {
            if !visited.insert(at) {
                return Err(IoError::ParseError {
                    reason: format!("curve on surfaces #{curve_ref} reaches #{at} again"),
                });
            }
            let entity = self.get_entity(at)?;
            let next = if CURVES_ON_SURFACES.contains(&entity.entity_type.as_str()) {
                ref_after_name(&entity.attrs)
            } else if entity.entity_type.is_empty()
                && let Some(body) = curve_on_surfaces_component(&entity.attrs)
            {
                parse_refs(body).first().copied()
            } else {
                return Ok(at);
            };
            at = next.ok_or_else(|| IoError::ParseError {
                reason: format!("curve on surfaces #{curve_ref} missing its 3D curve"),
            })?;
        }
    }

    /// Build a B-spline curve from parsed attributes.
    ///
    /// `rational_attrs` holds the attributes of the RATIONAL_B_SPLINE_CURVE
    /// component when the record is a complex entity.
    fn build_bspline_curve(
        &self,
        curve_ref: u64,
        attrs: &str,
        rational_attrs: Option<&str>,
    ) -> Result<EdgeCurve, IoError> {
        let parsed = parse_bspline_curve_attrs(attrs).ok_or_else(|| IoError::ParseError {
            reason: format!("B_SPLINE_CURVE #{curve_ref} could not parse attributes"),
        })?;
        let (degree, cp_refs, mults, knot_vals) = parsed;
        let knots = expand_knots(&mults, &knot_vals, cp_refs.len(), degree).ok_or_else(|| {
            IoError::ParseError {
                reason: format!(
                    "B_SPLINE_CURVE #{curve_ref} has a degree of {degree} over {} points, or \
                     knot multiplicities that do not add up to them",
                    cp_refs.len()
                ),
            }
        })?;

        let mut control_points = Vec::with_capacity(cp_refs.len());
        for &cp_ref in &cp_refs {
            control_points.push(self.build_cartesian_point(cp_ref)?);
        }

        let n_cps = control_points.len();
        let weights = if let Some(weights) = rational_attrs {
            parse_rational_weight_list(weights, n_cps).ok_or_else(|| IoError::ParseError {
                reason: format!(
                    "RATIONAL_B_SPLINE_CURVE #{curve_ref}: invalid weight list; \
                     expected {n_cps} positive finite weights"
                ),
            })?
        } else {
            vec![1.0; n_cps]
        };

        let nurbs = brepkit_math::nurbs::NurbsCurve::new(degree, knots, control_points, weights)
            .map_err(|e| IoError::ParseError {
                reason: format!("B_SPLINE_CURVE #{curve_ref}: {e}"),
            })?;
        if !nurbs.is_well_formed() {
            return Err(IoError::ParseError {
                reason: format!(
                    "B_SPLINE_CURVE #{curve_ref} has a degree, knots, weights or points \
                     it cannot be evaluated with"
                ),
            });
        }
        Ok(EdgeCurve::NurbsCurve(nurbs))
    }

    /// The B-spline surface of `curve` swept along `along` over the heights
    /// the face's edges span.
    fn swept_face_surface(
        &self,
        curve: &brepkit_math::nurbs::NurbsCurve,
        along: Vec3,
        outer: brepkit_topology::wire::WireId,
        inner_wires: &[brepkit_topology::wire::WireId],
        surface_ref: u64,
    ) -> Result<FaceSurface, IoError> {
        let mut span = (f64::INFINITY, f64::NEG_INFINITY);
        for wire in std::iter::once(outer).chain(inner_wires.iter().copied()) {
            for oe in self.topo.wire(wire)?.edges() {
                let edge = self.topo.edge(oe.edge())?;
                let (lo, hi) = edge_height_span(
                    edge.curve(),
                    self.topo.vertex(edge.start())?.point(),
                    self.topo.vertex(edge.end())?.point(),
                    along,
                );
                span = (span.0.min(lo), span.1.max(hi));
            }
        }
        if !(span.0.is_finite() && span.1.is_finite()) {
            return Err(IoError::ParseError {
                reason: format!("SURFACE_OF_LINEAR_EXTRUSION #{surface_ref}: face has no extent"),
            });
        }
        spline_extrusion(curve, along, span).map_err(|e| IoError::ParseError {
            reason: format!("SURFACE_OF_LINEAR_EXTRUSION #{surface_ref}: {e}"),
        })
    }

    /// The arc of `conic` (a circle or an ellipse) that a face swept from it
    /// along `along` covers: its edges' points slid along `along` on to the
    /// conic's plane, read as angles, and the turn less its widest gap. A
    /// face closing round the conic takes the whole turn from the conic's
    /// start. A surface wrapping on past its face would carry the rest of
    /// the conic's sweep, which a neighbouring face (the other half of a
    /// split tube) lies on.
    fn conic_cover(
        &self,
        conic: &EdgeCurve,
        along: Vec3,
        outer: brepkit_topology::wire::WireId,
        inner_wires: &[brepkit_topology::wire::WireId],
    ) -> Option<(f64, f64)> {
        use std::f64::consts::{PI, TAU};
        const GAP: f64 = 1e-6;
        let (centre, normal) = match conic {
            EdgeCurve::Circle(c) => (c.center(), c.normal()),
            EdgeCurve::Ellipse(e) => (e.center(), e.normal()),
            EdgeCurve::Line | EdgeCurve::NurbsCurve(_) => return None,
        };
        let slide = along.dot(normal);
        if slide.abs() < 1e-9 {
            return None;
        }
        let angle = |p: Point3| {
            let q = p - along * ((p - centre).dot(normal) / slide);
            let t = match conic {
                EdgeCurve::Circle(c) => c.project(q),
                EdgeCurve::Ellipse(e) => e.project(q),
                EdgeCurve::Line | EdgeCurve::NurbsCurve(_) => 0.0,
            };
            t.rem_euclid(TAU)
        };
        // Each edge covers the arcs between its consecutive samples, read
        // the short way round; they are laid in one turn, split at its end.
        let mut covered: Vec<(f64, f64)> = Vec::new();
        for wire in std::iter::once(outer).chain(inner_wires.iter().copied()) {
            for oe in self.topo.wire(wire).ok()?.edges() {
                let edge = self.topo.edge(oe.edge()).ok()?;
                let start = self.topo.vertex(edge.start()).ok()?.point();
                let end = self.topo.vertex(edge.end()).ok()?.point();
                let (t0, t1) = edge.curve().domain_with_endpoints(start, end);
                let at = |k: u32| {
                    let t = t0 + (t1 - t0) * f64::from(k) / 16.0;
                    angle(edge.curve().evaluate_with_endpoints(t, start, end))
                };
                for k in 0..16 {
                    let (a, b) = (at(k), at(k + 1));
                    let step = (b - a + PI).rem_euclid(TAU) - PI;
                    let (lo, hi) = if step >= 0.0 {
                        (a, a + step)
                    } else {
                        (a + step, a)
                    };
                    if lo < 0.0 {
                        covered.push((lo + TAU, TAU));
                        covered.push((0.0, hi));
                    } else if hi > TAU {
                        covered.push((lo, TAU));
                        covered.push((0.0, hi - TAU));
                    } else {
                        covered.push((lo, hi));
                    }
                }
            }
        }
        covered.sort_by(|a, b| a.0.total_cmp(&b.0));
        // The widest stretch no edge covers, the wrap included: the arc runs
        // from its far side round to its near side.
        let (first, _) = *covered.first()?;
        let mut reach = first;
        let mut gap = (0.0, 0.0, 0.0);
        for &(lo, hi) in &covered {
            if lo - reach > gap.0 {
                gap = (lo - reach, lo, reach + TAU);
            }
            reach = reach.max(hi);
        }
        if first + TAU - reach > gap.0 {
            gap = (first + TAU - reach, first, reach);
        }
        if gap.0 < GAP {
            return Some((0.0, TAU));
        }
        Some((gap.1, gap.2))
    }

    /// A surface of linear extrusion: its swept curve moved along a vector.
    /// A line sweeps a plane, a circle swept along its axis a cylinder, and a
    /// B-spline curve the B-spline surface that is linear across the sweep.
    /// The flag is set when the brepkit surface's normal opposes the
    /// extrusion's (the swept curve's tangent crossed with the vector): a
    /// circle swept against its own normal sweeps a cylinder whose normal
    /// points at the axis, while brepkit's cylinder faces away from it.
    fn read_extrusion(&self, surface_ref: u64) -> Result<(Extrusion, bool), IoError> {
        let attrs = self.get_entity(surface_ref)?.attrs.clone();
        let refs = refs_after_name(&attrs);
        let (Some(&swept), Some(&vector)) = (refs.first(), refs.get(1)) else {
            return Err(IoError::ParseError {
                reason: format!(
                    "SURFACE_OF_LINEAR_EXTRUSION #{surface_ref} needs a curve and a vector"
                ),
            });
        };
        let along = self.build_vector_direction(vector)?;
        let swept = self.plain_curve_ref(swept)?;
        let swept_entity = self.get_entity(swept)?;
        if swept_entity.entity_type == "LINE" {
            let line_refs = refs_after_name(&swept_entity.attrs);
            let (Some(&point), Some(&line_vector)) = (line_refs.first(), line_refs.get(1)) else {
                return Err(IoError::ParseError {
                    reason: format!("LINE #{swept} needs a point and a vector"),
                });
            };
            let point = self.build_cartesian_point(point)?;
            let normal = self
                .build_vector_direction(line_vector)?
                .cross(along)
                .normalize()
                .map_err(|e| IoError::ParseError {
                    reason: format!("SURFACE_OF_LINEAR_EXTRUSION #{surface_ref}: {e}"),
                })?;
            let d = normal.dot(Vec3::new(point.x(), point.y(), point.z()));
            return Ok((Extrusion::Surface(FaceSurface::Plane { normal, d }), false));
        }
        match self.build_curve_geometry(swept)? {
            EdgeCurve::Circle(c) if c.normal().cross(along).length() < 1e-12 => {
                let cyl =
                    brepkit_math::surfaces::CylindricalSurface::new(c.center(), along, c.radius())
                        .map_err(|e| IoError::ParseError {
                            reason: format!("SURFACE_OF_LINEAR_EXTRUSION #{surface_ref}: {e}"),
                        })?;
                Ok((
                    Extrusion::Surface(FaceSurface::Cylinder(cyl)),
                    c.normal().dot(along) < 0.0,
                ))
            }
            EdgeCurve::NurbsCurve(curve) => Ok((Extrusion::Spline(curve, along), false)),
            // An elliptic cylinder, or a circle swept aslant: the conic as a
            // rational B-spline over the arc each face takes of it.
            conic @ (EdgeCurve::Ellipse(_) | EdgeCurve::Circle(_)) => {
                Ok((Extrusion::Conic(conic, along), false))
            }
            EdgeCurve::Line => Err(IoError::UnsupportedEntity {
                entity: format!(
                    "SURFACE_OF_LINEAR_EXTRUSION #{surface_ref} of this curve and direction"
                ),
            }),
        }
    }

    /// A `SURFACE_OF_REVOLUTION` under face `face_ref`: its surface, and
    /// whether that surface's normal runs against the STEP surface's.
    fn read_revolution(
        &self,
        surface_ref: u64,
        face_ref: u64,
    ) -> Result<(FaceSurface, bool), IoError> {
        use super::revolution::{Axis, Profile, revolution};
        let attrs = self.get_entity(surface_ref)?.attrs.clone();
        let refs = refs_after_name(&attrs);
        let (Some(&swept), Some(&placement)) = (refs.first(), refs.get(1)) else {
            return Err(IoError::ParseError {
                reason: format!("SURFACE_OF_REVOLUTION #{surface_ref} needs a curve and an axis"),
            });
        };
        // AXIS1_PLACEMENT('', location, axis): an omitted axis is +Z.
        let placement_refs = refs_after_name(&self.get_entity(placement)?.attrs);
        let origin = placement_refs
            .first()
            .ok_or_else(|| IoError::ParseError {
                reason: format!("AXIS1_PLACEMENT #{placement} missing its location"),
            })
            .and_then(|&p| self.build_cartesian_point(p))?;
        let direction = match placement_refs.get(1) {
            Some(&d) => self.build_direction(d)?,
            None => Vec3::new(0.0, 0.0, 1.0),
        };
        let direction = direction.normalize().map_err(|e| IoError::ParseError {
            reason: format!("AXIS1_PLACEMENT #{placement}: {e}"),
        })?;

        let swept = self.plain_curve_ref(swept)?;
        let swept_entity = self.get_entity(swept)?;
        let profile = if swept_entity.entity_type == "LINE" {
            let line_refs = refs_after_name(&swept_entity.attrs);
            let (Some(&point), Some(&vector)) = (line_refs.first(), line_refs.get(1)) else {
                return Err(IoError::ParseError {
                    reason: format!("LINE #{swept} needs a point and a vector"),
                });
            };
            Profile::Line {
                point: self.build_cartesian_point(point)?,
                direction: self.build_vector_direction(vector)?,
            }
        } else {
            match self.build_curve_geometry(swept)? {
                EdgeCurve::Circle(c) => Profile::Circle(c),
                EdgeCurve::NurbsCurve(n) => Profile::Spline(n),
                EdgeCurve::Ellipse(e) => {
                    Profile::Spline(super::revolution::ellipse_profile(&e).map_err(|err| {
                        IoError::ParseError {
                            reason: format!("SURFACE_OF_REVOLUTION #{surface_ref}: {err}"),
                        }
                    })?)
                }
                EdgeCurve::Line => {
                    return Err(IoError::UnsupportedEntity {
                        entity: format!("SURFACE_OF_REVOLUTION #{surface_ref} of this curve"),
                    });
                }
            }
        };
        let boundary = self.revolution_boundary(face_ref, swept)?;
        revolution(&profile, Axis { origin, direction }, &boundary).map_err(|e| {
            IoError::ParseError {
                reason: format!("SURFACE_OF_REVOLUTION #{surface_ref}: {e}"),
            }
        })
    }

    /// Where face `face_ref` lies on a surface of revolution of `profile`:
    /// its boundary points, and the ends of its edges that run along the
    /// profile curve itself (a seam, as some systems write it).
    fn revolution_boundary(
        &self,
        face_ref: u64,
        profile: u64,
    ) -> Result<super::revolution::Boundary, IoError> {
        let mut boundary = super::revolution::Boundary::default();
        let point_of = |vertex: u64| -> Result<Point3, IoError> {
            let refs = parse_refs(&self.get_entity(vertex)?.attrs);
            let point = refs.first().copied().ok_or_else(|| IoError::ParseError {
                reason: format!("VERTEX_POINT #{vertex} missing point reference"),
            })?;
            self.build_cartesian_point(point)
        };
        for bound in parse_list_refs(&self.get_entity(face_ref)?.attrs) {
            let Some(&loop_ref) = parse_refs(&self.get_entity(bound)?.attrs).first() else {
                continue;
            };
            let lp = self.get_entity(loop_ref)?;
            if lp.entity_type == "VERTEX_LOOP" {
                if let Some(vertex) = ref_after_name(&lp.attrs) {
                    boundary.points.push(point_of(vertex)?);
                }
                continue;
            }
            for oe in parse_list_refs(&lp.attrs) {
                let Some(&ec) = parse_refs(&self.get_entity(oe)?.attrs).last() else {
                    continue;
                };
                let attrs = &self.get_entity(ec)?.attrs;
                let refs = parse_refs(attrs);
                if refs.len() < 3 {
                    continue;
                }
                let (start, end) = (point_of(refs[0])?, point_of(refs[1])?);
                boundary.points.extend([start, end]);
                // The profile itself, or the same circle written again (a
                // seam some writers give its own CIRCLE entity), running
                // the profile's way round or the other.
                let curve = self.plain_curve_ref(refs[2])?;
                let along = if curve == profile {
                    Some(true)
                } else {
                    self.same_circle(curve, profile)?
                };
                if let Some(along) = along {
                    let tail = attrs.trim_end_matches(')').trim();
                    let against = tail.ends_with(".F.") || tail.ends_with(".FALSE.");
                    boundary.on_profile.push(if against == along {
                        (end, start)
                    } else {
                        (start, end)
                    });
                }
            }
        }
        Ok(boundary)
    }

    /// Whether CIRCLE entities `a` and `b` are one circle (the same centre,
    /// radius and plane, to a file's digits): `Some(true)` where they run
    /// the same way round, `Some(false)` where they run opposite ways, and
    /// `None` where they differ or either is not a circle.
    fn same_circle(&self, a: u64, b: u64) -> Result<Option<bool>, IoError> {
        // A circle, or an ellipse.
        // Its centre, normal, major axis and radii.
        type Conic = (Point3, Vec3, Vec3, Vec<f64>);
        let conic = |r: u64| -> Result<Option<Conic>, IoError> {
            let entity = self.get_entity(r)?;
            if entity.entity_type != "CIRCLE" && entity.entity_type != "ELLIPSE" {
                return Ok(None);
            }
            let radii = parse_floats(&entity.attrs);
            let (Some(&axis), false) = (parse_refs(&entity.attrs).first(), radii.is_empty()) else {
                return Ok(None);
            };
            let (center, normal, major) = self.build_axis2_placement(axis)?;
            // The reference direction need not lie square to the axis: the
            // major axis runs along its part that does.
            Ok(normal.normalize().ok().map(|normal| {
                let square = major - normal * major.dot(normal);
                let major = square.normalize().unwrap_or(major);
                (center, normal, major, radii)
            }))
        };
        let (Some((ca, na, ma, ra)), Some((cb, nb, mb, rb))) = (conic(a)?, conic(b)?) else {
            return Ok(None);
        };
        let size = ra.iter().fold(0.0f64, |m, r| m.max(r.abs()));
        let tol = 1e-9 * (1.0 + size + (ca - Point3::new(0.0, 0.0, 0.0)).length());
        if ra.len() != rb.len()
            || ra.iter().zip(&rb).any(|(x, y)| (x - y).abs() > tol)
            || (ca - cb).length() > tol
            || na.cross(nb).length() > 1e-9
        {
            return Ok(None);
        }
        // An ellipse is the same one only along the same major axis, either
        // way (its points are those of the other half a turn on).
        if ra.len() > 1 && ma.cross(mb).length() > 1e-9 {
            return Ok(None);
        }
        Ok(Some(na.dot(nb) > 0.0))
    }

    /// The unit direction of a VECTOR entity.
    fn build_vector_direction(&self, vector_ref: u64) -> Result<Vec3, IoError> {
        let refs = refs_after_name(&self.get_entity(vector_ref)?.attrs);
        let dir = refs.first().copied().ok_or_else(|| IoError::ParseError {
            reason: format!("VECTOR #{vector_ref} missing its direction"),
        })?;
        self.build_direction(dir)?
            .normalize()
            .map_err(|e| IoError::ParseError {
                reason: format!("VECTOR #{vector_ref}: {e}"),
            })
    }

    /// Build a B-spline surface from parsed attributes.
    fn build_bspline_surface(
        &self,
        surface_ref: u64,
        attrs: &str,
        rational_attrs: Option<&str>,
    ) -> Result<FaceSurface, IoError> {
        let parsed = parse_bspline_surface_attrs(attrs).ok_or_else(|| IoError::ParseError {
            reason: format!("B_SPLINE_SURFACE #{surface_ref} could not parse attributes"),
        })?;
        let (degree_u, degree_v, cp_grid_refs, u_mults, v_mults, u_knots, v_knots) = parsed;
        let (rows, cols) = (cp_grid_refs.len(), cp_grid_refs.first().map_or(0, Vec::len));
        let (Some(knots_u), Some(knots_v)) = (
            expand_knots(&u_mults, &u_knots, rows, degree_u),
            expand_knots(&v_mults, &v_knots, cols, degree_v),
        ) else {
            return Err(IoError::ParseError {
                reason: format!(
                    "B_SPLINE_SURFACE #{surface_ref} has degrees of {degree_u} and {degree_v} \
                     over {rows} by {cols} points, or knot multiplicities that do not add up \
                     to them"
                ),
            });
        };

        let mut cp_grid: Vec<Vec<Point3>> = Vec::new();
        for row_refs in &cp_grid_refs {
            let mut row: Vec<Point3> = Vec::new();
            for &cp_ref in row_refs {
                row.push(self.build_cartesian_point(cp_ref)?);
            }
            cp_grid.push(row);
        }

        let n_rows = cp_grid.len();
        let n_cols = cp_grid.first().map_or(0, Vec::len);

        let weights = if let Some(weights) = rational_attrs {
            parse_rational_weight_grid(weights, n_rows, n_cols).ok_or_else(|| {
                IoError::ParseError {
                    reason: format!(
                        "RATIONAL_B_SPLINE_SURFACE #{surface_ref}: invalid weight grid; \
                     expected {n_rows} by {n_cols} positive finite weights"
                    ),
                }
            })?
        } else {
            vec![vec![1.0; n_cols]; n_rows]
        };

        let nurbs = brepkit_math::nurbs::NurbsSurface::new(
            degree_u, degree_v, knots_u, knots_v, cp_grid, weights,
        )
        .map_err(|e| IoError::ParseError {
            reason: format!("B_SPLINE_SURFACE #{surface_ref}: {e}"),
        })?;
        if !nurbs.is_well_formed() {
            return Err(IoError::ParseError {
                reason: format!(
                    "B_SPLINE_SURFACE #{surface_ref} has degrees, knots, weights or points \
                     it cannot be evaluated with"
                ),
            });
        }
        Ok(FaceSurface::Nurbs(nurbs))
    }

    fn build_vertex_point(
        &mut self,
        vp_ref: u64,
    ) -> Result<brepkit_topology::vertex::VertexId, IoError> {
        if let Some(&cached) = self.vertex_cache.get(&vp_ref) {
            return Ok(cached);
        }

        let attrs = self.get_entity(vp_ref)?.attrs.clone();
        let refs = parse_refs(&attrs);
        let cp_ref = refs.first().copied().ok_or_else(|| IoError::ParseError {
            reason: format!("VERTEX_POINT #{vp_ref} missing point reference"),
        })?;

        let point = self.build_cartesian_point(cp_ref)?;
        let vid = self.topo.add_vertex(Vertex::new(point, 1e-7));

        self.vertex_cache.insert(vp_ref, vid);
        Ok(vid)
    }

    fn build_cartesian_point(&self, cp_ref: u64) -> Result<Point3, IoError> {
        let attrs = &self.get_entity(cp_ref)?.attrs;
        let coords = parse_floats(attrs);
        if coords.len() < 3 {
            return Err(IoError::ParseError {
                reason: format!(
                    "CARTESIAN_POINT #{cp_ref} needs 3 coordinates, got {}",
                    coords.len()
                ),
            });
        }
        crate::bounded_point(Point3::new(coords[0], coords[1], coords[2]), || {
            format!("CARTESIAN_POINT #{cp_ref}")
        })
    }

    fn build_direction(&self, dir_ref: u64) -> Result<Vec3, IoError> {
        let attrs = &self.get_entity(dir_ref)?.attrs;
        let coords = parse_floats(attrs);
        if coords.len() < 3 {
            return Err(IoError::ParseError {
                reason: format!(
                    "DIRECTION #{dir_ref} needs 3 components, got {}",
                    coords.len()
                ),
            });
        }
        Ok(Vec3::new(coords[0], coords[1], coords[2]))
    }

    fn build_axis2_placement(&self, axis_ref: u64) -> Result<(Point3, Vec3, Vec3), IoError> {
        let attrs = self.get_entity(axis_ref)?.attrs.clone();
        let refs = parse_refs(&attrs);
        if refs.len() < 3 {
            return Err(IoError::ParseError {
                reason: format!("AXIS2_PLACEMENT_3D #{axis_ref} needs 3 sub-references"),
            });
        }
        let origin = self.build_cartesian_point(refs[0])?;
        let axis = self.build_direction(refs[1])?;
        let ref_dir = self.build_direction(refs[2])?;
        Ok((origin, axis, ref_dir))
    }

    fn get_entity(&self, id: u64) -> Result<&StepEntity, IoError> {
        self.entities.get(&id).ok_or_else(|| IoError::ParseError {
            reason: format!("entity #{id} not found"),
        })
    }
}

// ── Attribute parsing helpers ───────────────────────────────────────

/// An `EDGE_CURVE` on a B-spline curve, as its record gives it.
struct SplineEdge {
    edge: u64,
    vertices: [u64; 2],
    curve: brepkit_math::nurbs::NurbsCurve,
}

/// How far along one oblique direction a curve starts: curves that are the
/// same have the same place, and few others in a loop do.
fn place_of(curve: &brepkit_math::nurbs::NurbsCurve) -> f64 {
    let start = curve.control_points()[0];
    0.4373 * start.x() + 0.5641 * start.y() + 0.7004 * start.z()
}

/// Whether `curve` from `a` on to `b` is more than rounding: a part of its
/// domain, or farther than `band`, as a long side between two close knots is.
fn is_a_run(curve: &brepkit_math::nurbs::NurbsCurve, a: f64, b: f64, band: f64) -> bool {
    let (d0, d1) = brepkit_math::traits::ParametricCurve::domain(curve);
    let off = |t: f64| (curve.evaluate(t) - curve.evaluate(a)).length();
    b - a > 1e-6 * (d1 - d0) || (a < b && off(b).max(off(0.5 * (a + b))) > band)
}

/// Whether two records give one curve, within the rounding of their numbers.
fn same_curve(a: &brepkit_math::nurbs::NurbsCurve, b: &brepkit_math::nurbs::NurbsCurve) -> bool {
    let near = |a: f64, b: f64, scale: f64| (a - b).abs() <= 1e-9 * scale;
    let (d0, d1) = brepkit_math::traits::ParametricCurve::domain(b);
    let (p, q) = (a.control_points(), b.control_points());
    let (mut knots, mut weights) = (
        a.knots().iter().zip(b.knots()),
        a.weights().iter().zip(b.weights()),
    );
    let linear = brepkit_math::tolerance::Tolerance::new().linear;
    a.degree() == b.degree()
        && p.len() == q.len()
        && p.iter().zip(q).all(|(&p, &q)| (p - q).length() <= linear)
        && knots.all(|(&a, &b)| near(a, b, d1 - d0))
        && weights.all(|(&a, &b)| near(a, b, b.abs()))
}

/// Whether a vertex at `p`, whose foot on a closed curve is at `at`, can stand
/// for the point where the curve closes as well as for its foot.
fn stands_for_closure(curve: &brepkit_math::nurbs::NurbsCurve, p: Point3, at: f64) -> bool {
    let (d0, d1) = brepkit_math::traits::ParametricCurve::domain(curve);
    let off = |t: f64| (p - curve.evaluate(t)).length();
    off(d0).min(off(d1)) <= 2.0 * off(at)
}

/// `curve` run from its end to its start, or as it is where its knots cannot
/// be turned round.
fn turned_round(curve: brepkit_math::nurbs::NurbsCurve) -> brepkit_math::nurbs::NurbsCurve {
    match EdgeCurve::NurbsCurve(curve.clone()).reversed() {
        Ok(EdgeCurve::NurbsCurve(turned)) if turned.is_well_formed() => turned,
        Ok(
            EdgeCurve::NurbsCurve(_)
            | EdgeCurve::Line
            | EdgeCurve::Circle(_)
            | EdgeCurve::Ellipse(_),
        )
        | Err(_) => curve,
    }
}

/// Whether an `EDGE_CURVE` runs against its curve (`same_sense = .F.`).
fn runs_against(attrs: &str) -> bool {
    let tail = attrs.trim_end_matches(')').trim();
    tail.ends_with(".F.") || tail.ends_with(".FALSE.")
}

/// Extract all `#NNN` references from an attribute string.
pub(super) fn parse_refs(attrs: &str) -> Vec<u64> {
    let mut refs = Vec::new();
    let mut i = 0;
    let bytes = attrs.as_bytes();
    while i < bytes.len() {
        if bytes[i] == b'#' {
            i += 1;
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i > start
                && let Ok(num) = attrs[start..i].parse::<u64>()
            {
                refs.push(num);
            }
        } else {
            i += 1;
        }
    }
    refs
}

/// The entity kinds that wrap a 3D curve together with its images on faces.
const CURVES_ON_SURFACES: [&str; 3] = ["SURFACE_CURVE", "SEAM_CURVE", "INTERSECTION_CURVE"];

/// The `#NNN` references past a record's leading quoted name.
pub(super) fn refs_after_name(attrs: &str) -> Vec<u64> {
    let mut quoted = false;
    for (i, ch) in attrs.char_indices() {
        if ch == '\'' {
            quoted = !quoted;
        }
        if !quoted && ch == ',' {
            return parse_refs(&attrs[i + 1..]);
        }
    }
    Vec::new()
}

/// The sphere a B-spline surface lies on, when every knot span of it does
/// (to 1e-7 of its radius, see [`spans_lie_on_sphere`]), and whether the
/// surface's normal points out of it. Its axis runs to the surface's point
/// at the start of `u`.
fn nurbs_as_sphere(
    n: &brepkit_math::nurbs::surface::NurbsSurface,
) -> Option<(brepkit_math::surfaces::SphericalSurface, bool)> {
    const GRID: u32 = 9;
    let ((u0, u1), (v0, v1)) = (n.domain_u(), n.domain_v());
    let at = |i: u32, j: u32| {
        let (fu, fv) = (
            f64::from(i) / f64::from(GRID),
            f64::from(j) / f64::from(GRID),
        );
        n.evaluate((u1 - u0).madd(fu, u0), (v1 - v0).madd(fv, v0))
    };
    let pts: Vec<Point3> = (0..=GRID)
        .flat_map(|i| (0..=GRID).map(move |j| (i, j)))
        .map(|(i, j)| at(i, j))
        .collect();
    // |p|^2 = 2 c . p + k, least squares in (c, k)
    let mut m = [[0.0_f64; 5]; 4];
    for p in &pts {
        let row = [2.0 * p.x(), 2.0 * p.y(), 2.0 * p.z(), 1.0];
        let rhs = p.x().madd(p.x(), p.y().madd(p.y(), p.z() * p.z()));
        for a in 0..4 {
            for b in 0..4 {
                m[a][b] += row[a] * row[b];
            }
            m[a][4] += row[a] * rhs;
        }
    }
    for col in 0..4 {
        let pivot = (col..4).max_by(|&a, &b| m[a][col].abs().total_cmp(&m[b][col].abs()))?;
        m.swap(col, pivot);
        if m[col][col].abs() < 1e-300 {
            return None;
        }
        for r in 0..4 {
            if r != col {
                let f = m[r][col] / m[col][col];
                for c in col..5 {
                    m[r][c] -= f * m[col][c];
                }
            }
        }
    }
    let center = Point3::new(m[0][4] / m[0][0], m[1][4] / m[1][1], m[2][4] / m[2][2]);
    let k = m[3][4] / m[3][3];
    let c2 = Vec3::new(center.x(), center.y(), center.z()).length_squared();
    let radius = (k + c2).sqrt();
    if !radius.is_finite() || radius <= 0.0 {
        return None;
    }
    if pts
        .iter()
        .any(|p| ((*p - center).length() - radius).abs() > 1e-7 * radius)
        || !spans_lie_on_sphere(n, center, radius)
    {
        return None;
    }
    let (um, vm) = (0.5 * (u0 + u1), 0.5 * (v0 + v1));
    let outward = n.normal(um, vm).ok()?.dot(n.evaluate(um, vm) - center) > 0.0;
    let axis = (n.evaluate(u0, vm) - center).normalize().ok()?;
    let sphere = brepkit_math::surfaces::SphericalSurface::with_axis(center, radius, axis).ok()?;
    Some((sphere, outward))
}

/// Whether every knot span of `n` lies on the sphere about `center`. On one
/// span `(|S - c|^2 - r^2) w^2` is a polynomial of degree 2p in u and 2q in
/// v, so it is fixed over the span by its values on a grid of 2p + 1 by
/// 2q + 1 parameters; Chebyshev points one more each way keep a sample's
/// error from growing far between them. A grid over the whole surface can
/// step over a bump within one span.
#[allow(clippy::cast_precision_loss)]
fn spans_lie_on_sphere(
    n: &brepkit_math::nurbs::surface::NurbsSurface,
    center: Point3,
    radius: f64,
) -> bool {
    let spans = |knots: &[f64], (lo, hi): (f64, f64)| -> Vec<(f64, f64)> {
        let mut breaks: Vec<f64> = knots
            .iter()
            .copied()
            .filter(|&k| k >= lo && k <= hi)
            .collect();
        breaks.dedup();
        breaks
            .windows(2)
            .filter(|w| w[1] > w[0])
            .map(|w| (w[0], w[1]))
            .collect()
    };
    let nodes = |(a, b): (f64, f64), degree: usize| -> Vec<f64> {
        let m = 2 * degree + 2;
        (0..m)
            .map(|k| {
                let c = (std::f64::consts::PI * k as f64 / (m - 1) as f64).cos();
                (0.5 * (b - a)).madd(-c, 0.5 * (a + b))
            })
            .collect()
    };
    let v_nodes: Vec<Vec<f64>> = spans(n.knots_v(), n.domain_v())
        .into_iter()
        .map(|s| nodes(s, n.degree_v()))
        .collect();
    spans(n.knots_u(), n.domain_u()).into_iter().all(|su| {
        nodes(su, n.degree_u()).into_iter().all(|u| {
            v_nodes
                .iter()
                .flatten()
                .all(|&v| ((n.evaluate(u, v) - center).length() - radius).abs() <= 1e-7 * radius)
        })
    })
}

/// A surface of linear extrusion as brepkit reads it: a surface its curve
/// and direction fix on their own, or a B-spline curve and its unit
/// direction, whose sweep must span the face that lies on it.
enum Extrusion {
    Surface(FaceSurface),
    Spline(brepkit_math::nurbs::NurbsCurve, Vec3),
    /// A circle or an ellipse swept along a direction: a B-spline over the
    /// arc each face covers.
    Conic(EdgeCurve, Vec3),
}

/// The lowest and highest heights along unit `along` that an edge from
/// `start` to `end` reaches: a line's ends, a conic arc's ends and any
/// extreme inside it, and a B-spline curve's control points, whose hull
/// holds the whole curve.
fn edge_height_span(curve: &EdgeCurve, start: Point3, end: Point3, along: Vec3) -> (f64, f64) {
    let height = |p: Point3| along.dot(Vec3::new(p.x(), p.y(), p.z()));
    let ends = (
        height(start).min(height(end)),
        height(start).max(height(end)),
    );
    match curve {
        EdgeCurve::Line => ends,
        EdgeCurve::Circle(c) => {
            let (t0, t1) = curve.domain_with_endpoints(start, end);
            conic_height_span(
                height(c.center()),
                c.radius() * along.dot(c.u_axis()),
                c.radius() * along.dot(c.v_axis()),
                (t0, t1),
            )
        }
        EdgeCurve::Ellipse(e) => {
            let (t0, t1) = curve.domain_with_endpoints(start, end);
            conic_height_span(
                height(e.center()),
                e.semi_major() * along.dot(e.u_axis()),
                e.semi_minor() * along.dot(e.v_axis()),
                (t0, t1),
            )
        }
        EdgeCurve::NurbsCurve(n) => n
            .control_points()
            .iter()
            .fold(ends, |(lo, hi), &p| (lo.min(height(p)), hi.max(height(p)))),
    }
}

/// The span of `h0 + a cos t + b sin t` over `t0..=t1`: its ends, and its
/// peak at `atan2(b, a)` and trough half a turn on wherever they fall inside.
fn conic_height_span(h0: f64, a: f64, b: f64, (t0, t1): (f64, f64)) -> (f64, f64) {
    use std::f64::consts::{PI, TAU};
    let at = |t: f64| b.madd(t.sin(), a.madd(t.cos(), h0));
    let mut span = (at(t0).min(at(t1)), at(t0).max(at(t1)));
    let (peak, reach) = (b.atan2(a), a.hypot(b));
    for (t, h) in [(peak, h0 + reach), (peak + PI, h0 - reach)] {
        if t0 + (t - t0).rem_euclid(TAU) <= t1 {
            span = (span.0.min(h), span.1.max(h));
        }
    }
    span
}

/// The arc `t0..t1` of a circle or an ellipse as a rational quadratic
/// B-spline, in pieces of at most a quarter turn: each piece's middle
/// control point is the conic's point at its middle angle pushed out from
/// the centre by the secant of half its sweep, as a circle's is (an ellipse
/// is a circle's affine image), weighted by that cosine. Its knots are the
/// pieces' angles.
fn conic_arc_nurbs(
    conic: &EdgeCurve,
    t0: f64,
    t1: f64,
) -> Result<brepkit_math::nurbs::NurbsCurve, brepkit_math::MathError> {
    use std::f64::consts::FRAC_PI_2;
    let (centre, at): (Point3, Box<dyn Fn(f64) -> Point3 + '_>) = match conic {
        EdgeCurve::Circle(c) => (c.center(), Box::new(|t| c.evaluate(t))),
        EdgeCurve::Ellipse(e) => (e.center(), Box::new(|t| e.evaluate(t))),
        EdgeCurve::Line | EdgeCurve::NurbsCurve(_) => {
            return Err(brepkit_math::MathError::ParameterOutOfRange {
                value: t0,
                min: t0,
                max: t1,
            });
        }
    };
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let pieces = ((t1 - t0) / FRAC_PI_2 - 1e-9).ceil().max(1.0) as u32;
    let sweep = (t1 - t0) / f64::from(pieces);
    let w = (sweep / 2.0).cos();
    let mut control_points = Vec::new();
    let mut weights = Vec::new();
    let mut knots = vec![t0; 3];
    for k in 0..pieces {
        let a = t0 + sweep * f64::from(k);
        control_points.push(at(a));
        weights.push(1.0);
        control_points.push(centre + (at(a + sweep / 2.0) - centre) * (1.0 / w));
        weights.push(w);
        if k > 0 {
            knots.extend([a, a]);
        }
    }
    control_points.push(at(t1));
    weights.push(1.0);
    knots.extend([t1; 3]);
    brepkit_math::nurbs::NurbsCurve::new(2, knots, control_points, weights)
}

/// The hyperbola `centre + ax cosh t + by sinh t` from `t0` to `t1` (either
/// way) as a rational quadratic B-spline, in pieces of at most one unit of
/// `t`: a piece of half-sweep `h` about `m` has its middle point at
/// `centre + (ax cosh m + by sinh m) / cosh h`, of weight `cosh h`.
fn hyperbola_arc_nurbs(
    centre: Point3,
    ax: Vec3,
    by: Vec3,
    t0: f64,
    t1: f64,
    at: &dyn Fn(f64) -> Point3,
) -> Result<brepkit_math::nurbs::NurbsCurve, brepkit_math::MathError> {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let pieces = ((t1 - t0).abs().ceil() as u32).clamp(1, 64);
    let sweep = (t1 - t0) / f64::from(pieces);
    let half = sweep / 2.0;
    let w = half.cosh();
    let mut control_points = Vec::new();
    let mut weights = Vec::new();
    let mut knots = vec![0.0; 3];
    for k in 0..pieces {
        let a = t0 + sweep * f64::from(k);
        let m = a + half;
        control_points.push(at(a));
        weights.push(1.0);
        control_points.push(centre + (ax * m.cosh() + by * m.sinh()) * (1.0 / w));
        weights.push(w);
        if k > 0 {
            let s = (sweep * f64::from(k)).abs();
            knots.extend([s, s]);
        }
    }
    control_points.push(at(t1));
    weights.push(1.0);
    knots.extend([(t1 - t0).abs(); 3]);
    brepkit_math::nurbs::NurbsCurve::new(2, knots, control_points, weights)
}

/// `curve` swept along unit `along` far enough to cover heights `lo..=hi`
/// from every point of the curve: the B-spline surface of the curve's
/// degree across and degree one along, whose normal is the curve's tangent
/// crossed with `along`, as the extrusion's is.
fn spline_extrusion(
    curve: &brepkit_math::nurbs::NurbsCurve,
    along: Vec3,
    (lo, hi): (f64, f64),
) -> Result<FaceSurface, brepkit_math::MathError> {
    let height = |p: &Point3| along.dot(Vec3::new(p.x(), p.y(), p.z()));
    let (curve_lo, curve_hi) = curve
        .control_points()
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), p| {
            (l.min(height(p)), h.max(height(p)))
        });
    let (v0, v1) = (lo - curve_hi, hi - curve_lo);
    let control_points = curve
        .control_points()
        .iter()
        .map(|&p| vec![p + along * v0, p + along * v1])
        .collect();
    let weights = curve.weights().iter().map(|&w| vec![w, w]).collect();
    brepkit_math::nurbs::NurbsSurface::new(
        curve.degree(),
        1,
        curve.knots().to_vec(),
        vec![0.0, 0.0, 1.0, 1.0],
        control_points,
        weights,
    )
    .map(FaceSurface::Nurbs)
}

/// The first `#NNN` reference past a record's leading quoted name.
fn ref_after_name(attrs: &str) -> Option<u64> {
    let mut quoted = false;
    for (i, ch) in attrs.char_indices() {
        if ch == '\'' {
            quoted = !quoted;
        }
        if !quoted && ch == ',' {
            return parse_refs(&attrs[i + 1..]).first().copied();
        }
    }
    None
}

/// The attributes of a complex record's curve-on-surfaces component: the one
/// that carries them, since a subtype such as `SEAM_CURVE()` adds none.
fn curve_on_surfaces_component(attrs: &str) -> Option<&str> {
    composite_components(attrs)?
        .into_iter()
        .find(|(kind, body)| CURVES_ON_SURFACES.contains(kind) && !parse_refs(body).is_empty())
        .map(|(_, body)| body)
}

/// Extract `#NNN` references from the first parenthesized list in attrs.
fn parse_list_refs(attrs: &str) -> Vec<u64> {
    if let Some(start) = attrs.find('(')
        && let Some(end) = attrs[start..].find(')')
    {
        let inner = &attrs[start + 1..start + end];
        return parse_refs(inner);
    }
    Vec::new()
}

/// Refuses `solid` when `placement`, its unit scale and its place in the
/// assembly, would put a vertex past the size limit: a coordinate within it
/// in the file's unit can pass it in millimetres. Checked before the solid
/// moves.
fn check_placed_vertices(
    topo: &Topology,
    solid: SolidId,
    placement: &brepkit_math::mat::Mat4,
) -> Result<(), IoError> {
    for vertex in brepkit_topology::explorer::solid_vertices(topo, solid)? {
        let point = topo.vertex(vertex)?.point();
        crate::bounded_point(placement.mul_point(point), || {
            format!("a vertex at {point:?} scaled and placed")
        })?;
    }
    Ok(())
}

/// Refuses a placed `solid` whose curve or surface the placement scaled or
/// moved past what [`EdgeCurve::is_well_formed`] and
/// [`FaceSurface::is_well_formed`] accept: a radius scales with the unit.
fn check_placed_geometry(topo: &Topology, solid: SolidId) -> Result<(), IoError> {
    for face in brepkit_topology::explorer::solid_faces(topo, solid)? {
        if !topo.face(face)?.surface().is_well_formed() {
            return Err(IoError::ParseError {
                reason: "a surface scaled and placed is past the size limit".to_string(),
            });
        }
    }
    for edge in brepkit_topology::explorer::solid_edges(topo, solid)? {
        if !topo.edge(edge)?.curve().is_well_formed() {
            return Err(IoError::ParseError {
                reason: "a curve scaled and placed is past the size limit".to_string(),
            });
        }
    }
    Ok(())
}

/// `curve`, read from `#entity`, if it gives a finite point at each
/// parameter of its domain on the shape its type names.
fn evaluable_curve(curve: EdgeCurve, entity: u64) -> Result<EdgeCurve, IoError> {
    if curve.is_well_formed() {
        Ok(curve)
    } else {
        Err(IoError::ParseError {
            reason: format!(
                "curve #{entity} has a size, frame, knots, weights or points \
                 it cannot be evaluated with"
            ),
        })
    }
}

/// `surface`, read from `#entity`, if it gives a finite point at each
/// parameter pair of its domain on the shape its type names.
fn evaluable_surface(surface: FaceSurface, entity: u64) -> Result<FaceSurface, IoError> {
    if surface.is_well_formed() {
        Ok(surface)
    } else {
        Err(IoError::ParseError {
            reason: format!(
                "surface #{entity} has a size, frame, knots, weights or points \
                 it cannot be evaluated with"
            ),
        })
    }
}

/// Extract floating-point numbers from an attribute string.
///
/// Handles both nested `(1.0, 2.0)` and flat `'', #ref, 1.5E+00` formats.
pub(super) fn parse_floats(attrs: &str) -> Vec<f64> {
    let mut result = Vec::new();
    // Try nested parentheses first.
    if let Some(start) = attrs.find('(')
        && let Some(end) = attrs[start..].find(')')
    {
        let inner = &attrs[start + 1..start + end];
        for part in inner.split(',') {
            let trimmed = part.trim();
            if let Ok(v) = trimmed.parse::<f64>() {
                result.push(v);
            }
        }
    }
    // If no nested parens found, parse top-level comma-separated tokens.
    if result.is_empty() {
        for part in attrs.split(',') {
            let trimmed = part.trim().trim_matches('\'').trim_end_matches(')');
            if trimmed.starts_with('#') || trimmed.starts_with('.') || trimmed.is_empty() {
                continue;
            }
            if let Ok(v) = trimmed.parse::<f64>() {
                result.push(v);
            }
        }
    }
    result
}

/// Parse integers from a parenthesized list like `(4, 4)`.
fn parse_ints_in_parens(s: &str) -> Vec<u32> {
    let mut result = Vec::new();
    for part in s.split(',') {
        let trimmed = part.trim().trim_matches('(').trim_matches(')').trim();
        if let Ok(v) = trimmed.parse::<u32>() {
            result.push(v);
        }
    }
    result
}

/// Recombine the B-spline components of a complex entity record into the flat
/// `{base_name}_WITH_KNOTS` attribute layout, paired with the attributes of the
/// `RATIONAL_{base_name}` component when the record has one.
fn composite_bspline_parts<'a>(
    attrs: &'a str,
    base_name: &str,
    entity_ref: u64,
) -> Result<(String, Option<&'a str>), IoError> {
    let components = composite_components(attrs).ok_or_else(|| IoError::ParseError {
        reason: format!("malformed composite entity #{entity_ref}"),
    })?;
    let component = |name: &str| {
        components
            .iter()
            .find(|(kind, _)| *kind == name)
            .map(|(_, body)| *body)
    };
    let base = component(base_name).ok_or_else(|| IoError::UnsupportedEntity {
        entity: format!("composite {base_name} #{entity_ref}"),
    })?;
    let knots = component(&format!("{base_name}_WITH_KNOTS")).ok_or_else(|| {
        IoError::UnsupportedEntity {
            entity: format!("composite {base_name} #{entity_ref} without explicit knots"),
        }
    })?;
    Ok((
        format!("'', {base}, {knots}"),
        component(&format!("RATIONAL_{base_name}")),
    ))
}

/// Split complex entity components at their own balanced parentheses, not at
/// substrings of other component names or strings in REPRESENTATION_ITEM.
pub(super) fn composite_components(attrs: &str) -> Option<Vec<(&str, &str)>> {
    let mut rest = attrs.trim();
    let mut components = Vec::new();
    while rest != ")" && !rest.is_empty() {
        let open = rest.find('(')?;
        let name = rest[..open].trim();
        if name.is_empty()
            || !name
                .bytes()
                .all(|c| c.is_ascii_uppercase() || c == b'_' || c.is_ascii_digit())
        {
            return None;
        }
        let (body, tail) = take_parenthesized(&rest[open..])?;
        if components.iter().any(|(kind, _)| *kind == name) {
            return None;
        }
        components.push((name, body));
        rest = tail.trim();
    }
    Some(components)
}

/// Return the body of the first parenthesized expression and its unconsumed tail.
pub(super) fn take_parenthesized(s: &str) -> Option<(&str, &str)> {
    let rest = s.strip_prefix('(')?;
    let mut depth = 1_usize;
    let mut quoted = false;
    for (i, ch) in rest.char_indices() {
        if ch == '\'' {
            quoted = !quoted;
        }
        if quoted {
            continue;
        }
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return Some((&rest[..i], &rest[i + 1..]));
                }
            }
            _ => {}
        }
    }
    None
}

/// Parse exactly `count` weights from one comma-separated run.
fn parse_weight_run(run: &str, count: usize) -> Option<Vec<f64>> {
    let weights: Vec<f64> = run
        .split(',')
        .map(|w| w.trim().parse().ok())
        .collect::<Option<_>>()?;
    if weights.len() != count || weights.iter().any(|w| !w.is_finite() || *w <= 0.0) {
        return None;
    }
    Some(weights)
}

/// Parse exactly the declared weight list; never replace invalid/missing weights
/// with ones or round near-unit weights to polynomial geometry.
fn parse_rational_weight_list(attrs: &str, count: usize) -> Option<Vec<f64>> {
    let (body, tail) = take_parenthesized(attrs.trim())?;
    if !tail.trim().is_empty() || count == 0 {
        return None;
    }
    parse_weight_run(body, count)
}

/// Parse exactly the declared weight grid, with the same strictness as
/// [`parse_rational_weight_list`].
fn parse_rational_weight_grid(attrs: &str, n_rows: usize, n_cols: usize) -> Option<Vec<Vec<f64>>> {
    let (mut rest, tail) = take_parenthesized(attrs.trim())?;
    if !tail.trim().is_empty() || n_rows == 0 || n_cols == 0 {
        return None;
    }
    let mut rows = Vec::new();
    loop {
        let (row, tail) = take_parenthesized(rest.trim())?;
        rows.push(parse_weight_run(row, n_cols)?);
        if tail.trim().is_empty() {
            break;
        }
        rest = tail.trim().strip_prefix(',')?;
    }
    (rows.len() == n_rows).then_some(rows)
}

/// Parse a B_SPLINE_SURFACE_WITH_KNOTS attribute string into its components.
///
/// Format: `'', degree_u, degree_v, ((#cp, ...), ...), .XXX., .F., .F., .F.,
///          (mult_u, ...), (mult_v, ...), (knot_u, ...), (knot_v, ...), .XXX.`
///
/// Returns: `(degree_u, degree_v, cp_grid_refs, u_mults, v_mults, u_knots, v_knots)`
#[allow(clippy::type_complexity)]
fn parse_bspline_surface_attrs(
    attrs: &str,
) -> Option<(
    usize,
    usize,
    Vec<Vec<u64>>,
    Vec<u32>,
    Vec<u32>,
    Vec<f64>,
    Vec<f64>,
)> {
    // Strategy: parse the attribute string by finding the nested parenthesized
    // structures. The format has a specific sequence of tokens.

    // 1. Parse degrees: skip the name string, find the first two bare integers.
    let mut tokens = Vec::new();
    let mut depth = 0i32;
    let mut current = String::new();
    let mut groups: Vec<String> = Vec::new();

    for ch in attrs.chars() {
        match ch {
            '(' => {
                if depth == 0 && !current.trim().is_empty() {
                    tokens.push(current.trim().to_string());
                    current.clear();
                }
                depth += 1;
                current.push(ch);
            }
            ')' => {
                current.push(ch);
                depth -= 1;
                if depth == 0 {
                    groups.push(current.clone());
                    current.clear();
                }
            }
            ',' if depth == 0 => {
                let trimmed = current.trim().to_string();
                if !trimmed.is_empty() {
                    tokens.push(trimmed);
                }
                current.clear();
            }
            _ => {
                current.push(ch);
            }
        }
    }
    if !current.trim().is_empty() {
        tokens.push(current.trim().to_string());
    }

    // tokens: bare values between top-level commas (name, degrees, enums)
    // groups: parenthesized structures at depth 0 (cp grid, mult lists, knot lists)

    // Extract degrees from tokens (skip '' name string and .XXX. enum values).
    let mut degrees: Vec<usize> = Vec::new();
    for tok in &tokens {
        if tok.starts_with('\'') || tok.starts_with('.') {
            continue;
        }
        if let Ok(d) = tok.parse::<usize>() {
            degrees.push(d);
        }
    }

    if degrees.len() < 2 {
        return None;
    }
    let degree_u = degrees[0];
    let degree_v = degrees[1];

    // groups should have at least 5 items:
    // [0]: control point grid ((#cp, ...), ...)
    // [1]: u multiplicities (m1, m2, ...)
    // [2]: v multiplicities (m1, m2, ...)
    // [3]: u knots (k1, k2, ...)
    // [4]: v knots (k1, k2, ...)
    if groups.len() < 5 {
        return None;
    }

    // Parse control point grid: nested ((#1, #2), (#3, #4))
    let cp_grid = parse_nested_refs(&groups[0]);

    let u_mults = parse_ints_in_parens(&groups[1]);
    let v_mults = parse_ints_in_parens(&groups[2]);

    let u_knots = parse_floats(&groups[3]);
    let v_knots = parse_floats(&groups[4]);

    Some((
        degree_u, degree_v, cp_grid, u_mults, v_mults, u_knots, v_knots,
    ))
}

/// Parse nested `((#1, #2), (#3, #4))` into a Vec of Vec of entity refs.
fn parse_nested_refs(s: &str) -> Vec<Vec<u64>> {
    let mut rows: Vec<Vec<u64>> = Vec::new();
    let mut depth = 0i32;
    let mut current = String::new();

    for ch in s.chars() {
        match ch {
            '(' => {
                depth += 1;
                if depth >= 2 {
                    current.push(ch);
                }
            }
            ')' => {
                if depth >= 2 {
                    current.push(ch);
                }
                depth -= 1;
                if depth == 1 && !current.is_empty() {
                    // End of an inner row.
                    rows.push(parse_refs(&current));
                    current.clear();
                }
            }
            ',' if depth == 1 => {
                // Separator between rows — flush current if non-empty.
                if !current.is_empty() {
                    rows.push(parse_refs(&current));
                    current.clear();
                }
            }
            _ => {
                if depth >= 2 {
                    current.push(ch);
                }
            }
        }
    }

    rows
}

/// Expand knot multiplicities and unique values into a flat knot vector.
///
/// Given `mults = [3, 1, 3]` and `vals = [0.0, 0.5, 1.0]`, produces
/// `[0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0]`. The file gives the degree and each
/// multiplicity: `None` unless the degree is less than the number of
/// `points` and the multiplicities add up to the points, the degree and one
/// more, so a count from the file cannot overflow or fill memory.
fn expand_knots(mults: &[u32], vals: &[f64], points: usize, degree: usize) -> Option<Vec<f64>> {
    let want = brepkit_math::nurbs::basis::knot_count(points, degree)?;
    let total = mults.iter().zip(vals).try_fold(0_usize, |sum, (&m, _)| {
        sum.checked_add(usize::try_from(m).ok()?)
    })?;
    if degree >= points || total != want {
        return None;
    }
    let mut knots = Vec::with_capacity(want);
    for (&m, &v) in mults.iter().zip(vals) {
        knots.extend(std::iter::repeat_n(v, usize::try_from(m).ok()?));
    }
    Some(knots)
}

/// Parse a B_SPLINE_CURVE_WITH_KNOTS attribute string.
///
/// Format: `'', degree, (#cp, ...), .XXX., .F., (mults), (knots), .XXX.`
///
/// Returns: `(degree, cp_refs, mults, knots)`
#[allow(clippy::type_complexity)]
fn parse_bspline_curve_attrs(attrs: &str) -> Option<(usize, Vec<u64>, Vec<u32>, Vec<f64>)> {
    let mut tokens = Vec::new();
    let mut depth = 0i32;
    let mut current = String::new();
    let mut groups: Vec<String> = Vec::new();

    for ch in attrs.chars() {
        match ch {
            '(' => {
                if depth == 0 && !current.trim().is_empty() {
                    tokens.push(current.trim().to_string());
                    current.clear();
                }
                depth += 1;
                current.push(ch);
            }
            ')' => {
                current.push(ch);
                depth -= 1;
                if depth == 0 {
                    groups.push(current.clone());
                    current.clear();
                }
            }
            ',' if depth == 0 => {
                let trimmed = current.trim().to_string();
                if !trimmed.is_empty() {
                    tokens.push(trimmed);
                }
                current.clear();
            }
            _ => {
                current.push(ch);
            }
        }
    }
    if !current.trim().is_empty() {
        tokens.push(current.trim().to_string());
    }

    let mut degree = None;
    for tok in &tokens {
        if tok.starts_with('\'') || tok.starts_with('.') {
            continue;
        }
        if let Ok(d) = tok.parse::<usize>() {
            degree = Some(d);
            break;
        }
    }
    let degree = degree?;

    // groups: [0] = control points, [1] = multiplicities, [2] = knots
    if groups.len() < 3 {
        return None;
    }

    let cp_refs = parse_refs(&groups[0]);
    let mults = parse_ints_in_parens(&groups[1]);
    let knots = parse_floats(&groups[2]);

    Some((degree, cp_refs, mults, knots))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use brepkit_topology::Topology;
    use brepkit_topology::test_utils::make_unit_cube_non_manifold;

    use super::*;
    use crate::step::writer;

    /// A ball of radius 5 about the origin as one rational quadratic
    /// B-spline: a semicircle meridian from pole to pole in u, swept round
    /// z as a circle of four quarter arcs in v.
    fn bspline_ball() -> brepkit_math::nurbs::NurbsSurface {
        use std::f64::consts::FRAC_1_SQRT_2 as S;
        let r = 5.0;
        let meridian = [
            (0.0, -r, 1.0),
            (r, -r, S),
            (r, 0.0, 1.0),
            (r, r, S),
            (0.0, r, 1.0),
        ];
        let round = [
            (1.0, 0.0, 1.0),
            (1.0, 1.0, S),
            (0.0, 1.0, 1.0),
            (-1.0, 1.0, S),
            (-1.0, 0.0, 1.0),
            (-1.0, -1.0, S),
            (0.0, -1.0, 1.0),
            (1.0, -1.0, S),
            (1.0, 0.0, 1.0),
        ];
        let points = meridian
            .iter()
            .map(|&(x, z, _)| {
                round
                    .iter()
                    .map(|&(cx, cy, _)| Point3::new(x * cx, x * cy, z))
                    .collect()
            })
            .collect();
        let weights = meridian
            .iter()
            .map(|&(_, _, wm)| round.iter().map(|&(_, _, wc)| wm * wc).collect())
            .collect();
        brepkit_math::nurbs::NurbsSurface::new(
            2,
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 2.0],
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 4.0],
            points,
            weights,
        )
        .unwrap()
    }

    /// A bump confined to one short knot span, between every point of a
    /// grid over the whole surface, still keeps it from reading as a sphere.
    #[test]
    fn a_bump_within_one_knot_span_is_no_sphere() {
        use brepkit_math::nurbs::knot_ops::surface_knot_insert_u;
        let mut ball = bspline_ball();
        assert!(nurbs_as_sphere(&ball).is_some());
        // Row 3's basis function then lives on (0.30, 0.33) alone, between
        // grid rows at u = 2/9 and 4/9.
        for k in [0.30, 0.31, 0.32, 0.33] {
            ball = surface_knot_insert_u(&ball, k, 1).unwrap();
        }
        assert!(nurbs_as_sphere(&ball).is_some(), "refined, still the ball");
        let mut points = ball.control_points().to_vec();
        let p = points[3][2];
        points[3][2] = Point3::new(p.x() * 1.05, p.y() * 1.05, p.z() * 1.05);
        let bumped = brepkit_math::nurbs::NurbsSurface::new(
            2,
            2,
            ball.knots_u().to_vec(),
            ball.knots_v().to_vec(),
            points,
            ball.weights().to_vec(),
        )
        .unwrap();
        assert!(nurbs_as_sphere(&bumped).is_none());
    }

    #[test]
    fn rational_surface_roundtrip_preserves_rectangular_weight_grid() {
        use brepkit_math::nurbs::NurbsSurface;
        // The patch is a serialization carrier, not the real geometric support
        // of the cube's boundary wire.
        for weights in [
            vec![vec![1.0, 0.7, 1.3], vec![0.8, 1.2, 0.6]],
            vec![vec![1.0; 3]; 2],
            vec![vec![1.0, 1.0 + 1e-8, 1.0]; 2],
        ] {
            let source = NurbsSurface::new(
                1,
                2,
                vec![0.0, 0.0, 1.0, 1.0],
                vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
                vec![
                    vec![
                        Point3::new(0.0, 0.0, 0.0),
                        Point3::new(0.0, 1.0, 2.0),
                        Point3::new(0.0, 2.0, 0.0),
                    ],
                    vec![
                        Point3::new(1.0, 0.0, 1.0),
                        Point3::new(1.0, 1.0, 0.0),
                        Point3::new(1.0, 2.0, 3.0),
                    ],
                ],
                weights.clone(),
            )
            .unwrap();
            let mut topo = Topology::new();
            let cube = make_unit_cube_non_manifold(&mut topo);
            let fid = brepkit_topology::explorer::solid_faces(&topo, cube).unwrap()[0];
            topo.face_mut(fid)
                .unwrap()
                .set_surface(FaceSurface::Nurbs(source.clone()));
            let step = writer::write_step(&topo, &[cube]).unwrap();
            assert_eq!(
                step.contains("RATIONAL_B_SPLINE_SURFACE("),
                source.is_rational()
            );
            let entities = parse_step_entities(&step).unwrap();
            let (&sid, _) = entities
                .iter()
                .find(|(_, e)| {
                    e.entity_type == "B_SPLINE_SURFACE_WITH_KNOTS"
                        || (e.entity_type.is_empty() && e.attrs.contains("B_SPLINE_SURFACE("))
                })
                .unwrap();
            let mut imported = Topology::new();
            let surface = StepBuilder::new(&mut imported, &entities, false)
                .build_surface(sid)
                .unwrap();
            let FaceSurface::Nurbs(actual) = surface else {
                unreachable!()
            };
            assert_eq!(actual.weights().len(), weights.len());
            for (actual_row, expected_row) in actual.weights().iter().zip(&weights) {
                assert_eq!(actual_row.len(), expected_row.len());
                for (a, e) in actual_row.iter().zip(expected_row) {
                    assert!((a - e).abs() <= 1e-12 * e.abs(), "weight {a} vs {e}");
                }
            }
            assert_eq!(actual.degree_u(), source.degree_u());
            assert_eq!(actual.degree_v(), source.degree_v());
            assert_eq!(actual.knots_u(), source.knots_u());
            assert_eq!(actual.knots_v(), source.knots_v());
            for i in 0..=20 {
                for j in 0..=20 {
                    let (u, v) = (f64::from(i) / 20.0, f64::from(j) / 20.0);
                    assert!(
                        (actual.evaluate(u, v) - source.evaluate(u, v)).length()
                            < brepkit_math::tolerance::Tolerance::new().linear
                    );
                }
            }
        }
    }

    fn step_with_edge_curve(curve: &brepkit_math::nurbs::NurbsCurve) -> String {
        let mut topo = Topology::new();
        let cube = make_unit_cube_non_manifold(&mut topo);
        let eid = brepkit_topology::explorer::solid_edges(&topo, cube).unwrap()[0];
        topo.edge_mut(eid)
            .unwrap()
            .set_curve(EdgeCurve::NurbsCurve(curve.clone()));
        writer::write_step(&topo, &[cube]).unwrap()
    }

    fn read_back_nurbs_curve(step: &str) -> brepkit_math::nurbs::NurbsCurve {
        let entities = parse_step_entities(step).unwrap();
        let (&cid, _) = entities
            .iter()
            .find(|(_, e)| {
                e.entity_type == "B_SPLINE_CURVE_WITH_KNOTS"
                    || (e.entity_type.is_empty() && e.attrs.contains("B_SPLINE_CURVE("))
            })
            .unwrap();
        let mut imported = Topology::new();
        let curve = StepBuilder::new(&mut imported, &entities, false)
            .build_curve_geometry(cid)
            .unwrap();
        let EdgeCurve::NurbsCurve(nurbs) = curve else {
            unreachable!()
        };
        nurbs
    }

    #[test]
    fn rational_curve_roundtrip_preserves_arc_weights() {
        use std::f64::consts::FRAC_PI_2;

        use brepkit_geometry::convert::circle_to_nurbs;
        use brepkit_math::curves::Circle3D;

        let circle =
            Circle3D::new(Point3::new(1.0, 2.0, 3.0), Vec3::new(0.0, 0.0, 1.0), 2.0).unwrap();
        let arc = circle_to_nurbs(&circle, 0.0, FRAC_PI_2).unwrap();
        assert!(arc.is_rational());

        let step = step_with_edge_curve(&arc);
        assert!(step.contains("RATIONAL_B_SPLINE_CURVE("));

        let actual = read_back_nurbs_curve(&step);
        assert_eq!(actual.degree(), arc.degree());
        assert_eq!(actual.weights().len(), arc.weights().len());
        for (a, e) in actual.weights().iter().zip(arc.weights()) {
            assert!((a - e).abs() <= 1e-12 * e.abs(), "weight {a} vs {e}");
        }
        let (u0, u1) = arc.domain();
        for i in 0..=20 {
            let u = u0 + (u1 - u0) * f64::from(i) / 20.0;
            assert!(
                (actual.evaluate(u) - arc.evaluate(u)).length() < 1e-9,
                "sample at {u} moved"
            );
        }
    }

    #[test]
    fn polynomial_curve_roundtrip_stays_polynomial() {
        let curve = brepkit_math::nurbs::NurbsCurve::new(
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.0, 2.0, 0.0),
                Point3::new(2.0, 0.0, 1.0),
            ],
            vec![1.0; 3],
        )
        .unwrap();

        let step = step_with_edge_curve(&curve);
        assert!(!step.contains("RATIONAL_B_SPLINE_CURVE("));

        let actual = read_back_nurbs_curve(&step);
        assert!(!actual.is_rational());
        assert_eq!(actual.degree(), curve.degree());
        let (u0, u1) = curve.domain();
        for i in 0..=20 {
            let u = u0 + (u1 - u0) * f64::from(i) / 20.0;
            assert!(
                (actual.evaluate(u) - curve.evaluate(u)).length() < 1e-9,
                "sample at {u} moved"
            );
        }
    }

    /// The first B-spline curve and surface `step` holds, each as the reader
    /// builds it.
    fn build_first_bsplines(
        step: &str,
    ) -> (Result<EdgeCurve, IoError>, Result<FaceSurface, IoError>) {
        let entities = parse_step_entities(step).unwrap();
        let first = |name: &str| {
            entities
                .iter()
                .filter(|(_, e)| {
                    e.entity_type == format!("{name}_WITH_KNOTS")
                        || (e.entity_type.is_empty() && e.attrs.contains(&format!("{name}(")))
                })
                .map(|(&id, _)| id)
                .min()
        };
        let mut imported = Topology::new();
        let builder = StepBuilder::new(&mut imported, &entities, false);
        let curve = first("B_SPLINE_CURVE").map_or_else(
            || {
                Err(IoError::ParseError {
                    reason: "no curve".into(),
                })
            },
            |id| builder.build_curve_geometry(id),
        );
        let surface = first("B_SPLINE_SURFACE").map_or_else(
            || {
                Err(IoError::ParseError {
                    reason: "no surface".into(),
                })
            },
            |id| builder.build_surface(id),
        );
        (curve, surface)
    }

    /// A B-spline's degree, knots, weights and points come from the file,
    /// and a set no evaluation can walk panics, hangs or gives a wrong solid
    /// when it is evaluated: the reader refuses it. The file it was made from
    /// reads. Each edit replaces one number the file holds once in the curve
    /// and once in the surface (a knot of 0.375, a coordinate of 0.625, a
    /// weight of 0.875), or a degree and the multiplicities its knots then
    /// need.
    #[test]
    fn a_bspline_the_reader_cannot_evaluate_is_refused() {
        use brepkit_math::nurbs::{NurbsCurve, NurbsSurface};

        let knots = vec![0.0, 0.0, 0.0, 0.375, 1.0, 1.0, 1.0];
        let row = |x: f64, y: f64| {
            vec![
                Point3::new(x, 0.0, 0.0),
                Point3::new(x, y, 1.0),
                Point3::new(x, 1.5, 1.0),
                Point3::new(x, 2.0, 0.0),
            ]
        };
        let weights = vec![1.0, 0.875, 1.0, 1.0];
        let curve = NurbsCurve::new(2, knots.clone(), row(0.0, 0.625), weights.clone()).unwrap();
        let surface = NurbsSurface::new(
            1,
            2,
            vec![0.0, 0.0, 1.0, 1.0],
            knots,
            vec![row(0.0, 0.625), row(3.0, 0.75)],
            vec![weights, vec![1.0; 4]],
        )
        .unwrap();
        let mut topo = Topology::new();
        let cube = make_unit_cube_non_manifold(&mut topo);
        let eid = brepkit_topology::explorer::solid_edges(&topo, cube).unwrap()[0];
        topo.edge_mut(eid)
            .unwrap()
            .set_curve(EdgeCurve::NurbsCurve(curve));
        let fid = brepkit_topology::explorer::solid_faces(&topo, cube).unwrap()[0];
        topo.face_mut(fid)
            .unwrap()
            .set_surface(FaceSurface::Nurbs(surface));
        let step = writer::write_step(&topo, &[cube]).unwrap();
        let (knot, point, weight) = (fmt(0.375), fmt(0.625), fmt(0.875));
        for text in [&knot, &point, &weight] {
            assert_eq!(step.matches(text.as_str()).count(), 2, "{text}");
        }
        let (curve, surface) = build_first_bsplines(&step);
        assert!(curve.unwrap().is_well_formed());
        assert!(surface.unwrap().is_well_formed());

        // `text` with `from` replaced by `to` on each line that holds `marker`.
        let on_lines = |text: &str, marker: &str, from: &str, to: &str| {
            text.lines()
                .map(|line| {
                    if line.contains(marker) {
                        line.replace(from, to)
                    } else {
                        line.to_owned()
                    }
                })
                .collect::<Vec<_>>()
                .join("\n")
        };
        // Two more degrees on the curve over its four points, and one more
        // on the surface over its two rows; their first knots repeat as many
        // times more.
        let past_points = {
            let text = on_lines(
                &step,
                "B_SPLINE_CURVE(",
                "B_SPLINE_CURVE(2,",
                "B_SPLINE_CURVE(4,",
            );
            let text = on_lines(&text, "B_SPLINE_CURVE(", "(3, 1, 3)", "(5, 1, 3)");
            let text = on_lines(
                &text,
                "B_SPLINE_SURFACE(",
                "B_SPLINE_SURFACE(1, 2,",
                "B_SPLINE_SURFACE(2, 2,",
            );
            on_lines(&text, "B_SPLINE_SURFACE(", "(2, 2)", "(3, 2)")
        };
        // A degree whose knot count passes the largest `usize`, and a knot
        // repeated so often that its knots would fill memory.
        let huge_degree = {
            let text = on_lines(
                &step,
                "B_SPLINE_CURVE(",
                "B_SPLINE_CURVE(2,",
                "B_SPLINE_CURVE(18446744073709551615,",
            );
            on_lines(
                &text,
                "B_SPLINE_SURFACE(",
                "B_SPLINE_SURFACE(1, 2,",
                "B_SPLINE_SURFACE(18446744073709551615, 2,",
            )
        };
        let huge_repeat = {
            let text = on_lines(&step, "B_SPLINE_CURVE(", "(3, 1, 3)", "(3, 4000000000, 3)");
            on_lines(&text, "B_SPLINE_SURFACE(", "(2, 2)", "(2, 4000000000)")
        };
        let malformed = [
            past_points,
            huge_degree,
            huge_repeat,
            step.replace(&knot, "2.0"),
            step.replace(&knot, "NaN"),
            step.replace(&knot, "1E400"),
            step.replace(&point, "1E400"),
            step.replace(&point, "-inf"),
            step.replace(&weight, "1E-310"),
            step.replace(&weight, "1E308"),
            step.replace(&knot, "1E-310"),
            step.replace(&weight, "0."),
            step.replace(&weight, "-1."),
        ];
        for bad in &malformed {
            let (curve, surface) = build_first_bsplines(bad);
            assert!(
                matches!(curve, Err(IoError::ParseError { .. })),
                "{curve:?}"
            );
            assert!(
                matches!(surface, Err(IoError::ParseError { .. })),
                "{surface:?}"
            );
        }
    }

    /// A circle's or a cylinder's radius comes from the file. A radius that
    /// is not finite and positive gives a curve or surface with no points,
    /// and one past the size limit, or a centre that is not finite or past
    /// it, gives points that may not be finite: the reader refuses each. The
    /// file it was made from reads.
    #[test]
    fn a_circle_or_cylinder_the_reader_cannot_evaluate_is_refused() {
        let mut topo = Topology::new();
        let rod = brepkit_operations::primitives::make_cylinder(&mut topo, 2.0, 3.0).unwrap();
        let step = writer::write_step(&topo, &[rod]).unwrap();
        assert_eq!(read_step(&step, &mut Topology::new()).unwrap().len(), 1);

        // `text` with the last number of each `entity` record set to `value`.
        let sized = |entity: &str, value: &str| {
            step.lines()
                .map(|line| match line.find(&format!("= {entity}(")) {
                    Some(_) => {
                        let (head, _) = line.rsplit_once(',').unwrap();
                        format!("{head},{value});")
                    }
                    None => line.to_owned(),
                })
                .collect::<Vec<_>>()
                .join("\n")
        };
        // `text` with each circle placed on a new point at `x`.
        let centred = |x: &str| {
            let mut next = step
                .lines()
                .filter_map(|l| l.strip_prefix('#')?.split_once(' ')?.0.parse::<u64>().ok())
                .max()
                .unwrap();
            let placements: Vec<String> = step
                .lines()
                .filter(|l| l.contains("= CIRCLE("))
                .map(|l| {
                    l.split('#')
                        .nth(2)
                        .unwrap()
                        .split(',')
                        .next()
                        .unwrap()
                        .to_owned()
                })
                .collect();
            let mut extra = Vec::new();
            let lines: Vec<String> = step
                .lines()
                .map(|line| {
                    let id = line.strip_prefix('#').and_then(|l| l.split_once(' '));
                    match id {
                        Some((id, _))
                            if placements.iter().any(|p| p == id)
                                && line.contains("AXIS2_PLACEMENT_3D(") =>
                        {
                            next += 1;
                            extra.push(format!("#{next} = CARTESIAN_POINT('',({x},0.,0.));"));
                            let open = line.find('(').unwrap();
                            let at = open + line[open..].find('#').unwrap();
                            let end = at + line[at..].find(',').unwrap();
                            format!("{}#{next}{}", &line[..at], &line[end..])
                        }
                        _ => line.to_owned(),
                    }
                })
                .collect();
            lines.join("\n").replacen(
                "ENDSEC;\nEND-ISO",
                &format!("{}\nENDSEC;\nEND-ISO", extra.join("\n")),
                1,
            )
        };
        assert_eq!(
            read_step(&centred("0."), &mut Topology::new())
                .unwrap()
                .len(),
            1
        );

        let mut malformed = Vec::new();
        for entity in ["CIRCLE", "CYLINDRICAL_SURFACE"] {
            for value in ["NaN", "inf", "-inf", "1.E400", "1.E305", "0.", "-2."] {
                malformed.push((format!("{entity} {value}"), sized(entity, value)));
            }
        }
        for x in ["NaN", "1.E305"] {
            malformed.push((format!("centre {x}"), centred(x)));
        }
        for (what, bad) in &malformed {
            let found = read_step(bad, &mut Topology::new());
            assert!(
                matches!(found, Err(IoError::ParseError { .. })),
                "{what}: {found:?}"
            );
        }
    }

    /// A vertex point that is not finite, or past the size limit, gives an
    /// edge whose ends cannot be read: the reader refuses each. The file it
    /// was made from reads.
    #[test]
    fn a_vertex_point_the_reader_cannot_use_is_refused() {
        let mut topo = Topology::new();
        let block = brepkit_operations::primitives::make_box(&mut topo, 1.0, 2.0, 3.0).unwrap();
        let step = writer::write_step(&topo, &[block]).unwrap();
        assert_eq!(read_step(&step, &mut Topology::new()).unwrap().len(), 1);

        let point = step
            .lines()
            .find_map(|l| l.split_once("= VERTEX_POINT("))
            .and_then(|(_, rest)| rest.split_once('#'))
            .map(|(_, rest)| rest.trim_end_matches(");").to_owned())
            .unwrap();
        let head = format!("#{point} = CARTESIAN_POINT(");
        let moved = |x: &str| {
            step.lines()
                .map(|line| {
                    if line.starts_with(&head) {
                        format!("{head}'',({x},0.,0.));")
                    } else {
                        line.to_owned()
                    }
                })
                .collect::<Vec<_>>()
                .join("\n")
        };
        assert_ne!(moved("NaN"), step);
        for x in ["NaN", "inf", "-inf", "1.E400", "1.E305", "-1.E305"] {
            let found = read_step(&moved(x), &mut Topology::new());
            assert!(
                matches!(found, Err(IoError::ParseError { .. })),
                "{x}: {found:?}"
            );
        }
    }

    fn fmt(v: f64) -> String {
        format!("{v:.15E}")
    }

    /// `plain` with each edge's curve reference moved onto a new entity that
    /// `wrap` writes from its id and the original curve reference.
    fn wrap_edge_curves(plain: &str, wrap: impl Fn(u64, &str) -> String) -> String {
        let mut next = plain
            .lines()
            .filter_map(|l| l.strip_prefix('#')?.split_once(' ')?.0.parse::<u64>().ok())
            .max()
            .unwrap()
            + 1;
        let mut out = String::new();
        let mut extra = Vec::new();
        for line in plain.lines() {
            let Some(at) = line.find("EDGE_CURVE(") else {
                out.push_str(line);
                out.push('\n');
                continue;
            };
            let (head, args) = line.split_at(at + "EDGE_CURVE(".len());
            let mut parts: Vec<String> = args.split(',').map(str::to_string).collect();
            extra.push(wrap(next, parts[3].trim()));
            parts[3] = format!(" #{next}");
            next += 1;
            out.push_str(head);
            out.push_str(&parts.join(","));
            out.push('\n');
        }
        out.replacen(
            "ENDSEC;\nEND-ISO",
            &format!("{}\nENDSEC;\nEND-ISO", extra.join("\n")),
            1,
        )
    }

    /// Each edge's curve wrapped in a curve on surfaces, the form many
    /// writers use: the 3D curve first, then its images on the faces. A
    /// quoted name may hold `#` references of its own, a complex record gives
    /// the name to another component, and one may wrap another.
    #[test]
    fn surface_curves_read_through_their_3d_curve() {
        let mut topo = Topology::new();
        let rod = brepkit_operations::primitives::make_cylinder(&mut topo, 2.0, 3.0).unwrap();
        let plain = writer::write_step(&topo, &[rod]).unwrap();
        let expected = brepkit_operations::measure::solid_volume(&topo, rod, 0.001).unwrap();
        // The curve's associated geometry: one of the file's own surfaces.
        let surface = plain
            .lines()
            .find(|l| l.contains("PLANE("))
            .and_then(|l| l.split_once(' '))
            .map(|(id, _)| id.to_string())
            .unwrap();

        let simple = wrap_edge_curves(&plain, |id, curve| {
            format!("#{id} = SURFACE_CURVE('edge #1 of #2', {curve}, ({surface}), .CURVE_3D.);")
        });
        let complex = wrap_edge_curves(&plain, |id, curve| {
            format!(
                "#{id} = ( CURVE() GEOMETRIC_REPRESENTATION_ITEM() REPRESENTATION_ITEM('') \
                 SEAM_CURVE() SURFACE_CURVE({curve}, ({surface}), .CURVE_3D.) );"
            )
        });
        let chained = wrap_edge_curves(&simple, |id, curve| {
            format!("#{id} = SEAM_CURVE('', {curve}, ({surface}), .PCURVE_S1.);")
        });
        for step in [simple, complex, chained] {
            let mut read = Topology::new();
            let solids = read_step(&step, &mut read).unwrap();
            assert_eq!(solids.len(), 1);
            let volume =
                brepkit_operations::measure::solid_volume(&read, solids[0], 0.001).unwrap();
            assert!(
                (volume - expected).abs() < 1e-6 * expected,
                "{volume} against {expected}"
            );
        }

        let looped = wrap_edge_curves(&plain, |id, _| {
            format!("#{id} = SURFACE_CURVE('', #{id}, ({surface}), .CURVE_3D.);")
        });
        assert!(read_step(&looped, &mut Topology::new()).is_err());
    }

    /// `plain` with every PLANE rewritten as a surface of linear extrusion:
    /// a curve along the placement's reference direction, written by `curve`
    /// from its first free id, the location and that direction, swept along
    /// the in-plane direction normal to it.
    fn planes_as_extrusions(
        plain: &str,
        curve: impl Fn(u64, Point3, Vec3) -> (u64, Vec<String>),
    ) -> String {
        let record = |id: &str| {
            plain
                .lines()
                .find(|l| l.starts_with(&format!("{id} =")))
                .unwrap()
                .to_string()
        };
        let coords = |line: &str| {
            let inner = &line[line.rfind('(').unwrap() + 1..line.find(')').unwrap()];
            let v: Vec<f64> = inner
                .split(',')
                .map(|x| x.trim().parse().unwrap())
                .collect();
            (v[0], v[1], v[2])
        };
        let mut next = plain
            .lines()
            .filter_map(|l| l.strip_prefix('#')?.split_once(' ')?.0.parse::<u64>().ok())
            .max()
            .unwrap()
            + 1;
        let mut out = Vec::new();
        let mut extra = Vec::new();
        for line in plain.lines() {
            if !line.contains("= PLANE(") {
                out.push(line.to_string());
                continue;
            }
            let axis = &line[line.rfind('#').unwrap()..line.rfind(')').unwrap()];
            let parts: Vec<String> = record(axis)
                .split('#')
                .skip(2)
                .map(|p| format!("#{}", p.trim_end_matches(|c: char| !c.is_ascii_digit())))
                .collect();
            let (lx, ly, lz) = coords(&record(&parts[0]));
            let (nx, ny, nz) = coords(&record(&parts[1]));
            let (rx, ry, rz) = coords(&record(&parts[2]));
            let normal = Vec3::new(nx, ny, nz);
            let reference = Vec3::new(rx, ry, rz);
            let sweep = normal.cross(reference);
            let (curve_id, mut records) = curve(next, Point3::new(lx, ly, lz), reference);
            next = curve_id + 1;
            let (dir, vec) = (next, next + 1);
            next += 2;
            records.push(format!(
                "#{dir} = DIRECTION('', ({:.17}, {:.17}, {:.17}));",
                sweep.x(),
                sweep.y(),
                sweep.z()
            ));
            records.push(format!("#{vec} = VECTOR('', #{dir}, 1.);"));
            let id = line.split(' ').next().unwrap();
            out.push(format!(
                "{id} = SURFACE_OF_LINEAR_EXTRUSION('', #{curve_id}, #{vec});"
            ));
            extra.extend(records);
        }
        let out = out.join("\n");
        out.replacen(
            "ENDSEC;\nEND-ISO",
            &format!("{}\nENDSEC;\nEND-ISO", extra.join("\n")),
            1,
        )
    }

    /// A LINE through `at` along `along`, written from id `id`: its id and
    /// records.
    fn line_records(id: u64, at: Point3, along: Vec3) -> (u64, Vec<String>) {
        let (point, dir, vec, line) = (id, id + 1, id + 2, id + 3);
        (
            line,
            vec![
                format!(
                    "#{point} = CARTESIAN_POINT('', ({}, {}, {}));",
                    at.x(),
                    at.y(),
                    at.z()
                ),
                format!(
                    "#{dir} = DIRECTION('', ({}, {}, {}));",
                    along.x(),
                    along.y(),
                    along.z()
                ),
                format!("#{vec} = VECTOR('', #{dir}, 1.);"),
                format!("#{line} = LINE('', #{point}, #{vec});"),
            ],
        )
    }

    /// A box whose planes are written as lines swept along the plane (plain,
    /// and as the 3D curve of a curve on surfaces), and as straight B-spline
    /// curves swept the same way, reads back as the box on planes and on
    /// B-spline surfaces.
    #[test]
    fn linear_extrusions_read_as_their_surfaces() {
        let mut topo = Topology::new();
        let block = brepkit_operations::primitives::make_box(&mut topo, 2.0, 3.0, 4.0).unwrap();
        let plain = writer::write_step(&topo, &[block]).unwrap();

        let lines = planes_as_extrusions(&plain, line_records);
        let wrapped = planes_as_extrusions(&plain, |id, at, along| {
            let (line, mut records) = line_records(id, at, along);
            let wrap = line + 1;
            records.push(format!(
                "#{wrap} = SURFACE_CURVE('', #{line}, (), .CURVE_3D.);"
            ));
            (wrap, records)
        });
        let splines = planes_as_extrusions(&plain, |id, at, along| {
            let (p0, p1, curve) = (id, id + 1, id + 2);
            let (a, b) = (at + along * -10.0, at + along * 10.0);
            (
                curve,
                vec![
                    format!(
                        "#{p0} = CARTESIAN_POINT('', ({}, {}, {}));",
                        a.x(),
                        a.y(),
                        a.z()
                    ),
                    format!(
                        "#{p1} = CARTESIAN_POINT('', ({}, {}, {}));",
                        b.x(),
                        b.y(),
                        b.z()
                    ),
                    format!(
                        "#{curve} = B_SPLINE_CURVE_WITH_KNOTS('', 1, (#{p0}, #{p1}), \
                         .POLYLINE_FORM., .F., .F., (2, 2), (0., 1.), .UNSPECIFIED.);"
                    ),
                ],
            )
        });
        for (step, surface) in [(lines, "plane"), (wrapped, "plane"), (splines, "nurbs")] {
            assert!(step.contains("SURFACE_OF_LINEAR_EXTRUSION") && !step.contains("= PLANE("));
            let mut read = Topology::new();
            let solids = read_step(&step, &mut read).unwrap();
            assert_eq!(solids.len(), 1);
            let faces = brepkit_topology::explorer::solid_faces(&read, solids[0]).unwrap();
            assert_eq!(faces.len(), 6);
            for face in faces {
                assert_eq!(read.face(face).unwrap().surface().type_tag(), surface);
            }
            let report = brepkit_operations::validate::validate_solid(&read, solids[0]).unwrap();
            assert!(report.is_valid(), "{surface}: {report:?}");
            let volume =
                brepkit_operations::measure::solid_volume(&read, solids[0], 0.001).unwrap();
            assert!((volume - 24.0).abs() < 1e-6 * 24.0, "{volume}");
        }
    }

    /// A planar face written with plain FACE_BOUNDs, its hole first (as some
    /// writers write a drilled plate), reads back with the rim as the outer
    /// loop: the face is the plate, not the hole's disc.
    #[test]
    fn hole_first_face_bounds_read_rim_as_outer() {
        use brepkit_math::mat::Mat4;
        use brepkit_operations::boolean::{BooleanOp, boolean};

        let mut topo = Topology::new();
        let plate = brepkit_operations::primitives::make_box(&mut topo, 10.0, 10.0, 2.0).unwrap();
        let pin = brepkit_operations::primitives::make_cylinder(&mut topo, 1.0, 4.0).unwrap();
        brepkit_operations::transform::transform_solid(
            &mut topo,
            pin,
            &Mat4::translation(3.0, 4.0, -1.0),
        )
        .unwrap();
        let drilled = boolean(&mut topo, BooleanOp::Cut, plate, pin).unwrap();
        let written = writer::write_step(&topo, &[drilled]).unwrap();

        let mut swapped = 0;
        let step: String = written
            .replace("FACE_OUTER_BOUND", "FACE_BOUND")
            .lines()
            .map(|line| {
                let Some((head, rest)) = line.split_once("ADVANCED_FACE('', (") else {
                    return line.to_string();
                };
                let (bounds, tail) = rest.split_once(')').unwrap();
                let mut bounds: Vec<&str> = bounds.split(", ").collect();
                if bounds.len() > 1 {
                    bounds.reverse();
                    swapped += 1;
                }
                format!("{head}ADVANCED_FACE('', ({}){tail}", bounds.join(", "))
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert_eq!(swapped, 2, "the plate's two faces carry the hole");

        let mut read = Topology::new();
        let solids = read_step(&step, &mut read).unwrap();
        assert_eq!(solids.len(), 1);
        let report = brepkit_operations::validate::validate_solid(&read, solids[0]).unwrap();
        assert!(report.is_valid(), "{report:?}");
        for face in brepkit_topology::explorer::solid_faces(&read, solids[0]).unwrap() {
            let area = brepkit_operations::measure::face_area(&read, face, 0.001).unwrap();
            assert!(area > 0.0, "a face of negative area: its loops are swapped");
        }
        let volume = brepkit_operations::measure::solid_volume(&read, solids[0], 0.001).unwrap();
        let expected = 2.0f64.madd(-std::f64::consts::PI, 200.0);
        assert!(
            (volume - expected).abs() < 1e-3 * expected,
            "{volume} vs {expected}"
        );
    }

    /// A triangle whose third side is a B-spline that runs on 2 past its
    /// start vertex and passes 4e-3 from it (a writer's tolerance), written
    /// in millimetres or, with `metres`, in metres.
    fn off_curve_triangle(metres: bool) -> String {
        let scale = if metres { 1e-3 } else { 1.0 };
        let at = |x: f64, y: f64| format!("({:?},{:?},0.)", x * scale, y * scale);
        let unit = if metres {
            concat!(
                "#30=( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT($,.METRE.) );\n",
                "#31=( GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNIT_ASSIGNED_CONTEXT((#30)) ",
                "REPRESENTATION_CONTEXT('','') );\n",
            )
        } else {
            ""
        };
        format!(
            "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('t'),'2;1');\nFILE_NAME('t','',(''),(''),'','','');\nFILE_SCHEMA(('AUTOMOTIVE_DESIGN'));\nENDSEC;\nDATA;\n\
#1=CARTESIAN_POINT('',{});\n\
#2=CARTESIAN_POINT('',{});\n\
#3=CARTESIAN_POINT('',{});\n\
#4=VERTEX_POINT('',#1);\n#5=VERTEX_POINT('',#2);\n#6=VERTEX_POINT('',#3);\n\
#7=DIRECTION('',(1.,0.,0.));\n#8=VECTOR('',#7,1.);\n#9=LINE('',#1,#8);\n\
#10=EDGE_CURVE('',#4,#5,#9,.T.);\n\
#11=DIRECTION('',(-0.9781488097,0.9998792254,0.));\n#12=VECTOR('',#11,1.);\n#13=LINE('',#2,#12);\n\
#14=EDGE_CURVE('',#5,#6,#13,.T.);\n\
#15=CARTESIAN_POINT('',{});\n#16=CARTESIAN_POINT('',{});\n\
#17=B_SPLINE_CURVE_WITH_KNOTS('',2,(#15,#16,#1),.UNSPECIFIED.,.F.,.F.,(3,3),(0.,1.),.UNSPECIFIED.);\n\
#18=EDGE_CURVE('',#6,#4,#17,.T.);\n\
#19=ORIENTED_EDGE('',*,*,#10,.T.);\n#20=ORIENTED_EDGE('',*,*,#14,.T.);\n#21=ORIENTED_EDGE('',*,*,#18,.T.);\n\
#22=EDGE_LOOP('',(#19,#20,#21));\n#23=FACE_OUTER_BOUND('',#22,.T.);\n\
#24=DIRECTION('',(0.,0.,1.));\n#25=AXIS2_PLACEMENT_3D('',#1,#24,#7);\n#26=PLANE('',#25);\n\
#27=ADVANCED_FACE('',(#23),#26,.T.);\n#28=OPEN_SHELL('',(#27));\n\
#29=SHELL_BASED_SURFACE_MODEL('',(#28));\n{unit}ENDSEC;\nEND-ISO-10303-21;\n",
            at(0.0, 0.0),
            at(10.0, 0.0),
            at(-0.743_857_472_898_142_1, 9.998_792_253_793_04),
            at(0.0, 12.0),
            at(-3.0, 5.0),
        )
    }

    /// The triangle's spline edge, read from `step`: the edge and its gap
    /// in millimetres, the distance from its start vertex to the spline the
    /// file gives.
    fn spline_side(topo: &mut Topology, step: &str) -> (brepkit_topology::edge::EdgeId, f64) {
        let solids = read_step(step, topo).unwrap();
        assert_eq!(solids.len(), 1);
        let spline = brepkit_topology::explorer::solid_edges(topo, solids[0])
            .unwrap()
            .into_iter()
            .find(|&e| matches!(topo.edge(e).unwrap().curve(), EdgeCurve::NurbsCurve(_)))
            .unwrap();
        let written = brepkit_math::nurbs::NurbsCurve::new(
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![
                Point3::new(0.0, 12.0, 0.0),
                Point3::new(-3.0, 5.0, 0.0),
                Point3::new(0.0, 0.0, 0.0),
            ],
            vec![1.0; 3],
        )
        .unwrap();
        let start = topo
            .vertex(topo.edge(spline).unwrap().start())
            .unwrap()
            .point();
        let gap = brepkit_math::nurbs::projection::project_point_to_curve(&written, start, 1e-12)
            .unwrap()
            .distance;
        (spline, gap)
    }

    /// The triangle, in millimetres and in metres: the spline edge reads its
    /// curve cut at its start vertex and run onto it, so both vertices lie
    /// on it and it spans vertex to vertex; it spanned the whole curve, its
    /// start 2 units off. In metres the gap is 4e-6 of the file's unit, under
    /// the weld band in millimetres, which it is past once scaled. The start
    /// vertex keeps the gap as its tolerance, in millimetres.
    #[test]
    fn a_spline_edge_whose_vertex_lies_off_its_curve_reads_cut_at_it() {
        for metres in [false, true] {
            let mut topo = Topology::new();
            let (spline, gap) = spline_side(&mut topo, &off_curve_triangle(metres));
            assert!(gap > 3e-3 && gap < 5e-3, "metres {metres}: gap {gap:e}");
            let edge = topo.edge(spline).unwrap();
            let start = topo.vertex(edge.start()).unwrap();
            for v in [edge.start(), edge.end()] {
                let issues =
                    brepkit_check::validate::check_vertex_on_curve(&topo, v, spline, 1e-5).unwrap();
                assert!(issues.is_empty(), "metres {metres}: {issues:?}");
            }
            let origin = Point3::new(0.0, 0.0, 0.0);
            let (t0, t1) = edge.curve().domain_with_endpoints(start.point(), origin);
            let first = edge
                .curve()
                .evaluate_with_endpoints(t0, start.point(), origin);
            let last = edge
                .curve()
                .evaluate_with_endpoints(t1, start.point(), origin);
            assert!(
                (first - start.point()).length() < 1e-9,
                "metres {metres}: {first:?}"
            );
            assert!((last - origin).length() < 1e-9, "metres {metres}: {last:?}");
            let tolerance = start.tolerance();
            assert!(
                tolerance >= gap && tolerance <= gap * (1.0 + 1e-5) + 2e-7,
                "metres {metres}: tolerance {tolerance:e}, gap {gap:e}"
            );
        }
    }

    /// A rod drilled across, written with every loop a plain FACE_BOUND and
    /// each face's holes first: the rod's wall takes the loop that runs its
    /// seam both ways as its outline. Read with a hole as the outline, the
    /// wall bounded the holes' outside and its area read negative.
    #[test]
    fn a_drilled_rods_wall_written_hole_first_reads_its_seamed_loop_as_outer() {
        use brepkit_math::mat::Mat4;
        use brepkit_operations::boolean::{BooleanOp, boolean};

        let mut topo = Topology::new();
        let rod = brepkit_operations::primitives::make_cylinder(&mut topo, 3.0, 10.0).unwrap();
        let pin = brepkit_operations::primitives::make_cylinder(&mut topo, 1.0, 10.0).unwrap();
        brepkit_operations::transform::transform_solid(
            &mut topo,
            pin,
            &(Mat4::translation(-5.0, 0.0, 5.0) * Mat4::rotation_y(std::f64::consts::FRAC_PI_2)),
        )
        .unwrap();
        let drilled = boolean(&mut topo, BooleanOp::Cut, rod, pin).unwrap();
        let written = writer::write_step(&topo, &[drilled]).unwrap();

        let mut swapped = 0;
        let step: String = written
            .replace("FACE_OUTER_BOUND", "FACE_BOUND")
            .lines()
            .map(|line| {
                let Some((head, rest)) = line.split_once("ADVANCED_FACE('', (") else {
                    return line.to_string();
                };
                let (bounds, tail) = rest.split_once(')').unwrap();
                let mut bounds: Vec<&str> = bounds.split(", ").collect();
                if bounds.len() > 1 {
                    bounds.reverse();
                    swapped += 1;
                }
                format!("{head}ADVANCED_FACE('', ({}){tail}", bounds.join(", "))
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert_eq!(swapped, 1, "the rod's wall carries the holes");

        let mut plain = Topology::new();
        let as_written = read_step(&written, &mut plain).unwrap();
        let expected =
            brepkit_operations::measure::solid_volume(&plain, as_written[0], 0.001).unwrap();

        let mut read = Topology::new();
        let solids = read_step(&step, &mut read).unwrap();
        assert_eq!(solids.len(), 1);
        let report = brepkit_operations::validate::validate_solid(&read, solids[0]).unwrap();
        assert!(report.is_valid(), "{report:?}");
        for face in brepkit_topology::explorer::solid_faces(&read, solids[0]).unwrap() {
            let area = brepkit_operations::measure::face_area(&read, face, 0.001).unwrap();
            assert!(area > 0.0, "a face of negative area: its loops are swapped");
        }
        let volume = brepkit_operations::measure::solid_volume(&read, solids[0], 0.001).unwrap();
        assert!(
            (volume - expected).abs() < 1e-6 * expected,
            "{volume} vs {expected}"
        );
    }

    /// A thin washer's face written hole first, the hole (radius 9.95) as two
    /// half circles and the rim (radius 10) as one: the rim is its outer
    /// loop. Sampled the same number of times per edge, the hole's outline
    /// outmeasures the rim's.
    #[test]
    fn a_thin_washer_split_unevenly_reads_its_rim_as_outer() {
        let step = "ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n\
            #1 = MANIFOLD_SOLID_BREP('',#2);\n\
            #2 = CLOSED_SHELL('',(#3));\n\
            #3 = ADVANCED_FACE('',(#4,#5),#20,.T.);\n\
            #4 = FACE_BOUND('',#6,.T.);\n\
            #5 = FACE_BOUND('',#7,.T.);\n\
            #6 = EDGE_LOOP('',(#8,#9));\n\
            #7 = EDGE_LOOP('',(#10));\n\
            #8 = ORIENTED_EDGE('',*,*,#11,.F.);\n\
            #9 = ORIENTED_EDGE('',*,*,#12,.F.);\n\
            #10 = ORIENTED_EDGE('',*,*,#13,.T.);\n\
            #11 = EDGE_CURVE('',#14,#15,#30,.T.);\n\
            #12 = EDGE_CURVE('',#15,#14,#30,.T.);\n\
            #13 = EDGE_CURVE('',#16,#16,#31,.T.);\n\
            #14 = VERTEX_POINT('',#40);\n\
            #15 = VERTEX_POINT('',#41);\n\
            #16 = VERTEX_POINT('',#42);\n\
            #20 = PLANE('',#21);\n\
            #21 = AXIS2_PLACEMENT_3D('',#43,#44,#45);\n\
            #30 = CIRCLE('',#21,9.95);\n\
            #31 = CIRCLE('',#21,10.);\n\
            #40 = CARTESIAN_POINT('',(9.95,0.,0.));\n\
            #41 = CARTESIAN_POINT('',(-9.95,0.,0.));\n\
            #42 = CARTESIAN_POINT('',(10.,0.,0.));\n\
            #43 = CARTESIAN_POINT('',(0.,0.,0.));\n\
            #44 = DIRECTION('',(0.,0.,1.));\n\
            #45 = DIRECTION('',(1.,0.,0.));\n\
            ENDSEC;\nEND-ISO-10303-21;\n";
        let mut topo = Topology::new();
        let solids = read_step(step, &mut topo).unwrap();
        let faces = brepkit_topology::explorer::solid_faces(&topo, solids[0]).unwrap();
        assert_eq!(faces.len(), 1);
        let face = topo.face(faces[0]).unwrap();
        let outer = topo.wire(face.outer_wire()).unwrap();
        assert_eq!(outer.edges().len(), 1, "the rim, one circle");
        assert_eq!(face.inner_wires().len(), 1);
        let hole = topo.wire(face.inner_wires()[0]).unwrap();
        assert_eq!(hole.edges().len(), 2, "the hole, two half circles");
    }

    /// The span along a sweep that a face's edge reaches covers the whole
    /// edge: a cubic whose height peaks between its ends, away from evenly
    /// spaced samples, and an arc whose peak lies inside it.
    #[test]
    fn edge_height_spans_cover_the_whole_edge() {
        let up = Vec3::new(0.0, 0.0, 1.0);
        let at = |x: f64, z: f64| Point3::new(x, 0.0, z);
        let cubic = brepkit_math::nurbs::NurbsCurve::new(
            3,
            vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            vec![at(0.0, 0.0), at(1.0, 0.0), at(2.0, 100.0), at(3.0, 0.0)],
            vec![1.0; 4],
        )
        .unwrap();
        // The curve's height 300 t^2 (1 - t) peaks at 400/9 at t = 2/3.
        let (lo, hi) = edge_height_span(
            &EdgeCurve::NurbsCurve(cubic),
            at(0.0, 0.0),
            at(3.0, 0.0),
            up,
        );
        assert!(lo <= 0.0 && hi >= 400.0 / 9.0, "{lo} {hi}");

        let circle = brepkit_math::curves::Circle3D::new_with_ref(
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, -1.0, 0.0),
            1.0,
            up,
        )
        .unwrap();
        let quarter = std::f64::consts::FRAC_PI_4;
        let (start, end) = (circle.evaluate(-quarter), circle.evaluate(quarter));
        let (lo, hi) = edge_height_span(&EdgeCurve::Circle(circle), start, end, up);
        assert!((hi - 1.0).abs() < 1e-12, "{hi}");
        assert!((lo - quarter.cos()).abs() < 1e-12, "{lo}");
    }

    /// The largest distance from a cone face's boundary to its surface, read
    /// back: a misplaced cone leaves its boundary circles off the surface.
    fn cone_boundary_gap(step: &str) -> f64 {
        let mut read = Topology::new();
        let solids = read_step(step, &mut read).unwrap();
        let mut gap = 0.0_f64;
        for face in brepkit_topology::explorer::solid_faces(&read, solids[0]).unwrap() {
            let face = read.face(face).unwrap();
            if !matches!(face.surface(), FaceSurface::Cone(_)) {
                continue;
            }
            for oe in read.wire(face.outer_wire()).unwrap().edges() {
                let edge = read.edge(oe.edge()).unwrap();
                let (a, b) = (
                    read.vertex(edge.start()).unwrap().point(),
                    read.vertex(edge.end()).unwrap().point(),
                );
                let (t0, t1) = if edge.start() == edge.end() {
                    (0.0, std::f64::consts::TAU)
                } else {
                    edge.curve().domain_with_endpoints(a, b)
                };
                for k in 0..=8 {
                    let p = edge.curve().evaluate_with_endpoints(
                        (t1 - t0).madd(f64::from(k) / 8.0, t0),
                        a,
                        b,
                    );
                    let (u, v) = face.surface().project_point(p).unwrap();
                    gap = gap.max((face.surface().evaluate(u, v).unwrap() - p).length());
                }
            }
        }
        gap
    }

    /// A frustum's cone written by brepkit, with the cone record rewritten by
    /// `cone` from the record's id, the cone's apex and unit axis, its
    /// placement's reference id, and its semi-angle.
    fn frustum_with_cone(
        cone: impl Fn(&str, Point3, Vec3, &str, f64, &mut u64) -> Vec<String>,
    ) -> (f64, String) {
        let mut topo = Topology::new();
        let frustum = brepkit_operations::primitives::make_cone(&mut topo, 2.0, 1.0, 3.0).unwrap();
        let volume = brepkit_operations::measure::solid_volume(&topo, frustum, 0.001).unwrap();
        let plain = writer::write_step(&topo, &[frustum]).unwrap();
        let record = |id: &str| {
            plain
                .lines()
                .find(|l| l.starts_with(&format!("{id} =")))
                .unwrap()
                .to_string()
        };
        let refs = |line: &str| -> Vec<String> {
            line.split('#')
                .skip(2)
                .map(|p| {
                    let digits: String = p.chars().take_while(char::is_ascii_digit).collect();
                    format!("#{digits}")
                })
                .collect()
        };
        let coords = |line: &str| {
            let inner = &line[line.rfind('(').unwrap() + 1..line.find(')').unwrap()];
            let v: Vec<f64> = inner
                .split(',')
                .map(|x| x.trim().parse().unwrap())
                .collect();
            Vec3::new(v[0], v[1], v[2])
        };
        let mut next = plain
            .lines()
            .filter_map(|l| l.strip_prefix('#')?.split_once(' ')?.0.parse::<u64>().ok())
            .max()
            .unwrap()
            + 1;
        let mut out = Vec::new();
        let mut extra = Vec::new();
        for line in plain.lines() {
            if !line.contains("= CONICAL_SURFACE(") {
                out.push(line.to_string());
                continue;
            }
            let id = line.split(' ').next().unwrap();
            let placement = &refs(line)[0];
            let parts = refs(&record(placement));
            let at = coords(&record(&parts[0]));
            let axis = coords(&record(&parts[1]));
            let numbers: Vec<f64> = line[..line.rfind(')').unwrap()]
                .split(',')
                .skip(2)
                .map(|x| x.trim().parse().unwrap())
                .collect();
            let (radius, semi) = (numbers[0], numbers[1]);
            let apex = Point3::new(at.x(), at.y(), at.z()) - axis * (radius / semi.tan());
            let rewritten = cone(id, apex, axis, &parts[2], semi, &mut next);
            out.push(rewritten[0].clone());
            extra.extend(rewritten[1..].iter().cloned());
        }
        let step = out.join("\n").replacen(
            "ENDSEC;\nEND-ISO",
            &format!("{}\nENDSEC;\nEND-ISO", extra.join("\n")),
            1,
        );
        (volume, step)
    }

    /// A cone placed where its radius is 1.5, with its semi-angle from the
    /// axis: along a unit axis, along an axis of length 2, and along the
    /// reversed axis with a negative semi-angle, which opens the cone the
    /// other way.
    #[test]
    fn cones_read_from_their_placement_radius() {
        for (scale, sign) in [(1.0, 1.0), (2.0, 1.0), (1.0, -1.0)] {
            let (volume, step) = frustum_with_cone(|id, apex, axis, ref_ref, semi, next| {
                let (point, direction, placement) = (*next, *next + 1, *next + 2);
                *next += 3;
                let at = apex + axis * (1.5 / semi.tan());
                let written = axis * (scale * sign);
                let written_semi = sign * semi;
                vec![
                    format!("{id} = CONICAL_SURFACE('', #{placement}, 1.5, {written_semi:.17});"),
                    format!(
                        "#{point} = CARTESIAN_POINT('', ({}, {}, {}));",
                        at.x(),
                        at.y(),
                        at.z()
                    ),
                    format!(
                        "#{direction} = DIRECTION('', ({}, {}, {}));",
                        written.x(),
                        written.y(),
                        written.z()
                    ),
                    format!(
                        "#{placement} = AXIS2_PLACEMENT_3D('', #{point}, #{direction}, {ref_ref});"
                    ),
                ]
            });
            let mut read = Topology::new();
            let solids = read_step(&step, &mut read).unwrap();
            let got = brepkit_operations::measure::solid_volume(&read, solids[0], 0.001).unwrap();
            assert!(
                (got - volume).abs() < 1e-6 * volume,
                "axis x{scale}, sign {sign}: {got} against {volume}"
            );
            assert!(
                cone_boundary_gap(&step) < 1e-9,
                "axis x{scale}, sign {sign}"
            );
        }
    }

    /// A frustum's cone written by brepkit reads back on its boundary.
    #[test]
    fn brepkit_cones_round_trip() {
        let mut topo = Topology::new();
        let frustum = brepkit_operations::primitives::make_cone(&mut topo, 2.0, 1.0, 3.0).unwrap();
        let volume = brepkit_operations::measure::solid_volume(&topo, frustum, 0.001).unwrap();
        let step = writer::write_step(&topo, &[frustum]).unwrap();
        let mut read = Topology::new();
        let solids = read_step(&step, &mut read).unwrap();
        let got = brepkit_operations::measure::solid_volume(&read, solids[0], 0.001).unwrap();
        assert!(
            (got - volume).abs() < 1e-6 * volume,
            "{got} against {volume}"
        );
        assert!(cone_boundary_gap(&step) < 1e-9);
    }

    /// An earlier brepkit export placed a cone at its apex with its angle
    /// from the plane across its axis and has no cone marker; it still reads
    /// as written.
    #[test]
    fn earlier_brepkit_cones_read_as_written() {
        let (volume, current) = frustum_with_cone(|id, apex, axis, ref_ref, semi, next| {
            let (point, direction, placement) = (*next, *next + 1, *next + 2);
            *next += 3;
            vec![
                format!(
                    "{id} = CONICAL_SURFACE('', #{placement}, 0.0E0, {:.15E});",
                    std::f64::consts::FRAC_PI_2 - semi
                ),
                format!(
                    "#{point} = CARTESIAN_POINT('', ({}, {}, {}));",
                    apex.x(),
                    apex.y(),
                    apex.z()
                ),
                format!(
                    "#{direction} = DIRECTION('', ({}, {}, {}));",
                    axis.x(),
                    axis.y(),
                    axis.z()
                ),
                format!(
                    "#{placement} = AXIS2_PLACEMENT_3D('', #{point}, #{direction}, {ref_ref});"
                ),
            ]
        });
        let legacy = current.replace(&format!(", '{}'", super::super::ISO_CONE_ANGLES), "");
        assert!(!legacy.contains(super::super::ISO_CONE_ANGLES));
        let mut read = Topology::new();
        let solids = read_step(&legacy, &mut read).unwrap();
        let got = brepkit_operations::measure::solid_volume(&read, solids[0], 0.001).unwrap();
        assert!(
            (got - volume).abs() < 1e-6 * volume,
            "{got} against {volume}"
        );
        assert!(cone_boundary_gap(&legacy) < 1e-9);
    }

    #[test]
    fn complex_surface_components_are_not_substrings_or_quoted_names() {
        let components = composite_components(
            "REPRESENTATION_ITEM('B_SPLINE_SURFACE(99), don''t parse') \
            RATIONAL_B_SPLINE_SURFACE (((1.,2.),(3.,4.))) \
            B_SPLINE_SURFACE (1,1,((#1,#2),(#3,#4)),.UNSPECIFIED.,.F.,.F.,.F.))",
        )
        .unwrap();
        assert_eq!(components.len(), 3);
        assert_eq!(components[2].0, "B_SPLINE_SURFACE");
        assert_eq!(
            parse_rational_weight_grid(components[1].1, 2, 2).unwrap(),
            vec![vec![1.0, 2.0], vec![3.0, 4.0]]
        );
        assert!(composite_components("B_SPLINE_SURFACE() B_SPLINE_SURFACE())").is_none());
        assert!(composite_components("B_SPLINE_SURFACE((1,2)").is_none());
    }

    #[test]
    fn malformed_rational_surface_weights_are_refused() {
        // All examples must fail, not flatten/reshape or silently become ones.
        for attrs in [
            "",
            "((1.,2.),(3.))",
            "((1.),(2.,3.,4.))",
            "((1.,2.),(3.,4.),(5.,6.))",
            "((1.,2.),(3.,4.,5.))",
            "((1.,2.),(3.,4.)),42",
            "((1.,2.),(3.,4.),)",
            "((1.,2.),(3.,NaN))",
            "((1.,2.),(3.,inf))",
            "((1.,2.),(3.,0.))",
            "((1.,2.),(3.,-1.))",
            "((1.,2.),(3.,bad))",
            "((1.,2.),(3.,4.,bad))",
        ] {
            assert!(parse_rational_weight_grid(attrs, 2, 2).is_none(), "{attrs}");
        }
        // Verify the production surface builder propagates the refusal.
        let data = "DATA; #1=CARTESIAN_POINT('',(0.,0.,0.));
            #2=(BOUNDED_SURFACE() B_SPLINE_SURFACE(1,1,((#1,#1),(#1,#1)),.UNSPECIFIED.,.F.,.F.,.F.)
            B_SPLINE_SURFACE_WITH_KNOTS((2,2),(2,2),(0.,1.),(0.,1.),.UNSPECIFIED.)
            GEOMETRIC_REPRESENTATION_ITEM() RATIONAL_B_SPLINE_SURFACE(((1.,1.),(1.)))
            REPRESENTATION_ITEM('') SURFACE()); ENDSEC;";
        let entities = parse_step_entities(data).unwrap();
        let mut topo = Topology::new();
        let result = StepBuilder::new(&mut topo, &entities, false).build_surface(2);
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("invalid weight grid")
        );
    }

    #[test]
    fn roundtrip_unit_cube() {
        let mut write_topo = Topology::new();
        let solid = make_unit_cube_non_manifold(&mut write_topo);

        let step_str = writer::write_step(&write_topo, &[solid]).unwrap();

        let mut read_topo = Topology::new();
        let solids = read_step(&step_str, &mut read_topo).unwrap();

        assert_eq!(solids.len(), 1);

        let read_solid = read_topo.solid(solids[0]).unwrap();
        let shell = read_topo.shell(read_solid.outer_shell()).unwrap();
        assert_eq!(shell.faces().len(), 6);
    }

    #[test]
    fn roundtrip_box_primitive() {
        let mut write_topo = Topology::new();
        let solid =
            brepkit_operations::primitives::make_box(&mut write_topo, 2.0, 3.0, 4.0).unwrap();

        let step_str = writer::write_step(&write_topo, &[solid]).unwrap();

        let mut read_topo = Topology::new();
        let solids = read_step(&step_str, &mut read_topo).unwrap();

        assert_eq!(solids.len(), 1);
        let read_solid = read_topo.solid(solids[0]).unwrap();
        let shell = read_topo.shell(read_solid.outer_shell()).unwrap();
        assert_eq!(shell.faces().len(), 6);
    }

    #[test]
    fn roundtrip_multiple_solids() {
        let mut write_topo = Topology::new();
        let s1 = brepkit_operations::primitives::make_box(&mut write_topo, 1.0, 1.0, 1.0).unwrap();
        let s2 = make_unit_cube_non_manifold(&mut write_topo);

        let step_str = writer::write_step(&write_topo, &[s1, s2]).unwrap();

        let mut read_topo = Topology::new();
        let solids = read_step(&step_str, &mut read_topo).unwrap();

        assert_eq!(solids.len(), 2);
    }

    #[test]
    fn roundtrip_faces_have_wires() {
        let mut write_topo = Topology::new();
        let solid = make_unit_cube_non_manifold(&mut write_topo);

        let step_str = writer::write_step(&write_topo, &[solid]).unwrap();

        let mut read_topo = Topology::new();
        let solids = read_step(&step_str, &mut read_topo).unwrap();

        let read_solid = read_topo.solid(solids[0]).unwrap();
        let shell = read_topo.shell(read_solid.outer_shell()).unwrap();

        for &face_id in shell.faces() {
            let face = read_topo.face(face_id).unwrap();
            let wire = read_topo.wire(face.outer_wire()).unwrap();
            assert_eq!(wire.edges().len(), 4, "cube face should have 4 edges");
        }
    }

    #[test]
    fn roundtrip_faces_are_planar() {
        let mut write_topo = Topology::new();
        let solid = make_unit_cube_non_manifold(&mut write_topo);

        let step_str = writer::write_step(&write_topo, &[solid]).unwrap();

        let mut read_topo = Topology::new();
        let solids = read_step(&step_str, &mut read_topo).unwrap();

        let read_solid = read_topo.solid(solids[0]).unwrap();
        let shell = read_topo.shell(read_solid.outer_shell()).unwrap();

        for &face_id in shell.faces() {
            let face = read_topo.face(face_id).unwrap();
            assert!(matches!(face.surface(), FaceSurface::Plane { .. }));
        }
    }

    #[test]
    fn empty_input_error() {
        let mut topo = Topology::new();
        let result = read_step("", &mut topo);
        assert!(result.is_err());
    }

    /// A box whose planes are written facing in, each face turned against its
    /// plane (as some writers write the far sides of a part), reads as brepkit
    /// builds a box: every plane facing out, no face reversed, each outer loop
    /// counterclockwise about its plane. The boolean engine reads a planar
    /// face's orientation from its loop, so a reversed plane read as inward.
    #[test]
    fn planes_written_facing_in_read_facing_out() {
        let mut topo = Topology::new();
        let block = brepkit_operations::primitives::make_box(&mut topo, 2.0, 3.0, 4.0).unwrap();
        let plain = writer::write_step(&topo, &[block]).unwrap();

        let record = |id: &str| {
            plain
                .lines()
                .find(|l| l.starts_with(&format!("{id} =")))
                .unwrap()
                .to_string()
        };
        let mut next = plain
            .lines()
            .filter_map(|l| l.strip_prefix('#')?.split_once(' ')?.0.parse::<u64>().ok())
            .max()
            .unwrap()
            + 1;
        let mut extra = Vec::new();
        let mut planes = Vec::new();
        let mut out: Vec<String> = Vec::new();
        for line in plain.lines() {
            if !line.contains("= PLANE(") {
                out.push(line.to_string());
                continue;
            }
            // the plane's placement, its normal turned round
            let id = line.split_once(' ').unwrap().0.to_string();
            let axis = &line[line.rfind('#').unwrap()..line.rfind(')').unwrap()];
            let refs: Vec<String> = record(axis)
                .split('#')
                .skip(2)
                .map(|p| format!("#{}", p.trim_end_matches(|c: char| !c.is_ascii_digit())))
                .collect();
            let normal = record(&refs[1]);
            let inner = &normal[normal.rfind('(').unwrap() + 1..normal.find(')').unwrap()];
            let flipped: Vec<String> = inner
                .split(',')
                .map(|x| format!("{:?}", -x.trim().parse::<f64>().unwrap()))
                .collect();
            let (dir, place) = (next, next + 1);
            next += 2;
            extra.push(format!("#{dir} = DIRECTION('', ({}));", flipped.join(", ")));
            extra.push(format!(
                "#{place} = AXIS2_PLACEMENT_3D('', {}, #{dir}, {});",
                refs[0], refs[2]
            ));
            out.push(format!("{id} = PLANE('', #{place});"));
            planes.push(id);
        }
        assert_eq!(planes.len(), 6);
        let step = out
            .into_iter()
            .map(|line| {
                if line.contains("ADVANCED_FACE")
                    && planes.iter().any(|p| line.contains(&format!("{p}, .T.)")))
                {
                    line.replace(".T.)", ".F.)")
                } else {
                    line
                }
            })
            .collect::<Vec<_>>()
            .join("\n")
            .replace(
                "ENDSEC;\nEND-ISO",
                &format!("{}\nENDSEC;\nEND-ISO", extra.join("\n")),
            );
        assert_eq!(
            step.lines()
                .filter(|l| l.contains("ADVANCED_FACE") && l.ends_with(".F.);"))
                .count(),
            6,
            "every face turned"
        );

        let mut read = Topology::new();
        let solids = read_step(&step, &mut read).unwrap();
        let centre = Point3::new(1.0, 1.5, 2.0);
        for fid in brepkit_topology::explorer::solid_faces(&read, solids[0]).unwrap() {
            let face = read.face(fid).unwrap();
            let &FaceSurface::Plane { normal, d } = face.surface() else {
                unreachable!("a box face is a plane");
            };
            assert!(!face.is_reversed());
            let c = Vec3::new(centre.x(), centre.y(), centre.z());
            assert!(normal.dot(c) < d, "plane {normal:?} faces in");
            let pts: Vec<Point3> = read
                .wire(face.outer_wire())
                .unwrap()
                .edges()
                .iter()
                .map(|oe| {
                    let e = read.edge(oe.edge()).unwrap();
                    read.vertex(oe.oriented_start(e)).unwrap().point()
                })
                .collect();
            let mut wound = Vec3::new(0.0, 0.0, 0.0);
            for (i, p) in pts.iter().enumerate() {
                let q = pts[(i + 1) % pts.len()];
                wound += (*p - centre).cross(q - centre);
            }
            assert!(
                wound.dot(normal) > 0.0,
                "loop winds clockwise about {normal:?}"
            );
        }
        let report = brepkit_operations::validate::validate_solid(&read, solids[0]).unwrap();
        assert!(report.is_valid(), "{report:?}");
        let volume = brepkit_operations::measure::solid_volume(&read, solids[0], 0.001).unwrap();
        assert!((volume - 24.0).abs() < 1e-6 * 24.0, "{volume}");
    }

    /// A ball written as one spherical face bounded by a VERTEX_LOOP (as
    /// some writers write one) reads as a closed solid of two hemispheres,
    /// which fuses with a box on the exact path.
    #[test]
    fn vertex_loop_sphere_reads_as_hemispheres() {
        let step = "ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n\
            #1 = MANIFOLD_SOLID_BREP('',#2);\n\
            #2 = CLOSED_SHELL('',(#3));\n\
            #3 = ADVANCED_FACE('',(#4),#8,.T.);\n\
            #4 = FACE_BOUND('',#5,.T.);\n\
            #5 = VERTEX_LOOP('',#6);\n\
            #6 = VERTEX_POINT('',#7);\n\
            #7 = CARTESIAN_POINT('',(-1.,2.,3.));\n\
            #8 = SPHERICAL_SURFACE('',#9,2.);\n\
            #9 = AXIS2_PLACEMENT_3D('',#10,#11,#12);\n\
            #10 = CARTESIAN_POINT('',(1.,2.,3.));\n\
            #11 = DIRECTION('',(1.,0.,0.));\n\
            #12 = DIRECTION('',(0.,1.,0.));\n\
            ENDSEC;\nEND-ISO-10303-21;\n";
        let mut topo = Topology::new();
        let solids = read_step(step, &mut topo).unwrap();
        assert_eq!(solids.len(), 1);
        let faces = brepkit_topology::explorer::solid_faces(&topo, solids[0]).unwrap();
        assert_eq!(faces.len(), 2);
        let report = brepkit_operations::validate::validate_solid(&topo, solids[0]).unwrap();
        assert!(report.is_valid(), "{report:?}");
        let ball = 4.0 / 3.0 * std::f64::consts::PI * 8.0;
        let volume = brepkit_operations::measure::solid_volume(&topo, solids[0], 0.001).unwrap();
        assert!((volume - ball).abs() < 1e-3 * ball, "{volume} vs {ball}");

        let block = brepkit_operations::primitives::make_box(&mut topo, 2.0, 4.0, 6.0).unwrap();
        let fused = brepkit_algo::gfa::boolean(
            &mut topo,
            brepkit_algo::bop::BooleanOp::Fuse,
            solids[0],
            block,
        )
        .unwrap();
        let report = brepkit_operations::validate::validate_solid(&topo, fused).unwrap();
        assert!(report.is_valid(), "{report:?}");
        // The box and the two caps of the ball either side of its slab.
        let union = 48.0 + 10.0 / 3.0 * std::f64::consts::PI;
        let volume = brepkit_operations::measure::solid_volume(&topo, fused, 0.001).unwrap();
        assert!((volume - union).abs() < 1e-3 * union, "{volume} vs {union}");
    }

    /// The lower half of a ball of radius 2 about the origin, its sphere
    /// written in the frame about `axis`, its wire running along its rim
    /// (z = 0) and down the arc about `seam` from (2, 0, 0) to `pole`, out
    /// and back, as some writers write a hemisphere.
    fn hemisphere_step(axis: [f64; 3], seam: [f64; 3], pole: [f64; 3]) -> String {
        let d = |v: [f64; 3]| format!("({:?},{:?},{:?})", v[0], v[1], v[2]);
        format!(
            "ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n\
            #1 = MANIFOLD_SOLID_BREP('',#2);\n\
            #2 = CLOSED_SHELL('',(#3,#40));\n\
            #3 = ADVANCED_FACE('',(#4),#30,.T.);\n\
            #4 = FACE_BOUND('',#5,.T.);\n\
            #5 = EDGE_LOOP('',(#6,#7,#8));\n\
            #6 = ORIENTED_EDGE('',*,*,#10,.F.);\n\
            #7 = ORIENTED_EDGE('',*,*,#20,.T.);\n\
            #8 = ORIENTED_EDGE('',*,*,#20,.F.);\n\
            #10 = EDGE_CURVE('',#11,#11,#13,.T.);\n\
            #11 = VERTEX_POINT('',#12);\n\
            #12 = CARTESIAN_POINT('',(2.,0.,0.));\n\
            #13 = CIRCLE('',#14,2.);\n\
            #14 = AXIS2_PLACEMENT_3D('',#15,#16,#17);\n\
            #15 = CARTESIAN_POINT('',(0.,0.,0.));\n\
            #16 = DIRECTION('',(0.,0.,1.));\n\
            #17 = DIRECTION('',(1.,0.,0.));\n\
            #20 = EDGE_CURVE('',#11,#21,#23,.T.);\n\
            #21 = VERTEX_POINT('',#22);\n\
            #22 = CARTESIAN_POINT('',{});\n\
            #23 = CIRCLE('',#24,2.);\n\
            #24 = AXIS2_PLACEMENT_3D('',#15,#25,#17);\n\
            #25 = DIRECTION('',{});\n\
            #30 = SPHERICAL_SURFACE('',#31,2.);\n\
            #31 = AXIS2_PLACEMENT_3D('',#15,#32,#17);\n\
            #32 = DIRECTION('',{});\n\
            #40 = ADVANCED_FACE('',(#41),#44,.T.);\n\
            #41 = FACE_BOUND('',#42,.T.);\n\
            #42 = EDGE_LOOP('',(#43));\n\
            #43 = ORIENTED_EDGE('',*,*,#10,.T.);\n\
            #44 = PLANE('',#14);\n\
            ENDSEC;\nEND-ISO-10303-21;\n",
            d(pole),
            d(seam),
            d(axis)
        )
    }

    /// The axis of the sphere a hemisphere reads on and the number of edge
    /// uses in its sphere face's loop, after checking that it reads as the
    /// hemisphere and that cutting off its bottom (below z = -1) leaves the
    /// slab.
    fn hemisphere_axis(step: &str, cut: bool) -> (Vec3, usize) {
        let mut topo = Topology::new();
        let solids = read_step(step, &mut topo).unwrap();
        assert_eq!(solids.len(), 1);
        let report = brepkit_operations::validate::validate_solid(&topo, solids[0]).unwrap();
        assert!(report.is_valid(), "{report:?}");
        let half = 16.0 * std::f64::consts::PI / 3.0;
        let volume = brepkit_operations::measure::solid_volume(&topo, solids[0], 0.001).unwrap();
        assert!((volume - half).abs() < 1e-3 * half, "{volume} vs {half}");
        let (axis, rim) = brepkit_topology::explorer::solid_faces(&topo, solids[0])
            .unwrap()
            .into_iter()
            .find_map(|f| {
                let face = topo.face(f).unwrap();
                match face.surface() {
                    FaceSurface::Sphere(sphere) => Some((
                        sphere.z_axis(),
                        topo.wire(face.outer_wire()).unwrap().edges().len(),
                    )),
                    _ => None,
                }
            })
            .unwrap();
        if !cut {
            return (axis, rim);
        }

        let block = brepkit_operations::primitives::make_box(&mut topo, 6.0, 6.0, 2.0).unwrap();
        let shift = brepkit_math::mat::Mat4::translation(-3.0, -3.0, -3.0);
        brepkit_operations::transform::transform_solid(&mut topo, block, &shift).unwrap();
        let slab = brepkit_operations::boolean::boolean(
            &mut topo,
            brepkit_operations::boolean::BooleanOp::Cut,
            solids[0],
            block,
        )
        .unwrap();
        let report = brepkit_operations::validate::validate_solid(&topo, slab).unwrap();
        assert!(report.is_valid(), "{report:?}");
        // pi times the integral of 4 - z^2 over -1..0.
        let want = 11.0 * std::f64::consts::PI / 3.0;
        let volume = brepkit_operations::measure::solid_volume(&topo, slab, 0.001).unwrap();
        assert!((volume - want).abs() < 1e-3 * want, "{volume} vs {want}");
        (axis, rim)
    }

    /// A hemisphere written as its rim and a seam run down to the pole of
    /// the frame its sphere is written in, out and back, reads as a cap about
    /// its rim's axis, the rim alone its loop: the rim is then the sphere's
    /// equator. Read in a frame its rim is no latitude of, its rim lay off
    /// the `(u, v)` grid and a ball's mirror image cut differently from it.
    /// A rim already a latitude keeps the file's frame and its seam.
    #[test]
    fn a_hemisphere_s_seam_to_its_frame_s_pole_reads_as_a_cap() {
        for (axis, seam, pole, uses, cut) in [
            // Turned: a = (0, 0.6, 0.8), the seam its meridian through
            // (2, 0, 0) down to its pole -2a.
            (
                [0.0, 0.6, 0.8],
                [0.0, 0.8, -0.6],
                [0.0, -1.2, -1.6],
                1,
                true,
            ),
            // About -Z, the rim its equator and the seam its meridian. Its
            // cut is `a_seamed_hemisphere_cut_across_its_seam_splits_it`.
            (
                [0.0, 0.0, -1.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, -2.0],
                3,
                false,
            ),
        ] {
            let (read, rim) = hemisphere_axis(&hemisphere_step(axis, seam, pole), cut);
            assert!(
                (read - Vec3::new(0.0, 0.0, -1.0)).length() < 1e-9,
                "{axis:?}: {read:?}"
            );
            assert_eq!(rim, uses, "{axis:?}");
        }
    }

    /// The hemisphere about -Z that keeps its seam, cut by a box below
    /// z = -1: the latitude at z = -1 crosses the seam, which runs from the
    /// rim to the pole and back, and the seam is not split there, so the
    /// band keeps the whole seam with the latitude as a hole across it (an
    /// invalid face, though its volume is right).
    #[test]
    #[ignore = "ready repro: a sphere's seam run to its pole and back is not split by a latitude section"]
    fn a_seamed_hemisphere_cut_across_its_seam_splits_it() {
        hemisphere_axis(
            &hemisphere_step([0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [0.0, 0.0, -2.0]),
            true,
        );
    }

    /// A ball cut by a tilted plane, its sphere face written with the
    /// sphere's pole as a vertex loop and the cut circle as its one edge
    /// loop: the face is the big part round that pole. Its loop alone
    /// encloses the small cap on the sphere's own axis, which the mesher
    /// took, so the body's centre came out in the cap.
    #[test]
    fn tilted_cut_ball_meshes_the_side_its_vertex_loop_names() {
        // Radius 2, cut at distance 1 along n = (0, 0.96, 0.28), far enough
        // from the sphere's axis that the cap misses its pole; the circle's
        // axis points out of the material.
        let step = "ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n\
            #1 = MANIFOLD_SOLID_BREP('',#2);\n\
            #2 = CLOSED_SHELL('',(#3,#30));\n\
            #3 = ADVANCED_FACE('',(#4,#7),#8,.T.);\n\
            #4 = FACE_BOUND('',#5,.T.);\n\
            #5 = VERTEX_LOOP('',#6);\n\
            #6 = VERTEX_POINT('',#13);\n\
            #13 = CARTESIAN_POINT('',(0.,0.,-2.));\n\
            #7 = FACE_BOUND('',#14,.T.);\n\
            #14 = EDGE_LOOP('',(#15));\n\
            #15 = ORIENTED_EDGE('',*,*,#16,.F.);\n\
            #16 = EDGE_CURVE('',#17,#17,#18,.T.);\n\
            #17 = VERTEX_POINT('',#19);\n\
            #19 = CARTESIAN_POINT('',(1.7320508075688772,0.96,0.28));\n\
            #18 = CIRCLE('',#21,1.7320508075688772);\n\
            #21 = AXIS2_PLACEMENT_3D('',#22,#23,#24);\n\
            #22 = CARTESIAN_POINT('',(0.,0.96,0.28));\n\
            #23 = DIRECTION('',(0.,0.96,0.28));\n\
            #24 = DIRECTION('',(1.,0.,0.));\n\
            #8 = SPHERICAL_SURFACE('',#9,2.);\n\
            #9 = AXIS2_PLACEMENT_3D('',#10,#11,#12);\n\
            #10 = CARTESIAN_POINT('',(0.,0.,0.));\n\
            #11 = DIRECTION('',(0.,0.,1.));\n\
            #12 = DIRECTION('',(1.,0.,0.));\n\
            #30 = ADVANCED_FACE('',(#31),#34,.T.);\n\
            #31 = FACE_BOUND('',#32,.T.);\n\
            #32 = EDGE_LOOP('',(#33));\n\
            #33 = ORIENTED_EDGE('',*,*,#16,.T.);\n\
            #34 = PLANE('',#21);\n\
            ENDSEC;\nEND-ISO-10303-21;\n";
        let mut topo = Topology::new();
        let solids = read_step(step, &mut topo).unwrap();
        assert_eq!(solids.len(), 1);
        let pi = std::f64::consts::PI;
        // The ball less a cap 1 high: 32 pi / 3 - 5 pi / 3.
        let body = 9.0 * pi;
        let volume = brepkit_operations::measure::solid_volume(&topo, solids[0], 0.01).unwrap();
        assert!((volume - body).abs() < 1e-3 * body, "{volume} vs {body}");
        // The sphere face has 2 pi R (R + d) of the sphere, and its mesh
        // covers that, not the cap's 2 pi R (R - d).
        let sphere_face = brepkit_topology::explorer::solid_faces(&topo, solids[0])
            .unwrap()
            .into_iter()
            .find(|&f| matches!(topo.face(f).unwrap().surface(), FaceSurface::Sphere(_)))
            .unwrap();
        let mesh = brepkit_operations::tessellate::tessellate(&topo, sphere_face, 0.01).unwrap();
        let meshed: f64 = mesh
            .indices
            .chunks_exact(3)
            .map(|t| {
                let [a, b, c] = [t[0], t[1], t[2]].map(|i| mesh.positions[i as usize]);
                0.5 * (b - a).cross(c - a).length()
            })
            .sum();
        let big = 2.0 * pi * 2.0 * 3.0;
        assert!((meshed - big).abs() < 1e-2 * big, "{meshed} vs {big}");
        // The cap's moment taken off the ball's: the centre sits a quarter
        // of the way back along -n.
        let centre =
            brepkit_operations::measure::solid_center_of_mass(&topo, solids[0], 0.01).unwrap();
        let expected = Point3::new(0.0, -0.24, -0.07);
        assert!(
            (centre - expected).length() < 1e-3,
            "{centre:?} vs {expected:?}"
        );
    }

    #[test]
    fn no_data_section_error() {
        let mut topo = Topology::new();
        let result = read_step("ISO-10303-21;\nHEADER;\nENDSEC;\n", &mut topo);
        assert!(result.is_err());
    }

    #[test]
    fn parse_refs_basic() {
        let refs = parse_refs("'', #10, #20, #30");
        assert_eq!(refs, vec![10, 20, 30]);
    }

    #[test]
    fn parse_list_refs_basic() {
        let refs = parse_list_refs("'name', (#1, #2, #3), #4");
        assert_eq!(refs, vec![1, 2, 3]);
    }

    #[test]
    fn parse_floats_basic() {
        let floats = parse_floats("'', (1.5, -2.3, 0.)");
        assert_eq!(floats.len(), 3);
        assert!((floats[0] - 1.5).abs() < 1e-10);
        assert!((floats[1] - (-2.3)).abs() < 1e-10);
        assert!((floats[2]).abs() < 1e-10);
    }

    #[test]
    fn parse_floats_scientific() {
        let floats = parse_floats("'', (1.000000000000000E+00, -5.000000000000000E-01, 0.)");
        assert_eq!(floats.len(), 3);
        assert!((floats[0] - 1.0).abs() < 1e-10);
        assert!((floats[1] - (-0.5)).abs() < 1e-10);
    }

    #[test]
    fn roundtrip_cylinder_preserves_surface() {
        let mut write_topo = Topology::new();
        let solid =
            brepkit_operations::primitives::make_cylinder(&mut write_topo, 1.5, 3.0).unwrap();

        let step_str = writer::write_step(&write_topo, &[solid]).unwrap();

        assert!(step_str.contains("CYLINDRICAL_SURFACE"));

        let mut read_topo = Topology::new();
        let solids = read_step(&step_str, &mut read_topo).unwrap();
        assert!(!solids.is_empty(), "should import at least one solid");

        let read_solid = read_topo.solid(solids[0]).unwrap();
        let shell = read_topo.shell(read_solid.outer_shell()).unwrap();

        let has_cylinder = shell.faces().iter().any(|&fid| {
            matches!(
                read_topo.face(fid).unwrap().surface(),
                FaceSurface::Cylinder(_)
            )
        });
        assert!(
            has_cylinder,
            "imported cylinder should have a cylindrical face"
        );
    }

    #[test]
    fn roundtrip_nurbs_surface_loft() {
        // Create a NURBS-surfaced solid via loft_smooth (3 profiles → NURBS sides).
        let mut write_topo = Topology::new();

        let mut profiles = Vec::new();
        for &z in &[0.0, 1.0, 2.0] {
            let pts = vec![
                Point3::new(-1.0, -1.0, z),
                Point3::new(1.0, -1.0, z),
                Point3::new(1.0, 1.0, z),
                Point3::new(-1.0, 1.0, z),
            ];
            let wire_id =
                brepkit_topology::builder::make_polygon_wire(&mut write_topo, &pts, 1e-7).unwrap();
            let v01 = Vec3::new(
                pts[1].x() - pts[0].x(),
                pts[1].y() - pts[0].y(),
                pts[1].z() - pts[0].z(),
            );
            let v02 = Vec3::new(
                pts[2].x() - pts[0].x(),
                pts[2].y() - pts[0].y(),
                pts[2].z() - pts[0].z(),
            );
            let normal = v01.cross(v02).normalize().unwrap();
            let d = normal.x() * pts[0].x() + normal.y() * pts[0].y() + normal.z() * pts[0].z();
            let face = Face::new(wire_id, Vec::new(), FaceSurface::Plane { normal, d });
            profiles.push(write_topo.add_face(face));
        }
        let solid = brepkit_operations::loft::loft_smooth(&mut write_topo, &profiles).unwrap();

        let orig_solid = write_topo.solid(solid).unwrap();
        let orig_shell = write_topo.shell(orig_solid.outer_shell()).unwrap();
        let orig_nurbs_count = orig_shell
            .faces()
            .iter()
            .filter(|&&fid| {
                matches!(
                    write_topo.face(fid).unwrap().surface(),
                    FaceSurface::Nurbs(_)
                )
            })
            .count();
        assert!(orig_nurbs_count > 0, "lofted solid should have NURBS faces");

        let step_str = writer::write_step(&write_topo, &[solid]).unwrap();
        assert!(
            step_str.contains("B_SPLINE_SURFACE_WITH_KNOTS"),
            "STEP output should contain B_SPLINE_SURFACE_WITH_KNOTS"
        );

        let mut read_topo = Topology::new();
        let solids = read_step(&step_str, &mut read_topo).unwrap();
        assert!(!solids.is_empty(), "should import at least one solid");

        let read_solid = read_topo.solid(solids[0]).unwrap();
        let shell = read_topo.shell(read_solid.outer_shell()).unwrap();

        let nurbs_count = shell
            .faces()
            .iter()
            .filter(|&&fid| {
                matches!(
                    read_topo.face(fid).unwrap().surface(),
                    FaceSurface::Nurbs(_)
                )
            })
            .count();
        assert!(
            nurbs_count > 0,
            "imported solid should have NURBS faces (got {nurbs_count})"
        );
        assert_eq!(
            nurbs_count, orig_nurbs_count,
            "NURBS face count should be preserved: {orig_nurbs_count} → {nurbs_count}"
        );
    }

    #[test]
    fn roundtrip_nurbs_curve_preserved() {
        // Create a solid with NURBS edge curves (e.g., via loft_smooth).
        let mut write_topo = Topology::new();

        let mut profiles = Vec::new();
        for &z in &[0.0, 1.0, 2.0] {
            let pts = vec![
                Point3::new(-1.0, -1.0, z),
                Point3::new(1.0, -1.0, z),
                Point3::new(1.0, 1.0, z),
                Point3::new(-1.0, 1.0, z),
            ];
            let wire_id =
                brepkit_topology::builder::make_polygon_wire(&mut write_topo, &pts, 1e-7).unwrap();
            let v01 = Vec3::new(
                pts[1].x() - pts[0].x(),
                pts[1].y() - pts[0].y(),
                pts[1].z() - pts[0].z(),
            );
            let v02 = Vec3::new(
                pts[2].x() - pts[0].x(),
                pts[2].y() - pts[0].y(),
                pts[2].z() - pts[0].z(),
            );
            let normal = v01.cross(v02).normalize().unwrap();
            let d = normal.x() * pts[0].x() + normal.y() * pts[0].y() + normal.z() * pts[0].z();
            let face = Face::new(wire_id, Vec::new(), FaceSurface::Plane { normal, d });
            profiles.push(write_topo.add_face(face));
        }
        let solid = brepkit_operations::loft::loft_smooth(&mut write_topo, &profiles).unwrap();

        let step_str = writer::write_step(&write_topo, &[solid]).unwrap();

        let has_bspline_curve = step_str.contains("B_SPLINE_CURVE_WITH_KNOTS");

        if has_bspline_curve {
            let mut read_topo = Topology::new();
            let solids = read_step(&step_str, &mut read_topo).unwrap();
            assert!(!solids.is_empty());

            let read_solid = read_topo.solid(solids[0]).unwrap();
            let shell = read_topo.shell(read_solid.outer_shell()).unwrap();

            let has_nurbs_curve = shell.faces().iter().any(|&fid| {
                let face = read_topo.face(fid).unwrap();
                let wire = read_topo.wire(face.outer_wire()).unwrap();
                wire.edges().iter().any(|he| {
                    matches!(
                        read_topo.edge(he.edge()).unwrap().curve(),
                        EdgeCurve::NurbsCurve(_)
                    )
                })
            });
            assert!(
                has_nurbs_curve,
                "imported solid should have NURBS edge curves"
            );
        }
        // If no B_SPLINE_CURVE_WITH_KNOTS in output, the loft only produces
        // Line edges (which is valid for square profiles). Skip the curve check.
    }

    #[test]
    fn roundtrip_circle_edge_preserved() {
        // Cylinder has circle edges — they should round-trip.
        let mut write_topo = Topology::new();
        let solid =
            brepkit_operations::primitives::make_cylinder(&mut write_topo, 1.0, 2.0).unwrap();

        let step_str = writer::write_step(&write_topo, &[solid]).unwrap();
        assert!(step_str.contains("CIRCLE"));

        let mut read_topo = Topology::new();
        let solids = read_step(&step_str, &mut read_topo).unwrap();
        assert!(!solids.is_empty());

        let read_solid = read_topo.solid(solids[0]).unwrap();
        let shell = read_topo.shell(read_solid.outer_shell()).unwrap();

        let has_circle = shell.faces().iter().any(|&fid| {
            let face = read_topo.face(fid).unwrap();
            let wire = read_topo.wire(face.outer_wire()).unwrap();
            wire.edges().iter().any(|he| {
                matches!(
                    read_topo.edge(he.edge()).unwrap().curve(),
                    EdgeCurve::Circle(_)
                )
            })
        });
        assert!(
            has_circle,
            "imported cylinder should have circle edge curves"
        );
    }

    #[test]
    fn parse_bspline_surface_attrs_basic() {
        // Minimal B_SPLINE_SURFACE_WITH_KNOTS attribute string.
        let attrs = "'', 1, 1, ((#10, #11), (#12, #13)), .UNSPECIFIED., .F., .F., .F., \
                     (2, 2), (2, 2), (0.0, 1.0), (0.0, 1.0), .UNSPECIFIED.";
        let result = parse_bspline_surface_attrs(attrs);
        assert!(result.is_some(), "should parse B_SPLINE_SURFACE attributes");
        let (deg_u, deg_v, cp_grid, u_mults, v_mults, u_knots, v_knots) = result.unwrap();
        assert_eq!(deg_u, 1);
        assert_eq!(deg_v, 1);
        assert_eq!(cp_grid.len(), 2);
        assert_eq!(cp_grid[0].len(), 2);
        assert_eq!(u_mults, vec![2, 2]);
        assert_eq!(v_mults, vec![2, 2]);
        assert_eq!(u_knots, vec![0.0, 1.0]);
        assert_eq!(v_knots, vec![0.0, 1.0]);
    }

    #[test]
    fn parse_bspline_curve_attrs_basic() {
        let attrs = "'', 3, (#1, #2, #3, #4), .UNSPECIFIED., .F., .F., \
                     (4, 4), (0.0, 1.0), .UNSPECIFIED.";
        let result = parse_bspline_curve_attrs(attrs);
        assert!(result.is_some(), "should parse B_SPLINE_CURVE attributes");
        let (degree, cp_refs, mults, knots) = result.unwrap();
        assert_eq!(degree, 3);
        assert_eq!(cp_refs.len(), 4);
        assert_eq!(mults, vec![4, 4]);
        assert_eq!(knots, vec![0.0, 1.0]);
    }

    #[test]
    fn expand_knots_basic() {
        let mults = [3, 1, 3];
        let vals = [0.0, 0.5, 1.0];
        let flat = expand_knots(&mults, &vals, 4, 2).unwrap();
        assert_eq!(flat, vec![0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0]);
        assert!(expand_knots(&mults, &vals, 4, 3).is_none());
        assert!(expand_knots(&mults, &vals, 2, 4).is_none());
        assert!(expand_knots(&[3, u32::MAX, 3], &vals, 4, 2).is_none());
        assert!(expand_knots(&mults, &vals, 4, usize::MAX).is_none());
    }

    #[test]
    fn rational_curve_weights_parse_from_a_composite_record() {
        let (combined, rational) = composite_bspline_parts(
            "BOUNDED_CURVE() B_SPLINE_CURVE(2, (#1, #2, #3), .UNSPECIFIED., .F., .F.) \
             B_SPLINE_CURVE_WITH_KNOTS((3, 3), (0., 1.), .UNSPECIFIED.) \
             CURVE() GEOMETRIC_REPRESENTATION_ITEM() \
             RATIONAL_B_SPLINE_CURVE((1.000000E+00, 7.071068E-01, 1.000000E+00)) \
             REPRESENTATION_ITEM(''))",
            "B_SPLINE_CURVE",
            7,
        )
        .unwrap();
        let (degree, cp_refs, mults, knots) = parse_bspline_curve_attrs(&combined).unwrap();
        assert_eq!(degree, 2);
        assert_eq!(cp_refs, vec![1, 2, 3]);
        assert_eq!(mults, vec![3, 3]);
        assert_eq!(knots, vec![0.0, 1.0]);
        let weights = parse_rational_weight_list(rational.unwrap(), 3).unwrap();
        assert!((weights[0] - 1.0).abs() < 1e-10);
        assert!((weights[1] - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-6);
        assert!((weights[2] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn malformed_rational_curve_weights_are_refused() {
        // All examples must fail, not pad/truncate or silently become ones.
        for attrs in [
            "",
            "1.,2.",
            "((1.,2.))",
            "(1.,2.),42",
            "(1.,2.,)",
            "(1.,NaN)",
            "(1.,inf)",
            "(1.,0.)",
            "(1.,-1.)",
            "(1.,bad)",
            "(1.)",
            "(1.,2.,3.)",
        ] {
            assert!(parse_rational_weight_list(attrs, 2).is_none(), "{attrs}");
        }
        let data = "DATA; #1=CARTESIAN_POINT('',(0.,0.,0.));
            #2=(BOUNDED_CURVE() B_SPLINE_CURVE(1, (#1, #1), .UNSPECIFIED., .F., .F.)
            B_SPLINE_CURVE_WITH_KNOTS((2, 2), (0., 1.), .UNSPECIFIED.)
            CURVE() GEOMETRIC_REPRESENTATION_ITEM() RATIONAL_B_SPLINE_CURVE((1.))
            REPRESENTATION_ITEM('')); ENDSEC;";
        let entities = parse_step_entities(data).unwrap();
        let mut topo = Topology::new();
        let result = StepBuilder::new(&mut topo, &entities, false).build_curve_geometry(2);
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("invalid weight list")
        );
    }
}
