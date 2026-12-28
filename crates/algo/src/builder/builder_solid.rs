//! BuilderSolid — 4-phase shell assembly.
//!
//! Takes BOP-selected faces and assembles them into manifold shells,
//! classifies shells as Growth/Hole, and nests holes inside growth shells.
//!
//! # Phases
//!
//! 1. **`perform_shapes_to_avoid`** — iterative free-edge removal
//! 2. **`perform_loops`** — connectivity flood-fill into shells
//! 3. **`perform_areas`** — Growth vs Hole classification
//! 4. **Assemble** — build final Solid from shells

use brepkit_math::madd::Madd;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::{EdgeCurve, EdgeId};
use brepkit_topology::face::{Face, FaceId, FaceSurface};
use brepkit_topology::shell::Shell;
use brepkit_topology::solid::{Solid, SolidId};
use brepkit_topology::wire::{OrientedEdge, WireId};

use super::FaceProvenance;

use crate::bop::SelectedFace;
use crate::error::AlgoError;

/// Edge key for adjacency: canonical `(min, max)` quantized 3D position pair.
///
/// Using quantized positions instead of vertex indices ensures that edges at
/// the same geometric location are recognized as shared, even when faces from
/// different input solids have separate vertex entities at the same position.
type VPair = (QPos, QPos);

/// Build a solid from BOP-selected faces using the 4-phase algorithm.
///
/// # Errors
///
/// Returns [`AlgoError`] if assembly produces no valid shells or
/// topology lookups fail.
#[allow(clippy::too_many_lines)]
pub fn build_solid(
    topo: &mut Topology,
    selected: &[SelectedFace],
    cap_planes: &[CapPlane],
) -> Result<SolidId, AlgoError> {
    Ok(build_solid_with_origins(topo, selected, cap_planes)?.0)
}

/// Like [`build_solid`], but also returns each result face's provenance:
/// `(result face, Some(input source face) | None for a synthesised face)`.
///
/// `face_origins` is maintained as a vector parallel to `face_ids` —
/// the in-place edge/vertex rebuilds (`&mut [FaceId]`) replace faces by
/// position so the parallel entries stay aligned; only the length-changing
/// steps (sliver-retain, doubled-face removal, cap synthesis) sync it
/// explicitly. This is purely additive: it never changes `face_ids`, so the
/// assembled geometry is identical to [`build_solid`].
pub fn build_solid_with_origins(
    topo: &mut Topology,
    selected: &[SelectedFace],
    cap_planes: &[CapPlane],
) -> Result<(SolidId, FaceProvenance), AlgoError> {
    if selected.is_empty() {
        return Err(AlgoError::AssemblyFailed("no faces selected".into()));
    }
    log::debug!("BuilderSolid: {} faces selected", selected.len());
    if std::env::var("BK_SEL").is_ok() {
        for sf in selected {
            let Ok(face) = topo.face(sf.face_id) else {
                continue;
            };
            let mut rows: Vec<String> = Vec::new();
            for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied())
            {
                let Ok(wire) = topo.wire(wid) else { continue };
                for oe in wire.edges() {
                    let Ok(e) = topo.edge(oe.edge()) else {
                        continue;
                    };
                    let (Ok(a), Ok(b)) = (topo.vertex(e.start()), topo.vertex(e.end())) else {
                        continue;
                    };
                    let (a, b) = (a.point(), b.point());
                    rows.push(format!(
                        "{:?}{} {} ({:.3},{:.3},{:.3})->({:.3},{:.3},{:.3})",
                        oe.edge(),
                        if oe.is_forward() { "+" } else { "-" },
                        e.curve().type_tag(),
                        a.x(),
                        a.y(),
                        a.z(),
                        b.x(),
                        b.y(),
                        b.z()
                    ));
                }
            }
            log::debug!(
                "SEL face {:?} src={:?} {} rev={} flip={} edges: {}",
                sf.face_id,
                sf.source_face,
                face.surface().type_tag(),
                face.is_reversed(),
                sf.reversed,
                rows.join(" | ")
            );
        }
    }

    // Step 0: Create reversed copies for Cut B-faces
    let mut face_ids: Vec<FaceId> = Vec::with_capacity(selected.len());
    // Provenance parallel to `face_ids`: the input face each entry derives from.
    let mut sources: Vec<Option<FaceId>> = Vec::with_capacity(selected.len());
    for sf in selected {
        if sf.reversed {
            let face = topo.face(sf.face_id)?;
            let surface = face.surface().clone();
            let outer_wire = face.outer_wire();
            let inner_wires = face.inner_wires().to_vec();
            // `SelectedFace::reversed` is a flip request relative to the
            // face's CURRENT orientation. A tool face already stored
            // reversed (e.g. a flattened planar-NURBS extrusion wall)
            // flips back to forward; constructing `new_reversed`
            // unconditionally would no-op for it and leave the face
            // pointing into the result material.
            let flipped_face = if face.is_reversed() {
                Face::new(outer_wire, inner_wires, surface)
            } else {
                Face::new_reversed(outer_wire, inner_wires, surface)
            };
            face_ids.push(topo.add_face(flipped_face));
        } else {
            face_ids.push(sf.face_id);
        }
        sources.push(Some(sf.source_face));
    }

    settle_faces(topo, &mut face_ids, &mut sources, None)?;

    if face_ids.is_empty() {
        return Err(AlgoError::AssemblyFailed(
            "all faces avoided (all have free edges)".into(),
        ));
    }

    // Step 0c: Synthesise the floor/ceiling cap of a partial coplanar
    // same-domain overlap (e.g. a body whose rounded corner overhangs a
    // chamfered socket — gridfinity compartmented bin). The BOP selector
    // discarded both faces of such an overlap, leaving a closed planar loop of
    // free edges where the larger face's overhang remainder should be. Cap each
    // such loop with a planar face that reuses the existing edges.
    cap_partial_overlap_free_loops(topo, &mut face_ids, &mut sources, cap_planes)?;

    // Snapshot provenance now that face_ids / sources are final and parallel:
    // map each result-bound face to the input face it derives from (None for a
    // synthesised cap). Queried after assembly against the actual result faces.
    let face_source: std::collections::HashMap<FaceId, Option<FaceId>> = face_ids
        .iter()
        .copied()
        .zip(sources.iter().copied())
        .collect();

    // Phase 2: Build shells via connectivity flood-fill
    let shells = perform_loops(topo, &face_ids)?;

    if shells.is_empty() {
        return Err(AlgoError::AssemblyFailed("no shells formed".into()));
    }

    // A shell of faces lying on each other in pairs, facing apart over the
    // same edges, holds no material: closed by edge count, its volume is
    // zero and its growth/hole reading the sign of rounding.
    let count = shells.len();
    let shells: Vec<Vec<FaceId>> = shells
        .into_iter()
        .filter(|shell| {
            let fold = count > 1 && is_fold_shell(topo, shell);
            if fold {
                log::debug!("BuilderSolid: dropping a {}-face fold shell", shell.len());
            }
            !fold
        })
        .collect();

    // Phase 3: Classify Growth vs Hole
    let (growth, holes) = perform_areas(topo, &shells);

    if growth.is_empty() {
        return Err(AlgoError::AssemblyFailed(
            "no outer shell found (all shells classified as holes)".into(),
        ));
    }

    // Phase 4: Assemble
    let solid_id = assemble(topo, growth, holes, &face_source)?;
    let origins = brepkit_topology::explorer::solid_faces(topo, solid_id)?
        .into_iter()
        .map(|f| (f, face_source.get(&f).copied().flatten()))
        .collect();
    Ok((solid_id, origins))
}

/// Bring the selected faces to one set of edges, then drop doubled faces and
/// out-and-back spurs. `walls` holds the input faces of a split's partitions,
/// whose faces [`drop_doubled_boundary_faces`] keeps; without them every face
/// is boundary.
fn settle_faces(
    topo: &mut Topology,
    face_ids: &mut Vec<FaceId>,
    sources: &mut Vec<Option<FaceId>>,
    walls: Option<&HashSet<FaceId>>,
) -> Result<(), AlgoError> {
    unify_boundaries(topo, face_ids, sources)?;

    // Step 0b2: Drop doubled faces — two (or more) selected faces whose outer
    // wires reference the identical set of (merged) edge entities. Such faces
    // are geometrically coincident copies bounding zero volume between them
    // (e.g. the baseplate dovetail groove cut: the slanted slab wall and the
    // groove flank each emit the same corner triangle, and after edge-merging
    // both reference the same three edges). Keeping them makes every shared edge
    // incident to 3+ faces (non-manifold). Removing the whole group is sound:
    // coincident faces with one identical boundary cancel.
    match walls {
        Some(walls) => drop_doubled_boundary_faces(topo, face_ids, sources, walls)?,
        None => remove_doubled_faces(topo, face_ids, sources),
    }

    // Step 0b3: Excise out-and-back spurs — the same edge traversed forward
    // then immediately backward is a zero-width excursion contributing two
    // uses of one edge to a single face (a coincident-ring re-trace woven
    // through a wall's wire at a concave corner). Removing the pair never
    // changes the enclosed region. A face whose outer wire collapses below
    // 3 edges was ONLY the excursion (a slit) and is dropped entirely.
    excise_out_and_back_spurs(topo, face_ids, sources);
    Ok(())
}

/// Bring the selected faces to one set of edges: drop degenerate slivers,
/// separate two paths between one pair of points, weld what the pave filler
/// left apart and split each edge where a neighbour does, then merge, so faces
/// meeting along a boundary reference the same edge entity.
fn unify_boundaries(
    topo: &mut Topology,
    face_ids: &mut Vec<FaceId>,
    sources: &mut Vec<Option<FaceId>>,
) -> Result<(), AlgoError> {
    // Step 0a-pre: Drop degenerate sliver faces: all-Line outer wires with
    // fewer than 3 distinct vertex positions enclose zero area (e.g. a loft
    // band built over a duplicated profile point, giving [e, e-reversed]).
    // Keeping them turns their edges non-manifold in an otherwise valid
    // result. Faces with curved edges are exempt (two half-circles bound a
    // real disc with only 2 vertices).
    retain_aligned(face_ids, sources, |&fid| {
        !is_degenerate_line_sliver(topo, fid)
    });
    if face_ids.is_empty() {
        return Err(AlgoError::AssemblyFailed(
            "all faces degenerate slivers".into(),
        ));
    }

    // Step 0a-pre2: Strip zero-length Line edges from wires (duplicated
    // input vertices produce them; their twin lives only on the degenerate
    // slivers removed above, so they would survive as free edges).
    remove_zero_length_edges(topo, face_ids)?;

    // The separation reads the classes the weld below joins vertices into,
    // from the vertices the cleanup above leaves.
    let mut welds = Welds::of(topo, face_ids)?;
    separate_arcs_sharing_ends(topo, face_ids, sources, &welds)?;

    // Step 0a-pre3: Weld vertices that are coincident within snap tolerance.
    // Intersection in the pavefiller can place a vertex a few ULPs short of an
    // exact pre-existing vertex (e.g. a coincident-arc tangent point landing at
    // -11.999999 vs the body's -12.0). Such near-duplicates quantize to
    // different cells at MERGE_TOL, so the duplicate-edge merge never unifies
    // the two faces' partitions and the shared boundary stays open. Snapping
    // them to one canonical vertex (and dropping the resulting zero-length
    // slivers) lets the merge below see identical partitions.
    weld_coincident_vertices(topo, face_ids, &mut welds)?;

    // Step 0a: Split Line edges at intermediate collinear vertices.
    // Adjacent faces can partition the same geometric boundary differently
    // (one whole edge vs several sub-edges split at paves); refining every
    // Line edge against the global vertex set gives both sides identical
    // partitions so the merge below can unify them.
    split_edges_at_collinear_vertices(topo, face_ids)?;

    // Step 0a2: The same refinement for curved (Circle/Ellipse) rims. A
    // coincident rounded corner can arrive split at a seam vertex on one
    // operand but whole on the other; splitting each arc at the global vertex
    // set lets the merge below unify the shared rim.
    split_arc_edges_at_collinear_vertices(topo, face_ids)?;

    // Step 0b: Merge duplicate edges across selected faces.
    // Faces from different input solids may have separate edge entities for the
    // same geometric boundary. Merge them by quantized endpoint position so that
    // the BuilderSolid's connectivity flood-fill sees shared edges.
    // This is operation-safe: only operates on BOP-selected faces.
    merge_duplicate_edges(topo, face_ids)?;
    Ok(())
}

/// Retain entries of `items` for which `keep` is true, dropping the same
/// positions from the parallel `aligned` vector. The predicate runs exactly
/// once per element (a precomputed mask), so side effects are not duplicated.
fn retain_aligned<T, U>(
    items: &mut Vec<T>,
    aligned: &mut Vec<U>,
    mut keep: impl FnMut(&T) -> bool,
) {
    debug_assert_eq!(items.len(), aligned.len());
    let mask: Vec<bool> = items.iter().map(&mut keep).collect();
    let mut idx = 0;
    items.retain(|_| {
        let k = mask.get(idx).copied().unwrap_or(true);
        idx += 1;
        k
    });
    let mut idx = 0;
    aligned.retain(|_| {
        let k = mask.get(idx).copied().unwrap_or(true);
        idx += 1;
        k
    });
}

// ── Regions ──────────────────────────────────────────────────────────

/// One side of a face: `front` the way its effective normal points. A
/// boundary face has material behind it only; a wall has material both ways.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct FaceSide {
    face: usize,
    front: bool,
}

impl FaceSide {
    const fn index(self) -> usize {
        2 * self.face + self.front as usize
    }
}

/// Disjoint sets over the sides of a list of faces.
struct SideSets {
    parent: Vec<usize>,
}

impl SideSets {
    fn new(faces: usize) -> Self {
        Self {
            parent: (0..2 * faces).collect(),
        }
    }

    fn find(&mut self, side: FaceSide) -> usize {
        let mut at = side.index();
        while self.parent[at] != at {
            self.parent[at] = self.parent[self.parent[at]];
            at = self.parent[at];
        }
        at
    }

    fn union(&mut self, a: FaceSide, b: FaceSide) {
        let (a, b) = (self.find(a), self.find(b));
        self.parent[a] = b;
    }
}

/// One use of an edge by a face, placed around the edge.
struct RadialUse {
    face: usize,
    /// The angle about the edge at which the face leaves it.
    angle: f64,
    /// Whether the face's front looks toward increasing angle.
    front_toward_increasing: bool,
}

/// The solids `partitions` divide the closed `boundary` into.
///
/// Around every edge the faces meeting there are put in order, and two faces
/// neighbouring across a wedge of material bound one region, each on its side
/// toward that wedge. A partition with an edge nothing else meets, or with one
/// region on both sides, divides nothing and leaves the list. A shell touching
/// no partition (a cavity beside the walls) goes to the region holding it.
///
/// Returns no solids when nothing is divided.
///
/// # Errors
///
/// Returns [`AlgoError`] if the faces around an edge cannot be ordered, a wedge
/// of material is bounded on one side only, or a region does not assemble.
pub fn build_regions(
    topo: &mut Topology,
    boundary: &[SelectedFace],
    partitions: &[SelectedFace],
) -> Result<Vec<SolidId>, AlgoError> {
    let wall_sources: HashSet<FaceId> = partitions.iter().map(|sf| sf.source_face).collect();
    let mut face_ids: Vec<FaceId> = boundary
        .iter()
        .chain(partitions)
        .map(|sf| sf.face_id)
        .collect();
    let mut sources: Vec<Option<FaceId>> = boundary
        .iter()
        .chain(partitions)
        .map(|sf| Some(sf.source_face))
        .collect();
    settle_faces(topo, &mut face_ids, &mut sources, Some(&wall_sources))?;

    let walls: Vec<bool> = sources
        .iter()
        .map(|source| source.is_some_and(|f| wall_sources.contains(&f)))
        .collect();
    let mut active = vec![true; walls.len()];
    let mut loops: HashMap<usize, crate::classifier::FaceLoops2d> = HashMap::new();

    let mut sets = loop {
        drop_walls_with_free_edges(topo, &face_ids, &walls, &mut active)?;
        if !active.iter().zip(&walls).any(|(&on, &wall)| on && wall) {
            return Ok(Vec::new());
        }
        let mut sets = SideSets::new(face_ids.len());
        join_sides_around_edges(topo, &face_ids, &walls, &active, &mut loops, &mut sets)?;
        let mut divides_nothing = Vec::new();
        for wall in (0..walls.len()).filter(|&i| walls[i] && active[i]) {
            let front = FaceSide {
                face: wall,
                front: true,
            };
            let back = FaceSide {
                face: wall,
                front: false,
            };
            if sets.find(front) == sets.find(back) {
                divides_nothing.push(wall);
            }
        }
        if divides_nothing.is_empty() {
            break sets;
        }
        for wall in divides_nothing {
            active[wall] = false;
        }
    };

    let mut face_source: HashMap<FaceId, Option<FaceId>> = face_ids
        .iter()
        .copied()
        .zip(sources.iter().copied())
        .collect();
    let mut shells: BTreeMap<usize, Vec<FaceId>> = BTreeMap::new();
    for (i, &fid) in face_ids.iter().enumerate() {
        if !active[i] {
            continue;
        }
        let back = sets.find(FaceSide {
            face: i,
            front: false,
        });
        shells.entry(back).or_default().push(fid);
        if walls[i] {
            let front = sets.find(FaceSide {
                face: i,
                front: true,
            });
            let turned = turned_copy(topo, fid)?;
            face_source.insert(turned, sources[i]);
            shells.entry(front).or_default().push(turned);
        }
    }

    let (mut growth, mut holes) = (Vec::new(), Vec::new());
    for shell in shells.into_values() {
        if encloses_its_own_front(topo, &shell)? {
            holes.push(shell);
        } else {
            growth.push(shell);
        }
    }
    if growth.is_empty() {
        return Err(AlgoError::AssemblyFailed(
            "no region of a split closes outward".into(),
        ));
    }
    let mut held: Vec<Vec<Vec<FaceId>>> = vec![Vec::new(); growth.len()];
    for hole in holes {
        let holder = region_holding(topo, &growth, &hole).ok_or_else(|| {
            AlgoError::AssemblyFailed("a cavity lies in no region of a split".into())
        })?;
        held[holder].push(hole);
    }
    growth
        .into_iter()
        .zip(held)
        .map(|(region, cavities)| assemble(topo, vec![region], cavities, &face_source))
        .collect()
}

/// Whether the space in front of a shell's faces, away from its material, is
/// what the shell closes in: a cavity's shell, rather than a region's outside.
///
/// Every face of a region's shell looks away from the material, so a step off
/// one says it directly. [`perform_areas`] reads the sign of a corner fan, which
/// on a ball's hemispheres, cornered only on their shared rim, is rounding.
fn encloses_its_own_front(topo: &Topology, shell: &[FaceId]) -> Result<bool, AlgoError> {
    let tol = brepkit_math::tolerance::Tolerance::new();
    let widest_step = (shell_extent(topo, shell) * 1e-4).max(100.0 * tol.linear);
    let geoms = crate::classifier::RayCastGeoms::of_faces(topo, shell)?;
    let held = |at: Point3| {
        HOLD_RAYS
            .iter()
            .filter(|&&d| crate::classifier::ray_parity_cached(&geoms, at, d).0)
            .count()
            >= 2
    };
    let mut first_reading = None;
    for &fid in shell {
        let Ok(on_face) = super::sample_face_interior(topo, fid, tol) else {
            continue;
        };
        let Some(normal) = face_normal_at(topo, fid, on_face) else {
            continue;
        };
        let Ok(normal) = normal.normalize() else {
            continue;
        };
        // A step past a thin cavity's far wall reads outside on both sides, so
        // only a step whose two sides differ says anything.
        let mut step = widest_step;
        for _ in 0..4 {
            let front = held(on_face + normal * step);
            if front != held(on_face - normal * step) {
                return Ok(front);
            }
            first_reading.get_or_insert(front);
            step *= 0.1;
        }
    }
    first_reading.ok_or_else(|| {
        AlgoError::AssemblyFailed("no face of a region's shell gave a point to read it from".into())
    })
}

/// The same face turned to face the other way, on the same wires.
fn turned_copy(topo: &mut Topology, fid: FaceId) -> Result<FaceId, AlgoError> {
    let face = topo.face(fid)?;
    let (surface, outer, inner) = (
        face.surface().clone(),
        face.outer_wire(),
        face.inner_wires().to_vec(),
    );
    let turned = if face.is_reversed() {
        Face::new(outer, inner, surface)
    } else {
        Face::new_reversed(outer, inner, surface)
    };
    Ok(topo.add_face(turned))
}

/// The smallest of `regions` holding `shell`. A region on the shell's far side
/// (a tool's closed sheet bounds a piece and the cavity it leaves) shares its
/// edges, and rays from one of those say nothing.
fn region_holding(topo: &Topology, regions: &[Vec<FaceId>], shell: &[FaceId]) -> Option<usize> {
    let at = shell_edge_point(topo, shell)?;
    let edges_of = |faces: &[FaceId]| -> HashSet<EdgeId> {
        faces
            .iter()
            .filter_map(|&fid| face_edge_uses(topo, fid).ok())
            .flatten()
            .map(|(edge, _)| edge)
            .collect()
    };
    let shell_edges = edges_of(shell);
    regions
        .iter()
        .enumerate()
        .filter(|(_, region)| {
            edges_of(region).is_disjoint(&shell_edges)
                && crate::classifier::RayCastGeoms::of_faces(topo, region).is_ok_and(|geoms| {
                    HOLD_RAYS
                        .iter()
                        .filter(|&&d| crate::classifier::ray_parity_cached(&geoms, at, d).0)
                        .count()
                        >= 2
                })
        })
        .min_by(|(_, a), (_, b)| shell_extent(topo, a).total_cmp(&shell_extent(topo, b)))
        .map(|(i, _)| i)
}

/// [`remove_doubled_faces`] for the boundary alone, with one piece kept where
/// two tools lie in one place.
///
/// A wall can share its whole outline with a boundary face (a disc across a
/// ball's equator, on the rim of both hemispheres) or with a copy of itself.
/// Neither pair is a doubled face to cancel.
fn drop_doubled_boundary_faces(
    topo: &Topology,
    face_ids: &mut Vec<FaceId>,
    sources: &mut Vec<Option<FaceId>>,
    wall_sources: &HashSet<FaceId>,
) -> Result<(), AlgoError> {
    let is_wall = |source: &Option<FaceId>| source.is_some_and(|f| wall_sources.contains(&f));
    let mut seen: HashSet<Vec<EdgeId>> = HashSet::new();
    let mut walls: Vec<(FaceId, Option<FaceId>)> = Vec::new();
    let mut boundary: Vec<FaceId> = Vec::with_capacity(face_ids.len());
    let mut boundary_sources: Vec<Option<FaceId>> = Vec::with_capacity(face_ids.len());
    for (&fid, &source) in face_ids.iter().zip(sources.iter()) {
        if !is_wall(&source) {
            boundary.push(fid);
            boundary_sources.push(source);
            continue;
        }
        let mut key: Vec<EdgeId> = face_edge_uses(topo, fid)?
            .into_iter()
            .map(|(edge, _)| edge)
            .collect();
        key.sort_by_key(|e| e.index());
        // A plane holds one region inside one outline; a ball's hemispheres
        // are two faces on one rim.
        if !topo.face(fid)?.surface().is_planar() || seen.insert(key) {
            walls.push((fid, source));
        }
    }
    remove_doubled_faces(topo, &mut boundary, &mut boundary_sources);
    for (fid, source) in walls {
        boundary.push(fid);
        boundary_sources.push(source);
    }
    *face_ids = boundary;
    *sources = boundary_sources;
    Ok(())
}

/// Every use of an edge by a face's wires, with its direction.
fn face_edge_uses(topo: &Topology, fid: FaceId) -> Result<Vec<(EdgeId, bool)>, AlgoError> {
    let face = topo.face(fid)?;
    let mut uses = Vec::new();
    for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
        for oe in topo.wire(wid)?.edges() {
            uses.push((oe.edge(), oe.is_forward()));
        }
    }
    Ok(uses)
}

/// Per edge index: the edge, and each use of it as a position in the face list
/// with the direction the face's wire runs it.
type EdgeUses = BTreeMap<usize, (EdgeId, Vec<(usize, bool)>)>;

/// Each active face's uses of each edge, in a fixed order.
fn edge_uses(topo: &Topology, face_ids: &[FaceId], active: &[bool]) -> Result<EdgeUses, AlgoError> {
    let mut map = EdgeUses::new();
    for (i, &fid) in face_ids.iter().enumerate() {
        if active[i] {
            for (edge, forward) in face_edge_uses(topo, fid)? {
                map.entry(edge.index())
                    .or_insert_with(|| (edge, Vec::new()))
                    .1
                    .push((i, forward));
            }
        }
    }
    Ok(map)
}

/// Remove walls having an edge no other face uses, until none has.
fn drop_walls_with_free_edges(
    topo: &Topology,
    face_ids: &[FaceId],
    walls: &[bool],
    active: &mut [bool],
) -> Result<(), AlgoError> {
    loop {
        let uses = edge_uses(topo, face_ids, active)?;
        let mut any = false;
        for (_, faces) in uses.values() {
            if let [(only, _)] = faces[..]
                && walls[only]
            {
                active[only] = false;
                any = true;
            }
        }
        if !any {
            return Ok(());
        }
    }
}

/// Join the sides of active faces that bound one wedge of material at an edge.
fn join_sides_around_edges(
    topo: &Topology,
    face_ids: &[FaceId],
    walls: &[bool],
    active: &[bool],
    loops: &mut HashMap<usize, crate::classifier::FaceLoops2d>,
    sets: &mut SideSets,
) -> Result<(), AlgoError> {
    for (edge, uses) in edge_uses(topo, face_ids, active)?.into_values() {
        // A seam, or a whole ring's collapsed one: the face meets only itself.
        if uses.iter().all(|&(face, _)| face == uses[0].0) {
            continue;
        }
        if let [(a, _), (b, _)] = uses[..]
            && !walls[a]
            && !walls[b]
        {
            sets.union(
                FaceSide {
                    face: a,
                    front: false,
                },
                FaceSide {
                    face: b,
                    front: false,
                },
            );
            continue;
        }
        let Some(mut around) = order_around_edge(topo, face_ids, edge, &uses, loops)? else {
            continue;
        };
        around.sort_by(|p, q| p.angle.total_cmp(&q.angle));
        for k in 0..around.len() {
            let (lo, hi) = (&around[k], &around[(k + 1) % around.len()]);
            let toward_hi = FaceSide {
                face: lo.face,
                front: lo.front_toward_increasing,
            };
            let toward_lo = FaceSide {
                face: hi.face,
                front: !hi.front_toward_increasing,
            };
            let holds_material = |side: FaceSide| walls[side.face] || !side.front;
            match (holds_material(toward_hi), holds_material(toward_lo)) {
                (true, true) => sets.union(toward_hi, toward_lo),
                (false, false) => {}
                _ => {
                    return Err(AlgoError::AssemblyFailed(format!(
                        "material on one side only of a wedge at {edge:?}"
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Each use of `edge` placed around it, or `None` for an edge of no length.
///
/// Where a face leaves the edge is read a small step off it, inside the face,
/// not from its tangent plane: a wall tangent to a curved face along their
/// shared edge parts from it only away from the edge.
fn order_around_edge(
    topo: &Topology,
    face_ids: &[FaceId],
    edge: EdgeId,
    uses: &[(usize, bool)],
    loops: &mut HashMap<usize, crate::classifier::FaceLoops2d>,
) -> Result<Option<Vec<RadialUse>>, AlgoError> {
    let edge_data = topo.edge(edge)?;
    let (sp, ep) = (
        topo.vertex(edge_data.start())?.point(),
        topo.vertex(edge_data.end())?.point(),
    );
    let curve = edge_data.curve();
    let (t0, t1) = curve.domain_with_endpoints(sp, ep);
    let t_mid = 0.5 * (t0 + t1);
    let mid = curve.evaluate_with_endpoints(t_mid, sp, ep);
    let Ok(tangent) = curve.tangent_with_endpoints(t_mid, sp, ep).normalize() else {
        return Ok(None);
    };

    let mut leaves: Vec<(usize, Vec3)> = Vec::with_capacity(uses.len());
    for (k, &(face, forward)) in uses.iter().enumerate() {
        let fid = face_ids[face];
        let region = match loops.entry(face) {
            std::collections::hash_map::Entry::Occupied(slot) => slot.into_mut(),
            std::collections::hash_map::Entry::Vacant(slot) => {
                slot.insert(crate::classifier::FaceLoops2d::new(topo, fid)?)
            }
        };
        // A face on both sides of an edge (a seam) leaves it each way once.
        let again = uses[..k].iter().filter(|&&(f, _)| f == face).count();
        let along = AlongEdge {
            edge,
            mid,
            tangent,
            forward,
        };
        let Some(direction) = direction_into_face(topo, fid, region, &along, again)? else {
            return Err(AlgoError::AssemblyFailed(format!(
                "could not tell which way {fid:?} leaves {edge:?}"
            )));
        };
        leaves.push((face, direction));
    }
    let Some(&(_, x)) = leaves.first() else {
        return Ok(None);
    };
    let y = tangent.cross(x);
    let mut around = Vec::with_capacity(leaves.len());
    for (face, direction) in leaves {
        let normal = face_normal_at(topo, face_ids[face], mid).ok_or_else(|| {
            AlgoError::AssemblyFailed(format!("no normal for {:?} at {edge:?}", face_ids[face]))
        })?;
        around.push(RadialUse {
            face,
            angle: direction
                .dot(y)
                .atan2(direction.dot(x))
                .rem_euclid(std::f64::consts::TAU),
            front_toward_increasing: tangent.cross(direction).dot(normal) > 0.0,
        });
    }
    let mut angles: Vec<f64> = around.iter().map(|u| u.angle).collect();
    angles.sort_by(f64::total_cmp);
    if angles.windows(2).any(|w| w[1] - w[0] < RADIAL_TIE) {
        return Err(AlgoError::AssemblyFailed(format!(
            "faces around {edge:?} leave it together"
        )));
    }
    Ok(Some(around))
}

/// Two faces leaving an edge closer than this cannot be ordered around it.
const RADIAL_TIE: f64 = 1e-9;

/// Where and how a face's wire runs one of its edges.
struct AlongEdge {
    edge: EdgeId,
    mid: Point3,
    tangent: Vec3,
    forward: bool,
}

/// The unit direction, square to the edge, in which `fid` leaves the point
/// `mid` of its boundary. `again` counts the face's earlier uses of this edge:
/// a seam's second use takes the other way.
///
/// A face bounded by loops running right round its surface (a ball's
/// hemisphere, a band between two latitudes) has no polygon in its parameters
/// to hold a point. The rest of its boundary lies to one side of the edge, and
/// failing that, with the whole boundary in one loop, its wire says: the face
/// lies to the left, seen from outside.
fn direction_into_face(
    topo: &Topology,
    fid: FaceId,
    region: &crate::classifier::FaceLoops2d,
    along: &AlongEdge,
    again: usize,
) -> Result<Option<Vec3>, AlgoError> {
    let AlongEdge {
        edge,
        mid,
        tangent,
        forward,
    } = *along;
    let face = topo.face(fid)?;
    let raw = match face.surface() {
        FaceSurface::Plane { normal, .. } => *normal,
        surface => {
            let Some((u, v)) = surface.project_point(mid) else {
                return Ok(None);
            };
            surface.normal(u, v)
        }
    };
    let Ok(across) = raw.cross(tangent).normalize() else {
        return Ok(None);
    };
    let extent = Vec3::new(
        region.aabb[3] - region.aabb[0],
        region.aabb[4] - region.aabb[1],
        region.aabb[5] - region.aabb[2],
    )
    .length();
    let reversed = face.is_reversed();
    let probe = |step: f64| {
        let q = region.to_uv(mid + across * step)?;
        if !region.contains_over_pole(q, reversed) {
            return None;
        }
        let along = region.to_3d(q)? - mid;
        (along - tangent * along.dot(tangent)).normalize().ok()
    };
    for fraction in [1e-3, 1e-4, 1e-5] {
        let step = fraction * extent;
        match (probe(step), probe(-step)) {
            (Some(plus), Some(minus)) => {
                return Ok(Some(if again.is_multiple_of(2) { plus } else { minus }));
            }
            (Some(one), None) | (None, Some(one)) => return Ok(Some(one)),
            (None, None) => {}
        }
    }

    let (mut most, mut least) = (0.0_f64, 0.0_f64);
    for (other, _) in face_edge_uses(topo, fid)? {
        if other == edge {
            continue;
        }
        let data = topo.edge(other)?;
        let (sp, ep) = (
            topo.vertex(data.start())?.point(),
            topo.vertex(data.end())?.point(),
        );
        let (t0, t1) = data.curve().domain_with_endpoints(sp, ep);
        for k in 0..=8_u32 {
            let t = (t1 - t0).madd(f64::from(k) / 8.0, t0);
            let lean = (data.curve().evaluate_with_endpoints(t, sp, ep) - mid).dot(across);
            most = most.max(lean);
            least = least.min(lean);
        }
    }
    let clear = 1e-3 * extent;
    if most > clear && least > -clear {
        return Ok(Some(across));
    }
    if least < -clear && most < clear {
        return Ok(Some(-across));
    }
    let outward = if face.is_reversed() { -raw } else { raw };
    let running = if forward { tangent } else { -tangent };
    Ok(outward.cross(running).normalize().ok())
}

// ── Phase 1 ──────────────────────────────────────────────────────────

/// Iteratively remove faces with free (single-face) edges.
///
/// Only removes a face when ALL its edges are free (shared by ≤1 face).
/// This avoids stripping valid faces from multi-region boolean results.
#[allow(dead_code)] // Disabled pending full edge-identity sharing via CommonBlocks
fn perform_shapes_to_avoid(
    topo: &Topology,
    faces: &mut Vec<FaceId>,
) -> Result<Vec<FaceId>, AlgoError> {
    let mut avoided = Vec::new();

    loop {
        let edge_map = build_edge_face_map(topo, faces)?;
        let mut to_remove: HashSet<FaceId> = HashSet::new();

        // Only remove faces where EVERY edge is free (≤1 face). Removing a
        // face with *any* free edge would strip valid multi-region faces.
        for &fid in faces.iter() {
            let face_keys = face_edge_keys(topo, fid)?;
            if face_keys.is_empty() {
                continue;
            }
            let all_free = face_keys.iter().all(|key| {
                edge_map
                    .get(key)
                    .is_none_or(|faces_for_edge| faces_for_edge.len() <= 1)
            });
            if all_free {
                to_remove.insert(fid);
            }
        }

        if to_remove.is_empty() {
            break;
        }

        avoided.extend(to_remove.iter());
        faces.retain(|f| !to_remove.contains(f));
    }

    if !avoided.is_empty() {
        log::debug!(
            "BuilderSolid: avoided {} faces with free edges",
            avoided.len()
        );
    }

    Ok(avoided)
}

// ── Phase 2 ──────────────────────────────────────────────────────────

/// Group faces into connected shells via edge connectivity.
///
/// Uses flood-fill with dihedral angle selection at non-manifold edges.
#[allow(clippy::too_many_lines)]
fn perform_loops(topo: &Topology, faces: &[FaceId]) -> Result<Vec<Vec<FaceId>>, AlgoError> {
    let edge_map = build_edge_face_map(topo, faces)?;
    let edge_positions = build_edge_positions(topo, faces)?;

    let mut visited: HashSet<FaceId> = HashSet::new();
    let mut shells: Vec<Vec<FaceId>> = Vec::new();

    // Pre-compute face → edge keys for neighbor lookup
    let face_edges: HashMap<FaceId, Vec<VPair>> = faces
        .iter()
        .filter_map(|&fid| Some((fid, face_edge_keys(topo, fid).ok()?)))
        .collect();
    // The edges behind each face's keys: two edges can share a key (a hole's
    // arc and the straight edge across its opening join the same two
    // points), and a neighbour across the very edge comes before one that
    // only shares its ends.
    let mut key_edges: HashMap<(FaceId, VPair), Vec<brepkit_topology::edge::EdgeId>> =
        HashMap::new();
    let mut face_own_edges: HashMap<FaceId, Vec<brepkit_topology::edge::EdgeId>> = HashMap::new();
    for &fid in faces {
        let face = topo.face(fid)?;
        for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
            for oe in topo.wire(wid)?.edges() {
                let edge = topo.edge(oe.edge())?;
                let qs = quantize_point(topo.vertex(edge.start())?.point(), MERGE_TOL);
                let qe = quantize_point(topo.vertex(edge.end())?.point(), MERGE_TOL);
                let key = if qs <= qe { (qs, qe) } else { (qe, qs) };
                key_edges.entry((fid, key)).or_default().push(oe.edge());
                face_own_edges.entry(fid).or_default().push(oe.edge());
            }
        }
    }

    for &start_face in faces {
        if visited.contains(&start_face) {
            continue;
        }

        let mut shell = Vec::new();
        let mut queue = VecDeque::new();

        // Track edges already filled (2 faces) in this shell
        let mut shell_edge_count: HashMap<VPair, u32> = HashMap::new();
        // The same count per edge, for faces across the very edge.
        let mut shell_own_count: HashMap<brepkit_topology::edge::EdgeId, u32> = HashMap::new();
        let count_own = |fid: FaceId, counts: &mut HashMap<brepkit_topology::edge::EdgeId, u32>| {
            for e in face_own_edges.get(&fid).into_iter().flatten() {
                *counts.entry(*e).or_default() += 1;
            }
        };

        visited.insert(start_face);
        shell.push(start_face);
        queue.push_back(start_face);

        if let Some(keys) = face_edges.get(&start_face) {
            for key in keys {
                *shell_edge_count.entry(*key).or_default() += 1;
            }
        }
        count_own(start_face, &mut shell_own_count);

        while let Some(current) = queue.pop_front() {
            let Some(keys) = face_edges.get(&current) else {
                continue;
            };

            for key in keys {
                let Some(candidates) = edge_map.get(key) else {
                    continue;
                };

                let unvisited: Vec<FaceId> = candidates
                    .iter()
                    .filter(|&&f| f != current && !visited.contains(&f))
                    .copied()
                    .collect();

                if unvisited.is_empty() {
                    continue;
                }

                // A face across the very edge joins whatever the key's count:
                // the count is per pair of ends, and another edge on the same
                // ends (the box floor's chord across a hole's opening beside
                // the hole's arc) can fill it first.
                let current_edges = key_edges.get(&(current, *key));
                let across: Vec<FaceId> = unvisited
                    .iter()
                    .copied()
                    .filter(|&f| {
                        key_edges.get(&(f, *key)).is_some_and(|es| {
                            current_edges.is_some_and(|cs| {
                                es.iter().any(|e| {
                                    cs.contains(e)
                                        && shell_own_count.get(e).copied().unwrap_or(0) < 2
                                })
                            })
                        })
                    })
                    .collect();
                // Skip edges already manifold in this shell
                if across.is_empty() && shell_edge_count.get(key).copied().unwrap_or(0) >= 2 {
                    continue;
                }
                let unvisited = if across.is_empty() { unvisited } else { across };
                let selected = if unvisited.len() == 1 {
                    unvisited[0]
                } else if let Some((start, end)) = edge_positions.get(key) {
                    // Non-manifold: dihedral angle selection
                    get_face_off(topo, *start, *end, current, &unvisited).unwrap_or(unvisited[0])
                } else {
                    unvisited[0]
                };

                visited.insert(selected);
                shell.push(selected);
                queue.push_back(selected);

                if let Some(sel_keys) = face_edges.get(&selected) {
                    for k in sel_keys {
                        *shell_edge_count.entry(*k).or_default() += 1;
                    }
                }
                count_own(selected, &mut shell_own_count);
            }
        }

        shells.push(shell);
    }

    if std::env::var("BK_SHELLS").is_ok() {
        for (si, sh) in shells.iter().enumerate() {
            for &fid in sh {
                let Ok(f) = topo.face(fid) else { continue };
                let p = topo.wire(f.outer_wire()).ok().and_then(|w| {
                    let e = topo.edge(w.edges().first()?.edge()).ok()?;
                    Some(topo.vertex(e.start()).ok()?.point())
                });
                if let Some(p) = p {
                    log::debug!(
                        "SHELLS s{si} {fid:?} {} at ({:.3},{:.3},{:.3})",
                        f.surface().type_tag(),
                        p.x(),
                        p.y(),
                        p.z()
                    );
                }
            }
        }
    }
    log::debug!(
        "BuilderSolid: {} shells (sizes: {:?})",
        shells.len(),
        shells.iter().map(Vec::len).collect::<Vec<_>>()
    );

    Ok(shells)
}

/// Dihedral angle selection at a non-manifold edge.
///
/// At an edge shared by 3+ faces, selects the face with the smallest
/// positive dihedral angle relative to the current face. This implements
/// clockwise face traversal around the edge.
pub fn get_face_off(
    topo: &Topology,
    edge_start: Point3,
    edge_end: Point3,
    current_face: FaceId,
    candidates: &[FaceId],
) -> Option<FaceId> {
    let edge_dir = edge_end - edge_start;
    let edge_len = edge_dir.length();
    if edge_len < 1e-12 {
        return candidates.first().copied();
    }
    let t = edge_dir * (1.0 / edge_len);

    let mid = Point3::new(
        (edge_start.x() + edge_end.x()) * 0.5,
        (edge_start.y() + edge_end.y()) * 0.5,
        (edge_start.z() + edge_end.z()) * 0.5,
    );

    // Compute bi-normal for current face: b = t × n (outward from face)
    let n_current = face_normal_at(topo, current_face, mid)?;
    let b_current = t.cross(n_current);
    let b_current_len = b_current.length();
    if b_current_len < 1e-12 {
        return candidates.first().copied();
    }
    let b_current = b_current * (1.0 / b_current_len);

    // Reference direction: the edge tangent itself. The dihedral angle is
    // measured around the edge, so the signed angle reference must be along t.
    // (n × b ≈ t for planar faces, but diverges for curved surfaces.)
    let d_ref = t;

    let mut best_face = None;
    let mut best_angle = f64::MAX;

    for &cand in candidates {
        let Some(n_cand) = face_normal_at(topo, cand, mid) else {
            continue;
        };
        let b_cand = t.cross(n_cand);
        let b_cand_len = b_cand.length();
        if b_cand_len < 1e-12 {
            continue;
        }
        let b_cand = b_cand * (1.0 / b_cand_len);

        // Signed angle from b_current to b_cand using d_ref as reference
        let mut angle = angle_with_ref(b_current, b_cand, d_ref);

        // Coplanar same-direction: small angle → natural neighbor (keep as-is)
        // Coplanar opposite-direction: angle ≈ π (keep as-is)
        // Only adjust truly zero angles (identical faces — shouldn't happen
        // since candidates exclude current_face)
        if angle.abs() < 1e-10 {
            angle = std::f64::consts::TAU; // deprioritize identical geometry
        }

        if angle < 0.0 {
            angle += std::f64::consts::TAU;
        }

        if angle < best_angle {
            best_angle = angle;
            best_face = Some(cand);
        }
    }

    best_face
}

/// Signed angle between two direction vectors using a reference axis.
///
/// Returns the angle from `d1` to `d2` measured around `d_ref`.
fn angle_with_ref(d1: Vec3, d2: Vec3, d_ref: Vec3) -> f64 {
    let cross = d1.cross(d2);
    let sin_val = cross.length();
    let cos_val = d1.dot(d2);

    let mut angle = sin_val.atan2(cos_val);

    if cross.dot(d_ref) < 0.0 {
        angle = -angle;
    }

    angle
}

/// Get face normal at a given 3D point (projects point to surface).
fn face_normal_at(topo: &Topology, face_id: FaceId, point: Point3) -> Option<Vec3> {
    let face = topo.face(face_id).ok()?;
    let surface = face.surface();

    if let FaceSurface::Plane { normal, .. } = surface {
        let n = if face.is_reversed() {
            -*normal
        } else {
            *normal
        };
        Some(n)
    } else {
        let (u, v) = surface.project_point(point)?;
        let mut n = surface.normal(u, v);
        if face.is_reversed() {
            n = -n;
        }
        Some(n)
    }
}

// ── Phase 3 ──────────────────────────────────────────────────────────

/// Robust outward-orientation test for a closed shell, independent of face
/// curvature and wire winding.
///
/// `signed_volume_of_shell` signs each face by its surface normal but integrates
/// the magnitude over the outer-wire CORNER vertices only — a fan that
/// under-samples (and can sign-flip) a doubly-curved band whose corners barely
/// bound the wrapped surface (the torus−box notch band reads negative despite
/// being outward). This computes the divergence-theorem flux `∮ P · n dA` per
/// face with a curvature-aware quadrature — a planar face from its corner fan
/// (exact), a curved face from a `(u, v)` GRID over its boundary's parameter box
/// with the local area element `|∂P/∂u × ∂P/∂v|` — so a wrapped band integrates
/// correctly. A closed outward shell yields a positive total (≈ 3·Volume); a
/// genuinely inward-oriented lone shell (a Cut leaving only a cavity component)
/// yields negative and is still rejected. Returns `None` when no face yields a
/// usable contribution so the caller falls back to the volume sign.
fn shell_is_outward_oriented(topo: &Topology, faces: &[FaceId]) -> Option<bool> {
    // Two readings per face, arbitrated at the end. The reversed flag is not
    // a reliable orientation datum on every path: boolean outputs circulate
    // with mixed flag-vs-winding populations that every solid-level oracle
    // accepts (the op3 spacer body: 37 of 50 planar faces disagree, yet it
    // is halfedge-clean with positive mesh volume). A Cut-minted cavity, by
    // contrast, is flag-flipped COHERENTLY (`SelectedFace::reversed` on
    // every kept tool face, wires untouched). So: when the flag-composed
    // and wire-only integrals agree, use that sign; when they disagree, a
    // near-total reversed-mass means the flags are the datum (the cavity),
    // otherwise they are rot and the wires are the datum.
    let mut flux = 0.0_f64;
    let mut flux_wire = 0.0_f64;
    let mut rev_mass = 0.0_f64;
    let mut tot_mass = 0.0_f64;
    let mut any = false;
    let trace = std::env::var("BK_FLUX").is_ok();
    // Positions are taken from the shell's own centre: a curved face
    // integrates over its boundary's whole parameter box, not its trimmed
    // patch, and that error scales with the distance to the origin used.
    let origin = shell_corner_box(topo, faces).map_or(
        Point3::new(0.0, 0.0, 0.0),
        brepkit_math::aabb::Aabb3::center,
    );
    for &fid in faces {
        // Only meaningful under BK_FLUX; skip the bookkeeping otherwise.
        let flux_before = if trace { flux } else { 0.0 };
        let Ok(face) = topo.face(fid) else { continue };
        let surface = face.surface();
        if let FaceSurface::Plane { .. } = surface {
            // Planar: corner fan from sampled boundary points is exact.
            let Ok(wire) = topo.wire(face.outer_wire()) else {
                continue;
            };
            let mut pts: Vec<Point3> = Vec::new();
            for oe in wire.edges() {
                let Ok(edge) = topo.edge(oe.edge()) else {
                    continue;
                };
                let (Ok(sv), Ok(ev)) = (topo.vertex(edge.start()), topo.vertex(edge.end())) else {
                    continue;
                };
                let (sp, ep) = (sv.point(), ev.point());
                // `evaluate_with_endpoints` takes the curve's OWN parameter
                // (raw knot/angle domain for everything but Line) — a raw
                // [0,1] fraction extrapolates a marched-section NURBS edge to
                // astronomical coordinates and the flux sign becomes noise.
                let (d0, d1) = edge.curve().domain_with_endpoints(sp, ep);
                for k in 0..4 {
                    let f = f64::from(k) / 4.0;
                    let f = if oe.is_forward() { f } else { 1.0 - f };
                    pts.push(
                        edge.curve()
                            .evaluate_with_endpoints((d1 - d0).madd(f, d0), sp, ep),
                    );
                }
            }
            if pts.len() < 3 {
                continue;
            }
            let centroid = {
                let n = pts.len() as f64;
                let mut c = Vec3::new(0.0, 0.0, 0.0);
                for p in &pts {
                    c += Vec3::new(p.x(), p.y(), p.z());
                }
                Point3::new(c.x() / n, c.y() / n, c.z() / n)
            };
            let n2 = newell_normal(&pts);
            let c_wire = planar_flux(topo, face, origin)
                .unwrap_or_else(|| 0.5 * (centroid - origin).dot(n2));
            let c_comp = if face.is_reversed() { -c_wire } else { c_wire };
            flux += c_comp;
            flux_wire += c_wire;
            tot_mass += c_wire.abs();
            if face.is_reversed() {
                rev_mass += c_wire.abs();
            }
            any = true;
        } else {
            // Curved: integrate over the boundary's (u, v) parameter box.
            let Ok(wire) = topo.wire(face.outer_wire()) else {
                continue;
            };
            let mut uvs: Vec<(f64, f64)> = Vec::new();
            for oe in wire.edges() {
                let Ok(edge) = topo.edge(oe.edge()) else {
                    continue;
                };
                let (Ok(sv), Ok(ev)) = (topo.vertex(edge.start()), topo.vertex(edge.end())) else {
                    continue;
                };
                let (sp, ep) = (sv.point(), ev.point());
                let (mut d0, mut d1) = edge.curve().domain_with_endpoints(sp, ep);
                // A closed circle's domain starts at its frame's parameter
                // 0, not at its vertex: run the full turn from the vertex.
                // Read from 0, a strut's rim stepped a quarter turn off the
                // seam line it meets, the box below spanned a turn and a
                // quarter, and the wall's flux came out negative.
                if let EdgeCurve::Circle(c) = edge.curve()
                    && (sp - ep).length() < 1e-9
                {
                    d0 = c.project(sp);
                    d1 = d0 + std::f64::consts::TAU;
                }
                // Traversal order (is_forward-aware), each edge's end taken
                // too: a loop running a whole turn then spans the whole
                // period, not all of it but its last step.
                for k in 0..=8 {
                    let f = f64::from(k) / 8.0;
                    let f = if oe.is_forward() { f } else { 1.0 - f };
                    let p = edge
                        .curve()
                        .evaluate_with_endpoints((d1 - d0).madd(f, d0), sp, ep);
                    if let Some((u, v)) = surface.project_point(p) {
                        if trace && (v.abs() > 1e6 || u.abs() > 1e6) {
                            log::debug!(
                                "  FLUXUV edge {:?} {} f={f} p=({:.3},{:.3},{:.3}) uv=({u:.3},{v:.3})",
                                oe.edge(),
                                edge.curve().type_tag(),
                                p.x(),
                                p.y(),
                                p.z()
                            );
                        }
                        uvs.push((u, v));
                    }
                }
            }
            if uvs.len() < 3 {
                continue;
            }
            // The samples arrive as principal values, so a sector that wraps
            // through the seam (a barrel keeping 300 degrees of its wall
            // after a bracket fuse) reads as nearly the whole period and the
            // box below integrates the wrong patch. Unwrap along the wire so
            // consecutive samples never jump a period.
            let (u_period, v_period) = match surface {
                FaceSurface::Cylinder(_) | FaceSurface::Cone(_) | FaceSurface::Sphere(_) => {
                    (Some(std::f64::consts::TAU), None)
                }
                FaceSurface::Torus(_) => (Some(std::f64::consts::TAU), Some(std::f64::consts::TAU)),
                FaceSurface::Plane { .. } | FaceSurface::Nurbs(_) => (None, None),
            };
            for i in 1..uvs.len() {
                let (pu, pv) = uvs[i - 1];
                let (u, v) = uvs[i];
                let u = u_period.map_or(u, |p| u - ((u - pu) / p).round() * p);
                let v = v_period.map_or(v, |p| v - ((v - pv) / p).round() * p);
                uvs[i] = (u, v);
            }
            let (u_lo, u_hi, mut v_lo, mut v_hi) = uvs.iter().fold(
                (f64::MAX, f64::MIN, f64::MAX, f64::MIN),
                |(ul, uh, vl, vh), &(u, v)| (ul.min(u), uh.max(u), vl.min(v), vh.max(v)),
            );
            // A sphere face whose loop winds the axis holds the pole on the
            // loop's left, which the box of its boundary never reaches (a
            // hemisphere's box is a sliver on its equator, and the face's
            // flux would drop out of the vote).
            if matches!(surface, FaceSurface::Sphere(_)) {
                match pole_on_left(&uvs) {
                    Some(v) if v > 0.0 => v_hi = v,
                    Some(v) => v_lo = v,
                    None => {}
                }
            }
            // A whole ring's outer wire is its two seam placeholders, one
            // vertex, so its box is a point and the ring would drop out of
            // the vote; it spans the torus's whole domain, holes and all.
            let (u_lo, u_hi, v_lo, v_hi) = if super::whole_ring(topo, fid).is_some() {
                (0.0, std::f64::consts::TAU, 0.0, std::f64::consts::TAU)
            } else {
                (u_lo, u_hi, v_lo, v_hi)
            };
            let rev_flag = face.is_reversed();
            let (n_u, n_v) = (24usize, 24usize);
            let du = (u_hi - u_lo) / n_u as f64;
            let dv = (v_hi - v_lo) / n_v as f64;
            if du.abs() < 1e-12 || dv.abs() < 1e-12 {
                continue;
            }
            let eps_u = du * 1e-3;
            let eps_v = dv * 1e-3;
            let mut raw_surf = 0.0_f64;
            for iu in 0..n_u {
                for iv in 0..n_v {
                    let u = u_lo + (iu as f64 + 0.5) * du;
                    let v = v_lo + (iv as f64 + 0.5) * dv;
                    let (Some(p), Some(pu1), Some(pu0), Some(pv1), Some(pv0)) = (
                        surface.evaluate(u, v),
                        surface.evaluate(u + eps_u, v),
                        surface.evaluate(u - eps_u, v),
                        surface.evaluate(u, v + eps_v),
                        surface.evaluate(u, v - eps_v),
                    ) else {
                        continue;
                    };
                    let dp_du = (pu1 - pu0) * (1.0 / (2.0 * eps_u));
                    let dp_dv = (pv1 - pv0) * (1.0 / (2.0 * eps_v));
                    let cross = dp_du.cross(dp_dv);
                    let da = cross.length() * du.abs() * dv.abs();
                    if da < 1e-20 {
                        continue;
                    }
                    let n = surface.normal(u, v);
                    raw_surf += da * (p - origin).dot(n);
                }
            }
            let r = if rev_flag { -1.0 } else { 1.0 };
            // Composed = the historical flag-on-stored-normal reading, so
            // every case the old vote accepted is unchanged whenever the
            // arbitration picks the composed side. Wire = winding on the
            // parameterization normal, purely geometric. A face without a
            // wire reading contributes its flag reading to both integrals,
            // and its reversed flag still counts toward the coherence mass —
            // a cavity made of wrap-around bands must not read as mixed
            // merely because its windings are unreadable.
            // Curved faces use the historical flag reading on BOTH sides:
            // the splitter's uv loop-winding conventions (raw-frame CW
            // handling, seam splits) make a split curved face's wire winding
            // a non-datum — the notched-torus band foil is the proof. Only
            // planar faces, whose traversal-ordered Newell reading is
            // frame-free, contribute an independent wire reading; their
            // reversed mass still feeds the coherence arbitration.
            let c_comp = r * raw_surf;
            let c_wire = c_comp;
            flux += c_comp;
            flux_wire += c_wire;
            tot_mass += c_wire.abs();
            if rev_flag {
                rev_mass += c_wire.abs();
            }
            any = true;
        }
        if trace {
            log::debug!(
                "growth shell FLUX face {fid:?} {} reversed={} d={:.4}",
                surface.type_tag(),
                face.is_reversed(),
                flux - flux_before
            );
            if (flux - flux_before).abs() > 1e12
                && let Ok(wire) = topo.wire(face.outer_wire())
            {
                for oe in wire.edges() {
                    if let Ok(edge) = topo.edge(oe.edge())
                        && let (Ok(sv), Ok(ev)) =
                            (topo.vertex(edge.start()), topo.vertex(edge.end()))
                    {
                        let (sp, ep) = (sv.point(), ev.point());
                        let (d0, d1) = edge.curve().domain_with_endpoints(sp, ep);
                        let mid =
                            edge.curve()
                                .evaluate_with_endpoints((d1 - d0).madd(0.5, d0), sp, ep);
                        log::debug!(
                            "  FLUXEDGE {:?} {} ({:.3},{:.3},{:.3})->({:.3},{:.3},{:.3}) mid=({:.3},{:.3},{:.3})",
                            oe.edge(),
                            edge.curve().type_tag(),
                            sp.x(),
                            sp.y(),
                            sp.z(),
                            ep.x(),
                            ep.y(),
                            ep.z(),
                            mid.x(),
                            mid.y(),
                            mid.z()
                        );
                    }
                }
            }
        }
    }
    // A flux this small next to the faces' own contributions is rounding:
    // it says nothing about which way the shell faces, however large or
    // slender the shell.
    let tiny = 1e-12 * tot_mass;
    if !any || (flux.abs() <= tiny && flux_wire.abs() <= tiny) {
        return None;
    }
    let outward = if (flux > 0.0) == (flux_wire > 0.0) {
        flux > 0.0
    } else if rev_mass > 0.95 * tot_mass {
        // A coherent global flip is a Cut-minted cavity: the flags ARE the
        // datum (every kept tool face flag-flipped, wires untouched).
        flux > 0.0
    } else {
        // Mixed flags contradicting the wires are rot; the wires are the
        // datum (the solid-level mesh, which every oracle trusts, reads
        // these shells positive).
        flux_wire > 0.0
    };
    if trace {
        log::debug!(
            "growth shell FLUX composed={flux:.4} wire={flux_wire:.4} rev_mass={:.3} -> outward={outward}",
            if tot_mass > 0.0 {
                rev_mass / tot_mass
            } else {
                0.0
            }
        );
    }
    Some(outward)
}

/// Three directions in general position for a containment vote.
const HOLD_RAYS: [Vec3; 3] = [
    Vec3::new(
        0.534_522_483_824_848_8,
        0.801_783_725_737_273_2,
        0.267_261_241_912_424_4,
    ),
    Vec3::new(
        -0.447_213_595_499_957_9,
        0.365_148_371_670_110_7,
        0.816_496_580_927_726,
    ),
    Vec3::new(
        0.620_173_672_946_042_4,
        -0.248_069_469_178_417,
        -0.744_208_407_535_250_9,
    ),
];

/// The midpoint of a shell's first edge, a point on the shell away from its
/// vertices.
fn shell_edge_point(topo: &Topology, faces: &[FaceId]) -> Option<Point3> {
    let face = topo.face(*faces.first()?).ok()?;
    let oe = *topo.wire(face.outer_wire()).ok()?.edges().first()?;
    let edge = topo.edge(oe.edge()).ok()?;
    let a = topo.vertex(edge.start()).ok()?.point();
    let b = topo.vertex(edge.end()).ok()?.point();
    let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
    Some(edge.curve().evaluate_with_endpoints(0.5 * (t0 + t1), a, b))
}

/// Whether every face of `shell` pairs off with another lying on it over
/// the same edges, the two facing apart: a fold of no thickness.
fn is_fold_shell(topo: &Topology, shell: &[FaceId]) -> bool {
    if shell.len() < 2 || !shell.len().is_multiple_of(2) {
        return false;
    }
    let edge_set = |fid: FaceId| -> Option<Vec<EdgeId>> {
        let face = topo.face(fid).ok()?;
        let mut edges = Vec::new();
        for wire in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
            edges.extend(topo.wire(wire).ok()?.edges().iter().map(OrientedEdge::edge));
        }
        edges.sort_unstable();
        Some(edges)
    };
    let Some(sets): Option<Vec<Vec<EdgeId>>> = shell.iter().map(|&f| edge_set(f)).collect() else {
        return false;
    };
    let tol = brepkit_math::tolerance::Tolerance::new();
    let mut paired = vec![false; shell.len()];
    for i in 0..shell.len() {
        if paired[i] {
            continue;
        }
        let Ok(fi) = topo.face(shell[i]) else {
            return false;
        };
        let twin = (i + 1..shell.len()).find(|&j| {
            !paired[j]
                && sets[i] == sets[j]
                && topo.face(shell[j]).is_ok_and(|fj| {
                    super::same_domain::surfaces_same_domain(fi.surface(), fj.surface(), tol)
                        .is_some_and(|same_dir| same_dir == (fi.is_reversed() != fj.is_reversed()))
                })
        });
        let Some(j) = twin else {
            return false;
        };
        paired[i] = true;
        paired[j] = true;
    }
    true
}

/// Classify shells as Growth (outer) or Hole (inner).
///
/// Uses signed volume: positive → outward normals (growth),
/// negative → inward normals (hole).
fn perform_areas(topo: &Topology, shells: &[Vec<FaceId>]) -> (Vec<Vec<FaceId>>, Vec<Vec<FaceId>>) {
    let mut growth = Vec::new();
    let mut holes = Vec::new();

    for shell in shells {
        if shell.is_empty() {
            continue;
        }

        let signed_vol = signed_volume_of_shell(topo, shell);

        // `signed_volume_of_shell` fans each face over its outer-wire CORNER
        // vertices, so its sign can mislead: a doubly-curved band whose
        // corners barely bound the wrapped surface (the torus−box notch band)
        // reads negative despite being outward, and a shell cornered in one
        // plane, or not at all, holds no fan volume. The curvature-robust
        // surface-normal flux (`shell_is_outward_oriented`) settles those,
        // with one reserve: a positive flat fan stands unless another shell
        // holds the shell, since the flux reads a curved face over its
        // boundary's parameter box, which a drilled ring's torus face does
        // not span.
        //
        // Whether another shell holds this one: most of three rays from a
        // point on its edge cross that shell an odd number of times.
        let held = || {
            shell_edge_point(topo, shell).is_none_or(|p| {
                shells.iter().any(|other| {
                    !std::ptr::eq(other, shell)
                        && crate::classifier::RayCastGeoms::of_faces(topo, other).is_ok_and(|g| {
                            HOLD_RAYS
                                .iter()
                                .filter(|&&d| crate::classifier::ray_parity_cached(&g, p, d).0)
                                .count()
                                >= 2
                        })
                })
            })
        };
        let is_growth = if !has_corner_fan(topo, shell) {
            // No face has three corners (a cavity of a cap and its disc,
            // each bounded by one circle), so the fan holds no volume and
            // its sign says nothing: the surface-normal flux decides.
            shell_is_outward_oriented(topo, shell).unwrap_or(true)
        } else if !corner_fan_holds_holes(topo, shell) {
            // A face whose holes outmeasure it on their corners leaves the
            // fan no polyhedron to read: the surface-normal flux, which
            // takes every loop's exact area, decides.
            shell_is_outward_oriented(topo, shell).unwrap_or(signed_vol >= 0.0)
        } else if signed_vol >= 0.0 {
            // Positive corner-fan volume already reads outward — keep the
            // historical behaviour for every solid that integrates cleanly
            // (planar, and curved shells whose constant-v boundaries the fan
            // captures, e.g. the sphere − through-cylinder band). A flat fan's
            // sign is rounding, though: a shell another shell holds whose flux
            // reads inward is a cavity (a ball's two hemispheres, cornered
            // only on their equator).
            !(shells.len() > 1
                && fan_is_flat(topo, shell, signed_vol)
                && shell_is_outward_oriented(topo, shell) == Some(false)
                && held())
        } else if shells.len() == 1 || fan_is_flat(topo, shell, signed_vol) {
            // A LONE shell read NEGATIVE: either it is genuinely inward (a Cut
            // leaving only a cavity component — must be rejected) or its
            // corner-fan volume sign-flipped on a doubly-curved band whose
            // corners barely bound the wrapped surface (the torus−box notch
            // band). Disambiguate with the curvature-robust surface-normal flux;
            // fall back to the (negative) volume sign if it is inconclusive.
            shell_is_outward_oriented(topo, shell).unwrap_or(false)
        } else {
            // Multi-shell: a negative shell is the tool's interior cavity
            // (hole), unless it cannot be one. A cavity lies inside another
            // shell, so a shell no other shell holds (most of three rays
            // from a point on its edge crossing that shell an odd number of
            // times), whose flux reads outward, is a lump whose corner fan
            // flipped: the ball less a column with a corner inside it leaves
            // the wedge past the corner's two walls, curved faces cornered
            // only on its rims.
            !held() && shell_is_outward_oriented(topo, shell) == Some(true)
        };
        if std::env::var("BK_AREAS").is_ok() {
            let mut mix: HashMap<&str, usize> = HashMap::new();
            for &fid in shell {
                if let Ok(f) = topo.face(fid) {
                    *mix.entry(f.surface().type_tag()).or_default() += 1;
                }
            }
            let mut mix: Vec<_> = mix.into_iter().collect();
            mix.sort_unstable();
            log::debug!(
                "growth shell AREAS shell faces={} mix={mix:?} signed_vol={signed_vol:.6} lone={} outward={:?} -> {}",
                shell.len(),
                shells.len() == 1,
                shell_is_outward_oriented(topo, shell),
                if is_growth { "growth" } else { "hole" }
            );
        }
        if is_growth {
            growth.push(shell.clone());
        } else {
            holes.push(shell.clone());
        }
    }

    log::debug!(
        "BuilderSolid: {} growth shells, {} hole shells",
        growth.len(),
        holes.len()
    );

    (growth, holes)
}

/// The diagonal of the box around a shell's boundary: every edge sampled at
/// its quarter points, so a closed circle or an arc bounding a curved face
/// counts its full span.
fn shell_extent(topo: &Topology, faces: &[FaceId]) -> f64 {
    let points = faces
        .iter()
        .filter_map(|&fid| topo.face(fid).ok())
        .flat_map(|face| {
            std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied())
        })
        .filter_map(|wid| topo.wire(wid).ok())
        .flat_map(|wire| wire.edges().to_vec())
        .filter_map(|oe| topo.edge(oe.edge()).ok())
        .filter_map(|edge| {
            let ends = topo
                .vertex(edge.start())
                .ok()
                .zip(topo.vertex(edge.end()).ok())
                .map(|(a, b)| (a.point(), b.point()));
            ends.map(|(a, b)| {
                let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
                let at = |f: f64| {
                    edge.curve()
                        .evaluate_with_endpoints((t1 - t0).madd(f, t0), a, b)
                };
                [a, b, at(0.25), at(0.5), at(0.75)]
            })
        })
        .flatten();
    brepkit_math::aabb::Aabb3::try_from_points(points).map_or(0.0, |b| (b.max - b.min).length())
}

/// The box of a shell's outer-wire corners, if it has one and each is
/// finite.
fn shell_corner_box(topo: &Topology, faces: &[FaceId]) -> Option<brepkit_math::aabb::Aabb3> {
    let corners = faces
        .iter()
        .filter_map(|&fid| topo.face(fid).ok())
        .filter_map(|face| topo.wire(face.outer_wire()).ok())
        .flat_map(|wire| wire.edges().to_vec())
        .filter_map(|oe| topo.edge(oe.edge()).ok())
        .filter_map(|edge| topo.vertex(edge.start()).ok())
        .map(brepkit_topology::vertex::Vertex::point);
    brepkit_math::aabb::Aabb3::try_from_points(corners)
}

/// Whether any face of a shell has three corners on its outer wire, so the
/// corner fan of `signed_volume_of_shell` spans some volume.
fn has_corner_fan(topo: &Topology, faces: &[FaceId]) -> bool {
    faces.iter().any(|&fid| {
        topo.face(fid)
            .and_then(|face| topo.wire(face.outer_wire()))
            .is_ok_and(|wire| wire.edges().len() >= 3)
    })
}

/// Whether a shell's corner-fan volume is rounding next to its extent. The
/// fan's tetrahedra reach the world origin, so its rounding grows with the
/// shell's distance from it.
fn fan_is_flat(topo: &Topology, faces: &[FaceId], signed_vol: f64) -> bool {
    let Some(bbox) = shell_corner_box(topo, faces) else {
        return false;
    };
    let extent = (bbox.max - bbox.min).length();
    let reach = extent + (bbox.center() - Point3::new(0.0, 0.0, 0.0)).length();
    signed_vol.abs() <= 1e-9 * extent * reach * reach
}

/// Whether a shell is closed: every quantized boundary edge is shared by an
/// even number of the shell's own faces (a watertight, manifold lump).
fn shell_is_closed(topo: &Topology, faces: &[FaceId]) -> bool {
    let mut edge_counts: HashMap<VPair, u32> = HashMap::new();
    for &fid in faces {
        let Ok(keys) = face_edge_keys(topo, fid) else {
            return false;
        };
        for key in keys {
            *edge_counts.entry(key).or_default() += 1;
        }
    }
    !edge_counts.is_empty() && edge_counts.values().all(|&c| c % 2 == 0)
}

/// Whether an open piece is a web across a `shell` that is whole without it,
/// not a part of some other lump's boundary: it runs along an edge that two of
/// the shell's faces share, or has no vertex of its own (the disc in a socket's
/// mouth, where a pin in the socket is all that the mouth meets).
fn hangs_on(topo: &Topology, piece: &[FaceId], shell: brepkit_topology::shell::ShellId) -> bool {
    let bounds = |faces: &[FaceId]| {
        let mut uses: HashMap<EdgeId, u32> = HashMap::new();
        let mut vertices = HashSet::new();
        for &f in faces {
            let Ok(face) = topo.face(f) else { continue };
            for w in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
                for oe in topo.wire(w).map_or(&[][..], |w| w.edges()) {
                    *uses.entry(oe.edge()).or_default() += 1;
                    vertices.extend(
                        topo.edge(oe.edge())
                            .map(|e| [e.start(), e.end()])
                            .into_iter()
                            .flatten(),
                    );
                }
            }
        }
        (uses, vertices)
    };
    let Ok((shared, held)) = topo.shell(shell).map(|s| bounds(s.faces())) else {
        return false;
    };
    let (own, corners) = bounds(piece);
    corners.is_subset(&held)
        || own
            .keys()
            .any(|e| shared.get(e).is_some_and(|&uses| uses >= 2))
}

/// Newell's method normal for a polygon (unnormalized; magnitude = 2·area).
/// Robust to non-planar / non-convex loops.
fn newell_normal(verts: &[Point3]) -> Vec3 {
    let n = verts.len();
    let mut nx = 0.0;
    let mut ny = 0.0;
    let mut nz = 0.0;
    for i in 0..n {
        let a = verts[i];
        let b = verts[(i + 1) % n];
        nx += (a.y() - b.y()) * (a.z() + b.z());
        ny += (a.z() - b.z()) * (a.x() + b.x());
        nz += (a.x() - b.x()) * (a.y() + b.y());
    }
    Vec3::new(nx, ny, nz)
}

/// A planar face's share of the flux `∮ (p - origin) · n dA`, read on its
/// wire's winding: its plane's offset from `origin` times its loops' exact
/// signed area, holes taken out, so it does not depend on how the loops are
/// split into edges. `None` when a loop's area cannot be read.
fn planar_flux(topo: &Topology, face: &Face, origin: Point3) -> Option<f64> {
    let FaceSurface::Plane { normal, d } = face.surface() else {
        return None;
    };
    let frame =
        brepkit_math::frame::Frame3::from_normal(Point3::new(0.0, 0.0, 0.0), *normal).ok()?;
    let area = |w| {
        brepkit_topology::planar::wire_area_2d(topo, w, frame.x, frame.y)
            .ok()
            .flatten()
    };
    let outer = area(face.outer_wire())?;
    let holes = face
        .inner_wires()
        .iter()
        .map(|&w| area(w).map(f64::abs))
        .sum::<Option<f64>>()?;
    let net = outer.signum() * (outer.abs() - holes).max(0.0);
    let offset = d - normal.dot(Vec3::new(origin.x(), origin.y(), origin.z()));
    Some(offset * net)
}

/// The area of the polygon on a loop's corners: 0 on fewer than three.
fn corner_area(topo: &Topology, wire: WireId) -> Option<f64> {
    let mut corners = Vec::new();
    for oe in topo.wire(wire).ok()?.edges() {
        let edge = topo.edge(oe.edge()).ok()?;
        corners.push(topo.vertex(oe.oriented_start(edge)).ok()?.point());
    }
    Some(if corners.len() < 3 {
        0.0
    } else {
        0.5 * newell_normal(&corners).length()
    })
}

/// The share of a planar face's corner polygon that is face rather than
/// hole: the polygon's area less its holes' polygons', over its own; 1
/// without holes or when the outer loop has no polygon. The corner fan
/// integrates a planar face over its outer loop's corners alone; scaled by
/// this it counts its holes, which on a holed part far from the origin can
/// outweigh whole walls. The fan is the volume of the polyhedron on the
/// shell's vertices, which closes, and so reads the same wherever the shell
/// sits, only while a hole is cut by those same corners: a round hole and
/// the floor of its pocket, each on fewer than three corners, drop out
/// together.
fn planar_corner_share(topo: &Topology, face: &Face) -> f64 {
    if face.inner_wires().is_empty() || !matches!(face.surface(), FaceSurface::Plane { .. }) {
        return 1.0;
    }
    let Some(outer) = corner_area(topo, face.outer_wire()).filter(|&a| a > 0.0) else {
        return 1.0;
    };
    let holes: f64 = face
        .inner_wires()
        .iter()
        .filter_map(|&w| corner_area(topo, w))
        .sum();
    ((outer - holes) / outer).clamp(0.0, 1.0)
}

/// Whether every planar face's holes cut its corner polygon. A ring whose
/// rim is split into fewer pieces than its hole (a triangle on the rim, a
/// square on the hole) has holes outmeasuring its outline on their corners:
/// no polygon on those corners is the face, and the fan's sign says nothing.
fn corner_fan_holds_holes(topo: &Topology, faces: &[FaceId]) -> bool {
    faces.iter().all(|&fid| {
        let Ok(face) = topo.face(fid) else {
            return true;
        };
        if face.inner_wires().is_empty() || !matches!(face.surface(), FaceSurface::Plane { .. }) {
            return true;
        }
        let holes: f64 = face
            .inner_wires()
            .iter()
            .filter_map(|&w| corner_area(topo, w))
            .sum();
        holes <= 0.0 || corner_area(topo, face.outer_wire()).is_some_and(|outer| outer > holes)
    })
}

/// The latitude of the pole a sphere face's loop holds on its left, from
/// the loop's samples in `(u, v)`: a loop winding the axis toward +u holds
/// the north pole there. `None` when the loop does not wind the axis. A
/// sample at a pole has no longitude, and stepping through one could count
/// a turn the loop never makes, so those are passed over.
fn pole_on_left(uvs: &[(f64, f64)]) -> Option<f64> {
    use std::f64::consts::{FRAC_PI_2, PI, TAU};
    let off_pole: Vec<f64> = uvs
        .iter()
        .filter(|&&(_, v)| v.abs() < FRAC_PI_2 - 1e-6)
        .map(|&(u, _)| u)
        .collect();
    let progress: f64 = off_pole
        .iter()
        .zip(off_pole.iter().cycle().skip(1))
        .map(|(a, b)| (b - a + PI).rem_euclid(TAU) - PI)
        .sum();
    if progress > PI {
        Some(FRAC_PI_2)
    } else if progress < -PI {
        Some(-FRAC_PI_2)
    } else {
        None
    }
}

/// The outward normal of a sphere face whose outer loop winds the sphere's
/// axis, read at the pole the loop holds. The loop's corners centre on the
/// axis, at the sphere's centre for a hemisphere, where every point of the
/// sphere is equally near and no normal can be read. Past a hemisphere they
/// project to the pole the face does not hold.
fn sphere_pole_normal(topo: &Topology, face: &Face) -> Option<Vec3> {
    let surface = face.surface();
    if !matches!(surface, FaceSurface::Sphere(_)) {
        return None;
    }
    let wire = topo.wire(face.outer_wire()).ok()?;
    let mut uvs = Vec::new();
    for oe in wire.edges() {
        let edge = topo.edge(oe.edge()).ok()?;
        let sp = topo.vertex(edge.start()).ok()?.point();
        let ep = topo.vertex(edge.end()).ok()?.point();
        let (d0, d1) = edge.curve().domain_with_endpoints(sp, ep);
        for k in 0..8 {
            let f = f64::from(k) / 8.0;
            let f = if oe.is_forward() { f } else { 1.0 - f };
            let p = edge
                .curve()
                .evaluate_with_endpoints((d1 - d0).madd(f, d0), sp, ep);
            uvs.extend(surface.project_point(p));
        }
    }
    let n = surface.normal(0.0, pole_on_left(&uvs)?);
    Some(if face.is_reversed() { -n } else { n })
}

/// Compute a signed volume estimate for a shell using the divergence theorem.
///
/// Positive = outward-oriented normals (growth shell).
/// Negative = inward-oriented normals (hole shell).
///
/// Each face's fan-triangulation contribution is oriented by the face's actual
/// geometric surface normal (which already accounts for `is_reversed`), not by
/// the raw outer-wire winding. The two agree for solids built with a
/// CCW-against-the-outward-normal convention (e.g. `make_box`), but diverge for
/// equally valid solids whose wires were wound the other way (e.g. a profile
/// extruded *opposite* its face normal). Trusting the wire winding alone made
/// such a solid read as negative volume, so every shell of a fuse that
/// consumed it got misclassified as a hole and assembly failed. Anchoring the
/// sign to the surface normal makes the classifier construction-independent.
fn signed_volume_of_shell(topo: &Topology, faces: &[FaceId]) -> f64 {
    let mut volume = 0.0;

    for &fid in faces {
        let Ok(face) = topo.face(fid) else { continue };
        let Ok(wire) = topo.wire(face.outer_wire()) else {
            continue;
        };

        let mut verts = Vec::new();
        for oe in wire.edges() {
            let Ok(edge) = topo.edge(oe.edge()) else {
                continue;
            };
            let vid = oe.oriented_start(edge);
            if let Ok(v) = topo.vertex(vid) {
                verts.push(v.point());
            }
        }

        if verts.len() < 3 {
            continue;
        }

        // Sign the contribution by the face's outward geometric normal rather
        // than the wire winding. Use the wire's centroid as the projection
        // point so curved-surface normals are evaluated near the face interior.
        let centroid = {
            let mut c = Vec3::new(0.0, 0.0, 0.0);
            for v in &verts {
                c = Vec3::new(c.x() + v.x(), c.y() + v.y(), c.z() + v.z());
            }
            let inv = 1.0 / verts.len() as f64;
            Point3::new(c.x() * inv, c.y() * inv, c.z() * inv)
        };
        let wound_normal = newell_normal(&verts);
        let reading =
            sphere_pole_normal(topo, face).or_else(|| face_normal_at(topo, fid, centroid));
        let sign = match reading {
            // Flip when the wire winds opposite the outward normal so the
            // fan tets are consistent with the divergence-theorem convention.
            Some(outward) if wound_normal.dot(outward) < 0.0 => -1.0,
            Some(_) => 1.0,
            // No geometric normal available (degenerate face): fall back to the
            // legacy is_reversed sign.
            None => {
                if face.is_reversed() {
                    -1.0
                } else {
                    1.0
                }
            }
        };
        let sign = sign * planar_corner_share(topo, face);
        let v0 = verts[0];
        for i in 1..verts.len() - 1 {
            let v1 = verts[i];
            let v2 = verts[i + 1];
            // Signed volume of tetrahedron with the origin as apex.
            volume += sign
                * (v0.x() * (v1.y() * v2.z() - v2.y() * v1.z())
                    + v1.x() * (v2.y() * v0.z() - v0.y() * v2.z())
                    + v2.x() * (v0.y() * v1.z() - v1.y() * v0.z()));
        }
    }

    volume / 6.0
}

// ── Phase 4 ──────────────────────────────────────────────────────────

/// Quantized traversal-order endpoint positions for each oriented edge.
fn oriented_edge_endpoints(topo: &Topology, oes: &[OrientedEdge]) -> Option<Vec<(QPos, QPos)>> {
    let mut ends = Vec::with_capacity(oes.len());
    for oe in oes {
        let edge = topo.edge(oe.edge()).ok()?;
        let sp = topo.vertex(oe.oriented_start(edge)).ok()?.point();
        let ep = topo.vertex(oe.oriented_end(edge)).ok()?.point();
        ends.push((quantize_point(sp, MERGE_TOL), quantize_point(ep, MERGE_TOL)));
    }
    Some(ends)
}

/// Whether a list of oriented edges forms a closed loop in quantized-position
/// space: every endpoint chains to the next and the last closes back to the
/// first. Used to derive a wire's `closed` flag after normalization rather
/// than asserting it unconditionally.
fn oriented_edges_form_closed_loop(topo: &Topology, oes: &[OrientedEdge]) -> bool {
    let Some(ends) = oriented_edge_endpoints(topo, oes) else {
        return false;
    };
    let n = ends.len();
    if n == 0 {
        return false;
    }
    (0..n).all(|i| ends[i].1 == ends[(i + 1) % n].0)
}

/// Whether any oriented edge (same `EdgeId` and direction) appears more than
/// once in the list. Such a wire cannot be a simple loop: the repeat encloses
/// zero area and marks degenerate hole debris from coplanar section splitting.
fn has_repeated_oriented_edge(oes: &[OrientedEdge]) -> bool {
    let mut seen: HashSet<(usize, bool)> = HashSet::with_capacity(oes.len());
    for oe in oes {
        if !seen.insert((oe.edge().index(), oe.is_forward())) {
            return true;
        }
    }
    false
}

/// Remove cyclically-adjacent (edge, +dir)/(edge, -dir) pairs from every
/// face wire; drop faces whose outer wire collapses below 3 edges and inner
/// wires that collapse entirely.
fn excise_out_and_back_spurs(
    topo: &mut Topology,
    face_ids: &mut Vec<FaceId>,
    sources: &mut Vec<Option<FaceId>>,
) {
    let excise =
        |oes: &mut Vec<OrientedEdge>, seam: Option<brepkit_topology::edge::EdgeId>| -> bool {
            let mut changed = false;
            loop {
                let n = oes.len();
                if n < 2 {
                    return changed;
                }
                let mut removed = false;
                for i in 0..n {
                    let j = (i + 1) % n;
                    if i != j
                        && oes[i].edge() == oes[j].edge()
                        && oes[i].is_forward() != oes[j].is_forward()
                        && Some(oes[i].edge()) != seam
                    {
                        let (hi, lo) = if i > j { (i, j) } else { (j, i) };
                        oes.remove(hi);
                        oes.remove(lo);
                        removed = true;
                        changed = true;
                        break;
                    }
                }
                if !removed {
                    return changed;
                }
            }
        };

    let mut drop: Vec<usize> = Vec::new();
    for (fi, &fid) in face_ids.iter().enumerate() {
        let Ok(face) = topo.face(fid) else { continue };
        // A whole ring's seam pair collapses onto one vertex, which reads as
        // an out-and-back spur but bounds the full torus.
        let ring = super::whole_ring(topo, fid).is_some();
        let outer_wid = face.outer_wire();
        let inner_wids: Vec<WireId> = face.inner_wires().to_vec();
        let seam = pointed_cone_seam(topo, fid);

        let mut outer = match topo.wire(outer_wid) {
            Ok(w) => w.edges().to_vec(),
            Err(_) => continue,
        };
        if !ring && excise(&mut outer, seam) {
            if outer.len() < 3 {
                drop.push(fi);
                continue;
            }
            let closed = oriented_edges_form_closed_loop(topo, &outer);
            if let (Ok(new_wire), Ok(slot)) = (
                brepkit_topology::wire::Wire::new(outer, closed),
                topo.wire_mut(outer_wid),
            ) {
                *slot = new_wire;
            }
        }
        let mut kept_inners: Vec<WireId> = Vec::with_capacity(inner_wids.len());
        let mut inners_changed = false;
        for wid in inner_wids {
            let Ok(inner_wire) = topo.wire(wid) else {
                kept_inners.push(wid);
                continue;
            };
            let mut inner = inner_wire.edges().to_vec();
            if excise(&mut inner, None) {
                if inner.len() < 3 {
                    // The hole WAS the excursion (a zero-width slit): dropping
                    // it entirely is the only consistent outcome — writing the
                    // shrunken (or original) wire back would leave the spur.
                    inners_changed = true;
                    continue;
                }
                let closed = oriented_edges_form_closed_loop(topo, &inner);
                if let (Ok(new_wire), Ok(slot)) = (
                    brepkit_topology::wire::Wire::new(inner, closed),
                    topo.wire_mut(wid),
                ) {
                    *slot = new_wire;
                }
            }
            kept_inners.push(wid);
        }
        if inners_changed && let Ok(f) = topo.face_mut(fid) {
            *f.inner_wires_mut() = kept_inners;
        }
    }
    for &fi in drop.iter().rev() {
        log::debug!(
            "excise_out_and_back_spurs: dropping slit face {:?}",
            face_ids[fi]
        );
        face_ids.remove(fi);
        sources.remove(fi);
    }
}

/// The seam of a face whose outer wire is its one closed rim and a single
/// edge from the rim's vertex run out and back to one of `poles`: a dome
/// opened along a seam to its pole.
fn dome_seam(
    topo: &Topology,
    face: &brepkit_topology::face::Face,
    poles: &[Point3],
) -> Option<brepkit_topology::edge::EdgeId> {
    let wire = topo.wire(face.outer_wire()).ok()?;
    let [a, b, c] = wire.edges() else {
        return None;
    };
    let closed = |oe: &OrientedEdge| topo.edge(oe.edge()).is_ok_and(|e| e.start() == e.end());
    // The rim sits between the seam's two runs, wherever the wire starts.
    let (rim, out, back) = [(b, c, a), (c, a, b), (a, b, c)]
        .into_iter()
        .find(|(rim, _, _)| closed(rim))?;
    let seam = topo.edge(out.edge()).ok()?;
    let rim_vertex = topo.edge(rim.edge()).ok()?.start();
    let tip = if seam.start() == rim_vertex {
        seam.end()
    } else if seam.end() == rim_vertex {
        seam.start()
    } else {
        return None;
    };
    let tip = topo.vertex(tip).ok()?.point();
    (out.edge() == back.edge()
        && out.is_forward() != back.is_forward()
        && tip != topo.vertex(rim_vertex).ok()?.point()
        && poles.iter().any(|&p| (tip - p).length() < MERGE_TOL))
    .then_some(out.edge())
}

/// The points a B-spline surface collapses to: each boundary row or column
/// of its control net whose points all coincide.
fn nurbs_poles(surface: &brepkit_math::nurbs::surface::NurbsSurface) -> Vec<Point3> {
    let net = surface.control_points();
    let (Some(first), Some(last)) = (net.first(), net.last()) else {
        return Vec::new();
    };
    let column = |j: usize| net.iter().filter_map(move |row| row.get(j).copied());
    let width = first.len();
    let rows: [Vec<Point3>; 4] = [
        first.clone(),
        last.clone(),
        column(0).collect(),
        column(width.saturating_sub(1)).collect(),
    ];
    rows.into_iter()
        .filter_map(|row| {
            let p = *row.first()?;
            row.iter()
                .all(|&q| (q - p).length() < MERGE_TOL)
                .then_some(p)
        })
        .collect()
}

/// A pointed cone face's seam, or a spherical cap's: the line or meridian
/// its outer wire runs up to the apex or pole and straight back down, which
/// reads like a spur but is the cut the surface is opened along.
fn pointed_cone_seam(topo: &Topology, fid: FaceId) -> Option<brepkit_topology::edge::EdgeId> {
    use brepkit_topology::edge::EdgeCurve;
    use brepkit_topology::face::FaceSurface;

    let face = topo.face(fid).ok()?;
    let points: Vec<Point3> = match face.surface() {
        FaceSurface::Cone(cone) => vec![cone.apex()],
        FaceSurface::Sphere(sphere) => {
            let pole = sphere.z_axis() * sphere.radius();
            vec![sphere.center() + pole, sphere.center() - pole]
        }
        // A B-spline dome read from a file: one closed rim, its seam run up
        // to the pole and back down.
        FaceSurface::Nurbs(surface) => return dome_seam(topo, face, &nurbs_poles(surface)),
        _ => return None,
    };
    topo.wire(face.outer_wire())
        .ok()?
        .edges()
        .iter()
        .map(OrientedEdge::edge)
        .find(|&eid| {
            topo.edge(eid).is_ok_and(|edge| {
                matches!(edge.curve(), EdgeCurve::Line | EdgeCurve::Circle(_))
                    && edge.start() != edge.end()
                    && [edge.start(), edge.end()].iter().any(|&v| {
                        topo.vertex(v).is_ok_and(|vertex| {
                            points
                                .iter()
                                .any(|&p| (vertex.point() - p).length() < MERGE_TOL)
                        })
                    })
            })
        })
}

/// Iteratively remove edges that cannot belong to any closed loop: in a
/// closed wire every endpoint position has even degree >= 2, so an edge with
/// a degree-1 endpoint is dangling debris (e.g. a stray section edge left in
/// a face wire by coplanar splitting). Returns `true` if any edge was removed.
fn prune_dangling_edges(topo: &Topology, oes: &mut Vec<OrientedEdge>) -> bool {
    let mut changed = false;
    loop {
        let Some(ends) = oriented_edge_endpoints(topo, oes) else {
            return changed;
        };
        let mut degree: HashMap<QPos, usize> = HashMap::new();
        for (s, e) in &ends {
            *degree.entry(*s).or_insert(0) += 1;
            *degree.entry(*e).or_insert(0) += 1;
        }
        let keep: Vec<bool> = ends
            .iter()
            .map(|(s, e)| {
                degree.get(s).copied().unwrap_or(0) >= 2 && degree.get(e).copied().unwrap_or(0) >= 2
            })
            .collect();
        if keep.iter().all(|&k| k) {
            return changed;
        }
        let mut idx = 0;
        oes.retain(|_| {
            let k = keep[idx];
            idx += 1;
            k
        });
        changed = true;
        if oes.is_empty() {
            return changed;
        }
    }
}

/// Reorder oriented edges into sequential traversal order by quantized
/// endpoint position. Wires assembled from section edges can carry a
/// geometrically closed loop whose edge list is permuted (each edge
/// correctly oriented but stored out of chain order); downstream
/// wire-closure validation and polygon walks assume sequential order.
/// Lists that are not a single unambiguous closed chain are left untouched.
/// Returns `true` if the order changed.
fn order_edges_sequential(topo: &Topology, oes: &mut Vec<OrientedEdge>) -> bool {
    let n = oes.len();
    if n < 3 {
        return false;
    }
    let Some(ends) = oriented_edge_endpoints(topo, oes) else {
        return false;
    };
    if (0..n).all(|i| ends[i].1 == ends[(i + 1) % n].0) {
        return false;
    }
    let mut by_start: HashMap<QPos, usize> = HashMap::with_capacity(n);
    for (i, (s, _)) in ends.iter().enumerate() {
        if by_start.insert(*s, i).is_some() {
            return false;
        }
    }
    let mut order = Vec::with_capacity(n);
    let mut used = vec![false; n];
    let mut cur = 0usize;
    loop {
        order.push(cur);
        used[cur] = true;
        if order.len() == n {
            break;
        }
        let Some(&j) = by_start.get(&ends[cur].1) else {
            return false;
        };
        if used[j] {
            return false;
        }
        cur = j;
    }
    if ends[cur].1 != ends[order[0]].0 {
        return false;
    }
    *oes = order.iter().map(|&i| oes[i]).collect();
    true
}

/// Normalize a face's wires before final assembly: prune dangling debris
/// edges, drop inner wires that cannot form a loop, and restore sequential
/// edge order. The outer wire is never emptied — if pruning would remove
/// all of its edges the face is left untouched.
fn normalize_face_wires(topo: &mut Topology, fid: FaceId) {
    let Ok(face) = topo.face(fid) else { return };
    let outer_wid = face.outer_wire();
    let inner_wids: Vec<WireId> = face.inner_wires().to_vec();

    let load = |topo: &Topology, wid: WireId| -> Option<Vec<OrientedEdge>> {
        topo.wire(wid).ok().map(|w| w.edges().to_vec())
    };

    let Some(mut outer_oes) = load(topo, outer_wid) else {
        return;
    };
    let orig_outer = outer_oes.clone();
    let pruned = prune_dangling_edges(topo, &mut outer_oes);
    let outer_pruned = if outer_oes.is_empty() {
        outer_oes = orig_outer;
        false
    } else {
        pruned
    };
    let outer_changed = outer_pruned | order_edges_sequential(topo, &mut outer_oes);

    // Normalize each inner wire. A wire whose edges all prune away is dropped
    // (it could never form a loop). A wire that fails to load is kept as-is
    // rather than silently discarded, so a transient lookup error never
    // deletes hole geometry. Surviving wires reuse their original WireId by
    // overwriting in place, which avoids orphaning entries in the append-only
    // arena.
    //
    // An inner wire that lists the same oriented edge more than once is
    // degenerate hole debris (e.g. coplanar band-splitting can emit a single
    // section edge twice in the same direction, enclosing zero area). It
    // carries no real hole, so it is dropped. This is deliberately narrow:
    // valid hole wires never repeat an oriented edge, so genuine holes — even
    // ones whose edge order is permuted — are preserved. Outer wires are never
    // dropped this way; a malformed outer wire must survive to the acceptance
    // gate, which can fall the whole result back to mesh.
    let mut inners_changed = false;
    let mut kept_inner_wids: Vec<WireId> = Vec::with_capacity(inner_wids.len());
    let mut normalized_inners: Vec<(WireId, Vec<OrientedEdge>)> = Vec::new();
    for wid in &inner_wids {
        let Some(mut oes) = load(topo, *wid) else {
            kept_inner_wids.push(*wid);
            continue;
        };
        if has_repeated_oriented_edge(&oes) {
            inners_changed = true;
            continue;
        }
        let changed = prune_dangling_edges(topo, &mut oes);
        if oes.is_empty() {
            inners_changed = true;
            continue;
        }
        if changed | order_edges_sequential(topo, &mut oes) {
            inners_changed = true;
            normalized_inners.push((*wid, oes));
        }
        kept_inner_wids.push(*wid);
    }

    if !outer_changed && !inners_changed {
        return;
    }

    // Overwrite the outer wire in place (reuse its WireId) so the face's wire
    // references stay valid and no arena entry is orphaned.
    if outer_changed {
        let closed = oriented_edges_form_closed_loop(topo, &outer_oes);
        if let (Ok(new_outer), Ok(slot)) = (
            brepkit_topology::wire::Wire::new(outer_oes, closed),
            topo.wire_mut(outer_wid),
        ) {
            *slot = new_outer;
        }
    }

    for (wid, oes) in normalized_inners {
        let closed = oriented_edges_form_closed_loop(topo, &oes);
        if let (Ok(new_inner), Ok(slot)) = (
            brepkit_topology::wire::Wire::new(oes, closed),
            topo.wire_mut(wid),
        ) {
            *slot = new_inner;
        }
    }

    // Only the inner-wire *list* changes when empties were dropped; the face
    // already points at the (in-place updated) outer and surviving wires.
    if kept_inner_wids.len() != inner_wids.len()
        && let Ok(f) = topo.face_mut(fid)
    {
        *f.inner_wires_mut() = kept_inner_wids;
    }
}

/// Final assembly: build Solid from growth + hole shells.
/// `BK_OPEN_SHELL=1`: describe an open growth shell before the assembly aborts.
///
/// The abort message carries only a face count, which says nothing about WHY
/// the lump failed to pair. This prints each face's surface kind and a
/// representative point, then every unpaired edge with its curve kind and
/// endpoints — enough to tell a stray sliver from a real chunk, and to spot
/// near-duplicate junction vertices.
fn log_open_growth_shell(
    topo: &Topology,
    gs: &[FaceId],
    all: &[FaceId],
    face_source: &HashMap<FaceId, Option<FaceId>>,
) {
    if std::env::var("BK_OPEN_SHELL").is_err() {
        return;
    }
    let in_lump: HashSet<FaceId> = gs.iter().copied().collect();
    let mut uses: HashMap<EdgeId, usize> = HashMap::new();
    for &fid in gs {
        let Ok(f) = topo.face(fid) else { continue };
        for wid in std::iter::once(f.outer_wire()).chain(f.inner_wires().iter().copied()) {
            let Ok(w) = topo.wire(wid) else { continue };
            for oe in w.edges() {
                *uses.entry(oe.edge()).or_default() += 1;
            }
        }
    }
    // Vertex centroid of the whole lump. A BBOX centre is not a usable interior
    // sample for a non-convex shell (it can sit outside the lump entirely), and
    // reading one as "the lump's interior" is how a classification probe
    // silently answers about the wrong region.
    let mut c = [0.0_f64; 3];
    let mut nv = 0.0_f64;
    for &fid in gs {
        let Ok(f) = topo.face(fid) else { continue };
        for wid in std::iter::once(f.outer_wire()).chain(f.inner_wires().iter().copied()) {
            let Ok(w) = topo.wire(wid) else { continue };
            for oe in w.edges() {
                let Ok(e) = topo.edge(oe.edge()) else {
                    continue;
                };
                for vid in [e.start(), e.end()] {
                    if let Ok(v) = topo.vertex(vid) {
                        let p = v.point();
                        c[0] += p.x();
                        c[1] += p.y();
                        c[2] += p.z();
                        nv += 1.0;
                    }
                }
            }
        }
    }
    if nv > 0.0 {
        log::debug!(
            "growth shell OPENSHELL centroid ({:.4},{:.4},{:.4})",
            c[0] / nv,
            c[1] / nv,
            c[2] / nv
        );
    }
    log::debug!(
        "growth shell OPENSHELL faces={} signed_volume={:.6}",
        gs.len(),
        signed_volume_of_shell(topo, gs)
    );
    for &fid in gs {
        let Ok(f) = topo.face(fid) else { continue };
        let p = topo.wire(f.outer_wire()).ok().and_then(|w| {
            let e = topo.edge(w.edges().first()?.edge()).ok()?;
            Some(topo.vertex(e.start()).ok()?.point())
        });
        let src = face_source.get(&fid).copied().flatten();
        match p {
            Some(p) => log::debug!(
                "growth shell OPENSHELL face {fid:?} {} src={src:?} at ({:.3},{:.3},{:.3})",
                f.surface().type_tag(),
                p.x(),
                p.y(),
                p.z()
            ),
            None => log::debug!(
                "growth shell OPENSHELL face {fid:?} {} at ?",
                f.surface().type_tag()
            ),
        }
    }
    // Per-face samples offset either side of the face along its own normal.
    // This is the ONLY kind of interior sample that means anything for a
    // non-convex open shell (a bbox centre or vertex centroid can sit outside
    // the lump entirely). A legitimate union boundary face has one side inside
    // the union and the other outside; a face with BOTH sides on the same side
    // is an internal membrane and should not be in the result.
    if let Ok(faceopt) = std::env::var("BK_OPEN_SHELL_FACEPTS") {
        // Offset distance is tunable because a fixed one is not safe on this
        // geometry: too small and the sample lands ON a coincident operand
        // surface (OnBoundary, useless), too large and it leaves the local
        // feature entirely. Read two distances and keep only agreeing verdicts.
        let d: f64 = faceopt.trim().parse().unwrap_or(0.02);
        for &fid in gs.iter().take(24) {
            let Ok(f) = topo.face(fid) else { continue };
            // Sample the face's INTERIOR, not an edge midpoint. A point on a
            // boundary edge is not usable: at a convex edge, offsetting
            // perpendicular to the face exits the material on BOTH sides, which
            // reads as "this face bounds nothing" for perfectly good faces.
            let Some(p) = topo.wire(f.outer_wire()).ok().and_then(|w| {
                let mut acc = [0.0_f64; 3];
                let mut n = 0.0_f64;
                for oe in w.edges() {
                    let e = topo.edge(oe.edge()).ok()?;
                    for vid in [e.start(), e.end()] {
                        let q = topo.vertex(vid).ok()?.point();
                        acc[0] += q.x();
                        acc[1] += q.y();
                        acc[2] += q.z();
                        n += 1.0;
                    }
                }
                (n > 0.0)
                    .then(|| brepkit_math::vec::Point3::new(acc[0] / n, acc[1] / n, acc[2] / n))
            }) else {
                continue;
            };
            let (u, v) = f.surface().project_point(p).unwrap_or((0.0, 0.0));
            let mut n = f.surface().normal(u, v);
            if f.is_reversed() {
                n = -n;
            }
            let src = face_source.get(&fid).copied().flatten();
            log::debug!(
                "OPENSHELL facept {fid:?} src={src:?} plus={:.4},{:.4},{:.4} minus={:.4},{:.4},{:.4}",
                p.x() + n.x() * d,
                p.y() + n.y() * d,
                p.z() + n.z() * d,
                p.x() - n.x() * d,
                p.y() - n.y() * d,
                p.z() - n.z() * d
            );
        }
    }

    // What else was SELECTED near the lump? If the missing partners are base
    // faces that were never created, nothing of the base appears here; if they
    // exist but were not walked in, they show up.
    let mut lo = [f64::MAX; 3];
    let mut hi = [f64::MIN; 3];
    for &fid in gs {
        let Ok(f) = topo.face(fid) else { continue };
        for wid in std::iter::once(f.outer_wire()).chain(f.inner_wires().iter().copied()) {
            let Ok(w) = topo.wire(wid) else { continue };
            for oe in w.edges() {
                let Ok(e) = topo.edge(oe.edge()) else {
                    continue;
                };
                for vid in [e.start(), e.end()] {
                    let Ok(v) = topo.vertex(vid) else { continue };
                    let p = v.point();
                    for (k, c) in [p.x(), p.y(), p.z()].into_iter().enumerate() {
                        lo[k] = lo[k].min(c);
                        hi[k] = hi[k].max(c);
                    }
                }
            }
        }
    }
    log::debug!(
        "growth shell OPENSHELL bbox x[{:.3},{:.3}] y[{:.3},{:.3}] z[{:.3},{:.3}]",
        lo[0],
        hi[0],
        lo[1],
        hi[1],
        lo[2],
        hi[2]
    );
    let mut allmix: HashMap<&str, usize> = HashMap::new();
    for &ofid in all {
        if let Ok(f) = topo.face(ofid) {
            *allmix.entry(f.surface().type_tag()).or_default() += 1;
        }
    }
    let mut allmix: Vec<_> = allmix.into_iter().collect();
    allmix.sort_unstable();
    log::debug!("growth shell OPENSHELL selected-total {allmix:?}");
    let pad = 0.5;
    for &ofid in all {
        if in_lump.contains(&ofid) {
            continue;
        }
        let Ok(of) = topo.face(ofid) else { continue };
        let Ok(w) = topo.wire(of.outer_wire()) else {
            continue;
        };
        let inside = w.edges().iter().any(|oe| {
            let Ok(e) = topo.edge(oe.edge()) else {
                return false;
            };
            [e.start(), e.end()].into_iter().any(|vid| {
                topo.vertex(vid).is_ok_and(|v| {
                    let p = v.point();
                    [p.x(), p.y(), p.z()]
                        .into_iter()
                        .enumerate()
                        .all(|(k, c)| c >= lo[k] - pad && c <= hi[k] + pad)
                })
            })
        });
        if inside {
            let src = face_source.get(&ofid).copied().flatten();
            log::debug!(
                "growth shell OPENSHELL near {ofid:?} {} src={src:?}",
                of.surface().type_tag()
            );
        }
    }
    for (eid, count) in &uses {
        if *count != 1 {
            continue;
        }
        let Ok(e) = topo.edge(*eid) else { continue };
        let (Ok(a), Ok(b)) = (topo.vertex(e.start()), topo.vertex(e.end())) else {
            continue;
        };
        let (a, b) = (a.point(), b.point());
        // Is the partner MISSING, or does it exist under a different edge id?
        // "same id elsewhere" means the lump simply was not walked into the
        // main shell; a position-coincident DIFFERENT id means the junction was
        // minted twice and the two copies never merged. Those need opposite
        // fixes, so the distinction is the whole point of this probe.
        let mut same_id_outside = 0usize;
        let mut coincident_other_id = 0usize;
        let near = |p: Point3, q: Point3| (p - q).length() < 1e-4;
        for &ofid in all {
            if in_lump.contains(&ofid) {
                continue;
            }
            let Ok(of) = topo.face(ofid) else { continue };
            for wid in std::iter::once(of.outer_wire()).chain(of.inner_wires().iter().copied()) {
                let Ok(w) = topo.wire(wid) else { continue };
                for oe in w.edges() {
                    if oe.edge() == *eid {
                        same_id_outside += 1;
                        continue;
                    }
                    let Ok(oe2) = topo.edge(oe.edge()) else {
                        continue;
                    };
                    let (Ok(c), Ok(d)) = (topo.vertex(oe2.start()), topo.vertex(oe2.end())) else {
                        continue;
                    };
                    let (c, d) = (c.point(), d.point());
                    if (near(a, c) && near(b, d)) || (near(a, d) && near(b, c)) {
                        coincident_other_id += 1;
                    }
                }
            }
        }
        log::debug!(
            "growth shell OPENSHELL free {} ({:.3},{:.3},{:.3})->({:.3},{:.3},{:.3}) len={:.3e} same_id_outside={same_id_outside} coincident_other_id={coincident_other_id}",
            e.curve().type_tag(),
            a.x(),
            a.y(),
            a.z(),
            b.x(),
            b.y(),
            b.z(),
            (b - a).length()
        );
    }
}

fn assemble(
    topo: &mut Topology,
    growth_shells: Vec<Vec<FaceId>>,
    hole_shells: Vec<Vec<FaceId>>,
    face_source: &HashMap<FaceId, Option<FaceId>>,
) -> Result<SolidId, AlgoError> {
    let all_faces: Vec<FaceId> = growth_shells
        .iter()
        .chain(hole_shells.iter())
        .flatten()
        .copied()
        .collect();
    for &fid in &all_faces {
        normalize_face_wires(topo, fid);
    }

    // The outer shell bounds the largest enclosed region. Selecting by face
    // count instead lets a heavily fragmented but small growth shell (e.g. an
    // overlap region split into many tiny faces) win over the shell that
    // actually carries the bulk of the volume, demoting that bulk shell to an
    // inner shell and collapsing the measured volume.
    let outer_idx = growth_shells
        .iter()
        .enumerate()
        .map(|(i, s)| (i, signed_volume_of_shell(topo, s)))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(i, _)| i)
        .unwrap_or(0);

    // Additional growth shells (disjoint outward-oriented regions, e.g. a cut
    // that severs the solid into pieces, or a fuse that adds an interpenetrating
    // lump) join the same outer shell so their positive volume adds correctly —
    // inner shells are reserved for cavities (hole shells), and downstream
    // multi-region handling walks only the outer shell. A non-outer growth shell
    // joins only when it is closed in itself (watertight): a watertight,
    // outward-oriented shell is a genuine solid lump regardless of whether its
    // bounding box overlaps the outer shell's. A residual fragmentation sliver is
    // open (its boundary edges are not all paired), so it fails this test and is
    // dropped rather than polluting the assembled volume.
    // TODO: use a `Compound` for true multi-region results.
    let mut outer_faces = growth_shells[outer_idx].clone();
    let mut outer_extent: Option<f64> = None;
    // A sliver is small; an open piece spanning a real share of the result is
    // part of its boundary that lost its neighbours (a cone's wall split wrong
    // across its seam, a ball cut into a cap and a wall with no floor), and
    // dropping it would lose a lump or leave the rest stitched to each other
    // the wrong way.
    let mut spans_the_result = |topo: &Topology, open: &[FaceId]| {
        let outer =
            *outer_extent.get_or_insert_with(|| shell_extent(topo, &growth_shells[outer_idx]));
        shell_extent(topo, open) > 0.05 * outer
    };
    for (i, gs) in growth_shells.iter().enumerate() {
        if i == outer_idx {
            continue;
        }
        if shell_is_closed(topo, gs) {
            outer_faces.extend_from_slice(gs);
        } else if gs.len() >= 4 {
            // An OPEN growth shell of real size is not a fragmentation
            // sliver — it is a genuine solid lump whose selection left
            // unpaired junction edges. Silently discarding it deletes its
            // whole volume from a watertight-looking result (the lite
            // fused-foot: 72 faces, ~2700 units^3, invisible to every
            // edge-pairing gate). Fail the analytic assembly instead so the
            // boolean falls back to the volume-correct mesh path. Note the
            // OUTER shell is never subjected to this test, so which lump
            // dodges it historically depended on volume-ordering luck.
            log_open_growth_shell(topo, gs, &all_faces, face_source);
            return Err(AlgoError::AssemblyFailed(format!(
                "open growth shell with {} faces would be dropped; aborting analytic assembly",
                gs.len()
            )));
        } else if spans_the_result(topo, gs) {
            log_open_growth_shell(topo, gs, &all_faces, face_source);
            return Err(AlgoError::AssemblyFailed(format!(
                "open {}-face growth shell spans the result; aborting analytic assembly",
                gs.len()
            )));
        } else {
            log::debug!(
                "BuilderSolid: dropping open {}-face growth sliver",
                gs.len()
            );
        }
    }
    let outer_shell = Shell::new(outer_faces)
        .map_err(|e| AlgoError::AssemblyFailed(format!("outer shell: {e}")))?;
    let outer_id = topo.add_shell(outer_shell);

    // Genuine hole shells (negative signed volume) become inner shells. Same
    // closed-shell requirement as non-outer growth shells above: a cavity
    // boundary must be watertight in itself. A residual selection fragment
    // (e.g. a lone coincident-wall duplicate face) is open, and keeping it
    // as an "inner shell" over-shares its edges against the outer shell.
    let mut inner_ids = Vec::new();
    for hole in &hole_shells {
        if !shell_is_closed(topo, hole) {
            if hole.len() >= 4 {
                log_open_growth_shell(topo, hole, &all_faces, face_source);
                // Same fail-safe as the growth side: a sizeable open "hole"
                // is a mis-signed or mis-selected LUMP, not a cavity sliver —
                // silently discarding it deletes real material or cavity
                // boundary from a watertight-looking result.
                return Err(AlgoError::AssemblyFailed(format!(
                    "open hole shell with {} faces would be dropped; aborting analytic assembly",
                    hole.len()
                )));
            }
            if spans_the_result(topo, hole) && !hangs_on(topo, hole, outer_id) {
                log_open_growth_shell(topo, hole, &all_faces, face_source);
                return Err(AlgoError::AssemblyFailed(format!(
                    "open {}-face hole shell spans the result; aborting analytic assembly",
                    hole.len()
                )));
            }
            log::debug!(
                "BuilderSolid: dropping open {}-face hole-shell fragment",
                hole.len()
            );
            continue;
        }
        if let Ok(inner_shell) = Shell::new(hole.clone()) {
            inner_ids.push(topo.add_shell(inner_shell));
        }
    }

    let solid = Solid::new(outer_id, inner_ids);
    let solid_id = topo.add_solid(solid);

    log::debug!(
        "BuilderSolid: assembled solid {solid_id:?} with {} faces",
        growth_shells
            .iter()
            .chain(hole_shells.iter())
            .map(Vec::len)
            .sum::<usize>()
    );

    Ok(solid_id)
}

// ── Edge Merging ─────────────────────────────────────────────────────

/// Quantized 3D position key for edge endpoint matching.
pub(super) type QPos = (i64, i64, i64);

/// Quantized position pair (canonical order: min first). Alias for [`VPair`].
type QPosEdge = VPair;

/// Quantize a 3D point to integer coordinates at tolerance resolution.
pub(super) fn quantize_point(p: Point3, tol: f64) -> QPos {
    let scale = 1.0 / tol;
    (
        (p.x() * scale).round() as i64,
        (p.y() * scale).round() as i64,
        (p.z() * scale).round() as i64,
    )
}

/// Edge data for duplicate detection.
struct EdgeEntry {
    edge_id: brepkit_topology::edge::EdgeId,
    face_idx: usize,
    qpair: QPosEdge,
}

/// Uniform spatial hash over a set of points, for broad-phase "which points
/// lie near this segment" queries.
///
/// [`split_edges_at_collinear_vertices`] otherwise tests every vertex against
/// every Line edge — O(V·E), which on a body grown by many sequential booleans
/// (a honeycomb wall) dominates the boolean. A point can only be an interior
/// cut of a segment if it lies within `snap` of that segment, so bucketing
/// points by cell and probing only the cells a segment's AABB spans yields the
/// identical candidate set with O(V + Σ cells-per-segment) work.
struct PointGrid {
    inv_cell: f64,
    buckets: HashMap<(i64, i64, i64), Vec<usize>>,
}

impl PointGrid {
    /// Build a grid over `points`, choosing a cell size so the total bucket
    /// count stays ~O(N): the cube root of the AABB volume per point, but never
    /// smaller than `min_cell` (the query band) so a segment never has to walk
    /// an unbounded number of cells.
    fn new(points: &[Point3], min_cell: f64) -> Self {
        let cell = Self::choose_cell(points, min_cell);
        let inv_cell = 1.0 / cell;
        let mut buckets: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
        for (i, p) in points.iter().enumerate() {
            buckets
                .entry(Self::cell_of(*p, inv_cell))
                .or_default()
                .push(i);
        }
        Self { inv_cell, buckets }
    }

    fn choose_cell(points: &[Point3], min_cell: f64) -> f64 {
        let Some(bb) = brepkit_math::aabb::Aabb3::try_from_points(points.iter().copied()) else {
            return min_cell.max(1.0);
        };
        let ext = bb.max - bb.min;
        let (dx, dy, dz) = (ext.x().abs(), ext.y().abs(), ext.z().abs());
        // Largest non-degenerate extent sets the scale; aim for ~N cells along
        // it so the grid is roughly N cells total across the populated region.
        let span = dx.max(dy).max(dz);
        #[allow(clippy::cast_precision_loss)]
        let n = points.len().max(1) as f64;
        let target = span / n.cbrt().max(1.0);
        target.max(min_cell).max(f64::MIN_POSITIVE)
    }

    fn cell_of(p: Point3, inv_cell: f64) -> (i64, i64, i64) {
        (
            (p.x() * inv_cell).floor() as i64,
            (p.y() * inv_cell).floor() as i64,
            (p.z() * inv_cell).floor() as i64,
        )
    }

    /// Indices of points whose cell lies within the segment `[a, b]`'s AABB,
    /// inflated by `band` (so every point within `band` of the segment is
    /// included). Conservative: returns a superset of the truly-near points;
    /// the caller still applies the exact distance test.
    fn segment_candidates(&self, a: Point3, b: Point3, band: f64) -> Vec<usize> {
        let lo = Point3::new(a.x().min(b.x()), a.y().min(b.y()), a.z().min(b.z()));
        let hi = Point3::new(a.x().max(b.x()), a.y().max(b.y()), a.z().max(b.z()));
        self.box_candidates(lo, hi, band)
    }

    /// Indices of points whose cell lies within the AABB `[lo, hi]` inflated by
    /// `band`. The geometric primitive behind [`Self::segment_candidates`]; a
    /// caller with a curved edge passes the edge's own sampled AABB so the
    /// query covers the arc's bulge, not just its chord. Returns a superset of
    /// the truly-near points (exact test still applies downstream).
    fn box_candidates(&self, lo: Point3, hi: Point3, band: f64) -> Vec<usize> {
        let lo = Point3::new(lo.x() - band, lo.y() - band, lo.z() - band);
        let hi = Point3::new(hi.x() + band, hi.y() + band, hi.z() + band);
        let (clo, chi) = (
            Self::cell_of(lo, self.inv_cell),
            Self::cell_of(hi, self.inv_cell),
        );
        // Guard against a pathological cell range (a tiny cell size paired with
        // a long edge): iterating every empty cell would defeat the speedup.
        // Iterating the populated buckets directly is still a superset and
        // bounded by the point count, so correctness is preserved.
        let cells = chi
            .0
            .saturating_sub(clo.0)
            .saturating_add(1)
            .saturating_mul(chi.1.saturating_sub(clo.1).saturating_add(1))
            .saturating_mul(chi.2.saturating_sub(clo.2).saturating_add(1));
        let bucket_budget = i64::try_from(self.buckets.len())
            .unwrap_or(i64::MAX)
            .saturating_mul(4);
        let mut out = Vec::new();
        if cells > bucket_budget {
            for (&(cx, cy, cz), list) in &self.buckets {
                if cx >= clo.0
                    && cx <= chi.0
                    && cy >= clo.1
                    && cy <= chi.1
                    && cz >= clo.2
                    && cz <= chi.2
                {
                    out.extend_from_slice(list);
                }
            }
            return out;
        }
        for cx in clo.0..=chi.0 {
            for cy in clo.1..=chi.1 {
                for cz in clo.2..=chi.2 {
                    if let Some(list) = self.buckets.get(&(cx, cy, cz)) {
                        out.extend_from_slice(list);
                    }
                }
            }
        }
        out
    }
}

/// Rebuild faces whose wires contain zero-length Line edges (quantized
/// start == end), dropping those edges. Closed curved edges (full circles)
/// legitimately have coincident endpoints and are kept.
fn remove_zero_length_edges(topo: &mut Topology, face_ids: &mut [FaceId]) -> Result<(), AlgoError> {
    use brepkit_topology::edge::{EdgeCurve, EdgeId};

    for fid in face_ids.iter_mut() {
        let (surface, is_reversed, outer_oes, inner_oes_list, has_zero) = {
            let face = topo.face(*fid)?;
            let surface = face.surface().clone();
            let is_reversed = face.is_reversed();
            let collect = |wid| -> Result<Vec<(EdgeId, bool, bool)>, AlgoError> {
                let mut out = Vec::new();
                let wire = topo.wire(wid)?;
                for oe in wire.edges() {
                    let edge = topo.edge(oe.edge())?;
                    let zero = matches!(edge.curve(), EdgeCurve::Line) && {
                        let sp = topo.vertex(edge.start())?.point();
                        let ep = topo.vertex(edge.end())?.point();
                        quantize_point(sp, MERGE_TOL) == quantize_point(ep, MERGE_TOL)
                    };
                    out.push((oe.edge(), oe.is_forward(), zero));
                }
                Ok(out)
            };
            let outer_oes = collect(face.outer_wire())?;
            let inner_wids = face.inner_wires().to_vec();
            let mut inner_oes_list = Vec::new();
            for iw in inner_wids {
                inner_oes_list.push(collect(iw)?);
            }
            let has_zero = outer_oes
                .iter()
                .chain(inner_oes_list.iter().flatten())
                .any(|&(_, _, z)| z);
            (surface, is_reversed, outer_oes, inner_oes_list, has_zero)
        };
        if !has_zero {
            continue;
        }

        let strip = |oes: &[(EdgeId, bool, bool)]| -> Vec<OrientedEdge> {
            oes.iter()
                .filter(|&&(_, _, z)| !z)
                .map(|&(eid, fwd, _)| OrientedEdge::new(eid, fwd))
                .collect()
        };
        let new_outer = strip(&outer_oes);
        if !is_rebuildable_loop(topo, &new_outer) {
            continue;
        }
        let Ok(new_outer_wire) = brepkit_topology::wire::Wire::new(new_outer, true) else {
            continue;
        };
        let new_outer_id = topo.add_wire(new_outer_wire);
        let mut new_inner_ids = Vec::new();
        for inner_oes in &inner_oes_list {
            let kept = strip(inner_oes);
            if is_rebuildable_loop(topo, &kept)
                && let Ok(w) = brepkit_topology::wire::Wire::new(kept, true)
            {
                new_inner_ids.push(topo.add_wire(w));
            }
        }
        let mut new_face = Face::new(new_outer_id, new_inner_ids, surface);
        if is_reversed {
            new_face.set_reversed(true);
        }
        *fid = topo.add_face(new_face);
    }
    Ok(())
}

/// Whether a stripped edge list can form a valid closed wire loop. Two or
/// more edges always qualify. A single edge qualifies only when it is itself
/// closed (e.g. a circular hole is one closed-circle edge) — start vertex
/// equals end vertex, or the curve is inherently closed (Circle/Ellipse).
/// Genuinely degenerate single-Line leftovers are rejected.
fn is_rebuildable_loop(topo: &Topology, oes: &[OrientedEdge]) -> bool {
    use brepkit_topology::edge::EdgeCurve;

    match oes {
        [] => false,
        [single] => {
            let Ok(edge) = topo.edge(single.edge()) else {
                return false;
            };
            edge.is_closed() || matches!(edge.curve(), EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_))
        }
        _ => true,
    }
}

/// Whether a face's outer wire is an all-Line loop with fewer than 3
/// distinct vertex positions (zero enclosed area). A torus face's wire of
/// that shape is its seam pair collapsed onto one vertex: the whole ring,
/// less any holes.
fn is_degenerate_line_sliver(topo: &Topology, fid: FaceId) -> bool {
    use brepkit_topology::edge::EdgeCurve;

    let Ok(face) = topo.face(fid) else {
        return false;
    };
    if matches!(
        face.surface(),
        brepkit_topology::face::FaceSurface::Torus(_)
    ) {
        return false;
    }
    let Ok(wire) = topo.wire(face.outer_wire()) else {
        return false;
    };
    let mut positions: HashSet<QPos> = HashSet::new();
    for oe in wire.edges() {
        let Ok(edge) = topo.edge(oe.edge()) else {
            return false;
        };
        if !matches!(edge.curve(), EdgeCurve::Line) {
            return false;
        }
        for vid in [edge.start(), edge.end()] {
            let Ok(v) = topo.vertex(vid) else {
                return false;
            };
            positions.insert(quantize_point(v.point(), MERGE_TOL));
            if positions.len() >= 3 {
                return false;
            }
        }
    }
    true
}

/// The vertex each vertex of the faces welds onto: the lowest-index vertex
/// read before it within `100 * MERGE_TOL`, among those that weld onto no
/// other. One map serves the separation of paths and the weld, so the two
/// read the same classes: vertices read later, such as the middles the
/// separation adds, join it without moving the vertices read before them.
#[derive(Default)]
struct Welds {
    /// Each vertex that moves, with the vertex it moves onto.
    onto: HashMap<brepkit_topology::vertex::VertexId, brepkit_topology::vertex::VertexId>,
    /// Every vertex read.
    seen: HashSet<brepkit_topology::vertex::VertexId>,
    /// The vertices that stay, by the cell of a hash at the weld's reach.
    kept: HashMap<(i64, i64, i64), Vec<(brepkit_topology::vertex::VertexId, Point3)>>,
}

impl Welds {
    /// The welds of the vertices of `face_ids`.
    fn of(topo: &Topology, face_ids: &[FaceId]) -> Result<Self, AlgoError> {
        let mut welds = Self::default();
        welds.read(topo, face_ids)?;
        Ok(welds)
    }

    /// The vertex `v` welds onto, or `v` itself.
    fn class(&self, v: brepkit_topology::vertex::VertexId) -> brepkit_topology::vertex::VertexId {
        self.onto.get(&v).copied().unwrap_or(v)
    }

    /// Read the vertices of `face_ids` not read yet, in `VertexId` order.
    fn read(&mut self, topo: &Topology, face_ids: &[FaceId]) -> Result<(), AlgoError> {
        use brepkit_topology::vertex::VertexId;

        let snap = MERGE_TOL * 100.0;

        // Collect distinct vertices (id + position) referenced by the faces.
        let mut verts: Vec<(VertexId, Point3)> = Vec::new();
        for &fid in face_ids {
            let face = topo.face(fid)?;
            for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied())
            {
                for oe in topo.wire(wid)?.edges() {
                    let edge = topo.edge(oe.edge())?;
                    for vid in [edge.start(), edge.end()] {
                        if self.seen.insert(vid) {
                            verts.push((vid, topo.vertex(vid)?.point()));
                        }
                    }
                }
            }
        }
        // Deterministic clustering order.
        verts.sort_by_key(|(vid, _)| vid.index());

        // Coarse spatial hash at snap resolution maps a cell to canonical
        // vertices already chosen there; a candidate only needs to probe its own
        // and the 26 neighbouring cells to find a canonical within `snap`.
        let cell = |p: Point3| -> (i64, i64, i64) {
            let s = 1.0 / snap;
            (
                (p.x() * s).floor() as i64,
                (p.y() * s).floor() as i64,
                (p.z() * s).floor() as i64,
            )
        };
        for &(vid, p) in &verts {
            let c = cell(p);
            // Pick the lowest-index canonical within `snap` across the 27
            // cells, not merely the first one probed, so the choice is
            // independent of cell iteration order.
            let mut canonical: Option<VertexId> = None;
            for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        let nc = (c.0 + dx, c.1 + dy, c.2 + dz);
                        if let Some(list) = self.kept.get(&nc) {
                            for &(cid, cp) in list {
                                if (cp - p).length() <= snap
                                    && canonical.is_none_or(|b| cid.index() < b.index())
                                {
                                    canonical = Some(cid);
                                }
                            }
                        }
                    }
                }
            }
            match canonical {
                Some(cid) => {
                    self.onto.insert(vid, cid);
                }
                None => {
                    self.kept.entry(c).or_default().push((vid, p));
                }
            }
        }
        Ok(())
    }
}

/// Weld vertices on the selected faces that are coincident within the snap
/// tolerance onto a single canonical vertex, then rebuild any touched wire.
///
/// Quantization-based merging (`merge_duplicate_edges`) keys on `MERGE_TOL`
/// cells, so two vertices a few ULPs apart but within `snap` (100·`MERGE_TOL`)
/// land in different cells and are never recognized as the same point. This
/// pass clusters by actual distance (a coarse spatial hash bounds the
/// neighbour search) so coincident-but-displaced intersection vertices share
/// one entity. An edge whose once-distinct endpoints weld together is dropped
/// — a zero-length line, or an arc that must not be re-created with
/// `start == end` (the kernel reads that as a full circle); a genuinely closed
/// input arc is preserved. Clustering is deterministic: vertices are processed
/// in `VertexId` order and each non-canonical vertex maps to the lowest-index
/// canonical vertex within `snap`. The pass is O(V log V) and runs on every
/// `build_solid`, but returns early without rebuilding when nothing welds.
fn weld_coincident_vertices(
    topo: &mut Topology,
    face_ids: &mut [FaceId],
    welds: &mut Welds,
) -> Result<(), AlgoError> {
    use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
    use brepkit_topology::vertex::VertexId;

    welds.read(topo, face_ids)?;
    let weld = &welds.onto;
    if weld.is_empty() {
        return Ok(());
    }
    let resolve = |vid: VertexId| -> VertexId { welds.class(vid) };

    // Cache rewritten edges so a shared EdgeId is rebuilt once and stays shared.
    let mut edge_remap: HashMap<EdgeId, Option<EdgeId>> = HashMap::new();
    for fid in face_ids.iter_mut() {
        let (surface, is_reversed, outer_oes, inner_oes_list) = {
            let face = topo.face(*fid)?;
            let surface = face.surface().clone();
            let is_reversed = face.is_reversed();
            let collect = |wid| -> Result<Vec<(EdgeId, bool)>, AlgoError> {
                Ok(topo
                    .wire(wid)?
                    .edges()
                    .iter()
                    .map(|oe| (oe.edge(), oe.is_forward()))
                    .collect())
            };
            let outer_oes = collect(face.outer_wire())?;
            let mut inner_oes_list = Vec::new();
            for &iw in face.inner_wires() {
                inner_oes_list.push(collect(iw)?);
            }
            (surface, is_reversed, outer_oes, inner_oes_list)
        };

        let touched = outer_oes
            .iter()
            .chain(inner_oes_list.iter().flatten())
            .any(|(eid, _)| {
                topo.edge(*eid)
                    .is_ok_and(|e| weld.contains_key(&e.start()) || weld.contains_key(&e.end()))
            });
        if !touched {
            continue;
        }

        // Rebuild one edge under welding: returns the (possibly cached) new
        // EdgeId, or None when the edge collapses to a point.
        let mut rebuild_edge =
            |topo: &mut Topology, eid: EdgeId| -> Result<Option<EdgeId>, AlgoError> {
                if let Some(&cached) = edge_remap.get(&eid) {
                    return Ok(cached);
                }
                let edge = topo.edge(eid)?;
                let curve = edge.curve().clone();
                let (ov0, ov1) = (edge.start(), edge.end());
                let nv0 = resolve(ov0);
                let nv1 = resolve(ov1);
                // Drop an edge that welding collapsed to a point: a zero-length
                // line, or a once-distinct arc whose endpoints merged (it must
                // NOT be re-created with start == end, which this kernel reads
                // as a full circle). A genuinely closed input arc (ov0 == ov1,
                // e.g. a full circle) is preserved; a zero-length line is always
                // dropped.
                let collapsed = nv0 == nv1 && (ov0 != ov1 || matches!(curve, EdgeCurve::Line));
                let result = if collapsed {
                    None
                } else if nv0 == ov0 && nv1 == ov1 {
                    Some(eid)
                } else {
                    Some(topo.add_edge(Edge::new(nv0, nv1, curve)))
                };
                edge_remap.insert(eid, result);
                Ok(result)
            };

        let mut rebuild_wire =
            |topo: &mut Topology, oes: &[(EdgeId, bool)]| -> Result<Vec<OrientedEdge>, AlgoError> {
                let mut out = Vec::with_capacity(oes.len());
                for &(eid, fwd) in oes {
                    if let Some(new_eid) = rebuild_edge(topo, eid)? {
                        out.push(OrientedEdge::new(new_eid, fwd));
                    }
                }
                Ok(out)
            };

        let new_outer = rebuild_wire(topo, &outer_oes)?;
        if !is_rebuildable_loop(topo, &new_outer) {
            continue;
        }
        let Ok(new_outer_wire) = brepkit_topology::wire::Wire::new(new_outer, true) else {
            continue;
        };
        let new_outer_id = topo.add_wire(new_outer_wire);
        let mut new_inner_ids = Vec::new();
        for inner_oes in &inner_oes_list {
            let kept = rebuild_wire(topo, inner_oes)?;
            if is_rebuildable_loop(topo, &kept)
                && let Ok(w) = brepkit_topology::wire::Wire::new(kept, true)
            {
                new_inner_ids.push(topo.add_wire(w));
            }
        }
        let mut new_face = Face::new(new_outer_id, new_inner_ids, surface);
        if is_reversed {
            new_face.set_reversed(true);
        }
        *fid = topo.add_face(new_face);
    }

    Ok(())
}

/// Split Line edges at intermediate collinear vertices from the global
/// vertex set of the selected faces.
///
/// Splitting is driven purely by vertex position, so geometrically
/// coincident edges on different faces always receive identical
/// partitions; the sub-edge entities are created once per `EdgeId`, so
/// faces sharing an edge keep sharing its sub-edges.
#[allow(clippy::too_many_lines)]
fn split_edges_at_collinear_vertices(
    topo: &mut Topology,
    face_ids: &mut [FaceId],
) -> Result<(), AlgoError> {
    use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
    use brepkit_topology::vertex::VertexId;

    let tol = MERGE_TOL;
    let snap = tol * 10.0;

    // Canonical vertex per quantized position, and unique Line edges.
    let mut vert_at: HashMap<QPos, (VertexId, Point3)> = HashMap::new();
    let mut line_edges: Vec<(EdgeId, VertexId, VertexId, Point3, Point3)> = Vec::new();
    let mut seen_edges: HashSet<EdgeId> = HashSet::new();

    for &fid in face_ids.iter() {
        let face = topo.face(fid)?;
        let wids: Vec<WireId> = std::iter::once(face.outer_wire())
            .chain(face.inner_wires().iter().copied())
            .collect();
        for wid in wids {
            let wire = topo.wire(wid)?;
            for oe in wire.edges() {
                let edge = topo.edge(oe.edge())?;
                let (sv, ev) = (edge.start(), edge.end());
                let is_line = matches!(edge.curve(), EdgeCurve::Line);
                let sp = topo.vertex(sv)?.point();
                let ep = topo.vertex(ev)?.point();
                vert_at.entry(quantize_point(sp, tol)).or_insert((sv, sp));
                vert_at.entry(quantize_point(ep, tol)).or_insert((ev, ep));
                if is_line && seen_edges.insert(oe.edge()) {
                    line_edges.push((oe.edge(), sv, ev, sp, ep));
                }
            }
        }
    }

    // Deterministic order for sub-edge allocation.
    line_edges.sort_by_key(|(eid, ..)| eid.index());

    // Index the candidate vertices and bucket them spatially. The cut test
    // below only accepts a vertex within `snap` of the segment, so probing
    // just the grid cells the segment's AABB spans yields the same candidate
    // set as the former full scan of `vert_at`, but in O(near) per edge.
    let verts: Vec<(VertexId, Point3)> = vert_at.values().copied().collect();
    let positions: Vec<Point3> = verts.iter().map(|&(_, p)| p).collect();
    let grid = PointGrid::new(&positions, snap);

    let mut replacements: HashMap<EdgeId, Vec<OrientedEdge>> = HashMap::new();
    for (eid, sv, ev, sp, ep) in line_edges {
        let dir = ep - sp;
        let len2 = dir.dot(dir);
        if len2 < snap * snap {
            continue;
        }
        let mut cuts: Vec<(f64, VertexId)> = Vec::new();
        for ci in grid.segment_candidates(sp, ep, snap) {
            let (vid, p) = verts[ci];
            if (p - sp).length() < snap || (p - ep).length() < snap {
                continue;
            }
            let t = (p - sp).dot(dir) / len2;
            if !(0.0..=1.0).contains(&t) {
                continue;
            }
            let foot = sp + dir * t;
            if (p - foot).length() > snap {
                continue;
            }
            cuts.push((t, vid));
        }
        if cuts.is_empty() {
            continue;
        }
        // `cuts` is gathered by iterating grid buckets (a HashMap), so the `vid`
        // tiebreak makes this a total order — without it, cuts at equal `t` keep
        // nondeterministic hash order and sub-edge IDs drift.
        cuts.sort_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then_with(|| a.1.index().cmp(&b.1.index()))
        });

        let mut chain: Vec<VertexId> = Vec::with_capacity(cuts.len() + 2);
        chain.push(sv);
        chain.extend(cuts.iter().map(|&(_, vid)| vid));
        chain.push(ev);
        let mut subs = Vec::with_capacity(chain.len() - 1);
        for w in chain.windows(2) {
            let sub_eid = topo.add_edge(Edge::new(w[0], w[1], EdgeCurve::Line));
            subs.push(OrientedEdge::new(sub_eid, true));
        }
        replacements.insert(eid, subs);
    }

    if replacements.is_empty() {
        return Ok(());
    }
    let split_count = replacements.len();

    // Rebuild faces whose wires reference a split edge.
    for fid in face_ids.iter_mut() {
        let (surface, is_reversed, outer_oes, inner_oes_list) = {
            let face = topo.face(*fid)?;
            let surface = face.surface().clone();
            let is_reversed = face.is_reversed();
            let outer_oes: Vec<(EdgeId, bool)> = topo
                .wire(face.outer_wire())?
                .edges()
                .iter()
                .map(|oe| (oe.edge(), oe.is_forward()))
                .collect();
            let mut inner_oes_list = Vec::new();
            for &iw in face.inner_wires() {
                inner_oes_list.push(
                    topo.wire(iw)?
                        .edges()
                        .iter()
                        .map(|oe| (oe.edge(), oe.is_forward()))
                        .collect::<Vec<(EdgeId, bool)>>(),
                );
            }
            (surface, is_reversed, outer_oes, inner_oes_list)
        };

        let touched = outer_oes
            .iter()
            .chain(inner_oes_list.iter().flatten())
            .any(|(eid, _)| replacements.contains_key(eid));
        if !touched {
            continue;
        }

        let expand = |oes: &[(EdgeId, bool)]| -> Vec<OrientedEdge> {
            let mut out = Vec::with_capacity(oes.len());
            for &(eid, fwd) in oes {
                if let Some(subs) = replacements.get(&eid) {
                    if fwd {
                        out.extend(subs.iter().copied());
                    } else {
                        out.extend(
                            subs.iter()
                                .rev()
                                .map(|oe| OrientedEdge::new(oe.edge(), !oe.is_forward())),
                        );
                    }
                } else {
                    out.push(OrientedEdge::new(eid, fwd));
                }
            }
            out
        };

        let Ok(new_outer) = brepkit_topology::wire::Wire::new(expand(&outer_oes), true) else {
            continue;
        };
        let new_outer_id = topo.add_wire(new_outer);
        let mut new_inner_ids = Vec::new();
        for inner_oes in &inner_oes_list {
            if let Ok(w) = brepkit_topology::wire::Wire::new(expand(inner_oes), true) {
                new_inner_ids.push(topo.add_wire(w));
            }
        }

        let mut new_face = Face::new(new_outer_id, new_inner_ids, surface);
        if is_reversed {
            new_face.set_reversed(true);
        }
        *fid = topo.add_face(new_face);
    }

    log::debug!("split_edges_at_collinear_vertices: split {split_count} edges");

    Ok(())
}

/// Split Circle/Ellipse arc edges at interior vertices that lie ON the arc.
///
/// The arc analogue of [`split_edges_at_collinear_vertices`]. Two operands can
/// partition the same coincident curved rim differently: one solid's rounded
/// corner arrives as a single quarter-arc, the other's as two eighth-arcs
/// meeting at a 45° seam vertex (the gridfinity 3×3 stacking-lip fuse, where
/// the body corner is split at the diagonal seam but the lip corner is whole).
/// Refining each arc against the global vertex set so both sides carry the same
/// intermediate vertices lets [`merge_duplicate_edges`] unify the shared rim and
/// closes the otherwise-free corner boundary.
///
/// A child arc reuses its parent's `EdgeCurve::Circle`/`Ellipse` geometry with
/// the new endpoints; the edge's trimmed span is derived from its endpoints
/// (see [`brepkit_topology::edge::EdgeCurve::domain_with_endpoints`]), so no
/// geometry needs re-fitting. Full (closed) circles are skipped — they have no
/// interior to split and re-anchoring them is the section builder's job.
fn split_arc_edges_at_collinear_vertices(
    topo: &mut Topology,
    face_ids: &mut [FaceId],
) -> Result<(), AlgoError> {
    use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
    use brepkit_topology::vertex::VertexId;

    let tol = MERGE_TOL;
    let snap = tol * 10.0;

    // Canonical vertex per quantized position, and unique arc edges.
    let mut vert_at: HashMap<QPos, (VertexId, Point3)> = HashMap::new();
    // (edge, start_v, end_v, start_p, end_p, curve)
    let mut arc_edges: Vec<(EdgeId, VertexId, VertexId, Point3, Point3, EdgeCurve)> = Vec::new();
    let mut seen_edges: HashSet<EdgeId> = HashSet::new();

    for &fid in face_ids.iter() {
        let face = topo.face(fid)?;
        let wids: Vec<WireId> = std::iter::once(face.outer_wire())
            .chain(face.inner_wires().iter().copied())
            .collect();
        for wid in wids {
            let wire = topo.wire(wid)?;
            for oe in wire.edges() {
                let edge = topo.edge(oe.edge())?;
                let (sv, ev) = (edge.start(), edge.end());
                let sp = topo.vertex(sv)?.point();
                let ep = topo.vertex(ev)?.point();
                vert_at.entry(quantize_point(sp, tol)).or_insert((sv, sp));
                vert_at.entry(quantize_point(ep, tol)).or_insert((ev, ep));
                let is_refinable = matches!(
                    edge.curve(),
                    EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_) | EdgeCurve::NurbsCurve(_)
                );
                if is_refinable && seen_edges.insert(oe.edge()) {
                    arc_edges.push((oe.edge(), sv, ev, sp, ep, edge.curve().clone()));
                }
            }
        }
    }

    // Deterministic order for sub-edge allocation.
    arc_edges.sort_by_key(|(eid, ..)| eid.index());

    // Spatially index the candidate vertices: a vertex can only split an arc if
    // it lies within `snap` of it, so probing the grid cells the arc's AABB
    // spans yields the same candidate set as scanning all of `vert_at` — but in
    // O(near) per arc rather than O(V·E). The arc's AABB is bounded by its
    // endpoints inflated by its sagitta (it can bulge past the chord by up to
    // the radius), so the band is the radius scale; the grid query is
    // conservative and the exact on-arc test below still runs per candidate.
    let verts: Vec<(VertexId, Point3)> = vert_at.values().copied().collect();
    let positions: Vec<Point3> = verts.iter().map(|&(_, p)| p).collect();
    let grid = PointGrid::new(&positions, snap);

    // The open circle and ellipse arcs, by their two ends and middle: a full
    // rim cut once may match a mate rim already in two arcs (below).
    let open_arcs: Vec<(Point3, Point3, Point3)> = arc_edges
        .iter()
        .filter(|(_, _, _, sp, ep, curve)| {
            (*ep - *sp).length() >= snap
                && matches!(curve, EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_))
        })
        .map(|(_, _, _, sp, ep, curve)| {
            let (t0, t1) = curve.domain_with_endpoints(*sp, *ep);
            (
                *sp,
                *ep,
                curve.evaluate_with_endpoints(0.5 * (t0 + t1), *sp, *ep),
            )
        })
        .collect();

    // The whole rims, by their seam and the points a quarter, half and three
    // quarters of a turn on.
    let closed_rims: Vec<(EdgeId, Point3, [Point3; 3])> = arc_edges
        .iter()
        .filter(|(_, _, _, sp, ep, curve)| {
            (*ep - *sp).length() < snap
                && matches!(curve, EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_))
        })
        .map(|(eid, _, _, sp, ep, curve)| {
            let seam = project_angle_on_curve(curve, *sp);
            let on = [1.0, 2.0, 3.0].map(|k: f64| {
                curve.evaluate_with_endpoints(k.madd(std::f64::consts::FRAC_PI_2, seam), *sp, *ep)
            });
            (*eid, *sp, on)
        })
        .collect();

    let mut replacements: HashMap<EdgeId, Vec<OrientedEdge>> = HashMap::new();
    for (eid, sv, ev, sp, ep, curve) in arc_edges {
        // A closed (full) circle/ellipse CAN be refined — at global vertices
        // that lie on it — but only into 3+ sub-arcs. With a single interior
        // cut the two halves share BOTH endpoints, and the endpoint-keyed
        // duplicate merge below would conflate them into one arc. The mate
        // side of a full rim is typically already split at the crossing
        // vertices (e.g. a pad bore poking through inset walls), so matching
        // its partition here is what lets the flood-fill pair the shells.
        let is_closed = (ep - sp).length() < snap;
        // `snap` is a LINEAR tolerance (model units); the span / branch tests
        // below are in the curve's ANGULAR domain (radians). Convert via the
        // curve's radius scale (arc length ≈ radius·angle) so the angular guard
        // is metrically equivalent to `snap`. A degenerate near-zero radius has
        // no meaningful interior to split, so leave the edge whole.
        //
        // Only circle/ellipse arcs reach here (NURBS edges took the
        // parameter-space branch above; Lines are filtered at collection);
        // the unreachable arms stay explicit per the exhaustive-match
        // convention so a future curve variant can't be silently skipped.
        // Open marched-NURBS sections (plane×cone conics and friends) are
        // refined in PARAMETER space: two faces sharing the curve can split
        // it at different points (the winding-chain seam anchoring splits
        // the cone side's copy at the seam apex; the wall side's copy stays
        // whole), and without this refinement their partitions desynchronize
        // into free-edge pairs. Sub-spans are endpoint-parameterized like
        // every other NURBS section piece.
        if matches!(&curve, EdgeCurve::NurbsCurve(_)) {
            if is_closed {
                continue;
            }
            // Every step below reads the span as a fraction from the
            // parameter at `sp`: a curve stored against its edge runs from
            // `t0` DOWN to `t1`, and one spanning its edge exactly reports
            // its own domain whichever way it is stored.
            let (t0, t1) = curve.domain_with_endpoints(sp, ep);
            let at_t0 = curve.evaluate_with_endpoints(t0, sp, ep);
            let (t0, t1) = if (at_t0 - ep).length() < (at_t0 - sp).length() {
                (t1, t0)
            } else {
                (t0, t1)
            };
            if (t1 - t0).abs() < 1e-12 {
                continue;
            }
            let n_samples = 32_usize;
            let samples: Vec<Point3> = (0..=n_samples)
                .map(|k| {
                    let t = t0 + (t1 - t0) * (k as f64 / n_samples as f64);
                    curve.evaluate_with_endpoints(t, sp, ep)
                })
                .collect();
            let mut amin = sp;
            let mut amax = sp;
            for q in &samples {
                amin = Point3::new(
                    amin.x().min(q.x()),
                    amin.y().min(q.y()),
                    amin.z().min(q.z()),
                );
                amax = Point3::new(
                    amax.x().max(q.x()),
                    amax.y().max(q.y()),
                    amax.z().max(q.z()),
                );
            }
            // Every point of the curve lies in one of its pieces' boxes: a
            // vertex farther than `snap` from all of them is farther from the
            // curve, and the search below would leave it out. On a long
            // section through a dense part most candidates are such, each
            // 80 evaluations of the curve.
            let pieces = crate::pave_filler::phase_ef::curve_piece_boxes(&curve, sp, ep, t0, t1);
            let mut cuts: Vec<(f64, VertexId)> = Vec::new();
            for ci in grid.box_candidates(amin, amax, snap * 2.0) {
                let (vid, p) = verts[ci];
                if (p - sp).length() < snap || (p - ep).length() < snap {
                    continue;
                }
                if pieces.as_ref().is_some_and(|boxes| {
                    boxes
                        .iter()
                        .all(|b| b.distance_squared_to_point(p) > snap * snap)
                }) {
                    continue;
                }
                let mut best_k = 0;
                let mut best = f64::MAX;
                for (k, q) in samples.iter().enumerate() {
                    let d = (*q - p).length();
                    if d < best {
                        best = d;
                        best_k = k;
                    }
                }
                let mut lo = t0 + (t1 - t0) * (best_k.saturating_sub(1) as f64 / n_samples as f64);
                let mut hi =
                    t0 + (t1 - t0) * ((best_k + 1).min(n_samples) as f64 / n_samples as f64);
                for _ in 0..40 {
                    let m1 = lo + (hi - lo) / 3.0;
                    let m2 = hi - (hi - lo) / 3.0;
                    let d1 = (curve.evaluate_with_endpoints(m1, sp, ep) - p).length();
                    let d2 = (curve.evaluate_with_endpoints(m2, sp, ep) - p).length();
                    if d1 < d2 {
                        hi = m2;
                    } else {
                        lo = m1;
                    }
                }
                let tm = 0.5 * (lo + hi);
                if (curve.evaluate_with_endpoints(tm, sp, ep) - p).length() > snap {
                    continue;
                }
                cuts.push(((tm - t0) / (t1 - t0), vid));
            }
            if cuts.is_empty() {
                continue;
            }
            cuts.sort_by(|a, b| {
                a.0.total_cmp(&b.0)
                    .then_with(|| a.1.index().cmp(&b.1.index()))
            });
            cuts.dedup_by_key(|(_, vid)| *vid);
            let mut chain: Vec<VertexId> = Vec::with_capacity(cuts.len() + 2);
            chain.push(sv);
            chain.extend(cuts.iter().map(|&(_, vid)| vid));
            chain.push(ev);
            let mut subs = Vec::with_capacity(chain.len() - 1);
            for w in chain.windows(2) {
                let sub_eid = topo.add_edge(Edge::new(w[0], w[1], curve.clone()));
                subs.push(OrientedEdge::new(sub_eid, true));
            }
            replacements.insert(eid, subs);
            continue;
        }
        let radius_scale = match &curve {
            EdgeCurve::Circle(c) => c.radius(),
            EdgeCurve::Ellipse(e) => e.semi_major().max(e.semi_minor()),
            EdgeCurve::Line | EdgeCurve::NurbsCurve(_) => continue,
        };
        if radius_scale < snap {
            continue;
        }
        let angular_eps = snap / radius_scale;
        // The arc's CCW angular span [a0, a1] with a1 > a0. For a CLOSED edge
        // the endpoint-derived domain is the curve's intrinsic 0..TAU, but the
        // replacement chain below starts at the edge's seam vertex — anchor
        // the span at the seam's angle instead, or cuts sort in the intrinsic
        // frame and the sub-arcs overlap past one revolution (seam at pi with
        // cuts at pi/2 and 3pi/2 would sweep 4pi total).
        let (a0, a1) = if is_closed {
            let seam = project_angle_on_curve(&curve, sp);
            (seam, seam + std::f64::consts::TAU)
        } else {
            curve.domain_with_endpoints(sp, ep)
        };
        let span = a1 - a0;
        if span < angular_eps {
            continue;
        }

        // The arc's true 3D AABB (it bulges past the chord), sampled along the
        // span, so the spatial query covers every vertex that could lie on it.
        let mut amin = sp;
        let mut amax = sp;
        let arc_samples = ARC_AABB_SAMPLES;
        for k in 0..=arc_samples {
            let f = f64::from(k) / f64::from(arc_samples);
            let a = a0 + (a1 - a0) * f;
            let q = curve.evaluate_with_endpoints(a, sp, ep);
            amin = Point3::new(
                amin.x().min(q.x()),
                amin.y().min(q.y()),
                amin.z().min(q.z()),
            );
            amax = Point3::new(
                amax.x().max(q.x()),
                amax.y().max(q.y()),
                amax.z().max(q.z()),
            );
        }
        // A sampled min/max can under-cover the arc's bulge between samples by up
        // to the sagitta of one angular step; inflate the query band by that bound
        // so the broad phase stays conservative (never prunes a real collinear cut).
        let step = (a1 - a0) / f64::from(arc_samples);
        let sagitta = radius_scale * (1.0 - (step * 0.5).cos());
        let band = snap + sagitta;

        let mut cuts: Vec<(f64, VertexId)> = Vec::new();
        for ci in grid.box_candidates(amin, amax, band) {
            let (vid, p) = verts[ci];
            // Skip the arc's own endpoints.
            if (p - sp).length() < snap || (p - ep).length() < snap {
                continue;
            }
            // The vertex must lie ON the arc: evaluating the curve at the
            // vertex's projected angle must reproduce the vertex position.
            // `evaluate_with_endpoints` takes the angle directly for arcs.
            let a = project_angle_on_curve(&curve, p);
            let on = curve.evaluate_with_endpoints(a, sp, ep);
            if (on - p).length() > snap {
                continue;
            }
            // Bring the angle strictly inside the trimmed span [a0, a1]. The
            // margin is angular (radians), so use `angular_eps`, not the linear
            // `snap`.
            let a_branch = a0 + (a - a0).rem_euclid(std::f64::consts::TAU);
            if !(a0 + angular_eps..=a1 - angular_eps).contains(&a_branch) {
                continue;
            }
            cuts.push((a_branch, vid));
        }
        // A single cut halves a closed rim where a mate rim already runs
        // as both halves, two arcs of this curve between its seam vertex and
        // the cut (a wall's rim split where a section ends on it, its cap's
        // rim whole). Split at any one vertex on it, a rim whose mate is cut
        // elsewhere too, or not at all, would lose its partner.
        let halved_mate = || {
            let (_, cut_v) = cuts[0];
            let Ok(cut) = topo
                .vertex(cut_v)
                .map(brepkit_topology::vertex::Vertex::point)
            else {
                return false;
            };
            let mut halves: Vec<Point3> = Vec::new();
            for &(a, b, mid) in &open_arcs {
                let ends = ((a - sp).length() < snap && (b - cut).length() < snap)
                    || ((b - sp).length() < snap && (a - cut).length() < snap);
                let on = curve.evaluate_with_endpoints(project_angle_on_curve(&curve, mid), sp, ep);
                if ends
                    && (on - mid).length() < snap
                    && halves.iter().all(|&h| (h - mid).length() >= snap)
                {
                    halves.push(mid);
                }
            }
            halves.len() == 2
        };
        // A single cut also halves it where the cut is the seam of another
        // whole rim on the curve (two rods end to end, one turned about its
        // axis): each is cut at the other's seam, into the same two arcs.
        let rim_seamed_there = || {
            let (_, cut_v) = cuts[0];
            let Ok(cut) = topo
                .vertex(cut_v)
                .map(brepkit_topology::vertex::Vertex::point)
            else {
                return false;
            };
            closed_rims.iter().any(|(other, seam, on)| {
                *other != eid
                    && (*seam - cut).length() < snap
                    && on.iter().all(|&p| {
                        let here = curve.evaluate_with_endpoints(
                            project_angle_on_curve(&curve, p),
                            sp,
                            ep,
                        );
                        (here - p).length() < snap
                    })
            })
        };
        if cuts.is_empty() || (is_closed && cuts.len() < 2 && !halved_mate() && !rim_seamed_there())
        {
            continue;
        }
        // Total order: angle then vertex index (the `vert_at` HashMap iteration
        // is nondeterministic without the tiebreak).
        cuts.sort_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then_with(|| a.1.index().cmp(&b.1.index()))
        });
        cuts.dedup_by_key(|(_, vid)| *vid);

        let mut chain: Vec<VertexId> = Vec::with_capacity(cuts.len() + 2);
        chain.push(sv);
        chain.extend(cuts.iter().map(|&(_, vid)| vid));
        chain.push(ev);
        let mut subs = Vec::with_capacity(chain.len() - 1);
        for w in chain.windows(2) {
            // Children share the parent arc's geometry; their endpoints define
            // the sub-arc span.
            let sub_eid = topo.add_edge(Edge::new(w[0], w[1], curve.clone()));
            subs.push(OrientedEdge::new(sub_eid, true));
        }
        replacements.insert(eid, subs);
    }

    if replacements.is_empty() {
        return Ok(());
    }
    let split_count = replacements.len();
    replace_edges(topo, face_ids, &replacements)?;
    log::debug!("split_arc_edges_at_collinear_vertices: split {split_count} arcs");
    Ok(())
}

/// Split each curved edge in two where another edge joins the same two points
/// along a different path.
///
/// Assembly tells edges apart by their ends, so two paths between one pair of
/// points would read as one edge. An imprint keeps every piece of a section,
/// so a closed rim cut once beside its seam, or a ball's equator cut across,
/// reaches assembly as two arcs with the same ends. A plane through a vertex of
/// a cap that crosses the cap leaves it bounded by a piece of its spline and
/// the section's chord between the same two points.
///
/// The pieces of one path share their new middle vertex. A path with a line
/// on it stays whole: its ends are the key of the line.
///
/// A seam is no boundary: where a face is a lens between a piece of its
/// surface's seam and another path, and the face across the seam is of the
/// same input face, the other path takes the seam's place. The lens leaves
/// the list, and the face across the seam covers both. `sources` holds the
/// input face of each face, and loses the lens's entry with it.
///
/// # Errors
///
/// Returns [`AlgoError`] on a topology lookup failure.
fn separate_arcs_sharing_ends(
    topo: &mut Topology,
    face_ids: &mut Vec<FaceId>,
    sources: &mut Vec<Option<FaceId>>,
    welds: &Welds,
) -> Result<(), AlgoError> {
    use brepkit_topology::edge::{Edge, EdgeCurve};
    use brepkit_topology::vertex::Vertex;

    // Edges are grouped by the vertices the weld in `unify_boundaries` joins
    // their ends to, so two paths whose ends lie a weld apart meet here too.
    let class = |v: brepkit_topology::vertex::VertexId| welds.class(v).index();
    let mut seen: HashSet<EdgeId> = HashSet::new();
    let mut groups: BTreeMap<(usize, usize), Vec<EdgeId>> = BTreeMap::new();
    // A ball's equator is chords standing for arcs of its circle, which the
    // merge takes for the arcs they stand for.
    let mut on_sphere: HashSet<EdgeId> = HashSet::new();
    let mut edge_faces: HashMap<EdgeId, Vec<FaceId>> = HashMap::new();
    let mut faces_of: HashMap<EdgeId, Vec<(usize, bool)>> = HashMap::new();
    for (fi, &fid) in face_ids.iter().enumerate() {
        let ball = matches!(topo.face(fid)?.surface(), FaceSurface::Sphere(_));
        for (edge_id, forward) in face_edge_uses(topo, fid)? {
            if ball {
                on_sphere.insert(edge_id);
            }
            edge_faces.entry(edge_id).or_default().push(fid);
            faces_of.entry(edge_id).or_default().push((fi, forward));
            let edge = topo.edge(edge_id)?;
            if !seen.insert(edge_id) || edge.start() == edge.end() {
                continue;
            }
            let (cs, ce) = (class(edge.start()), class(edge.end()));
            if cs == ce {
                continue;
            }
            groups
                .entry((cs.min(ce), cs.max(ce)))
                .or_default()
                .push(edge_id);
        }
    }

    let is_line = |topo: &Topology, e: EdgeId| {
        topo.edge(e)
            .is_ok_and(|edge| matches!(edge.curve(), EdgeCurve::Line))
    };
    let is_arc = |topo: &Topology, e: &EdgeId| {
        topo.edge(*e)
            .is_ok_and(|edge| matches!(edge.curve(), EdgeCurve::Circle(_)))
    };
    let mid_of = |topo: &Topology, e: EdgeId| -> Result<Point3, AlgoError> {
        Ok(edge_path(topo, topo.edge(e)?)?(0.5))
    };
    let mut replacements: HashMap<EdgeId, Vec<OrientedEdge>> = HashMap::new();
    let mut folds: Vec<(EdgeId, EdgeId, bool)> = Vec::new();
    let mut lenses: HashSet<usize> = HashSet::new();
    for group in groups.values() {
        if group.len() < 2 || group.iter().all(|&e| is_line(topo, e)) {
            continue;
        }
        // A coplanar face's section along its partner's curved edge reaches
        // assembly as that edge's chord, on a plane the curve lies in: it
        // stands for the curve, as a ball's chord does for its arc. A chord
        // on a face that a curve of the group bounds too is a section across
        // that face, and stays apart.
        let stands_for = |e: EdgeId| -> Option<EdgeId> {
            if !is_line(topo, e) {
                return None;
            }
            let faces = edge_faces.get(&e)?;
            let crosses = group.iter().any(|&c| {
                !is_line(topo, c)
                    && edge_faces
                        .get(&c)
                        .is_some_and(|fs| fs.iter().any(|f| faces.contains(f)))
            });
            if crosses {
                return None;
            }
            group
                .iter()
                .copied()
                .find(|&c| !is_line(topo, c) && curve_in_planes(topo, faces, c))
        };
        let chord =
            |e: &EdgeId| is_line(topo, *e) && (on_sphere.contains(e) || stands_for(*e).is_some());
        let members: Vec<EdgeId> = group.iter().copied().filter(|e| !chord(e)).collect();
        let mut paths = paths_among(topo, &members, &faces_of)?;
        // A chord of a ball's equator joins the arc it stands for: the path
        // with an arc whose middle lies nearest its own.
        for &e in group.iter().filter(|e| chord(e)) {
            if !on_sphere.contains(&e)
                && let Some(c) = stands_for(e)
                && let Some(path) = paths.iter_mut().find(|path| path.contains(&c))
            {
                path.push(e);
                continue;
            }
            let at = mid_of(topo, e)?;
            let mut nearest: Option<(f64, usize)> = None;
            for (k, path) in paths.iter().enumerate() {
                if let Some(&arc) = path.iter().find(|e| is_arc(topo, e)) {
                    let d = (mid_of(topo, arc)? - at).length();
                    if nearest.is_none_or(|(best, _)| d < best) {
                        nearest = Some((d, k));
                    }
                }
            }
            match nearest {
                Some((_, k)) => paths[k].push(e),
                None => match paths.iter().position(|path| is_line(topo, path[0])) {
                    Some(k) => paths[k].push(e),
                    None => paths.push(vec![e]),
                },
            }
        }
        if let Some((seam, partner, lens)) =
            seam_beside_lens(topo, face_ids, sources, &faces_of, &paths)?
        {
            let partner_start = class(topo.edge(partner)?.start());
            for &e in &paths[seam] {
                let forward = class(topo.edge(e)?.start()) == partner_start;
                folds.push((e, partner, forward));
            }
            lenses.insert(lens);
            paths.remove(seam);
        }
        if paths.len() < 2 {
            continue;
        }
        // Pieces of one face's own loop between the same two points (a
        // B-spline rim cut short of a turn and the long way round) are no
        // two curves the merge could weld; their partner elsewhere may be
        // the rim whole, which the pieces split here would no longer rejoin.
        let mut owners = group.iter().filter_map(|e| edge_faces.get(e)).flatten();
        if let Some(first) = owners.next()
            && owners.all(|f| f == first)
        {
            continue;
        }
        let mut chords: Vec<(Point3, Vec3)> = Vec::new();
        for path in &paths {
            if let Some(&line) = path.iter().find(|&&e| is_line(topo, e)) {
                let edge = topo.edge(line)?;
                let a = topo.vertex(edge.start())?.point();
                chords.push((a, topo.vertex(edge.end())?.point() - a));
            }
        }
        for path in &paths {
            if path.iter().any(|&e| is_line(topo, e)) {
                continue;
            }
            // The middle, where a section split by its own faces breaks too,
            // unless it lies on a chord: the chord would break there as well
            // and its pieces would pair with the curve's. The split then
            // moves to where the curve stands farthest from the chords.
            let mid = {
                let lead = topo.edge(path[0])?;
                let at = edge_path(topo, lead)?;
                let apart = |f: f64| {
                    let p = at(f);
                    chords
                        .iter()
                        .map(|&(a, ab)| {
                            let ap = p - a;
                            let t =
                                (ap.dot(ab) / ab.dot(ab).max(f64::MIN_POSITIVE)).clamp(0.0, 1.0);
                            (ap - ab * t).length()
                        })
                        .fold(f64::MAX, f64::min)
                };
                let f = if apart(0.5) > PATH_MAX_TOL {
                    0.5
                } else {
                    path_steps(topo, lead)?
                        .into_iter()
                        .max_by(|a, b| apart(*a).total_cmp(&apart(*b)))
                        .unwrap_or(0.5)
                };
                at(f)
            };
            let middle = topo.add_vertex(Vertex::new(mid, MERGE_TOL));
            for &edge_id in path {
                let (start, end, head_curve, tail_curve) = {
                    let edge = topo.edge(edge_id)?;
                    let (start, end) = (edge.start(), edge.end());
                    let (sp, ep) = (topo.vertex(start)?.point(), topo.vertex(end)?.point());
                    let (head, tail) = split_edge_curve(edge.curve(), sp, ep, mid);
                    (start, end, head, tail)
                };
                let head = topo.add_edge(Edge::new(start, middle, head_curve));
                let tail = topo.add_edge(Edge::new(middle, end, tail_curve));
                replacements.insert(
                    edge_id,
                    vec![OrientedEdge::new(head, true), OrientedEdge::new(tail, true)],
                );
            }
        }
    }
    let split = replacements.len();
    for &(seam, partner, forward) in &folds {
        let run = replacements
            .get(&partner)
            .cloned()
            .unwrap_or_else(|| vec![OrientedEdge::new(partner, true)]);
        let run = if forward {
            run
        } else {
            run.iter()
                .rev()
                .map(|oe| OrientedEdge::new(oe.edge(), !oe.is_forward()))
                .collect()
        };
        replacements.insert(seam, run);
    }
    if replacements.is_empty() {
        return Ok(());
    }
    log::debug!(
        "separate_arcs_sharing_ends: split {split} edges, folded {} seam edges",
        folds.len()
    );
    replace_edges(topo, face_ids, &replacements)?;
    let mut place = 0..;
    retain_aligned(face_ids, sources, |_| {
        !place.next().is_some_and(|i| lenses.contains(&i))
    });
    Ok(())
}

/// The path of `paths` that is a piece of a seam with a lens beside it, the
/// lens's edge on another path, and the lens's place in the face list.
///
/// The seam's path is bounded by two faces of one input face, running it
/// opposite ways, and lies along an edge that input face's wires run both
/// ways. One of the two faces is the lens: an outer wire of the seam's edge
/// and one edge of another path, and no holes. The other face runs along no
/// stretch of that edge.
fn seam_beside_lens(
    topo: &Topology,
    face_ids: &[FaceId],
    sources: &[Option<FaceId>],
    faces_of: &HashMap<EdgeId, Vec<(usize, bool)>>,
    paths: &[Vec<EdgeId>],
) -> Result<Option<(usize, EdgeId, usize)>, AlgoError> {
    for (k, path) in paths.iter().enumerate() {
        let mut uses: Vec<(usize, bool, EdgeId)> = Vec::new();
        for &e in path {
            for &(fi, forward) in faces_of.get(&e).map_or(&[][..], Vec::as_slice) {
                uses.push((fi, forward, e));
            }
        }
        let [(fa, fwd_a, ea), (fb, fwd_b, eb)] = uses[..] else {
            continue;
        };
        if fa == fb {
            continue;
        }
        let way = |e: EdgeId, forward: bool| -> Result<_, AlgoError> {
            let edge = topo.edge(e)?;
            let start = topo.vertex(if forward { edge.start() } else { edge.end() })?;
            Ok(start.point())
        };
        if (way(ea, fwd_a)? - way(eb, fwd_b)?).length() <= PATH_MIN_TOL {
            continue;
        }
        let (Some(source), Some(other)) = (sources.get(fa).copied().flatten(), sources.get(fb))
        else {
            continue;
        };
        let (face_a, face_b) = (topo.face(face_ids[fa])?, topo.face(face_ids[fb])?);
        if *other != Some(source) || face_a.is_reversed() != face_b.is_reversed() {
            continue;
        }
        let mut pieces = true;
        for &e in path {
            pieces &= lies_on_seam_of(topo, source, e)?;
        }
        if !pieces {
            continue;
        }
        for (fi, seam_edge, across) in [(fa, ea, fb), (fb, eb, fa)] {
            let face = topo.face(face_ids[fi])?;
            if !face.inner_wires().is_empty() {
                continue;
            }
            let wire = topo.wire(face.outer_wire())?;
            let [first, second] = wire.edges() else {
                continue;
            };
            let partner = if first.edge() == seam_edge {
                second.edge()
            } else if second.edge() == seam_edge {
                first.edge()
            } else {
                continue;
            };
            let Some(partner_path) = paths
                .iter()
                .enumerate()
                .find(|&(j, other)| j != k && other.contains(&partner))
                .map(|(_, other)| other)
            else {
                continue;
            };
            // A face across the seam that runs along the partner, whole or in
            // pieces, would run it out and back once the partner took the
            // seam's place.
            if !face_runs_along(topo, face_ids[across], path, partner, partner_path)? {
                return Ok(Some((k, partner, fi)));
            }
        }
    }
    Ok(None)
}

/// Whether a wire of `face` runs along a stretch of `partner`, whole or in
/// pieces: an edge of `partner_path`, or points of the wire that lie on
/// `partner` one after another, read along the wire across its edges at the
/// steps [`path_parting`] reads and at each edge's ends, over more than twice
/// the tolerance of two fits of `partner`'s path. A run within that of one
/// point is an edge leaving `partner`'s end along its tangent. The wire is
/// read twice round, so a run across its first edge counts whole; the edges
/// in `skip` break runs.
fn face_runs_along(
    topo: &Topology,
    face: FaceId,
    skip: &[EdgeId],
    partner: EdgeId,
    partner_path: &[EdgeId],
) -> Result<bool, AlgoError> {
    let along_edge = topo.edge(partner)?;
    let along = edge_path(topo, along_edge)?;
    let span = (along(0.5) - along(0.0)).length() + (along(1.0) - along(0.5)).length();
    let tol = (PATH_REL_TOL * span).clamp(PATH_MIN_TOL, PATH_MAX_TOL);
    let face = topo.face(face)?;
    for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
        let wire = topo.wire(wid)?.edges();
        let mut run: Option<Point3> = None;
        for oe in wire.iter().chain(wire) {
            let e = oe.edge();
            if partner_path.contains(&e) {
                return Ok(true);
            }
            if skip.contains(&e) {
                run = None;
                continue;
            }
            let edge = topo.edge(e)?;
            let at = edge_path(topo, edge)?;
            let mut steps = path_steps(topo, edge)?;
            steps.extend([0.0, 1.0]);
            steps.sort_by(f64::total_cmp);
            if !oe.is_forward() {
                steps.reverse();
            }
            for f in steps {
                let p = at(f);
                if distance_to_path(&along, p) > tol {
                    run = None;
                } else if run.is_some_and(|q| (p - q).length() > 2.0 * tol) {
                    return Ok(true);
                } else if run.is_none() {
                    run = Some(p);
                }
            }
        }
    }
    Ok(false)
}

/// Whether `edge` is a piece of a seam of the input face `source`, an edge
/// its wires run both ways: a line between two points of a seam line, an arc
/// of a seam circle's own circle within the seam's span, or a span of a seam
/// spline's own curve within the seam's span.
fn lies_on_seam_of(topo: &Topology, source: FaceId, edge: EdgeId) -> Result<bool, AlgoError> {
    use brepkit_topology::edge::EdgeCurve;
    use std::f64::consts::TAU;

    let mut ways: HashMap<EdgeId, (bool, bool)> = HashMap::new();
    for (e, forward) in face_edge_uses(topo, source)? {
        let way = ways.entry(e).or_default();
        if forward {
            way.0 = true;
        } else {
            way.1 = true;
        }
    }
    let piece = topo.edge(edge)?;
    let (sp, ep) = (
        topo.vertex(piece.start())?.point(),
        topo.vertex(piece.end())?.point(),
    );
    for (&seam, &(forth, back)) in &ways {
        if !(forth && back) {
            continue;
        }
        let seam = topo.edge(seam)?;
        let (a, b) = (
            topo.vertex(seam.start())?.point(),
            topo.vertex(seam.end())?.point(),
        );
        let on_seam = match (piece.curve(), seam.curve()) {
            (EdgeCurve::Line, EdgeCurve::Line) => {
                let ab = b - a;
                let off = |p: Point3| {
                    let t = ((p - a).dot(ab) / ab.dot(ab).max(f64::MIN_POSITIVE)).clamp(0.0, 1.0);
                    (p - a - ab * t).length()
                };
                ab.length() > PATH_MIN_TOL && off(sp) <= PATH_MIN_TOL && off(ep) <= PATH_MIN_TOL
            }
            (EdgeCurve::Circle(arc), EdgeCurve::Circle(circle)) => {
                let same_circle = (arc.center() - circle.center()).length() <= PATH_MIN_TOL
                    && (arc.radius() - circle.radius()).abs() <= PATH_MIN_TOL
                    && arc.normal().cross(circle.normal()).length() <= PATH_ANGLE_TOL;
                // The piece's sweep, from where it starts round the seam
                // circle's own way, within the seam's sweep.
                let (t0, t1) = piece.curve().domain_with_endpoints(sp, ep);
                let (s0, s1) = seam.curve().domain_with_endpoints(a, b);
                let from = if arc.normal().dot(circle.normal()) > 0.0 {
                    circle.project(sp)
                } else {
                    circle.project(ep)
                };
                let slack = PATH_MIN_TOL / circle.radius();
                let whole_turn = seam.start() == seam.end();
                same_circle
                    && (whole_turn || (from - s0).rem_euclid(TAU) + (t1 - t0) <= s1 - s0 + slack)
            }
            (EdgeCurve::NurbsCurve(span), EdgeCurve::NurbsCurve(curve)) => {
                let (t0, t1) = piece.curve().domain_with_endpoints(sp, ep);
                let (s0, s1) = seam.curve().domain_with_endpoints(a, b);
                span == curve && t0.min(t1) >= s0.min(s1) && t0.max(t1) <= s0.max(s1)
            }
            _ => false,
        };
        if on_seam {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Whether every face of `faces` is a plane that the curve of `curve` lies
/// in, read at its ends and at five points between.
fn curve_in_planes(topo: &Topology, faces: &[FaceId], curve: EdgeId) -> bool {
    const IN_PLANE: f64 = 1e-7;
    let Ok(edge) = topo.edge(curve) else {
        return false;
    };
    let Ok(at) = edge_path(topo, edge) else {
        return false;
    };
    !faces.is_empty()
        && faces.iter().all(
            |f| match topo.face(*f).map(brepkit_topology::face::Face::surface) {
                Ok(FaceSurface::Plane { normal, d }) => (0..=6).all(|k| {
                    let p = at(f64::from(k) / 6.0);
                    let off = normal.dot(Vec3::new(p.x(), p.y(), p.z())) - d;
                    off.abs() <= IN_PLANE * d.abs().max(1.0)
                }),
                _ => false,
            },
        )
}

/// The curves of the two pieces of an edge from `sp` to `ep`, split at its
/// point nearest `mid`. A spline is cut there into the two spans its pieces
/// run over where `mid` lies off it by more than its pieces' ends may (a
/// second fit of one path, sharing the first's middle), or where a piece's
/// span is too narrow to read from its ends. Any other curve is kept whole,
/// its pieces reading their spans from their ends.
fn split_edge_curve(
    curve: &brepkit_topology::edge::EdgeCurve,
    sp: Point3,
    ep: Point3,
    mid: Point3,
) -> (
    brepkit_topology::edge::EdgeCurve,
    brepkit_topology::edge::EdgeCurve,
) {
    use brepkit_math::nurbs::knot_ops::curve_split;
    use brepkit_topology::edge::EdgeCurve;

    let whole = || (curve.clone(), curve.clone());
    let EdgeCurve::NurbsCurve(nurbs) = curve else {
        return whole();
    };
    let (t0, t1) = curve.domain_with_endpoints(sp, ep);
    let (lo, hi) = (t0.min(t1), t0.max(t1));
    let Ok(foot) = brepkit_math::nurbs::projection::project_point_to_curve(nurbs, mid, 1e-9) else {
        return whole();
    };
    let tm = foot.parameter;
    let span = hi - lo;
    if !(tm > lo + 1e-9 * span && tm < hi - 1e-9 * span) {
        return whole();
    }
    let (d0, d1) = brepkit_math::traits::ParametricCurve::domain(nurbs);
    if foot.distance <= SPAN_END_BAND && (tm - lo).min(hi - tm) > SPAN_READ_FLOOR * (d1 - d0) {
        return whole();
    }
    // The curve over `[a, b]`, cut out of the whole.
    let span_of = |a: f64, b: f64| -> Option<brepkit_math::nurbs::curve::NurbsCurve> {
        let right = if a > d0 + 1e-12 * (d1 - d0) {
            curve_split(nurbs, a).ok()?.1
        } else {
            nurbs.clone()
        };
        if b < d1 - 1e-12 * (d1 - d0) {
            Some(curve_split(&right, b).ok()?.0)
        } else {
            Some(right)
        }
    };
    let (Some(low), Some(high)) = (span_of(lo, tm), span_of(tm, hi)) else {
        return whole();
    };
    let (low, high) = (EdgeCurve::NurbsCurve(low), EdgeCurve::NurbsCurve(high));
    if t0 <= t1 { (low, high) } else { (high, low) }
}

/// The paths `members`, edges with the same ends, run along: each path's
/// edges in the order of `members`, the paths in the order of their first
/// edges.
///
/// Edges join nearest first, and two paths do not join where an edge of each
/// parts from the other by more than they may, so fits between two paths do
/// not bridge them. Two edges of one face may part by [`PATH_MIN_TOL`] at
/// most, as two copies of one seam do, so the two sides of a lens stay apart.
/// `faces_of` holds the faces each edge bounds, by their places in the face
/// list.
fn paths_among(
    topo: &Topology,
    members: &[EdgeId],
    faces_of: &HashMap<EdgeId, Vec<(usize, bool)>>,
) -> Result<Vec<Vec<EdgeId>>, AlgoError> {
    let one_face = |a: EdgeId, b: EdgeId| {
        let (fa, fb) = (faces_of.get(&a), faces_of.get(&b));
        fa.zip(fb).is_some_and(|(fa, fb)| {
            fa.iter()
                .any(|&(f, _)| fb.iter().any(|&(other, _)| other == f))
        })
    };
    let mut near: Vec<(f64, usize, usize)> = Vec::new();
    let mut apart: Vec<(usize, usize)> = Vec::new();
    for i in 0..members.len() {
        for j in i + 1..members.len() {
            let (a, b) = (members[i], members[j]);
            let lens = one_face(a, b);
            let tol = if lens {
                PATH_MIN_TOL
            } else {
                path_tolerance(topo, a, b)?
            };
            match path_parting(topo, a, b, tol)? {
                Some(d) => near.push((d, i, j)),
                None => apart.push((i, j)),
            }
        }
    }
    near.sort_by(|x, y| {
        x.0.total_cmp(&y.0)
            .then_with(|| x.1.cmp(&y.1))
            .then_with(|| x.2.cmp(&y.2))
    });
    let mut root: Vec<usize> = (0..members.len()).collect();
    let find = |root: &[usize], mut i: usize| {
        while root[i] != i {
            i = root[i];
        }
        i
    };
    for &(_, i, j) in &near {
        let (ri, rj) = (find(&root, i), find(&root, j));
        if ri == rj {
            continue;
        }
        let split = apart.iter().any(|&(k, l)| {
            let (rk, rl) = (find(&root, k), find(&root, l));
            (rk == ri && rl == rj) || (rk == rj && rl == ri)
        });
        if !split {
            root[ri.max(rj)] = ri.min(rj);
        }
    }
    let mut paths: Vec<Vec<EdgeId>> = Vec::new();
    let mut path_of: HashMap<usize, usize> = HashMap::new();
    for (i, &e) in members.iter().enumerate() {
        let r = find(&root, i);
        let k = *path_of.entry(r).or_insert_with(|| {
            paths.push(Vec::new());
            paths.len() - 1
        });
        paths[k].push(e);
    }
    Ok(paths)
}

/// How far two edges with the same ends may part and still run along one
/// path: [`PATH_REL_TOL`] of the shorter edge's length, within
/// [`PATH_MIN_TOL`] and [`PATH_MAX_TOL`].
fn path_tolerance(topo: &Topology, a: EdgeId, b: EdgeId) -> Result<f64, AlgoError> {
    let (at_a, at_b) = (
        edge_path(topo, topo.edge(a)?)?,
        edge_path(topo, topo.edge(b)?)?,
    );
    let span =
        |at: &dyn Fn(f64) -> Point3| (at(0.5) - at(0.0)).length() + (at(1.0) - at(0.5)).length();
    Ok((PATH_REL_TOL * span(&at_a).min(span(&at_b))).clamp(PATH_MIN_TOL, PATH_MAX_TOL))
}

/// How far apart two edges with the same ends run, or `None` where they
/// part by more than `tol`.
///
/// Each edge is read at seven even steps of its parameter, and a spline also
/// at each of its knots and the middle of each knot span, so a short span's
/// bulge is read too. The edges part by the most their points at those steps
/// part, or, where less, by the most each edge's points lie off the other
/// edge, read by distance, not by parameter, so a line and a spline that
/// traces it agree whatever their parameterizations.
fn path_parting(topo: &Topology, a: EdgeId, b: EdgeId, tol: f64) -> Result<Option<f64>, AlgoError> {
    use brepkit_topology::edge::EdgeCurve;

    let (ea, eb) = (topo.edge(a)?, topo.edge(b)?);
    if matches!(ea.curve(), EdgeCurve::Line) && matches!(eb.curve(), EdgeCurve::Line) {
        return Ok(Some(0.0));
    }
    let (at_a, at_b) = (edge_path(topo, ea)?, edge_path(topo, eb)?);
    let (steps_a, steps_b) = (path_steps(topo, ea)?, path_steps(topo, eb)?);
    // Two edges may run between their ends either way: a face's copy of a
    // section often runs against its partner's. Each step is a share of the
    // first edge's run, so the second edge's own steps (its knots, where a
    // bulge between samples shows) are reflected onto it when the edges run
    // against each other.
    let along = |back: bool| {
        let flip = |f: f64| if back { 1.0 - f } else { f };
        steps_a
            .iter()
            .copied()
            .chain(steps_b.iter().map(|&f| flip(f)))
            .map(|f| (at_a(f) - at_b(flip(f))).length())
            .fold(0.0, f64::max)
    };
    let by_step = along(false).min(along(true));
    if by_step <= PATH_MIN_TOL {
        return Ok(Some(by_step));
    }
    let bound = by_step.min(tol);
    let mut off = 0.0_f64;
    let reads = steps_a
        .iter()
        .map(|&f| (&at_b as &dyn Fn(f64) -> Point3, at_a(f)))
        .chain(
            steps_b
                .iter()
                .map(|&f| (&at_a as &dyn Fn(f64) -> Point3, at_b(f))),
        );
    for (other, p) in reads {
        off = off.max(distance_to_path(other, p));
        if off > bound {
            return Ok((by_step <= tol).then_some(by_step));
        }
    }
    Ok(Some(off))
}

/// The steps along an edge, as shares of its parameter domain, that
/// [`path_parting`] reads: [`PATH_CHECKS`] even steps, and for a spline
/// each knot inside the domain and the middle of each knot span.
fn path_steps(topo: &Topology, edge: &brepkit_topology::edge::Edge) -> Result<Vec<f64>, AlgoError> {
    use brepkit_topology::edge::EdgeCurve;

    let mut steps: Vec<f64> = (1..PATH_CHECKS)
        .map(|k| f64::from(k) / f64::from(PATH_CHECKS))
        .collect();
    let EdgeCurve::NurbsCurve(nurbs) = edge.curve() else {
        return Ok(steps);
    };
    let (sp, ep) = (
        topo.vertex(edge.start())?.point(),
        topo.vertex(edge.end())?.point(),
    );
    let (t0, t1) = edge.curve().domain_with_endpoints(sp, ep);
    let (lo, hi) = (t0.min(t1), t0.max(t1));
    if hi - lo <= f64::EPSILON * hi.abs().max(1.0) {
        return Ok(steps);
    }
    let mut cuts = vec![lo];
    cuts.extend(nurbs.knots().iter().copied().filter(|&k| k > lo && k < hi));
    cuts.push(hi);
    cuts.dedup();
    let share = |t: f64| (t - t0) / (t1 - t0);
    for pair in cuts.windows(2) {
        steps.push(share(0.5 * (pair[0] + pair[1])));
        if pair[1] < hi {
            steps.push(share(pair[1]));
        }
    }
    Ok(steps)
}

/// An edge's point at `f` of the way along its own parameter domain.
fn edge_path<'a>(
    topo: &Topology,
    edge: &'a brepkit_topology::edge::Edge,
) -> Result<impl Fn(f64) -> Point3 + 'a, AlgoError> {
    let (sp, ep) = (
        topo.vertex(edge.start())?.point(),
        topo.vertex(edge.end())?.point(),
    );
    let curve = edge.curve();
    let (t0, t1) = curve.domain_with_endpoints(sp, ep);
    Ok(move |f: f64| curve.evaluate_with_endpoints((t1 - t0).madd(f, t0), sp, ep))
}

/// The distance from `p` to the curve `at` traces over `[0, 1]`, refined from
/// its nearest of `PATH_SAMPLES` even steps.
fn distance_to_path(at: &dyn Fn(f64) -> Point3, p: Point3) -> f64 {
    let n = f64::from(PATH_SAMPLES);
    let off = |f: f64| (at(f) - p).length();
    let (nearest, best) = (0..=PATH_SAMPLES).map(|i| (i, off(f64::from(i) / n))).fold(
        (0, f64::MAX),
        |acc, (i, d)| if d < acc.1 { (i, d) } else { acc },
    );
    let (mut lo, mut hi) = (
        f64::from(nearest.saturating_sub(1)) / n,
        f64::from((nearest + 1).min(PATH_SAMPLES)) / n,
    );
    for _ in 0..PATH_REFINE_STEPS {
        let (m1, m2) = ((hi - lo).madd(1.0 / 3.0, lo), (hi - lo).madd(2.0 / 3.0, lo));
        if off(m1) <= off(m2) {
            hi = m2;
        } else {
            lo = m1;
        }
    }
    best.min(off(0.5 * (lo + hi)))
}

/// Even parameter steps a curve is read at to find its point nearest another.
const PATH_SAMPLES: u32 = 32;
/// Ternary steps that refine that nearest point.
const PATH_REFINE_STEPS: usize = 30;
/// Points of an edge read against the other, at even steps between its ends.
const PATH_CHECKS: u32 = 8;
/// How far a spline edge's end may lie off its curve and still bound its
/// span, as [`brepkit_topology::edge::EdgeCurve::domain_with_endpoints`]
/// reads it.
const SPAN_END_BAND: f64 = 1e-5;
/// The least share of a spline's domain that a piece of it may span and
/// still read it from its ends:
/// [`brepkit_topology::edge::EdgeCurve::domain_with_endpoints`] reads no span
/// under 1e-6 of the domain.
const SPAN_READ_FLOOR: f64 = 2e-6;
/// How far, as a share of the shorter edge's length, two paths may part and
/// still be one edge, within [`PATH_MIN_TOL`] and [`PATH_MAX_TOL`]: two fits
/// of one fillet's edge, ten long, part by 4e-4.
const PATH_REL_TOL: f64 = 1e-3;
/// The least such distance: above the weld band, so a fitted curve's error
/// keeps it on its own path.
const PATH_MIN_TOL: f64 = 1e-5;
/// How far apart, as the sine of their angle, two circles' axes may lie and
/// the circles still be one.
const PATH_ANGLE_TOL: f64 = 1e-9;
/// The largest such distance, so a long lens between two splines stays two
/// paths whatever its length.
const PATH_MAX_TOL: f64 = 1e-2;

/// Rebuild the faces whose wires use a replaced edge, each replaced by its
/// chain of pieces in the edge's own direction.
fn replace_edges(
    topo: &mut Topology,
    face_ids: &mut [FaceId],
    replacements: &HashMap<EdgeId, Vec<OrientedEdge>>,
) -> Result<(), AlgoError> {
    for fid in face_ids.iter_mut() {
        let (surface, is_reversed, outer_oes, inner_oes_list) = {
            let face = topo.face(*fid)?;
            let surface = face.surface().clone();
            let is_reversed = face.is_reversed();
            let outer_oes: Vec<(EdgeId, bool)> = topo
                .wire(face.outer_wire())?
                .edges()
                .iter()
                .map(|oe| (oe.edge(), oe.is_forward()))
                .collect();
            let mut inner_oes_list = Vec::new();
            for &iw in face.inner_wires() {
                inner_oes_list.push(
                    topo.wire(iw)?
                        .edges()
                        .iter()
                        .map(|oe| (oe.edge(), oe.is_forward()))
                        .collect::<Vec<(EdgeId, bool)>>(),
                );
            }
            (surface, is_reversed, outer_oes, inner_oes_list)
        };

        let touched = outer_oes
            .iter()
            .chain(inner_oes_list.iter().flatten())
            .any(|(eid, _)| replacements.contains_key(eid));
        if !touched {
            continue;
        }

        let expand = |oes: &[(EdgeId, bool)]| -> Vec<OrientedEdge> {
            let mut out = Vec::with_capacity(oes.len());
            for &(eid, fwd) in oes {
                if let Some(subs) = replacements.get(&eid) {
                    if fwd {
                        out.extend(subs.iter().copied());
                    } else {
                        out.extend(
                            subs.iter()
                                .rev()
                                .map(|oe| OrientedEdge::new(oe.edge(), !oe.is_forward())),
                        );
                    }
                } else {
                    out.push(OrientedEdge::new(eid, fwd));
                }
            }
            out
        };

        let Ok(new_outer) = brepkit_topology::wire::Wire::new(expand(&outer_oes), true) else {
            continue;
        };
        let new_outer_id = topo.add_wire(new_outer);
        let mut new_inner_ids = Vec::new();
        for inner_oes in &inner_oes_list {
            if let Ok(w) = brepkit_topology::wire::Wire::new(expand(inner_oes), true) {
                new_inner_ids.push(topo.add_wire(w));
            }
        }

        let mut new_face = Face::new(new_outer_id, new_inner_ids, surface);
        if is_reversed {
            new_face.set_reversed(true);
        }
        *fid = topo.add_face(new_face);
    }
    Ok(())
}

/// Project a point onto a Circle/Ellipse `EdgeCurve`, returning the angle
/// parameter; returns `0.0` for non-arc curves (never called on them).
fn project_angle_on_curve(curve: &brepkit_topology::edge::EdgeCurve, p: Point3) -> f64 {
    use brepkit_topology::edge::EdgeCurve;
    match curve {
        EdgeCurve::Circle(c) => c.project(p),
        EdgeCurve::Ellipse(e) => e.project(p),
        _ => 0.0,
    }
}

/// An edge's middle and size, as `merge_duplicate_edges` compares copies.
type EdgeMiddle = Option<(Point3, f64, u64)>;

/// Whether one of edges `a` and `b`, which share their ends, is fitted and
/// strays more than `band` off the other's exact curve (a line, circle or
/// ellipse, read whole) at one of seven places along its own span. A fit of
/// the exact curve keeps within its fit error of it. `false` where neither or
/// both are fitted, or where the fitted edge's span cannot be read: its
/// parameters then resolve to the whole parent curve, past the edge's ends.
fn fit_strays_from_exact(
    topo: &Topology,
    a: brepkit_topology::edge::EdgeId,
    b: brepkit_topology::edge::EdgeId,
    band: f64,
) -> bool {
    let read = |e: brepkit_topology::edge::EdgeId| -> Option<(EdgeCurve, Point3, Point3)> {
        let edge = topo.edge(e).ok()?;
        Some((
            edge.curve().clone(),
            topo.vertex(edge.start()).ok()?.point(),
            topo.vertex(edge.end()).ok()?.point(),
        ))
    };
    let (Some(x), Some(y)) = (read(a), read(b)) else {
        return false;
    };
    let (fitted, exact) = match (&x.0, &y.0) {
        (EdgeCurve::NurbsCurve(_), EdgeCurve::NurbsCurve(_)) => return false,
        (EdgeCurve::NurbsCurve(_), _) => (x, y),
        (_, EdgeCurve::NurbsCurve(_)) => (y, x),
        _ => return false,
    };
    let (EdgeCurve::NurbsCurve(fit), from, to) = fitted else {
        return false;
    };
    let (t0, t1) = EdgeCurve::NurbsCurve(fit.clone()).domain_with_endpoints(from, to);
    let (d0, d1) = fit.domain();
    let whole = (t1 - t0).abs() >= (d1 - d0) * (1.0 - 1e-9);
    let ends_are_curve_ends = [fit.evaluate(d0), fit.evaluate(d1)]
        .iter()
        .all(|p| (*p - from).length().min((*p - to).length()) <= band);
    if whole && !ends_are_curve_ends {
        return false;
    }
    let off = |p: Point3| -> f64 {
        match &exact.0 {
            EdgeCurve::Line => {
                let d = exact.2 - exact.1;
                let len2 = d.dot(d);
                if len2 <= 0.0 {
                    return (p - exact.1).length();
                }
                let w = p - exact.1;
                (w - d * (w.dot(d) / len2)).length()
            }
            EdgeCurve::Circle(c) => {
                let w = p - c.center();
                let height = w.dot(c.normal());
                let across = (w - c.normal() * height).length();
                (across - c.radius()).hypot(height)
            }
            EdgeCurve::Ellipse(e) => (p - e.evaluate(e.project(p))).length(),
            EdgeCurve::NurbsCurve(_) => 0.0,
        }
    };
    (1..8).any(|k| {
        let t = (t1 - t0).madd(f64::from(k) / 8.0, t0);
        let near = off(fit.evaluate(t)) <= band;
        !near
    })
}

/// A fitted curve's identity: its control points, weights and knots, so
/// edges cut from one curve key alike (never 0, which marks an exact curve).
fn nurbs_key(nc: &brepkit_math::nurbs::curve::NurbsCurve) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for p in nc.control_points() {
        [p.x(), p.y(), p.z()].map(f64::to_bits).hash(&mut h);
    }
    for w in nc.weights() {
        w.to_bits().hash(&mut h);
    }
    for k in nc.knots() {
        k.to_bits().hash(&mut h);
    }
    h.finish().max(1)
}

/// Merge duplicate edges across selected faces by quantized endpoint position.
///
/// For each group of edges with the same quantized start/end positions,
/// picks one canonical edge and rebuilds the other faces' wires to reference it.
/// Uses snapshot-then-allocate to satisfy the borrow checker.
#[allow(clippy::too_many_lines)]
fn merge_duplicate_edges(topo: &mut Topology, face_ids: &mut [FaceId]) -> Result<(), AlgoError> {
    use brepkit_topology::edge::EdgeId;

    let tol = MERGE_TOL;

    let mut entries: Vec<EdgeEntry> = Vec::new();

    for (fi, &fid) in face_ids.iter().enumerate() {
        let face = topo.face(fid)?;
        for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
            let wire = topo.wire(wid)?;
            for oe in wire.edges() {
                let edge = topo.edge(oe.edge())?;
                let sp = topo.vertex(edge.start())?.point();
                let ep = topo.vertex(edge.end())?.point();
                let qs = quantize_point(sp, tol);
                let qe = quantize_point(ep, tol);
                let qpair = if qs <= qe { (qs, qe) } else { (qe, qs) };
                entries.push(EdgeEntry {
                    edge_id: oe.edge(),
                    face_idx: fi,
                    qpair,
                });
            }
        }
    }

    // How many wire uses each edge has.
    let mut uses: HashMap<EdgeId, usize> = HashMap::new();
    for entry in &entries {
        *uses.entry(entry.edge_id).or_default() += 1;
    }

    // Find groups where multiple DIFFERENT EdgeIds share the same qpair.
    let mut groups: HashMap<QPosEdge, Vec<EdgeId>> = HashMap::new();
    for entry in &entries {
        groups.entry(entry.qpair).or_default().push(entry.edge_id);
    }
    // Zero-length lines that one face alone uses are that face's collapsed
    // seams (a whole torus's u and v seams, each used twice at its single
    // vertex): distinct edges no position can tell apart, never duplicates.
    groups.retain(|&(qs, qe), edge_ids| {
        if qs != qe {
            return true;
        }
        let is_line = |e: &EdgeId| {
            topo.edge(*e)
                .is_ok_and(|edge| matches!(edge.curve(), brepkit_topology::edge::EdgeCurve::Line))
        };
        // A closed curve starting on such a seam's vertex is no copy of it.
        if !edge_ids.iter().all(is_line) {
            edge_ids.retain(|e| !is_line(e));
            return true;
        }
        let mut faces = entries
            .iter()
            .filter(|entry| edge_ids.contains(&entry.edge_id))
            .map(|entry| entry.face_idx);
        let first = faces.next();
        !faces.all(|f| Some(f) == first)
    });

    // A ball's equator is chords standing for arcs of its circle. Where a
    // section arc shares a chord's ends, the arc is the edge both faces
    // should keep: it lies on the plane and on the ball, the chord on
    // neither face's true boundary.
    let mut on_sphere: HashSet<EdgeId> = HashSet::new();
    for entry in &entries {
        if matches!(
            topo.face(face_ids[entry.face_idx])?.surface(),
            brepkit_topology::face::FaceSurface::Sphere(_)
        ) {
            on_sphere.insert(entry.edge_id);
        }
    }
    let is_line = |e: EdgeId| {
        topo.edge(e)
            .is_ok_and(|edge| matches!(edge.curve(), brepkit_topology::edge::EdgeCurve::Line))
    };
    let is_arc = |e: EdgeId| {
        topo.edge(e).is_ok_and(|edge| {
            edge.start() != edge.end()
                && matches!(edge.curve(), brepkit_topology::edge::EdgeCurve::Circle(_))
        })
    };

    // Build edge replacement map: duplicate EdgeId → (canonical EdgeId, needs_flip).
    // needs_flip is true when the duplicate's vertex order is reversed vs canonical,
    // requiring the OrientedEdge's forward flag to be flipped during wire rebuilding.
    let mut replacements: HashMap<EdgeId, (EdgeId, bool)> = HashMap::new();
    let mut carried: Vec<(EdgeId, f64)> = Vec::new();
    for edge_ids in groups.values() {
        // Deduplicate edge IDs (same edge may appear multiple times from different faces)
        let mut unique: Vec<EdgeId> = edge_ids.clone();
        unique.sort_by_key(|e| e.index());
        unique.dedup();

        if unique.len() < 2 {
            continue; // Only one unique edge — no merge needed
        }

        // Edges sharing both ends are one edge only when they also run
        // through the same middle: a hole's arc and the straight edge across
        // it (a box's top crossing the hole) join the same two points, and
        // merged they give the arc's wall and the box's strip one edge set,
        // which then reads as a doubled face and drops both.
        // The middle of an edge, with the edge's size and, for a fitted
        // curve, its curve (0 for an exact one); `None` where it cannot be
        // trusted: a closed edge's middle hangs on its own parameter origin,
        // and a fitted curve's span may resolve to its whole parent curve.
        // Those keep matching by their ends alone. Fitted edges compare
        // middles only on the very same curve, where two pieces between the
        // same two points (a closed section's two halves) are two edges; two
        // fits of one section, one per face, read their spans each its own
        // way and still match by their ends.
        let middle = |e: EdgeId| -> Result<EdgeMiddle, AlgoError> {
            let edge = topo.edge(e)?;
            let sp = topo.vertex(edge.start())?.point();
            let ep = topo.vertex(edge.end())?.point();
            if quantize_point(sp, tol) == quantize_point(ep, tol) {
                return Ok(None);
            }
            let (t0, t1) = edge.curve().domain_with_endpoints(sp, ep);
            let curve_key = if let EdgeCurve::NurbsCurve(nc) = edge.curve() {
                let (d0, d1) = nc.domain();
                if (t1 - t0).abs() >= (d1 - d0) * (1.0 - 1e-9) {
                    return Ok(None);
                }
                nurbs_key(nc)
            } else {
                0
            };
            let mid = edge
                .curve()
                .evaluate_with_endpoints(0.5 * (t0 + t1), sp, ep);
            Ok(Some((
                mid,
                (ep - sp).length().max((mid - sp).length()),
                curve_key,
            )))
        };
        // How far apart two copies' middles may lie: a quarter of the edge's
        // size, so a faceted ball's chord still joins the exact arc it stands
        // for (2.5% apart at 32 segments), while an arc over a hole and the
        // straight edge across it (98%) stay apart.
        let alongside = |a: EdgeMiddle, b: EdgeMiddle| match (a, b) {
            (Some((ma, sa, ka)), Some((mb, sb, kb))) if ka == kb => {
                (ma - mb).length() <= 0.25 * sa.max(sb) + 10.0 * tol
            }
            _ => true,
        };
        // Copies of one edge share their middle outright.
        let same = |a: EdgeMiddle, b: EdgeMiddle| match (a, b) {
            (Some((ma, sa, ka)), Some((mb, sb, kb))) if ka == kb => {
                (ma - mb).length() <= 1e-4 * sa.max(sb) + 10.0 * tol
            }
            _ => true,
        };
        // Copies first; then a set of copies that still lacks a partner (an
        // odd number of uses) joins one alongside it that lacks one too. Two
        // sets each already paired are two edges: a hole's short rim arc and
        // a box edge's chord across the opening, each shared by its own two
        // faces, would otherwise weld into one edge of four faces.
        // An exact curve and a fitted one are not copies of one edge where
        // the fit strays off the exact curve: their middles read on two
        // curves, and a section fitted between a rim's two vertices (a cap's
        // section from a crossing to a touch on the rim) shares both its
        // ends with the rim's arc, 0.02 off it, and would trace the wall
        // along the rim. Such a pair can still join below, where each is one
        // use short of a partner: a chord standing for a curve.
        let fitted = |e: EdgeId| {
            topo.edge(e)
                .is_ok_and(|edge| matches!(edge.curve(), EdgeCurve::NurbsCurve(_)))
        };
        let one_kind = |x: EdgeId, y: EdgeId| {
            fitted(x) == fitted(y) || !fit_strays_from_exact(topo, x, y, 100.0 * tol)
        };
        // Whole circles or ellipses from one vertex (a bore's rim touching a
        // wider one's from inside) have no middles to compare: they are told
        // apart by the curves. No chord stands for a whole one, so however
        // wide they are, a gap between them makes them two rims.
        let whole = |e: EdgeId| {
            let edge = topo.edge(e).ok()?;
            let at = |v| Some(quantize_point(topo.vertex(v).ok()?.point(), tol));
            (at(edge.start())? == at(edge.end())?).then(|| edge.curve())
        };
        let apart = |x: EdgeId, y: EdgeId| match (whole(x), whole(y)) {
            (Some(p), Some(q)) => super::fill_images_faces::whole_conics_apart(p, q) > 10.0 * tol,
            _ => false,
        };
        let mut sets: Vec<(EdgeId, EdgeMiddle, Vec<EdgeId>, usize)> = Vec::new();
        for &e in &unique {
            let mid = middle(e)?;
            let n = uses.get(&e).copied().unwrap_or(0);
            if let Some(set) = sets
                .iter_mut()
                .find(|set| same(mid, set.1) && one_kind(e, set.0) && !apart(e, set.0))
            {
                set.2.push(e);
                set.3 += n;
            } else {
                sets.push((e, mid, vec![e], n));
            }
        }
        // The arc a ball's equator chords stand for is the canonical edge,
        // so its set goes first, and every chord joins it whatever its uses:
        // the chords are the arc, faceted.
        let chords_of_arc = unique.iter().filter(|&&e| is_arc(e)).count() == 1
            && unique
                .iter()
                .all(|&e| is_arc(e) || (is_line(e) && on_sphere.contains(&e)));
        if chords_of_arc {
            sets.sort_by_key(|set| !is_arc(set.0));
        }
        let mut canonicals: Vec<(EdgeId, EdgeMiddle, usize)> = Vec::new();
        let mut joins: Vec<(EdgeId, EdgeId)> = Vec::new();
        for (head, mid, members, n) in sets {
            let most = members
                .iter()
                .filter_map(|&m| {
                    topo.edge(m)
                        .ok()
                        .and_then(brepkit_topology::edge::Edge::tolerance)
                })
                .reduce(f64::max);
            let into = if chords_of_arc {
                canonicals.first_mut()
            } else if n % 2 == 1 {
                canonicals
                    .iter_mut()
                    .find(|(c, cm, cn)| *cn % 2 == 1 && alongside(mid, *cm) && !apart(head, *c))
            } else {
                None
            };
            let canonical = if let Some(c) = into {
                c.2 += n;
                c.0
            } else {
                canonicals.push((head, mid, n));
                head
            };
            // The edge kept stands for each member on its faces, a copy or a
            // set joined to it: it holds the largest of their tolerances.
            if let Some(t) = most {
                carried.push((canonical, t));
            }
            joins.extend(
                members
                    .into_iter()
                    .filter(|&m| m != canonical)
                    .map(|m| (m, canonical)),
            );
        }
        for (e, canonical) in joins {
            let dup = e;
            let canon_start = topo.edge(canonical)?.start();
            let canon_end = topo.edge(canonical)?.end();
            let canon_qs = quantize_point(topo.vertex(canon_start)?.point(), tol);
            let canon_qe = quantize_point(topo.vertex(canon_end)?.point(), tol);
            let dup_edge = topo.edge(dup)?;
            let dup_qs = quantize_point(topo.vertex(dup_edge.start())?.point(), tol);
            let dup_qe = quantize_point(topo.vertex(dup_edge.end())?.point(), tol);
            // Detect reversed vertex order. For closed edges (start == end),
            // qs == qe for both canonical and duplicate, so the vertex-order
            // condition is useless — but two coincident CLOSED edges can still
            // parameterize in opposite directions (a section-minted circle vs
            // a kept operand rim whose axis points the other way; the #1538
            // pocket ring). Decide by comparing tangents at the shared point:
            // parameter-frame evaluation is not valid here, a closed curve's
            // domain anchors at its own reference direction.
            let is_closed = canon_qs == canon_qe;
            let needs_flip = if is_closed {
                let canon_edge = topo.edge(canonical)?;
                let at = topo.vertex(canon_edge.start())?.point();
                !super::fill_images_faces::closed_curves_same_direction(
                    canon_edge.curve(),
                    dup_edge.curve(),
                    at,
                )
                .unwrap_or(true)
            } else {
                dup_qs == canon_qe && dup_qe == canon_qs
            };
            replacements.insert(dup, (canonical, needs_flip));
        }
    }

    for (edge, t) in carried {
        let e = topo.edge_mut(edge)?;
        if t > e.tolerance().unwrap_or(0.0) {
            e.set_tolerance(Some(t));
        }
    }

    if replacements.is_empty() {
        return Ok(());
    }

    let merge_count = replacements.len();

    // Sort the face indices before iterating so that `topo.add_wire` and
    // `topo.add_face` are called in a deterministic order. Iterating the
    // HashSet directly picks up a random per-process iteration order,
    // which assigns different underlying WireId/FaceId values to
    // structurally identical wires across runs. Downstream flood-fill in
    // `perform_loops` can be sensitive to those ID orderings at
    // near-degenerate geometry, so fix the order here.
    let faces_to_rebuild: HashSet<usize> = entries
        .iter()
        .filter(|e| replacements.contains_key(&e.edge_id))
        .map(|e| e.face_idx)
        .collect();
    let mut faces_to_rebuild_sorted: Vec<usize> = faces_to_rebuild.into_iter().collect();
    faces_to_rebuild_sorted.sort_unstable();

    for &fi in &faces_to_rebuild_sorted {
        let fid = face_ids[fi];

        let (surface, is_reversed, outer_oes, inner_oes_list) = {
            let face = topo.face(fid)?;
            let surface = face.surface().clone();
            let is_reversed = face.is_reversed();

            let outer_wire = topo.wire(face.outer_wire())?;
            let outer_oes: Vec<(EdgeId, bool)> = outer_wire
                .edges()
                .iter()
                .map(|oe| (oe.edge(), oe.is_forward()))
                .collect();

            let inner_wids = face.inner_wires().to_vec();
            let mut inner_oes_list = Vec::new();
            for &iw in &inner_wids {
                let w = topo.wire(iw)?;
                inner_oes_list.push(
                    w.edges()
                        .iter()
                        .map(|oe| (oe.edge(), oe.is_forward()))
                        .collect::<Vec<_>>(),
                );
            }

            (surface, is_reversed, outer_oes, inner_oes_list)
        };

        let new_outer_oes: Vec<_> = outer_oes
            .iter()
            .map(|(eid, fwd)| {
                if let Some(&(new_eid, flip)) = replacements.get(eid) {
                    let new_fwd = if flip { !*fwd } else { *fwd };
                    if std::env::var("BK_MERGE_TRACE").is_ok() {
                        log::debug!(
                            "merge-apply outer: face#{fi} {eid:?} fwd={fwd} -> {new_eid:?} fwd={new_fwd} (flip={flip})"
                        );
                    }
                    brepkit_topology::wire::OrientedEdge::new(new_eid, new_fwd)
                } else {
                    brepkit_topology::wire::OrientedEdge::new(*eid, *fwd)
                }
            })
            .collect();
        let Ok(new_outer) = brepkit_topology::wire::Wire::new(new_outer_oes, true) else {
            continue;
        };
        let new_outer_id = topo.add_wire(new_outer);

        let mut new_inner_ids = Vec::new();
        for inner_oes in &inner_oes_list {
            let new_oes: Vec<_> = inner_oes
                .iter()
                .map(|(eid, fwd)| {
                    if let Some(&(new_eid, flip)) = replacements.get(eid) {
                        let new_fwd = if flip { !*fwd } else { *fwd };
                        brepkit_topology::wire::OrientedEdge::new(new_eid, new_fwd)
                    } else {
                        brepkit_topology::wire::OrientedEdge::new(*eid, *fwd)
                    }
                })
                .collect();
            if let Ok(w) = brepkit_topology::wire::Wire::new(new_oes, true) {
                new_inner_ids.push(topo.add_wire(w));
            }
        }

        let mut new_face = Face::new(new_outer_id, new_inner_ids, surface);
        if is_reversed {
            new_face.set_reversed(true);
        }
        face_ids[fi] = topo.add_face(new_face);
    }

    log::debug!(
        "merge_duplicate_edges: merged {merge_count} duplicate edges across {} faces",
        faces_to_rebuild_sorted.len()
    );

    Ok(())
}

/// Remove doubled faces: two or more selected faces whose outer wires reference
/// the identical multiset of edge entities.
///
/// After [`merge_duplicate_edges`] has unified shared edges, two geometrically
/// coincident sub-faces (the same boundary traced twice) reference the exact
/// same edge IDs. Such faces bound zero volume between them and make every one
/// of their shared edges incident to 3+ faces (non-manifold). This arises when
/// the planar-arrangement splitter, fed a foreign (off-plane) section, emits a
/// sliver region that duplicates the true owner face on the adjacent surface —
/// the baseplate dovetail groove cut, where the slanted slab wall and the groove
/// flank each produce the same corner triangle.
///
/// Keying on the merged-edge-ID multiset is exact (no tolerance): only faces
/// that literally share every boundary edge group together, and a coincident
/// pair with one identical boundary always cancels, so dropping the whole group
/// is sound. Inner wires are ignored — a doubled hole boundary is not a
/// manifold defect on its own and removing the holed face would be unsafe.
///
/// Two faces on different surfaces whose edges no other face uses are not a
/// doubling: they close a volume between them, as a sphere's cap does with
/// the disc across its rim.
fn remove_doubled_faces(
    topo: &Topology,
    face_ids: &mut Vec<FaceId>,
    sources: &mut Vec<Option<FaceId>>,
) {
    use brepkit_topology::edge::EdgeId;
    use brepkit_topology::wire::OrientedEdge;

    // Key = sorted outer- AND inner-wire edge-ID multiset, so a face only
    // matches a TRULY identical one — a holed face never collides with a
    // coincident spurious non-holed copy (which would otherwise drop it).
    let mut groups: HashMap<Vec<EdgeId>, Vec<usize>> = HashMap::new();
    let mut users: HashMap<EdgeId, HashSet<usize>> = HashMap::new();
    for (fi, &fid) in face_ids.iter().enumerate() {
        let Ok(face) = topo.face(fid) else { continue };
        let Ok(wire) = topo.wire(face.outer_wire()) else {
            continue;
        };
        let mut key: Vec<EdgeId> = wire.edges().iter().map(OrientedEdge::edge).collect();
        for &iw in face.inner_wires() {
            if let Ok(inner) = topo.wire(iw) {
                key.extend(inner.edges().iter().map(OrientedEdge::edge));
            }
        }
        for &e in &key {
            users.entry(e).or_default().insert(fi);
        }
        key.sort_by_key(|e| e.index());
        groups.entry(key).or_default().push(fi);
    }
    let closes_a_volume = |key: &[EdgeId], members: &[usize]| {
        let [a, b] = members else {
            return false;
        };
        let isolated = key.iter().all(|e| {
            users
                .get(e)
                .is_some_and(|u| u.iter().all(|fi| members.contains(fi)))
        });
        let (Ok(fa), Ok(fb)) = (topo.face(face_ids[*a]), topo.face(face_ids[*b])) else {
            return false;
        };
        let same = super::same_domain::surfaces_same_domain(
            fa.surface(),
            fb.surface(),
            brepkit_math::tolerance::Tolerance::new(),
        );
        let other_surface = same.is_none();
        // Two faces of one surface that run every shared edge the opposite
        // way, flags alike, lie on opposite sides of it: the two halves of a
        // closed surface (a ball's hemispheres, a cavity's). A doubled copy
        // keeps its wire and runs them the same way.
        let halves = || {
            let senses = |face: &brepkit_topology::face::Face| {
                let mut out: HashMap<EdgeId, bool> = HashMap::new();
                for wid in
                    std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied())
                {
                    let Ok(wire) = topo.wire(wid) else {
                        return None;
                    };
                    for oe in wire.edges() {
                        if out.insert(oe.edge(), oe.is_forward()).is_some() {
                            return None;
                        }
                    }
                }
                Some(out)
            };
            same == Some(true)
                && fa.is_reversed() == fb.is_reversed()
                && matches!((senses(fa), senses(fb)), (Some(sa), Some(sb))
                    if sa.len() == sb.len()
                        && sa.iter().all(|(e, &fwd)| sb.get(e).is_some_and(|&other| other != fwd)))
        };
        isolated && (other_surface || halves())
    };

    let mut drop_idx: HashSet<usize> = HashSet::new();
    for (key, members) in &groups {
        if members.len() >= 2 && !closes_a_volume(key, members) {
            if log::log_enabled!(log::Level::Debug) {
                let ids: Vec<String> = members
                    .iter()
                    .map(|&m| format!("{:?}", face_ids[m]))
                    .collect();
                log::debug!("remove_doubled_faces: group {}", ids.join(" "));
            }
            for &m in members {
                drop_idx.insert(m);
            }
        }
    }

    if drop_idx.is_empty() {
        return;
    }
    log::debug!(
        "remove_doubled_faces: dropped {} doubled faces",
        drop_idx.len()
    );
    let mut keep = Vec::with_capacity(face_ids.len() - drop_idx.len());
    let mut keep_sources = Vec::with_capacity(keep.capacity());
    for (fi, &fid) in face_ids.iter().enumerate() {
        if !drop_idx.contains(&fi) {
            keep.push(fid);
            // `sources` is parallel to `face_ids`, so `fi` is always in bounds;
            // index directly (panics loudly in debug if the invariant breaks).
            keep_sources.push(sources[fi]);
        }
    }
    *face_ids = keep;
    *sources = keep_sources;
}

// ── Helpers ──────────────────────────────────────────────────────────

/// Build edge→face adjacency map using vertex-pair as key.
fn build_edge_face_map(
    topo: &Topology,
    faces: &[FaceId],
) -> Result<HashMap<VPair, Vec<FaceId>>, AlgoError> {
    let mut map: HashMap<VPair, Vec<FaceId>> = HashMap::new();

    for &fid in faces {
        for key in face_edge_keys(topo, fid)? {
            map.entry(key).or_default().push(fid);
        }
    }

    Ok(map)
}

/// Tolerance for position quantization (matches system linear tolerance).
pub(super) const MERGE_TOL: f64 = 1e-7;

/// Samples per arc when building its broad-phase AABB for the collinear-split
/// query (its bulge is covered by inflating the query band with the per-step
/// sagitta — see `split_arc_edges_at_collinear_vertices`).
const ARC_AABB_SAMPLES: u32 = 12;

/// Get all edge keys (quantized position-pair) for a face's wires.
fn face_edge_keys(topo: &Topology, fid: FaceId) -> Result<Vec<VPair>, AlgoError> {
    let face = topo.face(fid)?;
    let mut keys = Vec::new();
    for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
        let wire = topo.wire(wid)?;
        for oe in wire.edges() {
            let edge = topo.edge(oe.edge())?;
            let sp = topo.vertex(edge.start())?.point();
            let ep = topo.vertex(edge.end())?.point();
            let qs = quantize_point(sp, MERGE_TOL);
            let qe = quantize_point(ep, MERGE_TOL);
            keys.push(if qs <= qe { (qs, qe) } else { (qe, qs) });
        }
    }
    Ok(keys)
}

/// Build edge position-pair → 3D positions map for `get_face_off`.
fn build_edge_positions(
    topo: &Topology,
    faces: &[FaceId],
) -> Result<HashMap<VPair, (Point3, Point3)>, AlgoError> {
    let mut map: HashMap<VPair, (Point3, Point3)> = HashMap::new();

    for &fid in faces {
        let face = topo.face(fid)?;
        for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
            let wire = topo.wire(wid)?;
            for oe in wire.edges() {
                let edge = topo.edge(oe.edge())?;
                let sp = topo.vertex(edge.start())?.point();
                let ep = topo.vertex(edge.end())?.point();
                let qs = quantize_point(sp, MERGE_TOL);
                let qe = quantize_point(ep, MERGE_TOL);
                // Store points in the same canonical order as the key so
                // get_face_off sees a consistent tangent direction.
                let (key, ordered) = if qs <= qe {
                    ((qs, qe), (sp, ep))
                } else {
                    ((qe, qs), (ep, sp))
                };
                if let std::collections::hash_map::Entry::Vacant(entry) = map.entry(key) {
                    entry.insert(ordered);
                }
            }
        }
    }

    Ok(map)
}

/// A candidate cap plane derived from a partial-overlap same-domain pair.
///
/// `normal`/`d` describe the shared plane (`normal · p = d`); `out_normal` is
/// the **effective** outward normal of the larger discarded face, used to
/// orient any synthesised cap face so it contributes outward in the result.
#[derive(Debug, Clone, Copy)]
pub struct CapPlane {
    /// Plane normal (unit).
    pub normal: Vec3,
    /// Plane offset: `normal · p = d` for points on the plane.
    pub d: f64,
    /// Effective outward normal of the larger discarded face (unit).
    pub out_normal: Vec3,
}

impl CapPlane {
    /// The plane of a planar face. The normal that the face stores need not
    /// have unit length.
    pub fn of(face: &Face) -> Option<Self> {
        let FaceSurface::Plane { normal, d } = face.surface() else {
            return None;
        };
        let scale = normal.length().recip();
        Some(Self {
            normal: *normal * scale,
            d: *d * scale,
            out_normal: face.effective_plane_normal()? * scale,
        })
    }
}

/// A free loop on a cap plane: the plane's index, the loop wound about its
/// discarded face's normal, arc-true samples, and how the faces already on
/// the loop run its edges (`Some(true)` all with it, `Some(false)` all
/// against it).
type CapLoop = (usize, Vec<OrientedEdge>, Vec<Point3>, Option<bool>);

/// Synthesise the missing floor/ceiling cap face(s) of a partial coplanar
/// same-domain overlap.
///
/// When two opposing-solid faces share a plane but only *partially* overlap
/// (e.g. a body whose rounded corner overhangs a socket whose corner is
/// chamfered — gridfinity compartmented bin), the BOP selector discards both
/// (their contact is interior to the union) but the larger face's *overhang
/// remainder* is exterior and must remain. Discarding it leaves a closed planar
/// loop of free edges where that remainder face should be, so the shell never
/// closes and the result falls back to mesh.
///
/// This pass finds closed planar loops of free (single-incidence) edges that
/// lie in one of the `cap_planes` and builds a planar face for each, reusing the
/// existing edge entities (so the new face shares them exactly and the loop
/// becomes manifold). It only fires on loops coplanar with a partial-overlap SD
/// plane, so it cannot cap a legitimately-open boundary elsewhere.
fn cap_partial_overlap_free_loops(
    topo: &mut Topology,
    face_ids: &mut Vec<FaceId>,
    sources: &mut Vec<Option<FaceId>>,
    cap_planes: &[CapPlane],
) -> Result<(), AlgoError> {
    use brepkit_topology::edge::EdgeId;
    use brepkit_topology::wire::Wire;

    if cap_planes.is_empty() {
        return Ok(());
    }

    // Collect free edges: those whose quantized vertex-pair key is incident to
    // exactly one selected face.
    let edge_map = build_edge_face_map(topo, face_ids)?;
    let free_keys: HashSet<VPair> = edge_map
        .iter()
        .filter(|(_, faces)| faces.len() == 1)
        .map(|(k, _)| *k)
        .collect();
    if free_keys.is_empty() {
        return Ok(());
    }

    // Gather the actual EdgeIds whose endpoints match a free key (one canonical
    // edge per key — duplicates were merged earlier). Record each edge's
    // endpoints so we can walk loops by quantized position.
    let mut free_edges: Vec<(EdgeId, QPos, QPos)> = Vec::new();
    let mut seen_keys: HashSet<VPair> = HashSet::new();
    // The sense in which the one face on each free edge runs it.
    let mut neighbour_sense: HashMap<EdgeId, bool> = HashMap::new();
    for &fid in face_ids.iter() {
        let face = topo.face(fid)?;
        for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
            let wire = topo.wire(wid)?;
            for oe in wire.edges() {
                let edge = topo.edge(oe.edge())?;
                let sp = topo.vertex(edge.start())?.point();
                let ep = topo.vertex(edge.end())?.point();
                let qs = quantize_point(sp, MERGE_TOL);
                let qe = quantize_point(ep, MERGE_TOL);
                let key = if qs <= qe { (qs, qe) } else { (qe, qs) };
                if free_keys.contains(&key) && seen_keys.insert(key) {
                    free_edges.push((oe.edge(), qs, qe));
                    neighbour_sense.insert(oe.edge(), oe.is_forward() != face.is_reversed());
                }
            }
        }
    }

    // Build an undirected adjacency over quantized vertices, vertex -> list of
    // (edge index, other-endpoint). A closed loop walks vertices of degree 2.
    let mut adj: HashMap<QPos, Vec<(usize, QPos)>> = HashMap::new();
    for (i, &(_, qs, qe)) in free_edges.iter().enumerate() {
        adj.entry(qs).or_default().push((i, qe));
        adj.entry(qe).or_default().push((i, qs));
    }
    // Only loops whose every vertex has degree exactly 2 are unambiguous closed
    // cycles. A vertex of higher degree means the free edges branch (a T or a
    // pinch); capping those is ambiguous, so skip such components.
    let mut used_edge: Vec<bool> = vec![false; free_edges.len()];
    let mut branched: Vec<&[(usize, QPos)]> = adj
        .values()
        .filter(|v| v.len() != 2)
        .map(Vec::as_slice)
        .collect();
    while let Some(edges) = branched.pop() {
        for &(edge, other) in edges {
            if !std::mem::replace(&mut used_edge[edge], true) {
                branched.extend(adj.get(&other).map(Vec::as_slice));
            }
        }
    }

    let mut pos3d: HashMap<QPos, Point3> = HashMap::new();
    for &fid in face_ids.iter() {
        let face = topo.face(fid)?;
        for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
            let wire = topo.wire(wid)?;
            for oe in wire.edges() {
                let edge = topo.edge(oe.edge())?;
                let sp = topo.vertex(edge.start())?.point();
                let ep = topo.vertex(edge.end())?.point();
                pos3d.entry(quantize_point(sp, MERGE_TOL)).or_insert(sp);
                pos3d.entry(quantize_point(ep, MERGE_TOL)).or_insert(ep);
            }
        }
    }

    // Collected loops, one entry per closed cycle: the cap-plane index, the
    // CCW-normalized oriented edges, and the 3D vertices for containment
    // tests. Faces are built AFTER all loops are known so that loops nested
    // inside another loop on the SAME plane become that cap's holes instead
    // of independent coincident caps (the deep-cutout doubled bottom: SD
    // drops both an annulus and the tool cap, freeing TWO loops — the outer
    // ring and the kept disc's outline. Capping the inner loop separately
    // double-covers the disc same-sense).
    let cap_trace = std::env::var("BK_CAP_TRACE").is_ok();
    let mut cap_loops: Vec<CapLoop> = Vec::new();

    for start in 0..free_edges.len() {
        if used_edge[start] {
            continue;
        }
        // Walk the cycle containing `start`.
        let (e0, a0, b0) = free_edges[start];
        let mut loop_edges: Vec<EdgeId> = vec![e0];
        let mut loop_verts: Vec<QPos> = vec![a0, b0];
        used_edge[start] = true;
        let mut cur = b0;
        let mut ok = true;
        loop {
            if cur == a0 {
                break; // closed back to the loop start
            }
            let Some(neigh) = adj.get(&cur) else {
                ok = false;
                break;
            };
            // Degree is exactly 2; pick the edge that isn't where we came from.
            let next = neigh.iter().find(|&&(ei, _)| !used_edge[ei]).copied();
            let Some((ei, other)) = next else {
                ok = false;
                break;
            };
            used_edge[ei] = true;
            loop_edges.push(free_edges[ei].0);
            loop_verts.push(other);
            cur = other;
            if loop_edges.len() > free_edges.len() {
                ok = false;
                break;
            }
        }
        if !ok || loop_edges.len() < 3 {
            continue;
        }

        // Coplanarity: every loop vertex must lie in one cap plane (within tol).
        let verts3d: Vec<Point3> = loop_verts
            .iter()
            .filter_map(|q| pos3d.get(q).copied())
            .collect();
        if verts3d.len() != loop_verts.len() {
            continue;
        }
        let origin = Point3::new(0.0, 0.0, 0.0);
        let Some(cap_idx) = cap_planes.iter().position(|cp| {
            verts3d
                .iter()
                .all(|p| (cp.normal.dot(*p - origin) - cp.d).abs() <= MERGE_TOL * 10.0)
        }) else {
            continue;
        };
        let cap = cap_planes[cap_idx];

        // Build the outer wire from the existing edges in walk order. Each
        // OrientedEdge's natural direction is recovered by matching the edge's
        // stored start vertex against the walk's incoming vertex.
        let mut oriented: Vec<OrientedEdge> = Vec::with_capacity(loop_edges.len());
        let mut walk_from = loop_verts[0];
        let mut build_ok = true;
        for &eid in &loop_edges {
            let edge = topo.edge(eid)?;
            let es = quantize_point(topo.vertex(edge.start())?.point(), MERGE_TOL);
            let ee = quantize_point(topo.vertex(edge.end())?.point(), MERGE_TOL);
            let forward = if es == walk_from {
                walk_from = ee;
                true
            } else if ee == walk_from {
                walk_from = es;
                false
            } else {
                build_ok = false;
                break;
            };
            oriented.push(OrientedEdge::new(eid, forward));
        }
        if !build_ok {
            continue;
        }
        // The walk order alone yields an arbitrary winding; orient the wire CCW
        // around the cap's outward normal so the face winding matches its
        // surface normal (otherwise a manifold-but-inside-out cap could corrupt
        // a downstream boolean). Newell's method gives the loop's normal.
        let (mut nx, mut ny, mut nz) = (0.0_f64, 0.0_f64, 0.0_f64);
        let nverts = verts3d.len();
        for i in 0..nverts {
            let c = verts3d[i];
            let np = verts3d[(i + 1) % nverts];
            nx += (c.y() - np.y()) * (c.z() + np.z());
            ny += (c.z() - np.z()) * (c.x() + np.x());
            nz += (c.x() - np.x()) * (c.y() + np.y());
        }
        if Vec3::new(nx, ny, nz).dot(cap.out_normal) < 0.0 {
            oriented = oriented
                .into_iter()
                .rev()
                .map(|oe| OrientedEdge::new(oe.edge(), !oe.is_forward()))
                .collect();
        }
        // Sample the loop boundary arc-true for the nesting tests below: a
        // corner arc bulges past its chord by the sagitta, and a vertex-only
        // polygon wrongly excludes points in the bulge (the deep-cutout bite
        // corner sits exactly there).
        let mut samples: Vec<Point3> = Vec::new();
        for oe in &oriented {
            let Ok(edge) = topo.edge(oe.edge()) else {
                continue;
            };
            let (Ok(sv), Ok(ev)) = (topo.vertex(edge.start()), topo.vertex(edge.end())) else {
                continue;
            };
            // Always parameterize with the edge's STORED endpoints: an open
            // arc's domain is the CCW span start->end, and swapping them
            // describes the complement arc. Reverse the sample order for a
            // reverse-traversed edge instead.
            let (sp, ep) = (sv.point(), ev.point());
            if matches!(edge.curve(), brepkit_topology::edge::EdgeCurve::Line) {
                samples.push(if oe.is_forward() { sp } else { ep });
            } else {
                let (t0, t1) = edge.curve().domain_with_endpoints(sp, ep);
                let mut pts: Vec<Point3> = (0..8)
                    .map(|k| {
                        let t = t0 + (t1 - t0) * (f64::from(k) / 8.0);
                        edge.curve().evaluate_with_endpoints(t, sp, ep)
                    })
                    .collect();
                if !oe.is_forward() {
                    pts.reverse();
                }
                samples.extend(pts);
            }
        }
        // Wound about the discarded face's normal, the loop can run every
        // edge the same way as the face already on it: the cap of an
        // intersect's piece ending on a plane where the operands only touch
        // faces the other way. `Some(true)` when every edge runs with the
        // face on it, `Some(false)` when every edge runs against it.
        let with = |oe: &OrientedEdge| neighbour_sense.get(&oe.edge()) == Some(&oe.is_forward());
        let sense = if oriented.iter().all(with) {
            Some(true)
        } else if oriented.iter().all(|oe| !with(oe)) {
            Some(false)
        } else {
            None
        };
        cap_loops.push((cap_idx, oriented, samples, sense));
    }

    // Containment-nest loops sharing a cap plane: a loop whose vertices all
    // lie inside a larger loop's polygon is that cap's HOLE (its region is
    // already covered by the surviving face whose outline it is), wound
    // opposite the outer. Deeper nesting alternates in principle; free-loop
    // components here are tiny, so the direct-parent rule suffices.
    let loop_area = |verts: &[Point3], normal: Vec3| -> f64 {
        let mut n = Vec3::new(0.0, 0.0, 0.0);
        for i in 0..verts.len() {
            let c = verts[i];
            let np = verts[(i + 1) % verts.len()];
            n += Vec3::new(
                (c.y() - np.y()) * (c.z() + np.z()),
                (c.z() - np.z()) * (c.x() + np.x()),
                (c.x() - np.x()) * (c.y() + np.y()),
            );
        }
        n.dot(normal).abs() * 0.5
    };
    let contains = |outer: &[Point3], inner: &[Point3], normal: Vec3| -> bool {
        // Project to the plane's dominant axes and point-in-polygon test the
        // inner loop's vertices (they can lie ON the outer polygon only at
        // shared vertices, which free-loop cycles of degree 2 exclude).
        let (ax, ay) =
            if normal.z().abs() >= normal.x().abs() && normal.z().abs() >= normal.y().abs() {
                (0usize, 1usize)
            } else if normal.x().abs() >= normal.y().abs() {
                (1, 2)
            } else {
                (0, 2)
            };
        let coord = |p: &Point3, a: usize| match a {
            0 => p.x(),
            1 => p.y(),
            _ => p.z(),
        };
        inner.iter().all(|p| {
            let (px, py) = (coord(p, ax), coord(p, ay));
            let mut inside = false;
            for i in 0..outer.len() {
                let a = &outer[i];
                let b = &outer[(i + 1) % outer.len()];
                let (axx, ayy) = (coord(a, ax), coord(a, ay));
                let (bxx, byy) = (coord(b, ax), coord(b, ay));
                if (ayy > py) != (byy > py) && px < (bxx - axx) * (py - ayy) / (byy - ayy) + axx {
                    inside = !inside;
                }
            }
            if !inside && cap_trace {
                log::debug!("CAP pip FAIL at ({px:.2},{py:.2})");
            }
            inside
        })
    };

    if cap_trace {
        for (i, (ci, oes, verts, _)) in cap_loops.iter().enumerate() {
            log::debug!(
                "CAP loop {i}: plane#{ci} edges={} verts={} first=({:.2},{:.2},{:.2})",
                oes.len(),
                verts.len(),
                verts[0].x(),
                verts[0].y(),
                verts[0].z()
            );
        }
        for (ci, cp) in cap_planes.iter().enumerate() {
            log::debug!(
                "CAP plane#{ci}: n=({:.1},{:.1},{:.1}) d={:.2} out=({:.1},{:.1},{:.1})",
                cp.normal.x(),
                cp.normal.y(),
                cp.normal.z(),
                cp.d,
                cp.out_normal.x(),
                cp.out_normal.y(),
                cp.out_normal.z()
            );
        }
    }
    let mut parent: Vec<Option<usize>> = vec![None; cap_loops.len()];
    for i in 0..cap_loops.len() {
        let mut best: Option<(usize, f64)> = None;
        for j in 0..cap_loops.len() {
            if i == j || cap_loops[i].0 != cap_loops[j].0 {
                continue;
            }
            let normal = cap_planes[cap_loops[i].0].out_normal;
            let area_j = loop_area(&cap_loops[j].2, normal);
            if area_j <= loop_area(&cap_loops[i].2, normal) {
                continue;
            }
            let c = contains(&cap_loops[j].2, &cap_loops[i].2, normal);
            if cap_trace {
                log::debug!(
                    "CAP nest test i={i} j={j} area_i={:.1} area_j={area_j:.1} contains={c}",
                    loop_area(&cap_loops[i].2, normal)
                );
            }
            if c && best.is_none_or(|(_, a)| area_j < a) {
                best = Some((j, area_j));
            }
        }
        parent[i] = best.map(|(j, _)| j);
        if cap_trace {
            log::debug!("CAP parent[{i}] = {:?}", parent[i]);
        }
    }

    // Even-odd nesting: depth-even loops are cap faces (their direct
    // children as holes), depth-odd loops are consumed as holes. An island
    // inside a hole (depth 2) is a cap of its own again.
    let depth_of = |mut i: usize| -> usize {
        let mut d = 0;
        while let Some(p) = parent[i] {
            d += 1;
            i = p;
            if d > cap_loops.len() {
                break;
            }
        }
        d
    };
    for i in 0..cap_loops.len() {
        if depth_of(i) % 2 == 1 {
            continue; // odd depth: becomes a hole of its parent below
        }
        let (cap_idx, oriented, verts3d, sense) = &cap_loops[i];
        let against = *sense == Some(true);
        let cap = cap_planes[*cap_idx];
        let reversed = |oes: &[OrientedEdge]| -> Vec<OrientedEdge> {
            oes.iter()
                .rev()
                .map(|oe| OrientedEdge::new(oe.edge(), !oe.is_forward()))
                .collect()
        };
        let outer = if against {
            reversed(oriented)
        } else {
            oriented.clone()
        };
        let Ok(wire) = Wire::new(outer, true) else {
            continue;
        };
        let wid = topo.add_wire(wire);
        let mut inner_wids = Vec::new();
        for j in 0..cap_loops.len() {
            if parent[j] != Some(i) {
                continue;
            }
            // Each hole runs against the faces on its own edges; one whose
            // edges disagree winds opposite the outer.
            let hole = match cap_loops[j].3 {
                Some(true) => reversed(&cap_loops[j].1),
                Some(false) => cap_loops[j].1.clone(),
                None if against => cap_loops[j].1.clone(),
                None => reversed(&cap_loops[j].1),
            };
            if let Ok(w) = Wire::new(hole, true) {
                inner_wids.push(topo.add_wire(w));
            }
        }
        let origin = Point3::new(0.0, 0.0, 0.0);
        let normal = if against {
            -cap.out_normal
        } else {
            cap.out_normal
        };
        let fid = topo.add_face(Face::new(
            wid,
            inner_wids,
            FaceSurface::Plane {
                normal,
                d: normal.dot(verts3d[0] - origin),
            },
        ));
        face_ids.push(fid);
        // A synthesised cap has no input source — it is a generated face.
        sources.push(None);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    /// Two edges from `a` to `b`, one per curve, and whether they read as
    /// one path.
    fn one_path(a: Point3, b: Point3, first: EdgeCurveOf, second: EdgeCurveOf) -> bool {
        use brepkit_topology::edge::Edge;
        use brepkit_topology::vertex::Vertex;
        let mut topo = Topology::new();
        let va = topo.add_vertex(Vertex::new(a, 1e-7));
        let vb = topo.add_vertex(Vertex::new(b, 1e-7));
        let ea = topo.add_edge(Edge::new(va, vb, first));
        let eb = topo.add_edge(Edge::new(va, vb, second));
        let tol = path_tolerance(&topo, ea, eb).unwrap();
        path_parting(&topo, ea, eb, tol).unwrap().is_some()
    }

    type EdgeCurveOf = brepkit_topology::edge::EdgeCurve;

    fn spline(degree: usize, points: &[(f64, f64)], knots: Vec<f64>) -> EdgeCurveOf {
        let n = points.len();
        brepkit_topology::edge::EdgeCurve::NurbsCurve(
            brepkit_math::nurbs::curve::NurbsCurve::new(
                degree,
                knots,
                points
                    .iter()
                    .map(|&(x, y)| Point3::new(x, y, 0.0))
                    .collect(),
                vec![1.0; n],
            )
            .unwrap(),
        )
    }

    /// A long lens between two arches half a unit high and a thousand long
    /// is two paths, and so is a line beside a spline that meets it at its
    /// middle and parts from it on either side, or a line beside a polyline
    /// that leaves it only over a short span.
    #[test]
    fn paths_that_part_by_more_than_a_fit_stay_apart() {
        let clamped = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let (a, b) = (Point3::new(0.0, 0.0, 0.0), Point3::new(1000.0, 0.0, 0.0));
        let arch = |h: f64| spline(2, &[(0.0, 0.0), (500.0, h), (1000.0, 0.0)], clamped.clone());
        assert!(!one_path(a, b, arch(0.5), arch(-0.5)));
        assert!(one_path(a, b, arch(0.5), arch(0.5)));

        // The spline y = t (1 - t) (2t - 1)^2, interpolated through 41
        // points, meets the unit chord at its middle and leaves it by 0.047
        // a quarter along.
        let pts: Vec<Point3> = (0..=40)
            .map(|i| {
                let t = f64::from(i) / 40.0;
                let w = t.madd(2.0, -1.0);
                Point3::new(t, t * (1.0 - t) * w * w, 0.0)
            })
            .collect();
        let wave = brepkit_topology::edge::EdgeCurve::NurbsCurve(
            brepkit_math::nurbs::fitting::interpolate(&pts, 3).unwrap(),
        );
        let (a, b) = (Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0));
        assert!(!one_path(
            a,
            b,
            brepkit_topology::edge::EdgeCurve::Line,
            wave
        ));

        // A polyline 0.1 high over its first tenth, then 1e-4 off the chord:
        // no even step lands on the bulge, but its knot does.
        let bulge = spline(
            1,
            &[
                (0.0, 0.0),
                (0.05, 0.1),
                (0.1, 1e-4),
                (0.9, 1e-4),
                (1.0, 0.0),
            ],
            vec![0.0, 0.0, 0.05, 0.1, 0.9, 1.0, 1.0],
        );
        let straight = spline(1, &[(0.0, 0.0), (1.0, 0.0)], vec![0.0, 0.0, 1.0, 1.0]);
        assert!(!one_path(a, b, straight, bulge.clone()));
        assert!(!one_path(
            a,
            b,
            brepkit_topology::edge::EdgeCurve::Line,
            bulge
        ));
    }

    /// A polyline run from the line's end back to its start, on the line
    /// but for a bulge 1e-3 high at its own knot 0.3. Read backwards, no
    /// step of the line lands on the bulge; the polyline's own knots do,
    /// read on the polyline.
    #[test]
    fn a_path_run_backwards_is_read_at_its_own_steps() {
        use brepkit_topology::edge::Edge;
        use brepkit_topology::vertex::Vertex;
        let along: [f64; 8] = [0.0, 0.2, 0.28, 0.3, 0.32, 0.4, 0.9, 1.0];
        let points: Vec<(f64, f64)> = along
            .iter()
            .map(|&g| (1.0 - g, if (g - 0.3).abs() < 1e-12 { 1e-3 } else { 0.0 }))
            .collect();
        let mut knots = vec![0.0];
        knots.extend(along);
        knots.push(1.0);
        let back = spline(1, &points, knots);
        let mut topo = Topology::new();
        let va = topo.add_vertex(Vertex::new(Point3::new(0.0, 0.0, 0.0), 1e-7));
        let vb = topo.add_vertex(Vertex::new(Point3::new(1.0, 0.0, 0.0), 1e-7));
        let line = topo.add_edge(Edge::new(va, vb, EdgeCurveOf::Line));
        let bulge = topo.add_edge(Edge::new(vb, va, back));
        assert_eq!(path_parting(&topo, line, bulge, 1e-5).unwrap(), None);
        assert_eq!(path_parting(&topo, bulge, line, 1e-5).unwrap(), None);
    }

    /// One face bounded by a B-spline rim cut in two near each other, the
    /// short piece and the long way round between the same two points: both
    /// are the face's own, so neither is split (their partner on the face
    /// beyond can be the rim whole, which split pieces no longer rejoin: a
    /// cut through such a rim came back with four free edges).
    #[test]
    fn a_face_s_own_rim_pieces_are_not_separated() {
        use brepkit_topology::edge::{Edge, EdgeCurve};
        use brepkit_topology::face::Face;
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::Wire;

        let arc = |from: f64, to: f64| {
            let pts: Vec<Point3> = (0..=24)
                .map(|i| {
                    let t = (to - from).madd(f64::from(i) / 24.0, from);
                    Point3::new(t.cos(), t.sin(), 0.0)
                })
                .collect();
            EdgeCurve::NurbsCurve(brepkit_math::nurbs::fitting::interpolate(&pts, 3).unwrap())
        };
        let mut topo = Topology::new();
        let (t0, t1) = (0.0_f64, 0.3_f64);
        let a = topo.add_vertex(Vertex::new(Point3::new(t0.cos(), t0.sin(), 0.0), 1e-7));
        let b = topo.add_vertex(Vertex::new(Point3::new(t1.cos(), t1.sin(), 0.0), 1e-7));
        let short = topo.add_edge(Edge::new(a, b, arc(t0, t1)));
        let long = topo.add_edge(Edge::new(b, a, arc(t1, std::f64::consts::TAU)));
        let wire = topo.add_wire(
            Wire::new(
                vec![
                    OrientedEdge::new(short, true),
                    OrientedEdge::new(long, true),
                ],
                true,
            )
            .unwrap(),
        );
        let disc = topo.add_face(Face::new(
            wire,
            vec![],
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: 0.0,
            },
        ));
        let mut face_ids = vec![disc];
        let mut unsourced = vec![None; face_ids.len()];
        let welds = Welds::of(&topo, &face_ids).unwrap();
        separate_arcs_sharing_ends(&mut topo, &mut face_ids, &mut unsourced, &welds).unwrap();
        let edges: Vec<EdgeId> = face_edge_uses(&topo, face_ids[0])
            .unwrap()
            .into_iter()
            .map(|(e, _)| e)
            .collect();
        assert_eq!(edges, vec![short, long]);
    }

    /// Two faces each bounded by a chord and a spline that crosses it at its
    /// middle, the second face's spline a fit 4e-4 off the first's. After the
    /// paths are separated and the boundaries unified, the faces share each
    /// piece of the spline and the chord, every edge has two uses, and each
    /// piece of each fit runs over its own span. The same holds where the
    /// second face's ends lie 2e-7 off the first's, a cell of the merge apart
    /// but within the weld.
    #[test]
    fn a_chord_and_two_fits_of_one_spline_unify_piece_by_piece() {
        for shift in [0.0, 2e-7] {
            chord_and_two_fits_unify(shift);
        }
    }

    fn chord_and_two_fits_unify(shift: f64) {
        use brepkit_topology::edge::{Edge, EdgeCurve};
        use brepkit_topology::face::Face;
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::Wire;

        let wave = |lift: f64| {
            let pts: Vec<Point3> = (0..=40)
                .map(|i| {
                    let t = f64::from(i) / 40.0;
                    let w = t.madd(2.0, -1.0);
                    let y = t * (1.0 - t) * w.madd(w, 4.0 * lift);
                    Point3::new(t, y, 0.0)
                })
                .collect();
            EdgeCurve::NurbsCurve(brepkit_math::nurbs::fitting::interpolate(&pts, 3).unwrap())
        };
        let mut topo = Topology::new();
        let plane = FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        };
        let face = |topo: &mut Topology, curve: EdgeCurve, spline_first: bool, lift: f64| {
            let a = topo.add_vertex(Vertex::new(Point3::new(0.0, lift, 0.0), 1e-7));
            let b = topo.add_vertex(Vertex::new(Point3::new(1.0, lift, 0.0), 1e-7));
            let spline = topo.add_edge(Edge::new(a, b, curve));
            let chord = topo.add_edge(Edge::new(a, b, EdgeCurve::Line));
            let edges = if spline_first {
                vec![
                    OrientedEdge::new(spline, true),
                    OrientedEdge::new(chord, false),
                ]
            } else {
                vec![
                    OrientedEdge::new(chord, true),
                    OrientedEdge::new(spline, false),
                ]
            };
            let wire = topo.add_wire(Wire::new(edges, true).unwrap());
            topo.add_face(Face::new(wire, vec![], plane.clone()))
        };
        let mut face_ids = vec![
            face(&mut topo, wave(0.0), true, 0.0),
            face(&mut topo, wave(4e-4), false, shift),
        ];
        let mut sources = vec![None, None];
        unify_boundaries(&mut topo, &mut face_ids, &mut sources).unwrap();

        let mut uses: HashMap<EdgeId, usize> = HashMap::new();
        for &fid in &face_ids {
            for (edge, _) in face_edge_uses(&topo, fid).unwrap() {
                *uses.entry(edge).or_default() += 1;
            }
        }
        assert!(uses.values().all(|&n| n == 2), "{shift}: {uses:?}");
        assert_eq!(
            uses.len(),
            3,
            "{shift}: the chord and two pieces of the spline"
        );
        let pieces = uses
            .keys()
            .filter(|&&e| matches!(topo.edge(e).unwrap().curve(), EdgeCurve::NurbsCurve(_)))
            .count();
        assert_eq!(pieces, 2, "{shift}: the chord stays whole");
        for &edge in uses.keys() {
            let e = topo.edge(edge).unwrap();
            let (sp, ep) = (
                topo.vertex(e.start()).unwrap().point(),
                topo.vertex(e.end()).unwrap().point(),
            );
            let (t0, t1) = e.curve().domain_with_endpoints(sp, ep);
            let mid = e.curve().evaluate_with_endpoints(0.5 * (t0 + t1), sp, ep);
            let (lo, hi) = (sp.x().min(ep.x()), sp.x().max(ep.x()));
            assert!(
                mid.x() > lo && mid.x() < hi,
                "a piece runs past its own ends: {sp:?} {ep:?} {mid:?}"
            );
            assert!(
                !matches!(e.curve(), EdgeCurve::NurbsCurve(_)) || mid.y().abs() > 1e-3,
                "a piece of the spline lies on the chord"
            );
        }
    }

    /// A unit cylinder's wall from `z = 0` to `z = 1`, opened along the line
    /// at `x = 1`, `y = 0`: its wire runs that line both ways when `seam`,
    /// and runs a second line there back otherwise.
    fn opened_wall(topo: &mut Topology, seam: bool) -> (FaceId, FaceSurface) {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::CylindricalSurface;
        use brepkit_topology::edge::{Edge, EdgeCurve};
        use brepkit_topology::face::Face;
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::Wire;

        let axis = Vec3::new(0.0, 0.0, 1.0);
        let wall = FaceSurface::Cylinder(
            CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), axis, 1.0).unwrap(),
        );
        let foot = topo.add_vertex(Vertex::new(Point3::new(1.0, 0.0, 0.0), 1e-7));
        let head = topo.add_vertex(Vertex::new(Point3::new(1.0, 0.0, 1.0), 1e-7));
        let rim = |topo: &mut Topology, v, z: f64| {
            let circle = Circle3D::new(Point3::new(0.0, 0.0, z), axis, 1.0).unwrap();
            topo.add_edge(Edge::new(v, v, EdgeCurve::Circle(circle)))
        };
        let (bottom, top) = (rim(topo, foot, 0.0), rim(topo, head, 1.0));
        let generator = topo.add_edge(Edge::new(foot, head, EdgeCurve::Line));
        let back = if seam {
            generator
        } else {
            topo.add_edge(Edge::new(foot, head, EdgeCurve::Line))
        };
        let wire = topo.add_wire(
            Wire::new(
                vec![
                    OrientedEdge::new(bottom, true),
                    OrientedEdge::new(generator, true),
                    OrientedEdge::new(top, false),
                    OrientedEdge::new(back, false),
                ],
                true,
            )
            .unwrap(),
        );
        (topo.add_face(Face::new(wire, vec![], wall.clone())), wall)
    }

    /// A face from its edges and their directions.
    fn face_of(topo: &mut Topology, edges: &[(EdgeId, bool)], surface: FaceSurface) -> FaceId {
        use brepkit_topology::face::Face;
        use brepkit_topology::wire::Wire;

        let edges = edges
            .iter()
            .map(|&(e, forward)| OrientedEdge::new(e, forward))
            .collect();
        let wire = topo.add_wire(Wire::new(edges, true).unwrap());
        topo.add_face(Face::new(wire, vec![], surface))
    }

    /// A point on the unit cylinder's wall.
    fn on_wall(u: f64, z: f64) -> Point3 {
        Point3::new(u.cos(), u.sin(), z)
    }

    /// The curve a spline through `points` traces.
    fn through(points: &[Point3]) -> EdgeCurveOf {
        EdgeCurveOf::NurbsCurve(brepkit_math::nurbs::fitting::interpolate(points, 2).unwrap())
    }

    /// A unit cylinder's wall cut by a loop across its seam: the face beside
    /// the seam, the lens between the seam's piece from `z = 0.2` to `z = 0.8`
    /// and the loop's short side, and a cap on the loop, with the input face
    /// of each. `along` replaces the seam's piece with another curve between
    /// its ends.
    fn wall_beside_a_lens(
        topo: &mut Topology,
        seam: bool,
        along: Option<EdgeCurveOf>,
    ) -> (Vec<FaceId>, Vec<Option<FaceId>>) {
        use brepkit_topology::edge::Edge;
        use brepkit_topology::vertex::Vertex;

        let (source, wall) = opened_wall(topo, seam);
        let low = topo.add_vertex(Vertex::new(on_wall(0.0, 0.2), 1e-7));
        let high = topo.add_vertex(Vertex::new(on_wall(0.0, 0.8), 1e-7));
        let side = topo.add_vertex(Vertex::new(on_wall(0.6, 0.5), 1e-7));
        let piece = || along.clone().unwrap_or(EdgeCurveOf::Line);
        let short = || through(&[on_wall(0.0, 0.2), on_wall(-0.1, 0.5), on_wall(0.0, 0.8)]);
        let upper = || through(&[on_wall(0.0, 0.8), on_wall(0.4, 0.75), on_wall(0.6, 0.5)]);
        let lower = || through(&[on_wall(0.6, 0.5), on_wall(0.4, 0.25), on_wall(0.0, 0.2)]);
        let beside_seam = topo.add_edge(Edge::new(low, high, piece()));
        let lens_seam = topo.add_edge(Edge::new(high, low, piece()));
        let lens_short = topo.add_edge(Edge::new(low, high, short()));
        let up = topo.add_edge(Edge::new(high, side, upper()));
        let down = topo.add_edge(Edge::new(side, low, lower()));
        let cap_short = topo.add_edge(Edge::new(low, high, short()));
        let cap_up = topo.add_edge(Edge::new(high, side, upper()));
        let cap_down = topo.add_edge(Edge::new(side, low, lower()));
        let cap = FaceSurface::Plane {
            normal: Vec3::new(1.0, 0.0, 0.0),
            d: 0.0,
        };
        let face_ids = vec![
            face_of(
                topo,
                &[(beside_seam, true), (up, true), (down, true)],
                wall.clone(),
            ),
            face_of(topo, &[(lens_seam, true), (lens_short, true)], wall),
            face_of(
                topo,
                &[(cap_short, false), (cap_down, false), (cap_up, false)],
                cap,
            ),
        ];
        (face_ids, vec![Some(source), Some(source), None])
    }

    /// How many faces use each edge of `face_ids`.
    fn edge_use_counts(topo: &Topology, face_ids: &[FaceId]) -> HashMap<EdgeId, usize> {
        let mut uses: HashMap<EdgeId, usize> = HashMap::new();
        for &fid in face_ids {
            for (edge, _) in face_edge_uses(topo, fid).unwrap() {
                *uses.entry(edge).or_default() += 1;
            }
        }
        uses
    }

    /// The lines among `edges`.
    fn lines_of(topo: &Topology, edges: impl Iterator<Item = EdgeId>) -> usize {
        edges
            .filter(|&e| matches!(topo.edge(e).unwrap().curve(), EdgeCurveOf::Line))
            .count()
    }

    /// A loop across a cylinder's seam cuts the wall into a face beside the
    /// seam and a lens between a piece of the seam and the loop's short side,
    /// both kept, with a cap on the loop. The loop's short side takes the
    /// seam's place: the lens goes, and the face beside the seam covers both.
    /// The wall and the cap then share all three edges of the loop, and both
    /// stay through the doubled-face filter of a solid's and of a split's
    /// assembly. Where the line is no seam of the wall, it stays an edge and
    /// the lens a face.
    #[test]
    fn a_lens_beside_a_seam_joins_the_face_across_it() {
        for walls in [None, Some(HashSet::new())] {
            for seam in [true, false] {
                let mut topo = Topology::new();
                let (mut face_ids, mut sources) = wall_beside_a_lens(&mut topo, seam, None);
                settle_faces(&mut topo, &mut face_ids, &mut sources, walls.as_ref()).unwrap();
                let uses = edge_use_counts(&topo, &face_ids);
                let lines = lines_of(&topo, uses.keys().copied());
                if seam {
                    assert_eq!(face_ids.len(), 2, "the wall and the cap stay");
                    assert_eq!(lines, 0, "no piece of the seam stays");
                    assert!(uses.values().all(|&n| n == 2), "{uses:?}");
                    let joined = face_edge_uses(&topo, face_ids[0]).unwrap();
                    assert_eq!(joined.len(), 3, "the loop's three edges bound the wall");
                } else {
                    assert_eq!(face_ids.len(), 3, "the lens stays a face");
                    assert_eq!(lines, 1, "the line stays an edge");
                }
            }
        }
    }

    /// The wall's lens beside a spline that meets the seam at its ends and its
    /// middle, and leaves it by 0.05 radians at its quarters. The spline is no
    /// piece of the seam: it stays an edge, and the lens a face.
    #[test]
    fn a_spline_that_meets_a_seam_at_three_points_stays_an_edge() {
        let wavy: Vec<Point3> = (0..=40)
            .map(|i| {
                let t = f64::from(i) / 40.0;
                on_wall(0.05 * (std::f64::consts::TAU * t).sin(), t.madd(0.6, 0.2))
            })
            .collect();
        let mut topo = Topology::new();
        let (mut face_ids, mut sources) = wall_beside_a_lens(&mut topo, true, Some(through(&wavy)));
        settle_faces(&mut topo, &mut face_ids, &mut sources, None).unwrap();
        assert_eq!(face_ids.len(), 3, "the lens stays a face");
        let uses = edge_use_counts(&topo, &face_ids);
        assert!(uses.values().all(|&n| n == 2), "{uses:?}");
    }

    /// How the face across the seam runs the curve the lens runs.
    #[derive(Clone, Copy, Debug)]
    enum Across {
        /// As an edge of its own on the same curve.
        Whole,
        /// As two edges on the same curve, split at its middle.
        Halves,
        /// As a fit of the curve through 1001 of its points, densely knotted.
        Dense,
    }

    /// Two faces of one seamed wall, each between a piece of the seam and the
    /// same curve, run both of the seam's ways and the curve's, the second
    /// face's curve whole, in two pieces, or as a dense fit. The curve cannot
    /// take the seam's place, as the face across the seam would then run it
    /// out and back, so both faces stay, each with its piece of the seam.
    #[test]
    fn two_lenses_on_one_curve_keep_their_seam() {
        for across in [Across::Whole, Across::Halves, Across::Dense] {
            two_lenses_keep_their_seam(across);
        }
    }

    fn two_lenses_keep_their_seam(how: Across) {
        use brepkit_topology::edge::Edge;
        use brepkit_topology::vertex::Vertex;

        let mut topo = Topology::new();
        let (source, wall) = opened_wall(&mut topo, true);
        let low = topo.add_vertex(Vertex::new(on_wall(0.0, 0.2), 1e-7));
        let high = topo.add_vertex(Vertex::new(on_wall(0.0, 0.8), 1e-7));
        let curve = || through(&[on_wall(0.0, 0.2), on_wall(-0.1, 0.5), on_wall(0.0, 0.8)]);
        let seam_up = topo.add_edge(Edge::new(low, high, EdgeCurveOf::Line));
        let seam_down = topo.add_edge(Edge::new(high, low, EdgeCurveOf::Line));
        let curve_up = topo.add_edge(Edge::new(low, high, curve()));
        let mut across = vec![(seam_up, true)];
        let at =
            |topo: &Topology, f: f64| edge_path(topo, topo.edge(curve_up).unwrap()).unwrap()(f);
        match how {
            Across::Whole => {
                across.push((topo.add_edge(Edge::new(high, low, curve())), true));
            }
            Across::Halves => {
                let middle = topo.add_vertex(Vertex::new(at(&topo, 0.5), 1e-7));
                across.push((topo.add_edge(Edge::new(high, middle, curve())), true));
                across.push((topo.add_edge(Edge::new(middle, low, curve())), true));
            }
            Across::Dense => {
                let points: Vec<Point3> = (0..=1000)
                    .map(|i| at(&topo, f64::from(i) / 1000.0))
                    .collect();
                let fit = brepkit_math::nurbs::fitting::interpolate(&points, 3).unwrap();
                let fit = EdgeCurveOf::NurbsCurve(fit);
                across.push((topo.add_edge(Edge::new(high, low, fit)), true));
            }
        }
        let mut face_ids = vec![
            face_of(&mut topo, &across, wall.clone()),
            face_of(&mut topo, &[(seam_down, true), (curve_up, true)], wall),
        ];
        let mut sources = vec![Some(source), Some(source)];
        settle_faces(&mut topo, &mut face_ids, &mut sources, None).unwrap();
        assert_eq!(face_ids.len(), 2, "{how:?}: both faces stay");
        for &fid in &face_ids {
            let edges = face_edge_uses(&topo, fid).unwrap();
            let lines = lines_of(&topo, edges.iter().map(|&(e, _)| e));
            assert_eq!(lines, 1, "{how:?}: each face keeps its piece of the seam");
        }
        let uses = edge_use_counts(&topo, &face_ids);
        assert!(uses.values().all(|&n| n == 2), "{how:?}: {uses:?}");
    }

    /// A face whose wire runs a curve 1e-4 long in eight pieces of 1.25e-5,
    /// each shorter than twice the tolerance of the curve's path, runs along
    /// the curve. A face whose wire leaves the end of a curve along its
    /// tangent, through points packed within 1e-4 of the end, does not.
    #[test]
    fn a_face_runs_along_a_curve_in_short_pieces() {
        use brepkit_topology::edge::Edge;
        use brepkit_topology::vertex::Vertex;

        let plane = FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        };
        let mut topo = Topology::new();
        let bulge = || {
            spline(
                2,
                &[(0.0, 0.0), (5e-5, 3e-5), (1e-4, 0.0)],
                vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            )
        };
        let start = topo.add_vertex(Vertex::new(Point3::new(0.0, 0.0, 0.0), 1e-7));
        let end = topo.add_vertex(Vertex::new(Point3::new(1e-4, 0.0, 0.0), 1e-7));
        let partner = topo.add_edge(Edge::new(start, end, bulge()));
        let points: Vec<Point3> = {
            let at = edge_path(&topo, topo.edge(partner).unwrap()).unwrap();
            (0..=8).map(|k| at(f64::from(k) / 8.0)).collect()
        };
        let mut corners = vec![start];
        for &p in &points[1..8] {
            corners.push(topo.add_vertex(Vertex::new(p, 1e-7)));
        }
        corners.push(end);
        let mut wire: Vec<(EdgeId, bool)> = corners
            .windows(2)
            .map(|pair| (topo.add_edge(Edge::new(pair[0], pair[1], bulge())), true))
            .collect();
        let back = topo.add_edge(Edge::new(end, start, EdgeCurveOf::Line));
        wire.push((back, true));
        let pieces = face_of(&mut topo, &wire, plane.clone());
        assert!(face_runs_along(&topo, pieces, &[back], partner, &[partner]).unwrap());

        let arch = || {
            spline(
                2,
                &[(0.0, 0.0), (0.5, 0.3), (1.0, 0.0)],
                vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            )
        };
        let from = topo.add_vertex(Vertex::new(Point3::new(0.0, 0.0, 0.0), 1e-7));
        let to = topo.add_vertex(Vertex::new(Point3::new(1.0, 0.0, 0.0), 1e-7));
        let curve = topo.add_edge(Edge::new(from, to, arch()));
        // A polyline leaves the arch's end along its tangent, (1, -0.6), and
        // a line runs back.
        let mut onward: Vec<(f64, f64)> = (0..=50)
            .map(|k| {
                let d = 2e-6 * f64::from(k);
                (d.madd(1.0, 1.0), -0.6 * d)
            })
            .collect();
        onward.push((2.0, -0.6));
        let n = onward.len();
        let mut knots = vec![0.0, 0.0];
        knots.extend((1..n - 1).map(|k| k as f64 / (n - 1) as f64));
        knots.extend([1.0, 1.0]);
        let far = topo.add_vertex(Vertex::new(Point3::new(2.0, -0.6, 0.0), 1e-7));
        let leave = topo.add_edge(Edge::new(to, far, spline(1, &onward, knots)));
        let home = topo.add_edge(Edge::new(far, to, EdgeCurveOf::Line));
        let leaving = face_of(&mut topo, &[(leave, true), (home, true)], plane);
        assert!(!face_runs_along(&topo, leaving, &[], curve, &[curve]).unwrap());
    }

    /// A ring's face runs the circle across its tube both ways, as its seam.
    /// An arc of that circle across the circle's own start, from -0.2 to 0.2
    /// radians, and the arc the long way round between the same points, are
    /// both pieces of the seam.
    #[test]
    fn an_arc_of_a_whole_seam_circle_is_a_piece_of_it() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::ToroidalSurface;
        use brepkit_topology::edge::Edge;
        use brepkit_topology::vertex::Vertex;

        let mut topo = Topology::new();
        let ring =
            FaceSurface::Torus(ToroidalSurface::new(Point3::new(0.0, 0.0, 0.0), 3.0, 1.0).unwrap());
        let tube =
            Circle3D::new(Point3::new(3.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0), 1.0).unwrap();
        let equator =
            Circle3D::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 4.0).unwrap();
        let corner = topo.add_vertex(Vertex::new(Point3::new(4.0, 0.0, 0.0), 1e-7));
        let across = topo.add_edge(Edge::new(corner, corner, EdgeCurveOf::Circle(tube.clone())));
        let around = topo.add_edge(Edge::new(corner, corner, EdgeCurveOf::Circle(equator)));
        let source = face_of(
            &mut topo,
            &[
                (across, true),
                (around, true),
                (across, false),
                (around, false),
            ],
            ring,
        );
        let before = topo.add_vertex(Vertex::new(tube.evaluate(-0.2), 1e-7));
        let after = topo.add_vertex(Vertex::new(tube.evaluate(0.2), 1e-7));
        let short = topo.add_edge(Edge::new(before, after, EdgeCurveOf::Circle(tube.clone())));
        let long = topo.add_edge(Edge::new(after, before, EdgeCurveOf::Circle(tube)));
        assert!(lies_on_seam_of(&topo, source, short).unwrap());
        assert!(lies_on_seam_of(&topo, source, long).unwrap());
    }

    /// The chord and spline faces of the test above, the second face's ends
    /// 9e-6 along from the first's, beside a sliver whose vertex lies 9e-6
    /// before the first face's start and comes first. With the sliver, the
    /// two starts weld to different vertices; once the sliver goes, they weld
    /// together. The paths are still separated, so every edge has two uses.
    #[test]
    fn a_dropped_sliver_parts_no_paths_the_weld_joins() {
        use brepkit_topology::edge::{Edge, EdgeCurve};
        use brepkit_topology::vertex::Vertex;

        let wave = |lift: f64| {
            let pts: Vec<Point3> = (0..=40)
                .map(|i| {
                    let t = f64::from(i) / 40.0;
                    let w = t.madd(2.0, -1.0);
                    Point3::new(t, t * (1.0 - t) * w.madd(w, 4.0 * lift), 0.0)
                })
                .collect();
            EdgeCurve::NurbsCurve(brepkit_math::nurbs::fitting::interpolate(&pts, 3).unwrap())
        };
        let plane = FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        };
        let mut topo = Topology::new();
        let lone = topo.add_vertex(Vertex::new(Point3::new(0.0, 0.0, 0.0), 1e-7));
        let far = topo.add_vertex(Vertex::new(Point3::new(0.0, -5.0, 0.0), 1e-7));
        let out = topo.add_edge(Edge::new(lone, far, EdgeCurve::Line));
        let sliver = face_of(&mut topo, &[(out, true), (out, false)], plane.clone());
        let mut face = |along: f64, lift: f64, spline_first: bool| {
            let a = topo.add_vertex(Vertex::new(Point3::new(along, 0.0, 0.0), 1e-7));
            let b = topo.add_vertex(Vertex::new(Point3::new(1.0 + along, 0.0, 0.0), 1e-7));
            let spline = topo.add_edge(Edge::new(a, b, wave(lift)));
            let chord = topo.add_edge(Edge::new(a, b, EdgeCurve::Line));
            face_of(
                &mut topo,
                &[(spline, spline_first), (chord, !spline_first)],
                plane.clone(),
            )
        };
        let first = face(9e-6, 0.0, true);
        let second = face(18e-6, 4e-4, false);
        let mut face_ids = vec![sliver, first, second];
        let mut sources = vec![None; face_ids.len()];
        settle_faces(&mut topo, &mut face_ids, &mut sources, None).unwrap();
        assert_eq!(face_ids.len(), 2, "the sliver goes");
        let uses = edge_use_counts(&topo, &face_ids);
        assert!(uses.values().all(|&n| n == 2), "{uses:?}");
    }

    /// Three arches between one pair of points, each bounding a face of its
    /// own, part by 0.0075 from each neighbour and by 0.015 across the two
    /// outer ones, over the 0.01 two fits of one path may part. The outer two
    /// do not become one edge through the middle one.
    #[test]
    fn fits_between_two_paths_do_not_join_them() {
        use brepkit_topology::edge::Edge;
        use brepkit_topology::vertex::Vertex;

        let clamped = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let arch = |h: f64| spline(2, &[(0.0, 0.0), (500.0, h), (1000.0, 0.0)], clamped.clone());
        let plane = FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        };
        let mut topo = Topology::new();
        let a = topo.add_vertex(Vertex::new(Point3::new(0.0, 0.0, 0.0), 1e-7));
        let b = topo.add_vertex(Vertex::new(Point3::new(1000.0, 0.0, 0.0), 1e-7));
        let mut face_ids: Vec<FaceId> = [(0.0, 100.0), (0.015, 200.0), (0.03, 300.0)]
            .iter()
            .map(|&(low, high)| {
                let low = topo.add_edge(Edge::new(a, b, arch(low)));
                let high = topo.add_edge(Edge::new(a, b, arch(high)));
                face_of(&mut topo, &[(low, true), (high, false)], plane.clone())
            })
            .collect();
        let mut sources = vec![None; face_ids.len()];
        unify_boundaries(&mut topo, &mut face_ids, &mut sources).unwrap();
        let edges = |fid: FaceId| -> HashSet<EdgeId> {
            face_edge_uses(&topo, fid)
                .unwrap()
                .into_iter()
                .map(|(e, _)| e)
                .collect()
        };
        assert!(
            edges(face_ids[0]).is_disjoint(&edges(face_ids[2])),
            "the outer arches share an edge"
        );
    }

    /// A lens between two arches that part by 5e-3 over a length of 1000,
    /// under the most two fits of one path may part, with a face beside each
    /// arch and a face across the two outer arches. The lens's two sides stay
    /// two paths: after the paths are separated and the boundaries unified,
    /// the lens keeps four edges, and every edge has two uses.
    #[test]
    fn a_thin_lens_keeps_its_two_sides() {
        use brepkit_topology::edge::Edge;
        use brepkit_topology::face::Face;
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::Wire;

        let clamped = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let arch = |h: f64| spline(2, &[(0.0, 0.0), (500.0, h), (1000.0, 0.0)], clamped.clone());
        let plane = FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        };
        for beside_first in [false, true] {
            let mut topo = Topology::new();
            let a = topo.add_vertex(Vertex::new(Point3::new(0.0, 0.0, 0.0), 1e-7));
            let b = topo.add_vertex(Vertex::new(Point3::new(1000.0, 0.0, 0.0), 1e-7));
            let mut face = |below: f64, above: f64| {
                let low = topo.add_edge(Edge::new(a, b, arch(below)));
                let high = topo.add_edge(Edge::new(a, b, arch(above)));
                let wire = topo.add_wire(
                    Wire::new(
                        vec![OrientedEdge::new(low, true), OrientedEdge::new(high, false)],
                        true,
                    )
                    .unwrap(),
                );
                topo.add_face(Face::new(wire, vec![], plane.clone()))
            };
            let lens = face(-5e-3, 5e-3);
            let mut face_ids = vec![face(5e-3, 100.0), face(-100.0, -5e-3), face(-100.0, 100.0)];
            if beside_first {
                face_ids.push(lens);
            } else {
                face_ids.insert(0, lens);
            }
            let mut sources = vec![None; face_ids.len()];
            unify_boundaries(&mut topo, &mut face_ids, &mut sources).unwrap();
            let lens = face_ids[if beside_first { 3 } else { 0 }];
            let mut uses: HashMap<EdgeId, usize> = HashMap::new();
            for &fid in &face_ids {
                for (edge, _) in face_edge_uses(&topo, fid).unwrap() {
                    *uses.entry(edge).or_default() += 1;
                }
            }
            assert!(uses.values().all(|&n| n == 2), "{beside_first}: {uses:?}");
            let sides: HashSet<EdgeId> = face_edge_uses(&topo, lens)
                .unwrap()
                .into_iter()
                .map(|(e, _)| e)
                .collect();
            assert_eq!(
                sides.len(),
                4,
                "{beside_first}: the lens keeps two pieces of each side"
            );
        }
    }

    /// Two faces each bounded by a chord and a polyline that leaves it by 0.1
    /// over its first tenth only, and by 1e-8 after that. The polyline splits
    /// at its knot on the bulge, off the chord, so the chord stays whole and
    /// every edge has two uses. Each piece runs within its own ends, also
    /// where the bulge's knot lies 5e-8 into the polyline's domain.
    #[test]
    fn a_chord_and_a_short_bulge_unify_piece_by_piece() {
        use brepkit_topology::edge::{Edge, EdgeCurve};
        use brepkit_topology::face::Face;
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::Wire;

        let points = [
            (0.0, 0.0),
            (0.05, 0.1),
            (0.1, 1e-8),
            (0.9, 1e-8),
            (1.0, 0.0),
        ];
        for knots in [
            vec![0.0, 0.0, 0.05, 0.1, 0.9, 1.0, 1.0],
            vec![0.0, 0.0, 5e-8, 1e-7, 0.9, 1.0, 1.0],
        ] {
            let mut topo = Topology::new();
            let plane = FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: 0.0,
            };
            let a = topo.add_vertex(Vertex::new(Point3::new(0.0, 0.0, 0.0), 1e-7));
            let b = topo.add_vertex(Vertex::new(Point3::new(1.0, 0.0, 0.0), 1e-7));
            let mut face = |forward: bool| {
                let spline = topo.add_edge(Edge::new(a, b, spline(1, &points, knots.clone())));
                let chord = topo.add_edge(Edge::new(a, b, EdgeCurve::Line));
                let wire = topo.add_wire(
                    Wire::new(
                        vec![
                            OrientedEdge::new(spline, forward),
                            OrientedEdge::new(chord, !forward),
                        ],
                        true,
                    )
                    .unwrap(),
                );
                topo.add_face(Face::new(wire, vec![], plane.clone()))
            };
            let mut face_ids = vec![face(true), face(false)];
            let mut sources = vec![None, None];
            unify_boundaries(&mut topo, &mut face_ids, &mut sources).unwrap();
            let mut uses: HashMap<EdgeId, usize> = HashMap::new();
            for &fid in &face_ids {
                for (edge, _) in face_edge_uses(&topo, fid).unwrap() {
                    *uses.entry(edge).or_default() += 1;
                }
            }
            assert!(uses.values().all(|&n| n == 2), "{knots:?}: {uses:?}");
            assert_eq!(uses.len(), 3, "{knots:?}: the chord and two pieces");
            for &edge in uses.keys() {
                let e = topo.edge(edge).unwrap();
                let (sp, ep) = (
                    topo.vertex(e.start()).unwrap().point(),
                    topo.vertex(e.end()).unwrap().point(),
                );
                let (t0, t1) = e.curve().domain_with_endpoints(sp, ep);
                let mid = e.curve().evaluate_with_endpoints(0.5 * (t0 + t1), sp, ep);
                let (lo, hi) = (sp.x().min(ep.x()), sp.x().max(ep.x()));
                assert!(
                    mid.x() > lo && mid.x() < hi,
                    "{knots:?}: a piece runs past its own ends: {sp:?} {ep:?} {mid:?}"
                );
            }
        }
    }

    /// A ball's face bounded by a chord of its equator and the rest of the
    /// circle, beside a plane's face bounded by the arc the chord stands for
    /// and the same rest of the circle. The chord joins its arc and the rest
    /// pairs up: three edges, each with two uses.
    #[test]
    fn a_ball_chord_joins_the_arc_it_stands_for() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::SphericalSurface;
        use brepkit_topology::edge::{Edge, EdgeCurve};
        use brepkit_topology::face::Face;
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::Wire;

        let origin = Point3::new(0.0, 0.0, 0.0);
        let z = Vec3::new(0.0, 0.0, 1.0);
        let circle = || EdgeCurve::Circle(Circle3D::new(origin, z, 3.0).unwrap());
        let mut topo = Topology::new();
        let a = topo.add_vertex(Vertex::new(Point3::new(3.0, 0.0, 0.0), 1e-7));
        let b = topo.add_vertex(Vertex::new(Point3::new(0.0, 3.0, 0.0), 1e-7));
        let face = |topo: &mut Topology, near: EdgeCurve, surface: FaceSurface| {
            let near = topo.add_edge(Edge::new(a, b, near));
            let rest = topo.add_edge(Edge::new(b, a, circle()));
            let wire = topo.add_wire(
                Wire::new(
                    vec![OrientedEdge::new(near, true), OrientedEdge::new(rest, true)],
                    true,
                )
                .unwrap(),
            );
            topo.add_face(Face::new(wire, vec![], surface))
        };
        let ball = FaceSurface::Sphere(SphericalSurface::new(origin, 3.0).unwrap());
        let plane = FaceSurface::Plane { normal: z, d: 0.0 };
        let mut face_ids = vec![
            face(&mut topo, EdgeCurve::Line, ball),
            face(&mut topo, circle(), plane.clone()),
        ];
        let mut sources = vec![None, None];
        unify_boundaries(&mut topo, &mut face_ids, &mut sources).unwrap();
        let mut uses: HashMap<EdgeId, usize> = HashMap::new();
        for &fid in &face_ids {
            for (edge, _) in face_edge_uses(&topo, fid).unwrap() {
                *uses.entry(edge).or_default() += 1;
            }
        }
        assert!(uses.values().all(|&n| n == 2), "{uses:?}");
        assert_eq!(uses.len(), 3, "the arc and two pieces of the rest");
        assert!(
            uses.keys()
                .all(|&e| matches!(topo.edge(e).unwrap().curve(), EdgeCurve::Circle(_)))
        );

        // A spline fit of the arc read first, the arc itself after it: the
        // chord still joins their path, which then stays whole, and the
        // rest splits.
        let mut topo = Topology::new();
        let a = topo.add_vertex(Vertex::new(Point3::new(3.0, 0.0, 0.0), 1e-7));
        let b = topo.add_vertex(Vertex::new(Point3::new(0.0, 3.0, 0.0), 1e-7));
        let face = |topo: &mut Topology, near: EdgeCurve, surface: FaceSurface| {
            let near = topo.add_edge(Edge::new(a, b, near));
            let rest = topo.add_edge(Edge::new(b, a, circle()));
            let wire = topo.add_wire(
                Wire::new(
                    vec![OrientedEdge::new(near, true), OrientedEdge::new(rest, true)],
                    true,
                )
                .unwrap(),
            );
            topo.add_face(Face::new(wire, vec![], surface))
        };
        let pts: Vec<Point3> = (0..=40)
            .map(|i| {
                let t = std::f64::consts::FRAC_PI_2 * f64::from(i) / 40.0;
                Point3::new(3.0 * t.cos(), 3.0 * t.sin(), 0.0)
            })
            .collect();
        let fit =
            EdgeCurve::NurbsCurve(brepkit_math::nurbs::fitting::interpolate(&pts, 3).unwrap());
        let ball = FaceSurface::Sphere(SphericalSurface::new(origin, 3.0).unwrap());
        let mut face_ids = vec![
            face(&mut topo, fit, plane.clone()),
            face(&mut topo, circle(), plane),
            face(&mut topo, EdgeCurve::Line, ball),
        ];
        let mut unsourced = vec![None; face_ids.len()];
        let welds = Welds::of(&topo, &face_ids).unwrap();
        separate_arcs_sharing_ends(&mut topo, &mut face_ids, &mut unsourced, &welds).unwrap();
        for &fid in &face_ids {
            let uses = face_edge_uses(&topo, fid).unwrap();
            assert_eq!(uses.len(), 3, "the near edge whole and the rest in two");
        }
    }

    /// A line and a spline that runs along it at an uneven pace are one path.
    #[test]
    fn a_spline_along_a_line_at_its_own_pace_is_the_line() {
        let (a, b) = (Point3::new(0.0, 0.0, 0.0), Point3::new(10.0, 0.0, 0.0));
        let uneven = spline(
            2,
            &[(0.0, 0.0), (1.0, 0.0), (10.0, 0.0)],
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        );
        assert!(one_path(
            a,
            b,
            brepkit_topology::edge::EdgeCurve::Line,
            uneven
        ));
    }

    /// A planar face's flux and corner share with a square hole, and with a
    /// round one whose loop is a single closed circle or two half circles.
    /// The flux takes the round hole's exact area however it is split; the
    /// corner share, on fewer than three corners, leaves it out.
    #[test]
    fn planar_readings_count_square_and_round_holes() {
        use brepkit_topology::edge::{Edge, EdgeCurve};
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::Wire;

        let mut topo = Topology::new();
        let square = |topo: &mut Topology, lo: f64, hi: f64, ccw: bool| {
            let corners = [(lo, lo), (hi, lo), (hi, hi), (lo, hi)];
            let v: Vec<_> = corners
                .iter()
                .map(|&(x, y)| topo.add_vertex(Vertex::new(Point3::new(x, y, 100.0), 1e-7)))
                .collect();
            let mut edges: Vec<OrientedEdge> = (0..4)
                .map(|i| {
                    let e = topo.add_edge(Edge::new(v[i], v[(i + 1) % 4], EdgeCurve::Line));
                    OrientedEdge::new(e, true)
                })
                .collect();
            if !ccw {
                edges = edges
                    .iter()
                    .rev()
                    .map(|oe| OrientedEdge::new(oe.edge(), false))
                    .collect();
            }
            topo.add_wire(Wire::new(edges, true).unwrap())
        };
        let plane = FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 100.0,
        };
        let outer = square(&mut topo, 0.0, 10.0, true);
        let hole = square(&mut topo, 3.0, 7.0, false);
        let holed = Face::new(outer, vec![hole], plane.clone());
        let at_origin = Point3::new(0.0, 0.0, 0.0);
        assert!((planar_flux(&topo, &holed, at_origin).unwrap() - 8400.0).abs() < 1e-9);
        assert!((planar_corner_share(&topo, &holed) - 0.84).abs() < 1e-12);

        let circle = brepkit_math::curves::Circle3D::new(
            Point3::new(5.0, 5.0, 100.0),
            Vec3::new(0.0, 0.0, -1.0),
            2.0,
        )
        .unwrap();
        let east = topo.add_vertex(Vertex::new(Point3::new(7.0, 5.0, 100.0), 1e-7));
        let west = topo.add_vertex(Vertex::new(Point3::new(3.0, 5.0, 100.0), 1e-7));
        let whole = topo.add_edge(Edge::new(east, east, EdgeCurve::Circle(circle.clone())));
        let half_a = topo.add_edge(Edge::new(east, west, EdgeCurve::Circle(circle.clone())));
        let half_b = topo.add_edge(Edge::new(west, east, EdgeCurve::Circle(circle)));
        let one = topo.add_wire(Wire::new(vec![OrientedEdge::new(whole, true)], true).unwrap());
        let two = topo.add_wire(
            Wire::new(
                vec![
                    OrientedEdge::new(half_a, true),
                    OrientedEdge::new(half_b, true),
                ],
                true,
            )
            .unwrap(),
        );
        let disc = 4.0 * std::f64::consts::PI;
        for round in [one, two] {
            let outer = square(&mut topo, 0.0, 10.0, true);
            let drilled = Face::new(outer, vec![round], plane.clone());
            let flux = planar_flux(&topo, &drilled, at_origin).unwrap();
            assert!((flux - 100.0 * (100.0 - disc)).abs() < 1e-9, "{flux}");
            assert!((planar_corner_share(&topo, &drilled) - 1.0).abs() < 1e-12);
        }
    }

    /// A planar face on the loop `outer` with the holes `holes`, its normal
    /// the side of its plane `facing` points to: each loop's points in any
    /// order round it, wound here about the normal and against it for a
    /// hole. Every face takes its own edges, which is all the orientation
    /// readings look at.
    fn planar_face(
        topo: &mut Topology,
        outer: &[Point3],
        holes: &[&[Point3]],
        facing: Vec3,
    ) -> FaceId {
        use brepkit_topology::edge::{Edge, EdgeCurve};
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::Wire;

        let wire = |topo: &mut Topology, pts: &[Point3], ccw: bool| {
            let mut pts = pts.to_vec();
            if (newell_normal(&pts).dot(facing) > 0.0) != ccw {
                pts.reverse();
            }
            let v: Vec<_> = pts
                .iter()
                .map(|&p| topo.add_vertex(Vertex::new(p, 1e-7)))
                .collect();
            let edges = (0..v.len())
                .map(|i| {
                    let e = topo.add_edge(Edge::new(v[i], v[(i + 1) % v.len()], EdgeCurve::Line));
                    OrientedEdge::new(e, true)
                })
                .collect();
            topo.add_wire(Wire::new(edges, true).unwrap())
        };
        let outer_wire = wire(topo, outer, true);
        let inner: Vec<_> = holes.iter().map(|h| wire(topo, h, false)).collect();
        let wound = newell_normal(outer).normalize().unwrap();
        let normal = if wound.dot(facing) > 0.0 {
            wound
        } else {
            -wound
        };
        let d = normal.dot(Vec3::new(outer[0].x(), outer[0].y(), outer[0].z()));
        topo.add_face(Face::new(
            outer_wire,
            inner,
            FaceSurface::Plane { normal, d },
        ))
    }

    /// A circle of radius `r` about the z axis at height `z`, cut into `n`
    /// arcs from the +x side: its first vertex and its arcs in turn.
    fn arc_ring(
        topo: &mut Topology,
        r: f64,
        z: f64,
        n: usize,
    ) -> (brepkit_topology::vertex::VertexId, Vec<EdgeId>) {
        use brepkit_math::curves::Circle3D;
        use brepkit_topology::edge::{Edge, EdgeCurve};
        use brepkit_topology::vertex::Vertex;

        let circle = Circle3D::new(Point3::new(0.0, 0.0, z), Vec3::new(0.0, 0.0, 1.0), r).unwrap();
        let v: Vec<_> = (0..n)
            .map(|k| {
                #[allow(clippy::cast_precision_loss)]
                let a = std::f64::consts::TAU * k as f64 / n as f64;
                topo.add_vertex(Vertex::new(Point3::new(r * a.cos(), r * a.sin(), z), 1e-7))
            })
            .collect();
        let arcs = (0..n)
            .map(|k| {
                topo.add_edge(Edge::new(
                    v[k],
                    v[(k + 1) % n],
                    EdgeCurve::Circle(circle.clone()),
                ))
            })
            .collect();
        (v[0], arcs)
    }

    /// `arcs` run forward, or backward with each reversed.
    fn edge_run(arcs: &[EdgeId], forward: bool) -> Vec<OrientedEdge> {
        if forward {
            arcs.iter().map(|&e| OrientedEdge::new(e, true)).collect()
        } else {
            arcs.iter()
                .rev()
                .map(|&e| OrientedEdge::new(e, false))
                .collect()
        }
    }

    /// The wall of radius `r` about the z axis from the ring `lower` (first
    /// vertex `b0`) at `z_lo` up to the ring `upper` (first vertex `t0`),
    /// seamed at +x: its loop and surface.
    fn wall(
        topo: &mut Topology,
        r: f64,
        z_lo: f64,
        (b0, lower): (brepkit_topology::vertex::VertexId, &[EdgeId]),
        (t0, upper): (brepkit_topology::vertex::VertexId, &[EdgeId]),
    ) -> (Vec<OrientedEdge>, FaceSurface) {
        use brepkit_math::surfaces::CylindricalSurface;
        use brepkit_topology::edge::{Edge, EdgeCurve};

        let seam = topo.add_edge(Edge::new(b0, t0, EdgeCurve::Line));
        let mut wire = edge_run(lower, true);
        wire.push(OrientedEdge::new(seam, true));
        wire.extend(edge_run(upper, false));
        wire.push(OrientedEdge::new(seam, false));
        let axis = Vec3::new(0.0, 0.0, 1.0);
        let surface = CylindricalSurface::new(Point3::new(0.0, 0.0, z_lo), axis, r).unwrap();
        (wire, FaceSurface::Cylinder(surface))
    }

    /// The wall of radius `r` about the z axis from `z_lo` between the rings
    /// `lower` and `upper`, cut as they are (arc for arc) into sectors joined
    /// by lines up the wall: each sector's loop, on the one surface.
    fn sector_walls(
        topo: &mut Topology,
        r: f64,
        z_lo: f64,
        lower: &[EdgeId],
        upper: &[EdgeId],
    ) -> (Vec<Vec<OrientedEdge>>, FaceSurface) {
        use brepkit_math::surfaces::CylindricalSurface;
        use brepkit_topology::edge::{Edge, EdgeCurve};

        let starts = |topo: &Topology, ring: &[EdgeId]| -> Vec<_> {
            ring.iter()
                .map(|&e| topo.edge(e).unwrap().start())
                .collect()
        };
        let (b, t) = (starts(topo, lower), starts(topo, upper));
        let ups: Vec<EdgeId> = (0..b.len())
            .map(|k| topo.add_edge(Edge::new(b[k], t[k], EdgeCurve::Line)))
            .collect();
        let n = b.len();
        let loops = (0..n)
            .map(|k| {
                vec![
                    OrientedEdge::new(lower[k], true),
                    OrientedEdge::new(ups[(k + 1) % n], true),
                    OrientedEdge::new(upper[k], false),
                    OrientedEdge::new(ups[k], false),
                ]
            })
            .collect();
        let axis = Vec3::new(0.0, 0.0, 1.0);
        let surface = CylindricalSurface::new(Point3::new(0.0, 0.0, z_lo), axis, r).unwrap();
        (loops, FaceSurface::Cylinder(surface))
    }

    /// A face on `outer` with `holes`, its flag set when `reversed`.
    fn push_face(
        topo: &mut Topology,
        faces: &mut Vec<FaceId>,
        (outer, holes): (Vec<OrientedEdge>, Vec<Vec<OrientedEdge>>),
        surface: FaceSurface,
        reversed: bool,
    ) {
        use brepkit_topology::wire::Wire;

        let outer = topo.add_wire(Wire::new(outer, true).unwrap());
        let holes = holes
            .into_iter()
            .map(|h| topo.add_wire(Wire::new(h, true).unwrap()))
            .collect();
        faces.push(topo.add_face(if reversed {
            Face::new_reversed(outer, holes, surface)
        } else {
            Face::new(outer, holes, surface)
        }));
    }

    /// A z-facing plane at height `z`, up or down.
    const fn z_plane(z: f64, up: bool) -> FaceSurface {
        if up {
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: z,
            }
        } else {
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, -1.0),
                d: -z,
            }
        }
    }

    /// A tube `height` tall standing at `z0`, its rim of radius `size` cut
    /// into three arcs and its hole of radius `0.9 size` into four, facing
    /// out or in (every face's flag turned, as a cut turns a cavity's).
    fn split_tube(
        topo: &mut Topology,
        z0: f64,
        size: f64,
        height: f64,
        outward: bool,
    ) -> Vec<FaceId> {
        let (top, hole) = (z0 + height, 0.9 * size);
        let (_, rim_b) = arc_ring(topo, size, z0, 3);
        let (_, rim_t) = arc_ring(topo, size, top, 3);
        let (_, hole_b) = arc_ring(topo, hole, z0, 4);
        let (_, hole_t) = arc_ring(topo, hole, top, 4);
        let mut faces = Vec::new();
        let loops = (edge_run(&rim_b, false), vec![edge_run(&hole_b, true)]);
        push_face(topo, &mut faces, loops, z_plane(z0, false), !outward);
        let loops = (edge_run(&rim_t, true), vec![edge_run(&hole_t, false)]);
        push_face(topo, &mut faces, loops, z_plane(top, true), !outward);
        for (r, lower, upper, flipped) in [
            (size, &rim_b, &rim_t, false),
            (hole, &hole_b, &hole_t, true),
        ] {
            let (sectors, surface) = sector_walls(topo, r, z0, lower, upper);
            for sector in sectors {
                push_face(
                    topo,
                    &mut faces,
                    (sector, vec![]),
                    surface.clone(),
                    flipped == outward,
                );
            }
        }
        faces
    }

    /// A cup of radius and height 1, a bore of radius 0.9999 sunk from its
    /// top to 0.0001 above its base, its outer rings cut into three arcs and
    /// the bore's into four, facing out or in.
    fn blind_cup(topo: &mut Topology, outward: bool) -> Vec<FaceId> {
        let (floor, bore) = (1e-4, 0.9999);
        let (rim_b0, rim_b) = arc_ring(topo, 1.0, 0.0, 3);
        let (rim_t0, rim_t) = arc_ring(topo, 1.0, 1.0, 3);
        let (bore_f0, bore_f) = arc_ring(topo, bore, floor, 4);
        let (bore_t0, bore_t) = arc_ring(topo, bore, 1.0, 4);
        let mut faces = Vec::new();
        let loops = (edge_run(&rim_b, false), vec![]);
        push_face(topo, &mut faces, loops, z_plane(0.0, false), !outward);
        let loops = (edge_run(&rim_t, true), vec![edge_run(&bore_t, false)]);
        push_face(topo, &mut faces, loops, z_plane(1.0, true), !outward);
        let loops = (edge_run(&bore_f, true), vec![]);
        push_face(topo, &mut faces, loops, z_plane(floor, true), !outward);
        let (outer, surface) = wall(topo, 1.0, 0.0, (rim_b0, &rim_b), (rim_t0, &rim_t));
        push_face(topo, &mut faces, (outer, vec![]), surface, !outward);
        let (outer, surface) = wall(topo, bore, floor, (bore_f0, &bore_f), (bore_t0, &bore_t));
        push_face(topo, &mut faces, (outer, vec![]), surface, outward);
        faces
    }

    /// An upper hemispherical bowl between radii 1 and 0.999, its rim an
    /// annulus whose outer ring is cut into three arcs and its inner into
    /// four, facing out or in. The rim's holes outmeasure it on their
    /// corners, so the flux decides, and each hemisphere is integrated over
    /// its whole turn of longitude.
    #[test]
    fn a_bowl_split_unevenly_reads_by_its_whole_hemispheres() {
        use brepkit_math::surfaces::SphericalSurface;

        for outward in [true, false] {
            let mut topo = Topology::new();
            let (_, outer) = arc_ring(&mut topo, 1.0, 0.0, 3);
            let (_, inner) = arc_ring(&mut topo, 0.999, 0.0, 4);
            let mut faces = Vec::new();
            let loops = (edge_run(&outer, false), vec![edge_run(&inner, true)]);
            push_face(&mut topo, &mut faces, loops, z_plane(0.0, false), !outward);
            for (r, ring, flipped) in [(1.0, &outer, false), (0.999, &inner, true)] {
                let sphere = SphericalSurface::new(Point3::new(0.0, 0.0, 0.0), r).unwrap();
                let loops = (edge_run(ring, true), vec![]);
                push_face(
                    &mut topo,
                    &mut faces,
                    loops,
                    FaceSurface::Sphere(sphere),
                    flipped == outward,
                );
            }
            let (growth, holes) = perform_areas(&topo, &[faces]);
            assert_eq!(
                (growth.len(), holes.len()),
                if outward { (1, 0) } else { (0, 1) },
                "facing {}",
                if outward { "out" } else { "in" }
            );
        }
    }

    /// A cup whose walls and floor are a ten-thousandth thick, its rings cut
    /// unevenly, reads by its planar faces' exact areas: facing out, growth;
    /// facing in, a hole. Taken on outlines sampled per edge, the flux of
    /// such thin walls reads the wrong way round.
    #[test]
    fn a_thin_cup_split_unevenly_reads_by_its_exact_areas() {
        for outward in [true, false] {
            let mut topo = Topology::new();
            let faces = blind_cup(&mut topo, outward);
            let (growth, holes) = perform_areas(&topo, &[faces]);
            assert_eq!(
                (growth.len(), holes.len()),
                if outward { (1, 0) } else { (0, 1) },
                "facing {}",
                if outward { "out" } else { "in" }
            );
        }
    }

    /// A tube whose rim is cut into fewer arcs than its hole has caps whose
    /// holes outmeasure them on their corners: the corner fan has no
    /// polyhedron to read there, and the surface flux decides, the tube
    /// facing out read as growth and facing in as a hole, wherever it stands
    /// and however small or slender it is.
    #[test]
    fn a_tube_whose_hole_outmeasures_its_rim_on_their_corners_reads_by_its_flux() {
        for (z0, size, height) in [
            (0.0, 1.0, 1.0),
            (1000.0, 1.0, 1.0),
            (0.0, 5e-4, 5e-4),
            (0.0, 1e-4, 1000.0),
        ] {
            for outward in [true, false] {
                let mut topo = Topology::new();
                let faces = split_tube(&mut topo, z0, size, height, outward);
                assert!(!corner_fan_holds_holes(&topo, &faces));
                let (growth, holes) = perform_areas(&topo, &[faces]);
                assert_eq!(
                    (growth.len(), holes.len()),
                    if outward { (1, 0) } else { (0, 1) },
                    "size {size} by {height} at z {z0}, facing {}",
                    if outward { "out" } else { "in" }
                );
            }
        }
    }

    /// A U channel standing at z 1000 to 1010, its walls 0.4 thick, a deep
    /// rectangular pocket in the inside of each wall. The pockets open toward
    /// the channel's middle, so readings that count a holed face whole take
    /// their openings' areas against the shell, more than its volume: the
    /// outward shell read inward and was dropped. Built facing out, it is
    /// growth; facing in, a hole.
    #[test]
    fn a_channel_pocketed_inside_reads_by_its_faces_less_their_holes() {
        let at = |x: f64, y: f64, h: f64| Point3::new(x, y, 1000.0 + h);
        let profile = [
            (-5.0, -5.0),
            (5.0, -5.0),
            (5.0, 5.0),
            (4.6, 5.0),
            (4.6, -4.6),
            (-4.6, -4.6),
            (-4.6, 5.0),
            (-5.0, 5.0),
        ];
        for out in [1.0, -1.0] {
            let mut topo = Topology::new();
            let mut faces = Vec::new();
            let mut face = |topo: &mut Topology, outer: &[Point3], holes: &[&[Point3]], n: Vec3| {
                faces.push(planar_face(topo, outer, holes, n * out));
            };
            let bottom: Vec<_> = profile.iter().map(|&(x, y)| at(x, y, 0.0)).collect();
            let top: Vec<_> = profile.iter().map(|&(x, y)| at(x, y, 10.0)).collect();
            face(&mut topo, &bottom, &[], Vec3::new(0.0, 0.0, -1.0));
            face(&mut topo, &top, &[], Vec3::new(0.0, 0.0, 1.0));
            // A pocket in the wall at `x = side * 4.6`, 0.2 deep, 8 by 8.
            let opening = |side: f64, depth: f64| {
                let x = side * (4.6 + depth);
                [
                    at(x, -3.5, 1.0),
                    at(x, 4.5, 1.0),
                    at(x, 4.5, 9.0),
                    at(x, -3.5, 9.0),
                ]
            };
            for i in 0..profile.len() {
                let (a, b) = (profile[i], profile[(i + 1) % profile.len()]);
                let n = Vec3::new(b.1 - a.1, a.0 - b.0, 0.0);
                let quad = [
                    at(a.0, a.1, 0.0),
                    at(b.0, b.1, 0.0),
                    at(b.0, b.1, 10.0),
                    at(a.0, a.1, 10.0),
                ];
                let inside = (a.0 - b.0).abs() < 1e-12 && a.0.abs() < 4.7;
                if inside {
                    let side = a.0.signum();
                    face(&mut topo, &quad, &[&opening(side, 0.0)], n);
                    let (rim, floor) = (opening(side, 0.0), opening(side, 0.2));
                    face(&mut topo, &floor, &[], Vec3::new(-side, 0.0, 0.0));
                    for k in 0..4 {
                        let wall = [rim[k], rim[(k + 1) % 4], floor[(k + 1) % 4], floor[k]];
                        let mid = (rim[k] - rim[(k + 2) % 4]) * 0.5;
                        let into = Vec3::new(0.0, mid.y(), mid.z());
                        face(&mut topo, &wall, &[], into * -1.0);
                    }
                } else {
                    face(&mut topo, &quad, &[], n);
                }
            }
            let (growth, holes) = perform_areas(&topo, &[faces]);
            assert_eq!(
                (growth.len(), holes.len()),
                if out > 0.0 { (1, 0) } else { (0, 1) },
                "facing {}",
                if out > 0.0 { "out" } else { "in" }
            );
        }
    }

    /// A square and its twin over the same edges, facing the other way, is a
    /// fold of no thickness; the same square twice facing one way, or a
    /// cube, is not.
    #[test]
    fn a_face_and_its_reversed_twin_are_a_fold() {
        let mut topo = Topology::new();
        let square = brepkit_topology::test_utils::make_unit_square_face(&mut topo);
        let snapshot = topo.face(square).unwrap().clone();
        let mut twin = snapshot.clone();
        twin.set_reversed(true);
        let twin = topo.add_face(twin);
        assert!(is_fold_shell(&topo, &[square, twin]));
        let copy = topo.add_face(snapshot);
        assert!(!is_fold_shell(&topo, &[square, copy]));
        let solid = brepkit_topology::test_utils::make_unit_cube_manifold(&mut topo);
        let faces = brepkit_topology::explorer::solid_faces(&topo, solid).unwrap();
        assert!(!is_fold_shell(&topo, &faces));
    }

    #[test]
    fn shell_outward_orientation_outward_cube_is_growth() {
        let mut topo = Topology::new();
        let solid = brepkit_topology::test_utils::make_unit_cube_manifold(&mut topo);
        let faces = brepkit_topology::explorer::solid_faces(&topo, solid).unwrap();
        assert_eq!(
            shell_is_outward_oriented(&topo, &faces),
            Some(true),
            "a standard outward cube shell must read outward (growth)"
        );
    }

    /// A unit cube missing its top, capped from a discarded face that faced
    /// down: the cap faces up anyway and runs every rim edge against the side
    /// face already on it.
    #[test]
    fn a_cap_runs_its_loop_against_the_faces_on_it() {
        let mut topo = Topology::new();
        let solid = brepkit_topology::test_utils::make_unit_cube_manifold(&mut topo);
        let all = brepkit_topology::explorer::solid_faces(&topo, solid).unwrap();
        let up = Vec3::new(0.0, 0.0, 1.0);
        let is_top = |fid: FaceId| {
            let face = topo.face(fid).unwrap();
            let FaceSurface::Plane { normal, d } = face.surface() else {
                return false;
            };
            normal.dot(up).abs() > 0.5 && (d.abs() - 1.0).abs() < 1e-9
        };
        let mut face_ids: Vec<FaceId> = all.iter().copied().filter(|&f| !is_top(f)).collect();
        assert_eq!(face_ids.len(), 5);
        let mut sources = vec![None; face_ids.len()];
        let plane = CapPlane {
            normal: up,
            d: 1.0,
            out_normal: -up,
        };
        cap_partial_overlap_free_loops(&mut topo, &mut face_ids, &mut sources, &[plane]).unwrap();
        assert_eq!(face_ids.len(), 6);
        let cap = topo.face(face_ids[5]).unwrap();
        let normal = match cap.surface() {
            FaceSurface::Plane { normal, .. } => *normal,
            other => unreachable!("the cap is a plane, not {}", other.type_tag()),
        };
        assert!(normal.dot(up) > 0.99, "the cap faces up: {normal:?}");
        let mut senses: HashMap<EdgeId, Vec<bool>> = HashMap::new();
        for &fid in &face_ids {
            let face = topo.face(fid).unwrap();
            for oe in topo.wire(face.outer_wire()).unwrap().edges() {
                senses
                    .entry(oe.edge())
                    .or_default()
                    .push(oe.is_forward() != face.is_reversed());
            }
        }
        for oe in topo.wire(cap.outer_wire()).unwrap().edges() {
            let uses = &senses[&oe.edge()];
            assert_eq!(uses.len(), 2);
            assert_ne!(uses[0], uses[1], "edge {:?} runs one way twice", oe.edge());
        }
    }

    /// A cap plane measures lengths, so its normal has unit length whatever
    /// length the face stores.
    #[test]
    fn a_cap_plane_has_a_unit_normal() {
        let mut topo = Topology::new();
        let corners = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)].map(|(x, y)| Point3::new(x, y, 3.0));
        let wire = brepkit_topology::builder::make_polygon_wire(&mut topo, &corners, 1e-7).unwrap();
        for length in [0.5, 1.0, 2.0] {
            let plane = FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, length),
                d: 3.0 * length,
            };
            let mut face = Face::new(wire, vec![], plane);
            face.set_reversed(true);
            let cap = CapPlane::of(&face).unwrap();
            assert!((cap.normal - Vec3::new(0.0, 0.0, 1.0)).length() < 1e-15);
            assert!((cap.d - 3.0).abs() < 1e-15, "length {length}: {}", cap.d);
            assert!((cap.out_normal + cap.normal).length() < 1e-15);
        }
    }

    /// Two stray triangles that meet at one point leave free edges that
    /// branch there: they get no cap, and the open cube beside them still
    /// gets its own.
    #[test]
    fn a_loop_beside_a_branched_one_gets_its_cap() {
        use brepkit_topology::edge::{Edge, EdgeCurve};
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::Wire;

        let mut topo = Topology::new();
        let solid = brepkit_topology::test_utils::make_unit_cube_manifold(&mut topo);
        let up = Vec3::new(0.0, 0.0, 1.0);
        let mut face_ids: Vec<FaceId> = brepkit_topology::explorer::solid_faces(&topo, solid)
            .unwrap()
            .into_iter()
            .filter(|&f| match topo.face(f).unwrap().surface() {
                FaceSurface::Plane { normal, d } => normal.dot(up) * d < 0.5,
                other => unreachable!("a cube has no {}", other.type_tag()),
            })
            .collect();
        assert_eq!(face_ids.len(), 5);
        let mut vertex = |x, y| topo.add_vertex(Vertex::new(Point3::new(x, y, 1.0), 1e-7));
        let (middle, left, right) = (
            vertex(5.0, 0.0),
            [vertex(4.0, 1.0), vertex(4.0, -1.0)],
            [vertex(6.0, -1.0), vertex(6.0, 1.0)],
        );
        for [a, b] in [left, right] {
            let edges = [(middle, a), (a, b), (b, middle)]
                .map(|(p, q)| topo.add_edge(Edge::new(p, q, EdgeCurve::Line)))
                .map(|e| OrientedEdge::new(e, true));
            let wire = topo.add_wire(Wire::new(edges.to_vec(), true).unwrap());
            let plane = FaceSurface::Plane { normal: up, d: 1.0 };
            face_ids.push(topo.add_face(Face::new(wire, vec![], plane)));
        }
        let mut sources = vec![None; face_ids.len()];
        let plane = CapPlane {
            normal: up,
            d: 1.0,
            out_normal: up,
        };
        cap_partial_overlap_free_loops(&mut topo, &mut face_ids, &mut sources, &[plane]).unwrap();
        assert_eq!(face_ids.len(), 8, "the cube alone gets a cap");
        let cap = topo.face(face_ids[7]).unwrap().outer_wire();
        assert_eq!(topo.wire(cap).unwrap().edges().len(), 4);
    }

    /// A square wall missing its top, with a pillar standing in its middle
    /// whose top is missing too, capped from a discarded face that faced
    /// down: the ring between them runs its outer loop and its hole each
    /// against the walls already on them, though both sets of walls face out.
    #[test]
    fn a_capped_ring_runs_its_hole_against_the_pillar_walls() {
        use brepkit_topology::edge::{Edge, EdgeCurve};
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::Wire;

        let mut topo = Topology::new();
        let square = |lo: f64, hi: f64| [(lo, lo), (hi, lo), (hi, hi), (lo, hi)];
        let mut face_ids: Vec<FaceId> = Vec::new();
        for corners in [square(0.0, 4.0), square(1.0, 3.0)] {
            let bottom: Vec<_> = corners
                .iter()
                .map(|&(x, y)| topo.add_vertex(Vertex::new(Point3::new(x, y, 0.0), 1e-7)))
                .collect();
            let top: Vec<_> = corners
                .iter()
                .map(|&(x, y)| topo.add_vertex(Vertex::new(Point3::new(x, y, 1.0), 1e-7)))
                .collect();
            let mut edge = |a, b| topo.add_edge(Edge::new(a, b, EdgeCurve::Line));
            let lower: Vec<EdgeId> = (0..4)
                .map(|i| edge(bottom[i], bottom[(i + 1) % 4]))
                .collect();
            let upper: Vec<EdgeId> = (0..4).map(|i| edge(top[i], top[(i + 1) % 4])).collect();
            let rise: Vec<EdgeId> = (0..4).map(|i| edge(bottom[i], top[i])).collect();
            for i in 0..4 {
                let j = (i + 1) % 4;
                let oes = [
                    (lower[i], true),
                    (rise[j], true),
                    (upper[i], false),
                    (rise[i], false),
                ];
                let wire = topo.add_wire(
                    Wire::new(
                        oes.iter().map(|&(e, f)| OrientedEdge::new(e, f)).collect(),
                        true,
                    )
                    .unwrap(),
                );
                let (a, b) = (corners[i], corners[j]);
                let (dx, dy) = (b.0 - a.0, b.1 - a.1);
                let len = dx.hypot(dy);
                let normal = Vec3::new(dy / len, -dx / len, 0.0);
                let d = normal.dot(Vec3::new(a.0, a.1, 0.0));
                face_ids.push(topo.add_face(Face::new(
                    wire,
                    vec![],
                    FaceSurface::Plane { normal, d },
                )));
            }
        }
        let mut sources = vec![None; face_ids.len()];
        let up = Vec3::new(0.0, 0.0, 1.0);
        let plane = CapPlane {
            normal: up,
            d: 1.0,
            out_normal: -up,
        };
        cap_partial_overlap_free_loops(&mut topo, &mut face_ids, &mut sources, &[plane]).unwrap();
        assert_eq!(face_ids.len(), 9, "one ring cap");
        let cap = topo.face(face_ids[8]).unwrap();
        assert_eq!(cap.inner_wires().len(), 1);
        let normal = match cap.surface() {
            FaceSurface::Plane { normal, .. } => *normal,
            other => unreachable!("the cap is a plane, not {}", other.type_tag()),
        };
        assert!(normal.dot(up) > 0.99, "the cap faces up: {normal:?}");
        let mut senses: HashMap<EdgeId, Vec<bool>> = HashMap::new();
        for &fid in &face_ids {
            let face = topo.face(fid).unwrap();
            for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied())
            {
                for oe in topo.wire(wid).unwrap().edges() {
                    senses
                        .entry(oe.edge())
                        .or_default()
                        .push(oe.is_forward() != face.is_reversed());
                }
            }
        }
        for wid in std::iter::once(cap.outer_wire()).chain(cap.inner_wires().iter().copied()) {
            for oe in topo.wire(wid).unwrap().edges() {
                let uses = &senses[&oe.edge()];
                assert_eq!(uses.len(), 2);
                assert_ne!(uses[0], uses[1], "edge {:?} runs one way twice", oe.edge());
            }
        }
    }

    /// Two edges between the same two points, each used by one face of a
    /// plane: a line, and an arc 0.01 off it at its middle with a tolerance of
    /// 5e-4 (a set short of a partner joined to the one alongside it). Then a
    /// chord on a sphere face, with that tolerance, and the arc it stands for.
    /// The edge kept for both faces holds at least 5e-4. Upright, turned and
    /// mirrored.
    #[test]
    fn an_edge_that_a_joined_set_merges_into_holds_its_tolerance() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::SphericalSurface;
        use brepkit_topology::edge::{Edge, EdgeCurve};
        use brepkit_topology::face::{Face, FaceSurface};
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::Wire;

        let axis = Vec3::new(1.0, 2.0, 3.0).normalize().unwrap();
        let (sin, cos) = 0.7f64.sin_cos();
        let turn = |e: Vec3| e * cos + axis.cross(e) * sin + axis * (axis.dot(e) * (1.0 - cos));
        let mirror = |e: Vec3| Vec3::new(-e.x(), e.y(), e.z());
        let o = Point3::new(3.0, -2.0, 5.0);
        let (x, y, z) = (
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        );
        let poses: [(&str, Point3, [Vec3; 3]); 3] = [
            ("upright", Point3::new(0.0, 0.0, 0.0), [x, y, z]),
            ("turned", o, [turn(x), turn(y), turn(z)]),
            (
                "mirrored",
                Point3::new(-o.x(), o.y(), o.z()),
                [mirror(turn(x)), mirror(turn(y)), mirror(turn(z))],
            ),
        ];
        for (name, origin, [u, v, w]) in poses {
            let at = |a: f64, b: f64| origin + u * a + v * b;
            let sag = 0.01;
            let radius = (1.0 + sag * sag) / (2.0 * sag);
            let circle = Circle3D::new(at(1.0, sag - radius), w, radius).unwrap();
            let plane = FaceSurface::Plane {
                normal: w,
                d: w.dot(Vec3::new(origin.x(), origin.y(), origin.z())),
            };
            let ball = FaceSurface::Sphere(SphericalSurface::new(at(1.0, 0.0), 1.0).unwrap());
            for (what, kept_is_line, first_surface) in [
                ("joined alongside", true, plane.clone()),
                ("chord", false, ball),
            ] {
                let mut topo = Topology::new();
                let mut vertex = |p: Point3| topo.add_vertex(Vertex::new(p, 1e-7));
                let (a, b, c, d) = (
                    vertex(at(0.0, 0.0)),
                    vertex(at(2.0, 0.0)),
                    vertex(at(1.0, -1.0)),
                    vertex(at(1.0, 1.5)),
                );
                let line = topo.add_edge(Edge::new(a, b, EdgeCurve::Line));
                // The arc runs its short way round the axis: from b to a where
                // the frame turns the axis's way, else from a to b.
                let forward = u.cross(v).dot(w) > 0.0;
                let (from, to) = if forward { (b, a) } else { (a, b) };
                let arc = topo.add_edge(Edge::new(from, to, EdgeCurve::Circle(circle.clone())));
                let (held, bare) = if kept_is_line {
                    (arc, line)
                } else {
                    (line, arc)
                };
                topo.edge_mut(held).unwrap().set_tolerance(Some(5e-4));
                let face = |topo: &mut Topology, oes: Vec<OrientedEdge>, surface| {
                    let wire = topo.add_wire(Wire::new(oes, true).unwrap());
                    topo.add_face(Face::new(wire, vec![], surface))
                };
                let (bc, ca) = (
                    topo.add_edge(Edge::new(b, c, EdgeCurve::Line)),
                    topo.add_edge(Edge::new(c, a, EdgeCurve::Line)),
                );
                let (ad, db) = (
                    topo.add_edge(Edge::new(a, d, EdgeCurve::Line)),
                    topo.add_edge(Edge::new(d, b, EdgeCurve::Line)),
                );
                let first = face(
                    &mut topo,
                    vec![
                        OrientedEdge::new(line, true),
                        OrientedEdge::new(bc, true),
                        OrientedEdge::new(ca, true),
                    ],
                    first_surface,
                );
                let second = face(
                    &mut topo,
                    vec![
                        OrientedEdge::new(arc, forward),
                        OrientedEdge::new(ad, true),
                        OrientedEdge::new(db, true),
                    ],
                    plane.clone(),
                );
                let mut face_ids = vec![first, second];
                merge_duplicate_edges(&mut topo, &mut face_ids).unwrap();

                let between = |face: FaceId| {
                    let f = topo.face(face).unwrap();
                    topo.wire(f.outer_wire())
                        .unwrap()
                        .edges()
                        .iter()
                        .map(OrientedEdge::edge)
                        .find(|&e| {
                            let edge = topo.edge(e).unwrap();
                            [edge.start(), edge.end()].contains(&a)
                                && [edge.start(), edge.end()].contains(&b)
                        })
                        .unwrap()
                };
                let kept = between(face_ids[0]);
                assert_eq!(kept, between(face_ids[1]), "{name}, {what}: one edge kept");
                assert_eq!(kept, bare, "{name}, {what}: the edge kept");
                let tolerance = topo.edge(kept).unwrap().tolerance();
                assert!(
                    tolerance.is_some_and(|t| t >= 5e-4),
                    "{name}, {what}: the edge kept holds {tolerance:?}"
                );
            }
        }
    }

    /// Two whole circles or ellipses from one vertex, each the rim of two
    /// faces, or of one that still lacks its partner: one edge where they are
    /// copies of one curve, whichever way each runs, and two edges where they
    /// only meet at the vertex, however near they run.
    #[test]
    fn whole_curves_from_one_vertex_merge_only_where_they_are_one_curve() {
        use brepkit_math::curves::{Circle3D, Ellipse3D};
        use brepkit_topology::edge::{Edge, EdgeCurve};
        use brepkit_topology::face::Face;
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::Wire;

        let at = Point3::new(2.0, 0.0, 0.0);
        let (x, z) = (Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0));
        let leaning = Vec3::new(0.0, 0.6, 0.8);
        let circle =
            |r: f64, axis: Vec3| EdgeCurve::Circle(Circle3D::new(at - x * r, axis, r).unwrap());
        let ellipse = |a: f64, b: f64, axis: Vec3| {
            EdgeCurve::Ellipse(Ellipse3D::new_with_ref(at - x * a, axis, a, b, x).unwrap())
        };
        let wide = || circle(2.0, z);
        let oval = || ellipse(3.0, 1.5, z);
        let y = Vec3::new(0.0, 1.0, 0.0);
        let aside = |b: f64, major: Vec3, off: f64| {
            let centre = at - x * 3.0 + y * off;
            EdgeCurve::Ellipse(Ellipse3D::new_with_ref(centre, z, 3.0, b, major).unwrap())
        };
        for (what, a, b, one) in [
            ("copies", wide(), circle(2.0, z), true),
            ("a copy the other way round", wide(), circle(2.0, -z), true),
            ("a rounding step apart", wide(), circle(2.0 + 1e-9, z), true),
            ("a circle touching inside", wide(), circle(1.0, z), false),
            ("one a little smaller", wide(), circle(1.9, z), false),
            ("one smaller by 1e-4", wide(), circle(1.9999, z), false),
            ("one smaller by 1e-5", wide(), circle(1.99999, z), false),
            (
                "one circle leaning on the other",
                wide(),
                circle(2.0, leaning),
                false,
            ),
            ("ellipse copies", oval(), ellipse(3.0, 1.5, -z), true),
            ("a flatter ellipse", oval(), ellipse(3.0, 1.0, z), false),
            (
                "one flatter by 1e-4",
                oval(),
                ellipse(3.0, 1.4999, z),
                false,
            ),
            (
                "an ellipse about a circle",
                wide(),
                ellipse(2.5, 2.0, z),
                false,
            ),
            (
                "a flat ellipse and its copy a rounding step aside",
                aside(0.01, x, 0.0),
                aside(0.01, x, 1e-8),
                true,
            ),
            (
                "a flat ellipse and its copy too far aside",
                aside(0.01, x, 0.0),
                aside(0.01, x, 1e-5),
                false,
            ),
            (
                "a nearly round ellipse and its copy with its axes a little turned",
                aside(2.999, x, 0.0),
                aside(2.999, x + y * 1e-5, 0.0),
                true,
            ),
        ] {
            for uses in [1, 2] {
                let mut topo = Topology::new();
                let mut faces_of = |curve: &EdgeCurve| {
                    let v = topo.add_vertex(Vertex::new(at, 1e-7));
                    let e = topo.add_edge(Edge::new(v, v, curve.clone()));
                    let mut face = |forward| {
                        let rim = Wire::new(vec![OrientedEdge::new(e, forward)], true).unwrap();
                        let rim = topo.add_wire(rim);
                        let plane = FaceSurface::Plane { normal: z, d: 0.0 };
                        topo.add_face(Face::new(rim, vec![], plane))
                    };
                    (0..uses).map(|k| face(k == 0)).collect::<Vec<_>>()
                };
                let mut face_ids = [faces_of(&a), faces_of(&b)].concat();
                merge_duplicate_edges(&mut topo, &mut face_ids).unwrap();
                let rims: Vec<EdgeId> = face_ids
                    .iter()
                    .map(|&f| face_edge_uses(&topo, f).unwrap()[0].0)
                    .collect();
                assert_eq!(rims[0], rims[uses - 1], "{what}, {uses}");
                assert_eq!(rims[uses], rims[2 * uses - 1], "{what}, {uses}");
                assert_eq!(rims[0] == rims[uses], one, "{what}, {uses}");
            }
        }
    }

    #[test]
    fn closed_circle_splits_at_matching_mate_vertices() {
        // A full-circle rim on one face vs the SAME circle split into three
        // arcs on the mate face (a pad bore whose rim crosses other faces).
        // The refinement must split the full circle at the mate's vertices so
        // the duplicate merge can pair the two partitions.
        use brepkit_math::curves::Circle3D;
        use brepkit_topology::edge::{Edge, EdgeCurve};
        use brepkit_topology::face::{Face, FaceSurface};
        use brepkit_topology::wire::Wire;

        let mut topo = Topology::new();
        let circle =
            Circle3D::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 2.0).unwrap();
        let plane = FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        };

        // Face A: disc bounded by the full circle (one closed edge).
        let seam = topo.add_vertex(brepkit_topology::vertex::Vertex::new(
            circle.evaluate(0.0),
            1e-7,
        ));
        let full = topo.add_edge(Edge::new(seam, seam, EdgeCurve::Circle(circle.clone())));
        let wire_a = topo.add_wire(Wire::new(vec![OrientedEdge::new(full, true)], true).unwrap());
        let face_a = topo.add_face(Face::new(wire_a, vec![], plane.clone()));

        // Face B: the same circle as three arcs split at 0, 2π/3, 4π/3.
        let thirds = std::f64::consts::TAU / 3.0;
        let v0 = topo.add_vertex(brepkit_topology::vertex::Vertex::new(
            circle.evaluate(0.0),
            1e-7,
        ));
        let v1 = topo.add_vertex(brepkit_topology::vertex::Vertex::new(
            circle.evaluate(thirds),
            1e-7,
        ));
        let v2 = topo.add_vertex(brepkit_topology::vertex::Vertex::new(
            circle.evaluate(2.0 * thirds),
            1e-7,
        ));
        let mut oes = Vec::new();
        for (a, b) in [(v0, v1), (v1, v2), (v2, v0)] {
            let e = topo.add_edge(Edge::new(a, b, EdgeCurve::Circle(circle.clone())));
            oes.push(OrientedEdge::new(e, true));
        }
        let wire_b = topo.add_wire(Wire::new(oes, true).unwrap());
        let face_b = topo.add_face(Face::new(wire_b, vec![], plane));

        let mut face_ids = vec![face_a, face_b];
        split_arc_edges_at_collinear_vertices(&mut topo, &mut face_ids).unwrap();
        merge_duplicate_edges(&mut topo, &mut face_ids).unwrap();

        let keys_a = face_edge_keys(&topo, face_ids[0]).unwrap();
        let keys_b = face_edge_keys(&topo, face_ids[1]).unwrap();
        assert_eq!(keys_a.len(), 3, "full circle must split into 3 arcs");
        let mut ka = keys_a;
        let mut kb = keys_b;
        ka.sort_unstable();
        kb.sort_unstable();
        assert_eq!(ka, kb, "the two partitions must pair edge-for-edge");
    }

    #[test]
    fn closed_circle_with_single_cut_vertex_stays_whole() {
        // One interior cut would produce two arcs sharing BOTH endpoints —
        // the endpoint-keyed merge would conflate them. The refinement must
        // leave the circle whole in that case.
        use brepkit_math::curves::Circle3D;
        use brepkit_topology::edge::{Edge, EdgeCurve};
        use brepkit_topology::face::{Face, FaceSurface};
        use brepkit_topology::wire::Wire;

        let mut topo = Topology::new();
        let circle =
            Circle3D::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 2.0).unwrap();
        let plane = FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        };
        let seam = topo.add_vertex(brepkit_topology::vertex::Vertex::new(
            circle.evaluate(0.0),
            1e-7,
        ));
        let full = topo.add_edge(Edge::new(seam, seam, EdgeCurve::Circle(circle.clone())));
        let wire_a = topo.add_wire(Wire::new(vec![OrientedEdge::new(full, true)], true).unwrap());
        let face_a = topo.add_face(Face::new(wire_a, vec![], plane.clone()));

        // A lone vertex on the circle, referenced by an unrelated line edge.
        let v_on = topo.add_vertex(brepkit_topology::vertex::Vertex::new(
            circle.evaluate(std::f64::consts::PI),
            1e-7,
        ));
        let v_off = topo.add_vertex(brepkit_topology::vertex::Vertex::new(
            Point3::new(5.0, 5.0, 0.0),
            1e-7,
        ));
        let line = topo.add_edge(Edge::new(v_on, v_off, EdgeCurve::Line));
        let back = topo.add_edge(Edge::new(v_off, v_on, EdgeCurve::Line));
        let wire_b = topo.add_wire(
            Wire::new(
                vec![OrientedEdge::new(line, true), OrientedEdge::new(back, true)],
                true,
            )
            .unwrap(),
        );
        let face_b = topo.add_face(Face::new(wire_b, vec![], plane));

        let mut face_ids = vec![face_a, face_b];
        split_arc_edges_at_collinear_vertices(&mut topo, &mut face_ids).unwrap();

        let keys_a = face_edge_keys(&topo, face_ids[0]).unwrap();
        assert_eq!(keys_a.len(), 1, "single-cut circle must stay whole");
    }

    #[test]
    fn closed_circle_with_offset_seam_splits_into_single_revolution() {
        // Seam at pi, cuts at pi/2 and 3pi/2: the sub-arc spans must be
        // anchored at the seam, or they overlap past one revolution. The
        // three arcs must partition the rim exactly (total sweep TAU) and
        // pair with the mate's partition, which shares the seam vertex.
        use brepkit_math::curves::Circle3D;
        use brepkit_topology::edge::{Edge, EdgeCurve};
        use brepkit_topology::face::{Face, FaceSurface};
        use brepkit_topology::wire::Wire;

        let mut topo = Topology::new();
        let circle =
            Circle3D::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 2.0).unwrap();
        let plane = FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        };
        let pi = std::f64::consts::PI;
        let seam = topo.add_vertex(brepkit_topology::vertex::Vertex::new(
            circle.evaluate(pi),
            1e-7,
        ));
        let full = topo.add_edge(Edge::new(seam, seam, EdgeCurve::Circle(circle.clone())));
        let wire_a = topo.add_wire(Wire::new(vec![OrientedEdge::new(full, true)], true).unwrap());
        let face_a = topo.add_face(Face::new(wire_a, vec![], plane.clone()));

        let vs = topo.add_vertex(brepkit_topology::vertex::Vertex::new(
            circle.evaluate(pi),
            1e-7,
        ));
        let v1 = topo.add_vertex(brepkit_topology::vertex::Vertex::new(
            circle.evaluate(pi / 2.0),
            1e-7,
        ));
        let v2 = topo.add_vertex(brepkit_topology::vertex::Vertex::new(
            circle.evaluate(3.0 * pi / 2.0),
            1e-7,
        ));
        let mut oes = Vec::new();
        for (a, b) in [(vs, v2), (v2, v1), (v1, vs)] {
            let e = topo.add_edge(Edge::new(a, b, EdgeCurve::Circle(circle.clone())));
            oes.push(OrientedEdge::new(e, true));
        }
        let wire_b = topo.add_wire(Wire::new(oes, true).unwrap());
        let face_b = topo.add_face(Face::new(wire_b, vec![], plane));

        let mut face_ids = vec![face_a, face_b];
        split_arc_edges_at_collinear_vertices(&mut topo, &mut face_ids).unwrap();
        merge_duplicate_edges(&mut topo, &mut face_ids).unwrap();

        let mut ka = face_edge_keys(&topo, face_ids[0]).unwrap();
        let mut kb = face_edge_keys(&topo, face_ids[1]).unwrap();
        assert_eq!(ka.len(), 3, "offset-seam circle must split into 3 arcs");
        ka.sort_unstable();
        kb.sort_unstable();
        assert_eq!(ka, kb, "seam-anchored partitions must pair edge-for-edge");
    }

    #[test]
    fn closed_ellipse_splits_at_matching_mate_vertices() {
        use brepkit_math::curves::Ellipse3D;
        use brepkit_topology::edge::{Edge, EdgeCurve};
        use brepkit_topology::face::{Face, FaceSurface};
        use brepkit_topology::wire::Wire;

        let mut topo = Topology::new();
        let ellipse = Ellipse3D::new(
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            3.0,
            1.5,
        )
        .unwrap();
        let plane = FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        };
        let seam = topo.add_vertex(brepkit_topology::vertex::Vertex::new(
            ellipse.evaluate(0.0),
            1e-7,
        ));
        let full = topo.add_edge(Edge::new(seam, seam, EdgeCurve::Ellipse(ellipse.clone())));
        let wire_a = topo.add_wire(Wire::new(vec![OrientedEdge::new(full, true)], true).unwrap());
        let face_a = topo.add_face(Face::new(wire_a, vec![], plane.clone()));

        let thirds = std::f64::consts::TAU / 3.0;
        let v0 = topo.add_vertex(brepkit_topology::vertex::Vertex::new(
            ellipse.evaluate(0.0),
            1e-7,
        ));
        let v1 = topo.add_vertex(brepkit_topology::vertex::Vertex::new(
            ellipse.evaluate(thirds),
            1e-7,
        ));
        let v2 = topo.add_vertex(brepkit_topology::vertex::Vertex::new(
            ellipse.evaluate(2.0 * thirds),
            1e-7,
        ));
        let mut oes = Vec::new();
        for (a, b) in [(v0, v1), (v1, v2), (v2, v0)] {
            let e = topo.add_edge(Edge::new(a, b, EdgeCurve::Ellipse(ellipse.clone())));
            oes.push(OrientedEdge::new(e, true));
        }
        let wire_b = topo.add_wire(Wire::new(oes, true).unwrap());
        let face_b = topo.add_face(Face::new(wire_b, vec![], plane));

        let mut face_ids = vec![face_a, face_b];
        split_arc_edges_at_collinear_vertices(&mut topo, &mut face_ids).unwrap();
        merge_duplicate_edges(&mut topo, &mut face_ids).unwrap();

        let mut ka = face_edge_keys(&topo, face_ids[0]).unwrap();
        let mut kb = face_edge_keys(&topo, face_ids[1]).unwrap();
        assert_eq!(ka.len(), 3, "full ellipse must split into 3 arcs");
        ka.sort_unstable();
        kb.sort_unstable();
        assert_eq!(ka, kb, "ellipse partitions must pair edge-for-edge");
    }

    #[test]
    fn shell_outward_orientation_inward_cube_is_rejected() {
        // A single INWARD shell (every face reversed, normals point in — the
        // "Cut leaving only a cavity" case Greptile flagged) must NOT read as
        // growth, or `perform_areas` would invert it into a solid.
        let mut topo = Topology::new();
        let solid = brepkit_topology::test_utils::make_unit_cube_manifold(&mut topo);
        let faces = brepkit_topology::explorer::solid_faces(&topo, solid).unwrap();
        for &fid in &faces {
            let reversed = topo.face(fid).unwrap().is_reversed();
            if let Ok(f) = topo.face_mut(fid) {
                f.set_reversed(!reversed);
            }
        }
        assert_eq!(
            shell_is_outward_oriented(&topo, &faces),
            Some(false),
            "an all-faces-reversed (inward) cube shell must read inward (rejected)"
        );
    }

    #[test]
    fn angle_with_ref_perpendicular() {
        let d1 = Vec3::new(1.0, 0.0, 0.0);
        let d2 = Vec3::new(0.0, 1.0, 0.0);
        let d_ref = Vec3::new(0.0, 0.0, 1.0);

        let angle = angle_with_ref(d1, d2, d_ref);
        assert!(
            (angle - std::f64::consts::FRAC_PI_2).abs() < 1e-10,
            "90° between X and Y around Z: got {angle}"
        );
    }

    #[test]
    fn angle_with_ref_opposite() {
        let d1 = Vec3::new(1.0, 0.0, 0.0);
        let d2 = Vec3::new(-1.0, 0.0, 0.0);
        let d_ref = Vec3::new(0.0, 0.0, 1.0);

        let angle = angle_with_ref(d1, d2, d_ref);
        assert!(
            (angle.abs() - std::f64::consts::PI).abs() < 1e-10,
            "180° between X and -X: got {angle}"
        );
    }

    #[test]
    fn angle_with_ref_negative() {
        let d1 = Vec3::new(0.0, 1.0, 0.0);
        let d2 = Vec3::new(1.0, 0.0, 0.0);
        let d_ref = Vec3::new(0.0, 0.0, 1.0);

        let angle = angle_with_ref(d1, d2, d_ref);
        assert!(
            (angle + std::f64::consts::FRAC_PI_2).abs() < 1e-10,
            "-90° between Y and X around Z: got {angle}"
        );
    }

    #[test]
    fn angle_with_ref_coplanar_same_direction() {
        let d1 = Vec3::new(1.0, 0.0, 0.0);
        let d2 = Vec3::new(1.0, 0.0, 0.0);
        let d_ref = Vec3::new(0.0, 0.0, 1.0);

        let angle = angle_with_ref(d1, d2, d_ref);
        assert!(angle.abs() < 1e-10, "0° between X and X: got {angle}");
    }

    #[test]
    fn open_growth_shell_aborts_assembly_instead_of_vanishing() {
        // Outer lump: a closed unit cube. Second lump: a translated cube with
        // one face REMOVED — a 5-face OPEN shell. Depending on which face is
        // omitted, the corner-fan volume signs it growth or hole; BOTH silent
        // discard paths deleted its material from a result that still read
        // watertight to every edge-pairing gate (the lite fused-foot). The
        // assembler must abort in every open >=4-face case so the boolean
        // falls back to the mesh path. Exercise each omission to cover both
        // branches.
        for omit in 0..6 {
            let mut topo = Topology::new();
            let outer = brepkit_topology::test_utils::make_unit_cube_manifold(&mut topo);
            let second = brepkit_topology::test_utils::make_unit_cube_manifold(&mut topo);
            let ids: Vec<_> = brepkit_topology::explorer::solid_faces(&topo, second).unwrap();
            let mut moved: std::collections::HashSet<brepkit_topology::vertex::VertexId> =
                std::collections::HashSet::new();
            for &fid in &ids {
                let face = topo.face(fid).unwrap();
                let wires: Vec<_> = std::iter::once(face.outer_wire())
                    .chain(face.inner_wires().iter().copied())
                    .collect();
                for wid in wires {
                    let oes: Vec<_> = topo.wire(wid).unwrap().edges().to_vec();
                    for oe in oes {
                        let e = topo.edge(oe.edge()).unwrap();
                        for vid in [e.start(), e.end()] {
                            if moved.insert(vid) {
                                let pnt = topo.vertex(vid).unwrap().point();
                                topo.vertex_mut(vid).unwrap().set_point(Point3::new(
                                    pnt.x() + 10.0,
                                    pnt.y(),
                                    pnt.z(),
                                ));
                            }
                        }
                    }
                }
            }
            let mut selected: Vec<SelectedFace> = Vec::new();
            for &fid in &brepkit_topology::explorer::solid_faces(&topo, outer).unwrap() {
                selected.push(SelectedFace {
                    face_id: fid,
                    source_face: fid,
                    reversed: false,
                });
            }
            for (i, &fid) in ids.iter().enumerate() {
                if i == omit {
                    continue;
                }
                selected.push(SelectedFace {
                    face_id: fid,
                    source_face: fid,
                    reversed: false,
                });
            }
            // An open shell whose fan volume WINS the outer selection is the
            // sanctioned-lenient open-outer case (Cut/Fuse keep "best
            // available" open results); the fail-safe covers NON-outer lumps
            // only. Skip omissions where the open group becomes the outer.
            let face_ids: Vec<_> = selected.iter().map(|sf| sf.face_id).collect();
            let shells = perform_loops(&topo, &face_ids).unwrap();
            let (growth, _) = perform_areas(&topo, &shells);
            let outer_is_open = growth
                .iter()
                .map(|g| (signed_volume_of_shell(&topo, g), g))
                .max_by(|a, b| a.0.total_cmp(&b.0))
                .is_some_and(|(_, g)| !shell_is_closed(&topo, g));
            if outer_is_open {
                continue;
            }
            let err = build_solid(&mut topo, &selected, &[]);
            assert!(
                matches!(err, Err(AlgoError::AssemblyFailed(_))),
                "omit={omit}: a 5-face open shell must abort assembly, got {err:?}"
            );
        }
    }

    /// A spline edge stored from `C(t_s)` down to `C(t_e)`, and its mate split
    /// at `C(0.7)` and `C(0.3)`: once refined, both faces' edges pair up,
    /// whether the curve runs past the edge's vertices or spans it exactly.
    #[test]
    fn a_reversed_spline_splits_where_its_mate_does() {
        use brepkit_math::nurbs::curve::NurbsCurve;
        use brepkit_math::traits::ParametricCurve;
        use brepkit_topology::edge::{Edge, EdgeCurve};
        use brepkit_topology::face::{Face, FaceSurface};
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::{OrientedEdge, Wire};

        let nc = NurbsCurve::new(
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.0, 2.0, 0.0),
                Point3::new(2.0, 0.0, 0.0),
            ],
            vec![1.0, 1.0, 1.0],
        )
        .unwrap();
        let c = |t: f64| ParametricCurve::evaluate(&nc, t);
        for (t_s, t_e) in [(0.9, 0.1), (1.0, 0.0)] {
            let curve = EdgeCurve::NurbsCurve(nc.clone());
            let plane = FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: 0.0,
            };
            let mut topo = Topology::new();
            let a0 = topo.add_vertex(Vertex::new(c(t_s), 1e-7));
            let a1 = topo.add_vertex(Vertex::new(c(t_e), 1e-7));
            let arc = topo.add_edge(Edge::new(a0, a1, curve.clone()));
            let back = topo.add_edge(Edge::new(a1, a0, EdgeCurve::Line));
            let wa = topo.add_wire(
                Wire::new(
                    vec![OrientedEdge::new(arc, true), OrientedEdge::new(back, true)],
                    true,
                )
                .unwrap(),
            );
            let fa = topo.add_face(Face::new(wa, vec![], plane.clone()));
            let vs: Vec<_> = [t_s, 0.7, 0.3, t_e]
                .iter()
                .map(|&t| topo.add_vertex(Vertex::new(c(t), 1e-7)))
                .collect();
            let mut oes: Vec<OrientedEdge> = vs
                .windows(2)
                .map(|w| {
                    OrientedEdge::new(topo.add_edge(Edge::new(w[0], w[1], curve.clone())), true)
                })
                .collect();
            oes.push(OrientedEdge::new(
                topo.add_edge(Edge::new(vs[3], vs[0], EdgeCurve::Line)),
                true,
            ));
            let wb = topo.add_wire(Wire::new(oes, true).unwrap());
            let fb = topo.add_face(Face::new(wb, vec![], plane));
            let mut face_ids = vec![fa, fb];
            split_arc_edges_at_collinear_vertices(&mut topo, &mut face_ids).unwrap();
            let mut ka = face_edge_keys(&topo, face_ids[0]).unwrap();
            let mut kb = face_edge_keys(&topo, face_ids[1]).unwrap();
            ka.sort_unstable();
            kb.sort_unstable();
            assert_eq!(ka, kb, "stored from {t_s} to {t_e}");
        }
    }

    /// Half of a closed wall over a unit circle, one unit tall: the upper
    /// half (`side` 1) or the lower, its section run from (1, 0) to (-1, 0),
    /// or the other way round when `turned`.
    fn half_wall(side: f64, turned: bool) -> brepkit_math::nurbs::surface::NurbsSurface {
        let w = std::f64::consts::FRAC_1_SQRT_2;
        let mut profile = [
            (1.0, 0.0, 1.0),
            (1.0, side, w),
            (0.0, side, 1.0),
            (-1.0, side, w),
            (-1.0, 0.0, 1.0),
        ];
        if turned {
            profile.reverse();
        }
        brepkit_math::nurbs::surface::NurbsSurface::new(
            2,
            1,
            vec![0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
            profile
                .iter()
                .map(|&(x, y, _)| vec![Point3::new(x, y, 0.0), Point3::new(x, y, 1.0)])
                .collect(),
            profile.iter().map(|&(_, _, w)| vec![w, w]).collect(),
        )
        .unwrap()
    }

    /// Two faces on the two halves of a closed wall, bounded by the same
    /// edges that no other face uses (a body closed by just the two): they
    /// enclose the volume between them and both stay, whichever way the
    /// lower half's normal runs.
    #[test]
    fn two_halves_of_a_wall_on_the_same_edges_both_stay() {
        use brepkit_topology::builder::make_polygon_wire;
        use brepkit_topology::face::Face;
        for turned in [false, true] {
            let mut topo = Topology::new();
            let corners = [(1.0, 0.0), (1.0, 1.0), (-1.0, 1.0), (-1.0, 0.0)]
                .map(|(x, z)| Point3::new(x, 0.0, z));
            let wire = make_polygon_wire(&mut topo, &corners, 1e-7).unwrap();
            let upper = topo.add_face(Face::new(
                wire,
                vec![],
                FaceSurface::Nurbs(half_wall(1.0, false)),
            ));
            let lower = topo.add_face(Face::new(
                wire,
                vec![],
                FaceSurface::Nurbs(half_wall(-1.0, turned)),
            ));
            let mut faces = vec![upper, lower];
            let mut sources = vec![None, None];
            remove_doubled_faces(&topo, &mut faces, &mut sources);
            assert_eq!(faces, vec![upper, lower], "turned: {turned}");
        }
    }
}
