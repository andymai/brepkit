//! A part with B-spline walls whose volume integrals settle only at their
//! samples' noise: each settles, but a face's boundary integral then asks for
//! them without end. The volume must come back promptly, by another way where
//! that face's integral runs past its budget.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::sync::mpsc;
use std::time::Duration;

#[test]
fn a_spline_walled_part_measures_promptly() {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let text = include_str!("data/spline_wall_volume_settles.step");
        let mut topo = brepkit_topology::Topology::new();
        let solids = brepkit_io::step::read_step(text, &mut topo).unwrap();
        assert_eq!(solids.len(), 1);
        let v = brepkit_operations::measure::solid_volume(&topo, solids[0], 0.001).unwrap();
        tx.send(v).unwrap();
    });
    // It takes seconds, and a minute or more with coverage counters on a slow
    // machine.
    let counted = std::env::var_os("LLVM_PROFILE_FILE").is_some();
    let limit = Duration::from_secs(if counted { 300 } else { 60 });
    let v = rx
        .recv_timeout(limit)
        .expect("the volume did not come back in time");
    assert!((v - 149_078.878_8).abs() <= 1e-6 * v, "volume {v}");
}
