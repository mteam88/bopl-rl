// Include only inside rollout::tests in a disposable source copy. See README.md.
fn tesla_pair() -> RolloutWorld {
    let mut world = RolloutWorld::new();
    let mut cfg = test_config();
    cfg.player[0].abilities[0] = ABILITY_TESLA;
    world.reset(&cfg).unwrap();
    let data = data::get();
    assert_eq!(data.tesla.buffer_size, 2);
    for _ in 0..2 {
        assert!(world.spawn_tesla_node(0, data));
        world.tick += 1;
        world.append_updater_batch();
        world.register_pending_objects(data);
    }
    assert_eq!(world.tesla_nodes[1].child, Some(0));
    assert_eq!(world.tesla_nodes[0].parent, Some(1));
    world
}

#[test]
#[cfg_attr(not(bopl_game_data), ignore = "requires game submodule")]
fn tesla_ring_eviction_survives_black_hole_cleanup_until_unlink() {
    // Exercise real placement, eviction, cleanup and reuse, without interposed
    // casts or partner updates. In particular there is no black hole in play.
    let mut world = tesla_pair();
    let data = data::get();
    assert!(world.black_holes.is_empty());
    assert!(world.spawn_tesla_node(0, data));
    let old = world.tesla_nodes[0].entity.unwrap();
    let wall = world.tesla_nodes[0].platform_index;
    assert!(!world.tesla_nodes[0].active);
    assert!(fix_destroyed(&world.entities, Some(old)));
    assert_eq!(world.platform_dynamics[wall].attached_children, 3);
    let before = world.entities[old].flags;
    world.black_holes_tick(data, DT);
    let after = world.entities[old].flags;
    world.remove_destroyed_colliders();
    let physics = world.entities[old].flags;
    world.tesla_nodes_destroyed_drain();
    world.destroy_marked_objects();
    let child = world.tesla_nodes[1].child;
    let attached = world.platform_dynamics[wall].attached_children;
    assert_eq!(world.tesla_nodes[1].parent, Some(2));
    assert_eq!(world.tesla_nodes[2].child, Some(1));
    world.tick += 1;
    world.append_updater_batch();
    world.register_pending_objects(data);
    // Reuse the old storage for a different owner, who cannot be a partner.
    assert!(world.spawn_tesla_node(1, data));
    assert_eq!(world.tesla_nodes.len(), 3);
    assert_eq!(world.tesla_nodes[0].owner, 1);
    assert_eq!(world.tesla_nodes[0].parent, None);
    let cross_link = world.tesla_nodes[1].child;
    eprintln!(
        "eviction flags before={before:#x}, after={after:#x}, physics={physics:#x}; attached={attached}, child={child:?}, after reuse={cross_link:?}"
    );
    assert_eq!((child, cross_link), (None, None));
    assert_eq!(after, before);
    assert_eq!(physics, E_REMOVED | E_FIX_DESTROYED);
    assert_eq!(attached, 2);
    assert_eq!(world.entities[old].flags, E_REMOVED);
}

#[test]
#[cfg_attr(not(bopl_game_data), ignore = "requires game submodule")]
fn tesla_ring_eviction_via_step() {
    let mut world = RolloutWorld::new();
    let mut cfg = test_config();
    cfg.map = 76;
    cfg.seed = 1756316966;
    cfg.stocks = 0;
    cfg.max_episode_ticks = 10800;
    cfg.player[0].abilities = [25, 27, 10];
    cfg.player[1].abilities = [23, 6, 24];
    cfg.player[1].team = 1;
    world.reset(&cfg).unwrap();
    let mut actions = [CAction::default(); 2];
    for t in 0..300 {
        actions[1].buttons = if t % 4 == 0 { 2 } else { 0 };
        world.step(&actions, 1).unwrap();
        if world.tesla_nodes.len() == 3 {
            let n = &world.tesla_nodes;
            eprintln!(
                "map=76, step {}, ring {:?}",
                t + 1,
                n.iter()
                    .map(|p| (p.active, p.connected, p.parent, p.child, p.line_entity))
                    .collect::<Vec<_>>()
            );
            assert!(!n[0].active);
            assert_eq!(n[1].child, None);
            assert_eq!(n[1].parent, Some(2));
            assert_eq!(n[2].child, Some(1));
            assert_eq!(
                world.platform_dynamics[n[1].platform_index].attached_children,
                2
            );
            return;
        }
    }
    panic!("third cast did not occur");
}

fn tesla_line_members(world: &RolloutWorld, owner: u32) -> (usize, usize, usize, usize) {
    let batch = world.updater_batch.iter().filter(|e| e.1 == owner);
    let list = world.updater_list.iter().filter(|e| e.2 == owner);
    (
        batch.clone().count(),
        batch.filter(|e| e.2).count(),
        list.clone().count(),
        list.filter(|e| e.3).count(),
    )
}

fn tesla_advance(world: &mut RolloutWorld) {
    world.tick += 1;
    world.append_updater_batch();
    world.register_pending_objects(data::get());
}

#[test]
#[cfg_attr(not(bopl_game_data), ignore = "requires game submodule")]
fn tesla_cancel_marks_only_owned_updaters() {
    let data = data::get();
    for registered in [false, true] {
        for deferred in [false, true] {
            let mut world = tesla_pair();
            world.tesla_nodes_tick(data, DT);
            let owner = world.tesla_nodes[1].line_hierarchy_base;
            let sentinel = world.register_prefab(data.prefab("Chain_Lightning"));
            assert_ne!(sentinel, owner);
            if registered {
                tesla_advance(&mut world);
            }
            let entity = world.tesla_nodes[1].line_entity;
            assert_eq!(entity.is_some(), registered);
            let live = if registered {
                (0, 0, 6, 0)
            } else {
                (6, 0, 0, 0)
            };
            let dead = if registered {
                (0, 0, 6, 6)
            } else {
                (6, 6, 0, 0)
            };
            assert_eq!(tesla_line_members(&world, owner), live);
            // A default endpoint base is not an owner. Force alias with a
            // known-live sentinel so unconditional destroy_fix is observable.
            world.tesla_nodes[0].line_hierarchy_base = sentinel;
            world.remove_tesla_node(0, deferred);
            assert_eq!(
                tesla_line_members(&world, owner),
                if deferred { live } else { dead },
                "before close {registered}/{deferred}"
            );
            if deferred {
                assert!(world.tesla_nodes[1].connected);
            }
            world.tesla_nodes_destroyed_drain();
            assert!(!world.tesla_nodes[1].connected);
            assert_eq!(
                tesla_line_members(&world, owner),
                dead,
                "after callback {registered}/{deferred}"
            );
            assert_eq!(tesla_line_members(&world, sentinel), live);
            if let Some(e) = entity {
                assert!(fix_destroyed(&world.entities, Some(e)));
            }
            world.destroy_marked_objects();
            if let Some(e) = entity {
                assert!(!fix_destroyed(&world.entities, Some(e)));
            }
            tesla_advance(&mut world);
            world.remove_destroyed_updatables();
            assert_eq!(tesla_line_members(&world, owner), (0, 0, 0, 0));
            assert_eq!(tesla_line_members(&world, sentinel), (0, 0, 6, 0));
            assert!(world.tesla_nodes[1].line_entity.is_none());
        }
    }
}

#[test]
#[cfg_attr(not(bopl_game_data), ignore = "requires game submodule")]
fn tesla_missing_child_removes_line_not_orb() {
    let data = data::get();
    for phase in 0..3 {
        let mut world = tesla_pair();
        world.connect_tesla_node(1, 0, data);
        let owner = world.tesla_nodes[1].line_hierarchy_base;
        // 0: still in batch at UpdateSim (synthetic). 1: null before
        // next Init. 2: line already initialized before the child is lost.
        if phase == 2 {
            tesla_advance(&mut world);
        }
        world.tesla_node_unlink(0);
        if phase == 1 {
            tesla_advance(&mut world);
        }
        let entity = world.tesla_nodes[1].line_entity;
        assert_eq!(
            entity.is_some(),
            phase != 0,
            "Init skipped before UpdateSim, phase {phase}"
        );
        let left = world.tesla_nodes[1].orb_enter_left;
        assert!(left > 0);
        world.tesla_nodes_tick(data, DT);
        let n = &world.tesla_nodes[1];
        assert!(n.connected && n.child.is_none() && n.line_entity.is_none());
        assert_eq!(n.orb_enter_left, left - 1);
        if let Some(e) = entity {
            assert_ne!(world.entities[e].flags & E_DESTROYED, 0);
        }
        assert_eq!(
            tesla_line_members(&world, owner),
            if phase == 0 {
                (6, 6, 0, 0)
            } else {
                (0, 0, 6, 6)
            }
        );
        world.destroy_marked_objects();
        for _ in 1..left {
            tesla_advance(&mut world);
            world.tesla_nodes_tick(data, DT);
        }
        let n = &world.tesla_nodes[1];
        assert!(n.connected && n.lethal && n.line_entity.is_none());
        assert_eq!(tesla_line_members(&world, owner), (0, 0, 0, 0));
    }
}

#[test]
#[cfg_attr(not(bopl_game_data), ignore = "requires game submodule")]
fn tesla_late_casualty_rebuilds_composite_during_next_purge() {
    let mut world = tesla_pair();
    let data = data::get();
    let old = world.tesla_nodes[0].entity.unwrap();
    let wall = world.tesla_nodes[0].platform_index;
    // As for HoleTarget::Node during OnCollide, after this pass's physics purge.
    world.remove_tesla_node(0, true);
    world.tesla_nodes_destroyed_drain();
    world.destroy_marked_objects();
    assert_eq!(world.entities[old].flags, E_DESTROYED | E_COMPOSITE);
    assert_eq!(world.platform_dynamics[wall].attached_children, 2);
    tesla_advance(&mut world);
    world.black_holes_tick(data, DT);
    world.remove_destroyed_colliders();
    assert_eq!(world.entities[old].flags, E_REMOVED);
    assert_eq!(world.platform_dynamics[wall].attached_children, 1);
}
