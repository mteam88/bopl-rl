// Include only inside rollout::tests in a disposable source copy. See README.md.
#[test]
#[cfg_attr(
    not(bopl_game_data),
    ignore = "needs game-derived data from the game/ submodule"
)]
fn tesla_connected_endpoint_does_not_register_a_phantom_line() {
    let mut world = RolloutWorld::new();
    world.reset(&test_config()).unwrap();
    let data = data::get();
    // Minimal post-eviction graph: the middle node still references its retired child.
    // It never created a line of its own. No attempt to reconstruct earlier gameplay.
    world.tesla_nodes = vec![
        SpawnedTeslaNode {
            parent: Some(1),
            ..SpawnedTeslaNode::default()
        },
        SpawnedTeslaNode {
            active: true,
            child: Some(0),
            parent: Some(2),
            ..SpawnedTeslaNode::default()
        },
        SpawnedTeslaNode {
            active: true,
            child: Some(1),
            ..SpawnedTeslaNode::default()
        },
    ];
    world.connect_tesla_node(2, 1, data);
    world.tick += 1;
    // Drive real registration rather than a copy of the predicate. Before the fix
    // this should panic in register_tesla_line, even though node 2 has a valid prefab.
    world.register_pending_objects(data);
    assert!(world.tesla_nodes[1].line_entity.is_none());
    let line = world.tesla_nodes[2]
        .line_entity
        .expect("actual line registered");
    let count = world.entities.len();
    world.tick += 1;
    world.register_pending_objects(data);
    assert_eq!(world.tesla_nodes[2].line_entity, Some(line));
    assert_eq!(world.entities.len(), count);
}

#[test]
#[cfg_attr(
    not(bopl_game_data),
    ignore = "needs game-derived data from the game/ submodule"
)]
fn tesla_cancelled_line_cannot_resurrect_as_endpoint() {
    let mut world = RolloutWorld::new();
    world.reset(&test_config()).unwrap();
    let data = data::get();
    world.tesla_nodes = vec![
        SpawnedTeslaNode {
            active: true,
            ..Default::default()
        };
        3
    ];
    world.tesla_nodes[1].child = Some(0);
    world.tesla_nodes[0].parent = Some(1);
    world.connect_tesla_node(1, 0, data);
    world.register_pending_objects(data);
    assert!(
        world.tesla_nodes[1].line_entity.is_none(),
        "registered on creation tick"
    );
    world.disconnect_tesla_node(1, false);
    // The cancelled line left valid numerical extents. A guard on zero extents is insufficient.
    world.tesla_nodes[2].child = Some(1);
    world.tesla_nodes[1].parent = Some(2);
    world.connect_tesla_node(2, 1, data);
    world.tick += 1;
    world.register_pending_objects(data);
    assert!(
        world.tesla_nodes[1].line_entity.is_none(),
        "cancelled line reappeared"
    );
    assert!(world.tesla_nodes[2].line_entity.is_some());
    world.disconnect_tesla_node(2, false);
    world.connect_tesla_node(1, 0, data);
    world.tick += 1;
    world.register_pending_objects(data);
    assert!(
        world.tesla_nodes[1].line_entity.is_some(),
        "fresh reconnect failed"
    );
    assert!(world.tesla_nodes[2].line_entity.is_none());
}

#[test]
#[cfg_attr(
    not(bopl_game_data),
    ignore = "needs game-derived data from the game/ submodule"
)]
fn tesla_reused_slot_cannot_inherit_line_ownership() {
    let mut world = RolloutWorld::new();
    world.reset(&test_config()).unwrap();
    let data = data::get();
    world.tesla_nodes = vec![
        SpawnedTeslaNode {
            active: true,
            ..Default::default()
        };
        2
    ];
    world.tesla_nodes[0].child = Some(1);
    world.connect_tesla_node(0, 1, data);
    // Model a freed slot with a stale schedule. Exercise the actual pool replacement.
    world.tesla_nodes[0].active = false;
    world.tesla_nodes[1].connected = false;
    world.tesla_nodes[1].ability_slot = world.players[0].active_slot;
    world.tesla_nodes[1].ability_generation =
        world.players[0].ability_generation[world.players[0].active_slot];
    assert!(world.spawn_tesla_node(0, data));
    assert_eq!(world.tesla_nodes.len(), 2);
    assert_eq!(world.tesla_nodes[0].child, Some(1));
    assert!(world.tesla_nodes[0].entity.is_some());
    world.tesla_nodes.push(SpawnedTeslaNode {
        active: true,
        child: Some(0),
        ..Default::default()
    });
    world.tesla_nodes[0].parent = Some(2);
    world.connect_tesla_node(2, 0, data);
    world.tick += 1;
    world.register_pending_objects(data);
    assert!(world.tesla_nodes[0].line_entity.is_none());
    assert!(world.tesla_nodes[2].line_entity.is_some());
}
