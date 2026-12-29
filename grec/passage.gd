extends SceneTree
# Sample a static level in its own engine. Use only imported, trusted projects.

func _initialize() -> void:
	call_deferred("measure")

func static_only(node: Node) -> void:
	node.set_script(null)
	if node is AnimationPlayer:
		node.autoplay = ""
		node.stop(true)
	if node is CollisionObject3D and (not node is StaticBody3D or node is AnimatableBody3D):
		node.collision_layer = 0
		node.collision_mask = 0
	for child in node.get_children(true):
		static_only(child)

func blocker(level: Node, hit: Dictionary) -> String:
	var who = hit.collider
	if not who is Node:
		return ""
	var source: Node = who
	if who is CollisionObject3D and hit.shape >= 0:
		var owner_node = who.shape_owner_get_owner(who.shape_find_owner(hit.shape))
		if owner_node is Node:
			source = owner_node
	return str(level.get_path_to(source))

func measure() -> void:
	var args = OS.get_cmdline_user_args()
	var data = JSON.parse_string(FileAccess.get_file_as_string(args[0]))
	var scene = load(data.scene)
	if scene == null:
		quit(3)
		return
	var level = scene.instantiate()
	static_only(level)
	root.add_child(level)
	if args.size() > 2 and not preload("wall_filter.gd").apply_to(level, args[2]):
		quit(5)
		return
	for frame in 5:
		await physics_frame
	var state = root.world_3d.direct_space_state
	var ray = PhysicsRayQueryParameters3D.new()
	ray.hit_back_faces = true
	ray.collide_with_areas = false
	ray.collision_mask = int(data.layer)
	var sphere = PhysicsShapeQueryParameters3D.new()
	sphere.shape = SphereShape3D.new()
	sphere.shape.radius = data.radius_m
	sphere.collision_mask = int(data.layer)
	sphere.collide_with_areas = false
	var rows = []
	for q in data.stations:
		var center = Vector3(q[0], q[2], -q[1])
		var side = Vector3(q[3], 0, -q[4])
		sphere.transform = Transform3D(Basis.IDENTITY, center + Vector3.UP * data.center_m)
		var hits = state.intersect_shape(sphere, 1)
		var row = [not hits.is_empty(), blocker(level, hits[0]) if hits else ""]
		for offset in data.offsets_m:
			ray.from = center + side * offset + Vector3.UP * data.half_ray_m
			ray.to = center + side * offset - Vector3.UP * data.half_ray_m
			var hit = state.intersect_ray(ray)
			row.append(null if hit.is_empty() else hit.position.y - q[2])
		rows.append(row)
	var file = FileAccess.open(args[1], FileAccess.WRITE)
	if not file:
		quit(4)
		return
	file.store_string(JSON.stringify({"version": Engine.get_version_info().string,
		"physics": ProjectSettings.get_setting("physics/3d/physics_engine"), "rows": rows}, "", true, true))
	file.close()
	level.free()
	quit(0)
