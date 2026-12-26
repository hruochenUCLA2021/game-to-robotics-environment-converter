extends SceneTree
# Query Godot's own physics world. Keep the hierarchy intact, disable gameplay scripts.
func _initialize() -> void:
	call_deferred("measure")
func static_only(node:Node) -> void:
	node.set_script(null)
	if node is CollisionObject3D and not node is StaticBody3D:
		node.collision_layer = 0
	if node is AnimationPlayer:
		node.autoplay = ""
	for child in node.get_children(true):
		static_only(child)
func to_godot(v:Array) -> Vector3:
	return Vector3(v[0],v[2],-v[1])
func measure() -> void:
	var args := OS.get_cmdline_user_args()
	var scene = load(args[0]).instantiate()
	var frames:=int(args[3]) if args.size()>3 else 0
	if frames==0:
		static_only(scene)
	else:
		seed(1701)
	root.add_child(scene)
	for i in frames:
		await physics_frame
	await physics_frame
	await physics_frame
	var data = JSON.parse_string(FileAccess.get_file_as_string(args[1]))
	var state := root.world_3d.direct_space_state
	var result := []
	for q in data:
		var a := to_godot(q[0])
		var b := to_godot(q[1])
		var params := PhysicsRayQueryParameters3D.create(a,b,1)
		params.hit_back_faces = true
		params.hit_from_inside = false
		var hit := state.intersect_ray(params)
		if hit.is_empty():
			result.append([-1.0,""])
		else:
			var who:Node = hit.collider
			var source:Node = who
			if who is CollisionObject3D:
				source=who.shape_owner_get_owner(who.shape_find_owner(hit.shape))
			result.append([a.distance_to(hit.position),str(scene.get_path_to(source)) if source else ""])
	var f := FileAccess.open(args[2], FileAccess.WRITE)
	f.store_string(JSON.stringify(result,"",true,true))
	f.close()
	print("GREC_REFERENCE ",result.size())
	scene.free()
	quit()
