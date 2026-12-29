extends SceneTree
# Query Godot's own physics world. Keep the hierarchy intact, disable gameplay scripts.
func _initialize() -> void:
	call_deferred("measure")
func static_only(node:Node, freeze:String) -> void:
	node.set_script(null)
	if node is RigidBody3D and node.get_class()=="RigidBody3D" and freeze in ["rigid","both"]:
		node.freeze=true
	elif node is CollisionObject3D and not node is StaticBody3D:
		node.collision_layer = 0
	# AnimatableBody3D inherits StaticBody3D. Only a frozen lift belongs to this snapshot.
	elif node is AnimatableBody3D and freeze not in ["animatable","both"]:
		node.collision_layer=0
	if node is AnimationPlayer:
		node.autoplay = ""
		if node.is_inside_tree():
			node.stop(true)
	for child in node.get_children(true):
		static_only(child,freeze)
func to_godot(v:Array) -> Vector3:
	return Vector3(v[0],v[2],-v[1])
func first_hit(state:PhysicsDirectSpaceState3D, params:PhysicsRayQueryParameters3D, scene:Node) -> Array:
	var hit := state.intersect_ray(params)
	if hit.is_empty():
		return [-1.0,""]
	var who:Node = hit.collider
	var source:Node = who
	if who is CollisionObject3D:
		source=who.shape_owner_get_owner(who.shape_find_owner(hit.shape))
	return [params.from.distance_to(hit.position),str(scene.get_path_to(source)) if source else ""]

func save_hits(path:String, hits:Array) -> void:
	var f := FileAccess.open(path, FileAccess.WRITE)
	if not f:
		push_error("Could not save native ray query")
		quit(3)
		return
	f.store_string(JSON.stringify(hits,"",true,true))
	f.close()

func measure() -> void:
	var args := OS.get_cmdline_user_args()
	var scene = load(args[0]).instantiate()
	var frames:=int(args[3]) if args.size()>3 else 0
	var freeze:=args[5] if args.size()>5 else ""
	var also_inside:=args.size()>4 and args[4] not in ["","-"]
	if frames==0:
		static_only(scene,freeze)
	else:
		seed(1701)
	root.add_child(scene)
	for i in frames:
		await physics_frame
	if frames>0 and freeze not in ["", "-"]:
		await process_frame
		static_only(scene,freeze)
	if args.size() > 6 and not preload("wall_filter.gd").apply_to(scene, args[6]):
		quit(5)
		return
	await physics_frame
	await physics_frame
	var data = JSON.parse_string(FileAccess.get_file_as_string(args[1]))
	var state := root.world_3d.direct_space_state
	var result := []
	var inside := []
	for q in data:
		var a := to_godot(q[0])
		var b := to_godot(q[1])
		var layer := int(q[2]) if q.size() > 2 else 1
		var params := PhysicsRayQueryParameters3D.create(a,b,layer)
		params.hit_back_faces = true
		params.hit_from_inside = false
		result.append(first_hit(state,params,scene))
		if also_inside:
			params.hit_from_inside = true
			inside.append(first_hit(state,params,scene))
	save_hits(args[2],result)
	if also_inside:
		save_hits(args[4],inside)
	print("GREC_REFERENCE ",result.size())
	scene.free()
	quit()
