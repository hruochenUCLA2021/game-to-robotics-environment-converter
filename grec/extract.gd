extends SceneTree

# Run with a trusted imported project. A detached snapshot skips _ready and game logic.
var nodes: Array = []
var colliders: Array = []
var visuals: Array = []
var warnings: Array = []
var meshes: Dictionary = {}
var instances: Dictionary = {}
var generated: Array = []
var output: String
var data: FileAccess
var scene: Node

func v3(v: Vector3) -> Array:
	return [v.x, v.y, v.z]

func pose(t: Transform3D) -> Array:
	return [v3(t.basis.x), v3(t.basis.y), v3(t.basis.z), v3(t.origin)]

func packed(a: PackedByteArray) -> Array:
	var start := data.get_position()
	data.store_buffer(a)
	return [start,a.size()]

func shape_info(s: Shape3D) -> Dictionary:
	var rec := {"kind":s.get_class(),"resource":s.resource_path,"margin":s.margin}
	if s is BoxShape3D:
		rec.size = v3(s.size)
	elif s is SphereShape3D:
		rec.radius = s.radius
	elif s is CapsuleShape3D or s is CylinderShape3D:
		rec.height = s.height
		rec.radius = s.radius
	elif s is ConvexPolygonShape3D:
		rec.points = packed(s.points.to_byte_array())
	elif s is ConcavePolygonShape3D:
		rec.points = packed(s.get_faces().to_byte_array())
	elif s is HeightMapShape3D:
		rec.width = s.map_width
		rec.depth = s.map_depth
		rec.samples = packed(s.map_data.to_byte_array())
	elif s is WorldBoundaryShape3D:
		rec.normal = v3(s.plane.normal)
		rec.distance = s.plane.d
	return rec

func mesh_id(m:Mesh) -> String:
	if instances.has(m.get_instance_id()):
		return instances[m.get_instance_id()]
	var id := str(meshes.size())
	instances[m.get_instance_id()] = id
	var parts := []
	for j in m.get_surface_count():
		if m is ArrayMesh and m.surface_get_primitive_type(j) != Mesh.PRIMITIVE_TRIANGLES:
			warnings.append([m.resource_path, "non-triangle surface", j])
			continue
		var a := m.surface_get_arrays(j)
		if a.is_empty() or a[Mesh.ARRAY_VERTEX] == null:
			warnings.append([m.resource_path, "empty surface", j])
			continue
		var part := {"v":packed(a[Mesh.ARRAY_VERTEX].to_byte_array()),"surface":j}
		if a[Mesh.ARRAY_INDEX] != null:
			part.f = packed(a[Mesh.ARRAY_INDEX].to_byte_array())
		if a[Mesh.ARRAY_TEX_UV] != null:
			part.uv = packed(a[Mesh.ARRAY_TEX_UV].to_byte_array())
		var mat = m.surface_get_material(j)
		if mat:
			part.material = mat.resource_path
			if mat is BaseMaterial3D:
				var c:Color = mat.albedo_color
				part.rgba = [c.r,c.g,c.b,c.a]
				if mat.albedo_texture:
					part.texture = mat.albedo_texture.resource_path
		parts.append(part)
	meshes[id] = {"resource":m.resource_path,"surfaces":parts}
	return id

func primitive(m:Mesh) -> Dictionary:
	if m is BoxMesh:
		return {"kind":"BoxShape3D","size":v3(m.size)}
	if m is CylinderMesh and is_equal_approx(m.top_radius,m.bottom_radius):
		return {"kind":"CylinderShape3D","radius":m.top_radius,"height":m.height}
	if m is SphereMesh and is_equal_approx(m.height,2*m.radius) and not m.is_hemisphere:
		return {"kind":"SphereShape3D","radius":m.radius}
	return {}

func visit(n:Node, parent_pose:Transform3D, shown:bool) -> void:
	var t := parent_pose
	var path := str(scene.get_path_to(n))
	if n is Node3D:
		t = n.transform if n.top_level else parent_pose * n.transform
		shown = shown and n.visible
	else:
		t = Transform3D.IDENTITY
	var item := {"path":path,"type":n.get_class(),"transform":pose(t),"visible":shown}
	if not n.scene_file_path.is_empty():
		item.scene = n.scene_file_path
	if n.get_script():
		item.script = n.get_script().resource_path
	nodes.append(item)
	if n is CollisionShape3D:
		var body = n.get_parent()
		if not n.shape or not body is CollisionObject3D:
			warnings.append([path,"missing shape or body"])
		else:
			var c := shape_info(n.shape)
			c.merge({"path":path,"transform":pose(t),"body":body.get_class(),"layer":body.collision_layer,"mask":body.collision_mask,"disabled":n.disabled})
			if body is StaticBody3D and body.physics_material_override:
				c.friction = body.physics_material_override.friction
				c.bounce = body.physics_material_override.bounce
			colliders.append(c)
	elif n is CSGBox3D and not n.get_parent() is CSGShape3D and n.get_child_count()==0:
		# An isolated box has a closed form. Do not expand boolean operations as separate walls.
		var bm := BoxMesh.new()
		bm.size = n.size
		bm.material = n.material
		generated.append(bm)
		visuals.append({"path":path,"transform":pose(t),"visible":shown,"mesh":mesh_id(bm),"primitive":primitive(bm)})
		if n.use_collision:
			colliders.append({"path":path,"transform":pose(t),"kind":"BoxShape3D","size":v3(n.size),"body":"StaticBody3D","layer":n.collision_layer,"mask":n.collision_mask,"disabled":false})
		else:
			warnings.append([path,"visual CSG box without authored collision"])
	elif n is MeshInstance3D and n.mesh:
		visuals.append({"path":path,"transform":pose(t),"visible":shown,"mesh":mesh_id(n.mesh),"primitive":primitive(n.mesh)})
	elif n is MultiMeshInstance3D and n.multimesh and n.multimesh.mesh:
		var multi: MultiMesh = n.multimesh
		var count := multi.instance_count if multi.visible_instance_count < 0 else multi.visible_instance_count
		if multi.transform_format == MultiMesh.TRANSFORM_3D:
			for j in count:
				visuals.append({"path":path+"#"+str(j),"transform":pose(t*multi.get_instance_transform(j)),"visible":shown,"mesh":mesh_id(multi.mesh)})
	elif n is CollisionPolygon3D:
		var body = n.get_parent()
		if not body is CollisionObject3D or n.depth<=0 or n.polygon.size()<3:
			warnings.append([path,"invalid collision polygon"])
		else:
			var pieces:=Geometry2D.decompose_polygon_in_convex(n.polygon)
			if pieces.is_empty():
				warnings.append([path,"polygon decomposition failed"])
			for polygon in pieces:
				var points:=PackedVector3Array()
				for v in polygon:
					points.append(Vector3(v.x,v.y,-0.5*n.depth))
					points.append(Vector3(v.x,v.y,0.5*n.depth))
				colliders.append({"path":path,"transform":pose(t),"kind":"ConvexPolygonShape3D","original":"CollisionPolygon3D","points":packed(points.to_byte_array()),"body":body.get_class(),"layer":body.collision_layer,"mask":body.collision_mask,"disabled":n.disabled})
	elif n is CSGShape3D:
		# Child CSG operands contribute to a single root. Do not export subtraction
		# nodes as solids. Runtime baking requires a completed process frame.
		if n.is_inside_tree():
			if n.is_root_shape():
				var baked: ArrayMesh = n.bake_static_mesh()
				if baked and baked.get_surface_count()>0:
					generated.append(baked)
					visuals.append({"path":path,"transform":pose(t),"visible":shown,"mesh":mesh_id(baked),"primitive":{}})
					if n.use_collision:
						var shape:ConcavePolygonShape3D=n.bake_collision_shape()
						if shape and shape.get_faces().size()>0:
							var field:=shape_info(shape)
							field.merge({"path":path,"transform":pose(t),"original":"CSGShape3D","body":"StaticBody3D","layer":n.collision_layer,"mask":n.collision_mask,"disabled":false})
							colliders.append(field)
						else:
							warnings.append([path,"empty baked collision"])
				else:
					warnings.append([path,"empty baked CSG mesh"])
		elif not n.get_parent() is CSGShape3D:
			warnings.append([path,"CSG boolean tree requires runtime baking",n.get_class()])
	elif n is GridMap or n.get_class()=="Terrain3D":
		warnings.append([path,"requires separate geometry adapter",n.get_class()])
	for child in n.get_children(true):
		visit(child,t,shown)

func _initialize() -> void:
	call_deferred("capture")

func capture() -> void:
	var args := OS.get_cmdline_user_args()
	if args.size() < 2:
		push_error("usage: -- res://scene.tscn /absolute/out [run_frames]")
		quit(2)
		return
	output = args[1]
	DirAccess.make_dir_recursive_absolute(output)
	var src = load(args[0])
	if not src is PackedScene:
		push_error("Unable to load scene")
		quit(3)
		return
	scene = src.instantiate()
	var frames := int(args[2]) if args.size()>2 else 0
	if frames > 0:
		seed(1701)
		root.add_child(scene)
		for i in frames:
			await physics_frame
		await process_frame
	data = FileAccess.open(output+"/buffers.bin",FileAccess.WRITE)
	if not data:
		quit(4)
		return
	visit(scene,Transform3D.IDENTITY,true)
	data.close()
	var doc := {"schema":"grec.scene/1","engine":Engine.get_version_info().string,"source":args[0],"frames":frames,"seed":1701 if frames>0 else null,"nodes":nodes,"colliders":colliders,"visuals":visuals,"meshes":meshes,"warnings":warnings}
	var f := FileAccess.open(output+"/scene.json",FileAccess.WRITE)
	f.store_string(JSON.stringify(doc,"",true,true))
	f.close()
	print("GREC_SNAPSHOT ",nodes.size()," nodes ",colliders.size()," shapes ",visuals.size()," visual instances ",meshes.size()," meshes")
	scene.free()
	quit()
