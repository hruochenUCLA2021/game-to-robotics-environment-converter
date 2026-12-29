extends SceneTree

# Run with a trusted imported project. A detached snapshot skips _ready and game logic.
var nodes: Array = []
var colliders: Array = []
var visuals: Array = []
var warnings: Array = []
var meshes: Dictionary = {}
var instances: Dictionary = {}
var generated: Array = []
var capture_images := false
var stage_csg := false
var path_captures := []
var csg:=preload("csg.gd").new()
var saved_images: Dictionary = {}
var image_keys: Dictionary = {}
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
		rec.backface_collision = s.backface_collision
	elif s is HeightMapShape3D:
		rec.width = s.map_width
		rec.depth = s.map_depth
		rec.samples = packed(s.map_data.to_byte_array())
	elif s is WorldBoundaryShape3D:
		rec.normal = v3(s.plane.normal)
		rec.distance = s.plane.d
	return rec

func albedo_uri(texture:Texture2D) -> String:
	var uri := texture.resource_path
	if not capture_images or not texture is ImageTexture:
		return uri
	if not uri.contains("::") and not uri.is_empty():
		return uri
	if image_keys.has(texture.get_instance_id()):
		return image_keys[texture.get_instance_id()]
	var relative := "albedo_" + str(image_keys.size()) + ".png"
	if uri.is_empty():
		uri = "embedded://" + relative
	image_keys[texture.get_instance_id()] = uri
	if saved_images.has(uri):
		return uri
	var image := texture.get_image()
	if image and not image.is_empty():
		if image.is_compressed() and image.decompress()!=OK:
			return uri
		if image.save_png(output.path_join(relative)) == OK:
			saved_images[uri] = relative
	return uri

func material_info(mat:Material) -> Dictionary:
	if not mat:
		return {}
	var info := {"material":mat.resource_path, "material_type":mat.get_class()}
	if mat is BaseMaterial3D:
		var c:Color = mat.albedo_color
		info.rgba = [c.r,c.g,c.b,c.a]
		# BaseMaterial3D uses a source_color parameter. Preserve its UI value
		# and the scene-linear factor for physically based USD materials.
		var linear_color := c.srgb_to_linear()
		info.linear_rgba = [linear_color.r,linear_color.g,linear_color.b,c.a]
		if mat.albedo_texture:
			info.texture = albedo_uri(mat.albedo_texture)
	elif mat is ShaderMaterial and mat.shader:
		info.shader = mat.shader.resource_path
	return info

func active_overrides(n:GeometryInstance3D, mesh:Mesh) -> Dictionary:
	var changed := {}
	for j in mesh.get_surface_count():
		var mat:Material = n.material_override
		if n is MeshInstance3D:
			mat = n.get_active_material(j)
		if mat and mat != mesh.surface_get_material(j):
			changed[str(j)] = material_info(mat)
	return changed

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
		part.merge(material_info(m.surface_get_material(j)))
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

func visit_grid(grid:GridMap, path:String, t:Transform3D, shown:bool, item:Dictionary) -> void:
	var library := grid.mesh_library
	var cells := grid.get_used_cells()
	cells.sort()
	item.used_cells = cells.size()
	if not library:
		warnings.append([path, "missing MeshLibrary", cells.size()])
		return
	item.mesh_library = library.resource_path
	var entries := {}
	var available := library.get_item_list()
	for cell in cells:
		var id := grid.get_cell_item(cell)
		var key := path + "/@cell[%d,%d,%d]" % [cell.x,cell.y,cell.z]
		if not entries.has(id):
			if not available.has(id):
				warnings.append([key,"missing MeshLibrary item",id])
				continue
			var entry := {"shapes":[], "name":library.get_item_name(id)}
			var mesh := library.get_item_mesh(id)
			if mesh:
				entry.mesh = mesh_id(mesh)
				entry.primitive = primitive(mesh)
				entry.visual_transform = library.get_item_mesh_transform(id)
			# Item colliders have independent local poses. Cache the packed
			# shape data once even if a library tile appears thousands of times.
			var pairs := library.get_item_shapes(id)
			for i in range(0,pairs.size(),2):
				if i+1 >= pairs.size() or not pairs[i] is Shape3D or not pairs[i+1] is Transform3D:
					warnings.append([key,"bad MeshLibrary shape pair",id,i])
					continue
				entry.shapes.append([shape_info(pairs[i]),pairs[i+1],i >> 1])
			entries[id] = entry
		var tile:Dictionary = entries[id]
		var basis := grid.get_cell_item_basis(cell).scaled(Vector3.ONE*grid.cell_scale)
		var world := t * Transform3D(basis,grid.map_to_local(cell))
		var source := {"original":"GridMap","grid":path,"cell":[cell.x,cell.y,cell.z],"item":id,"item_name":tile.name}
		if tile.has("mesh"):
			var visual := source.duplicate()
			visual.merge({"path":key,"transform":pose(world*tile.visual_transform),"visible":shown,"mesh":tile.mesh,"primitive":tile.primitive})
			visuals.append(visual)
		for part in tile.shapes:
			var c:Dictionary = part[0].duplicate()
			c.merge(source)
			c.merge({"path":key+"/shape%d"%part[2],"transform":pose(world*part[1]),"body":"StaticBody3D","layer":grid.collision_layer,"mask":grid.collision_mask,"disabled":false})
			if grid.physics_material:
				c.friction = grid.physics_material.friction
				c.bounce = grid.physics_material.bounce
			colliders.append(c)

func visit(n:Node, parent_pose:Transform3D, shown:bool) -> void:
	var t := parent_pose
	var path := str(scene.get_path_to(n))
	if n is Node3D:
		t = n.transform if n.top_level else parent_pose * n.transform
		shown = shown and n.visible
	else:
		t = Transform3D.IDENTITY
	var item := {"path":path,"type":n.get_class(),"transform":pose(t),"visible":shown}
	var groups := []
	for g in n.get_groups():
		if not str(g).begins_with("_"):
			groups.append(str(g))
	if groups.size():
		groups.sort()
		item.groups = groups
	if n is Area3D:
		item.monitoring = n.monitoring
		item.monitorable = n.monitorable
		item.connections = []
		for event in ["body_entered","body_exited","body_shape_entered","body_shape_exited","area_entered","area_exited","area_shape_entered","area_shape_exited"]:
			for wire in n.get_signal_connection_list(event):
				var call_target = wire.callable.get_object()
				if call_target is Node and (call_target == scene or scene.is_ancestor_of(call_target)):
					item.connections.append({"signal":event,"target":str(scene.get_path_to(call_target)),"method":str(wire.callable.get_method())})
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
			if (body is StaticBody3D or body is RigidBody3D) and body.physics_material_override:
				c.friction = body.physics_material_override.friction
				c.bounce = body.physics_material_override.bounce
			colliders.append(c)
	elif n is CSGBox3D and not stage_csg and not n.get_parent() is CSGShape3D and n.get_child_count()==0:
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
		var visual := {"path":path,"transform":pose(t),"visible":shown,"mesh":mesh_id(n.mesh),"primitive":primitive(n.mesh)}
		var overrides:=active_overrides(n,n.mesh)
		if not overrides.is_empty():
			visual.surface_materials = overrides
		visuals.append(visual)
	elif n is MultiMeshInstance3D and n.multimesh and n.multimesh.mesh:
		var multi: MultiMesh = n.multimesh
		var count := multi.instance_count if multi.visible_instance_count < 0 else multi.visible_instance_count
		if multi.transform_format == MultiMesh.TRANSFORM_3D:
			var overrides:=active_overrides(n,multi.mesh)
			for j in count:
				var visual:={"path":path+"#"+str(j),"transform":pose(t*multi.get_instance_transform(j)),"visible":shown,"mesh":mesh_id(multi.mesh)}
				if not overrides.is_empty():
					visual.surface_materials = overrides
				visuals.append(visual)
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
				var c := {"path":path,"transform":pose(t),"kind":"ConvexPolygonShape3D","original":"CollisionPolygon3D","points":packed(points.to_byte_array()),"body":body.get_class(),"layer":body.collision_layer,"mask":body.collision_mask,"disabled":n.disabled}
				if (body is StaticBody3D or body is RigidBody3D) and body.physics_material_override:
					c.friction = body.physics_material_override.friction
					c.bounce = body.physics_material_override.bounce
				colliders.append(c)
	elif n is CSGShape3D:
		# Child CSG operands contribute to a single root. Do not export subtraction
		# nodes as solids. Runtime baking requires a completed process frame.
		var evaluated:CSGShape3D=csg.copies.get(n,n)
		if evaluated.is_inside_tree():
			if evaluated.is_root_shape():
				var baked: ArrayMesh = evaluated.bake_static_mesh()
				if baked and baked.get_surface_count()>0:
					generated.append(baked)
					var visual:={"path":path,"transform":pose(t),"visible":shown,"mesh":mesh_id(baked),"primitive":{}}
					var changes:=active_overrides(n,baked)
					if not changes.is_empty():
						visual.surface_materials=changes
					visuals.append(visual)
					if n.use_collision:
						var shape:ConcavePolygonShape3D=evaluated.bake_collision_shape()
						if shape and shape.get_faces().size()>0:
							var field:=shape_info(shape)
							field.merge({"path":path,"transform":pose(t),"original":"CSGShape3D","body":"StaticBody3D","layer":n.collision_layer,"mask":n.collision_mask,"disabled":false})
							if stage_csg:
								field.csg_class=n.get_class()
								if csg.paths.has(n):
									path_captures.append(path)
								if n is CSGBox3D and n.get_child_count()==0:
									field.box_size=v3(n.size)
							colliders.append(field)
						else:
							warnings.append([path,"empty baked collision"])
				else:
					warnings.append([path,"empty baked CSG mesh"])
		elif not n.get_parent() is CSGShape3D:
			warnings.append([path,csg.unsupported.get(n,"CSG boolean tree requires --bake-csg or runtime baking"),n.get_class()])
	elif n is GridMap:
		visit_grid(n,path,t,shown,item)
	elif n.get_class()=="Terrain3D":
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
	capture_images = args.size()>3 and args[3]=="textures"
	csg.recover_paths=args.size()>4 and args[4]=="repair"
	stage_csg=args.size()>4 and (args[4]=="csg" or csg.recover_paths)
	if frames > 0:
		seed(1701)
		root.add_child(scene)
		for i in frames:
			await physics_frame
		await process_frame
	elif stage_csg:
		csg.stage(scene,root)
		await process_frame
		await process_frame
	data = FileAccess.open(output+"/buffers.bin",FileAccess.WRITE)
	if not data:
		quit(4)
		return
	visit(scene,Transform3D.IDENTITY,true)
	csg.release()
	data.close()
	var doc := {"schema":"grec.scene/1","engine":Engine.get_version_info().string,"source":args[0],"frames":frames,"seed":1701 if frames>0 else null,"nodes":nodes,"colliders":colliders,"visuals":visuals,"meshes":meshes,"warnings":warnings}
	if not saved_images.is_empty():
		doc.embedded_albedos = saved_images
	doc.physics_engine = ProjectSettings.get_setting("physics/3d/physics_engine","")
	if stage_csg:
		doc.baked_csg = true
	if not path_captures.is_empty():
		doc.path_captures = path_captures
	var f := FileAccess.open(output+"/scene.json",FileAccess.WRITE)
	f.store_string(JSON.stringify(doc,"",true,true))
	f.close()
	print("GREC_SNAPSHOT ",nodes.size()," nodes ",colliders.size()," shapes ",visuals.size()," visual instances ",meshes.size()," meshes")
	scene.free()
	quit()
