extends SceneTree
# In an isolated physics world, query the selected original Area3D shapes.
# The instantiated game scene stays detached. No player or signal logic runs.
const LIMIT := 512
var problem := ""

func _initialize() -> void:
	call_deferred("measure")

func world_pose(node:Node) -> Transform3D:
	if not node is Node3D:
		return Transform3D.IDENTITY
	if node.top_level or not node.get_parent():
		return node.transform
	return world_pose(node.get_parent()) * node.transform

func vec(values:Array) -> Vector3:
	return Vector3(values[0], values[1], values[2])

func same_pose(t:Transform3D, ref:Array) -> bool:
	var columns := [t.basis.x, t.basis.y, t.basis.z, t.origin]
	for i in 4:
		if columns[i].distance_to(vec(ref[i])) > 0.00001:
			return false
	return true

func matches(s:Shape3D, ref:Dictionary) -> bool:
	if not s or s.get_class() != ref.kind or not is_equal_approx(s.margin,ref.margin):
		return false
	if s is BoxShape3D:
		return s.size.is_equal_approx(vec(ref.size))
	if s is SphereShape3D:
		return is_equal_approx(s.radius,ref.radius)
	if s is CapsuleShape3D or s is CylinderShape3D:
		return is_equal_approx(s.height,ref.height) and is_equal_approx(s.radius,ref.radius)
	if s is ConvexPolygonShape3D or s is ConcavePolygonShape3D:
		var points:PackedVector3Array
		if s is ConvexPolygonShape3D:
			points=s.points
		else:
			if s.backface_collision != ref.backface_collision:
				return false
			points=s.get_faces()
		var digest:=HashingContext.new()
		digest.start(HashingContext.HASH_SHA256)
		digest.update(points.to_byte_array())
		return digest.finish().hex_encode() == ref.points_sha256
	return false

func attach_area(view:SubViewport, scene:Node, entry:Dictionary, idx:int) -> bool:
	var original := scene.get_node_or_null(NodePath(entry.path))
	if not original is Area3D or not original.monitoring:
		return false
	var sensor := Area3D.new()
	sensor.transform=world_pose(original)
	# A game sensor can monitor a layer while belonging to no layer itself.
	# This private copy is queryable after validating its original filters.
	sensor.collision_layer=1
	sensor.collision_mask=0
	sensor.set_meta("index",idx)
	view.add_child(sensor)
	var n:=0
	for node in original.get_children(true):
		if node is CollisionPolygon3D:
			return false
		if not node is CollisionShape3D:
			continue
		if n>=entry.shapes.size() or node.top_level:
			return false
		var ref:Dictionary=entry.shapes[n]
		n+=1
		if original.collision_layer!=int(ref.layer) or original.collision_mask!=int(ref.mask):
			return false
		if node.disabled!=ref.disabled or not same_pose(world_pose(node),ref.transform) or not matches(node.shape,ref):
			return false
		if node.disabled:
			continue
		var part:=CollisionShape3D.new()
		part.shape=node.shape
		part.transform=node.transform
		sensor.add_child(part)
	return n==entry.shapes.size() and sensor.get_child_count()>0

func geometry(g:Dictionary) -> Shape3D:
	if g.kind=="sphere":
		var sphere:=SphereShape3D.new()
		sphere.radius=g.size[0]
		return sphere
	if g.kind=="box":
		var cube:=BoxShape3D.new()
		cube.size=2.0*Vector3(g.size[0],g.size[2],g.size[1])
		return cube
	if g.kind=="cylinder":
		var cylinder:=CylinderShape3D.new()
		cylinder.height=2.0*g.size[1]
		cylinder.radius=g.size[0]
		return cylinder
	return null

func read_v(a:PackedFloat32Array, i:int) -> Vector3:
	return Vector3(a[i],a[i+1],a[i+2])

func include_hits(hits:Array, flags:Array, flag:int) -> void:
	if hits.size()>=LIMIT:
		problem="native hit budget exceeded"
	for hit in hits:
		var i:int=hit.collider.get_meta("index")
		flags[i]=int(flags[i])|flag

func measure() -> void:
	var args:=OS.get_cmdline_user_args()
	var spec:Dictionary=JSON.parse_string(FileAccess.get_file_as_string(args[0]))
	var values:=FileAccess.get_file_as_bytes(args[1]).to_float32_array()
	var count:=int(spec.samples)
	var stride:int=3+12*spec.robot.size()
	if values.size()!=count*stride:
		push_error("Incomplete pose binary")
		quit(2)
		return
	var original=load(spec.scene).instantiate()
	var view:=SubViewport.new()
	view.world_3d=World3D.new()
	view.render_target_update_mode=SubViewport.UPDATE_DISABLED
	root.add_child(view)
	for i in spec.areas.size():
		if not attach_area(view,original,spec.areas[i],i):
			push_error("Changed or unsupported Area3D: "+spec.areas[i].path)
			original.free()
			quit(2)
			return
	original.free()
	var queries: Array[PhysicsShapeQueryParameters3D]=[]
	for item in spec.robot:
		var shape:=PhysicsShapeQueryParameters3D.new()
		shape.shape=geometry(item)
		shape.collide_with_bodies=false
		shape.collide_with_areas=true
		shape.collision_mask=1
		shape.margin=0.
		queries.append(shape)
	var point:=PhysicsPointQueryParameters3D.new()
	point.collide_with_bodies=false
	point.collide_with_areas=true
	point.collision_mask=1
	await physics_frame
	await physics_frame
	var state:=view.world_3d.direct_space_state
	var result:=[]
	for i in count:
		var offset:=i*stride
		var flags:=[]
		flags.resize(spec.areas.size())
		flags.fill(0)
		point.position=read_v(values,offset)
		include_hits(state.intersect_point(point,LIMIT),flags,1)
		for j in queries.size():
			var k:=offset+3+j*12
			queries[j].transform=Transform3D(Basis(read_v(values,k),read_v(values,k+3),read_v(values,k+6)),read_v(values,k+9))
			include_hits(state.intersect_shape(queries[j],LIMIT),flags,1<<(j+1))
		result.append(flags)
		if not problem.is_empty():
			push_error(problem)
			quit(2)
			return
	var f:=FileAccess.open(args[2],FileAccess.WRITE)
	if not f:
		quit(2)
		return
	f.store_string(JSON.stringify(result))
	f.close()
	print("GREC_AREA_CHECK ",result.size()," poses ",queries.size()," shapes")
	quit()
