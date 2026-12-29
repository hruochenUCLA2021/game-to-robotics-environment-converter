extends RefCounted
# Operate on the newly instantiated query scene only. A resource or parent
# body can be shared by walls that the user deliberately kept.

static func vec(a: Array) -> Vector3:
	return Vector3(a[0], a[1], a[2])

static func matches(node: Node, row: Dictionary) -> bool:
	if not node is CollisionShape3D or node.disabled or not node.shape:
		return false
	var body = node.get_parent()
	if body.get_class() != "StaticBody3D" or body.collision_layer != int(row.layer):
		return false
	if node.shape.get_class() != row.kind:
		return false
	var t = row.transform
	var expected := Transform3D(vec(t[0]), vec(t[1]), vec(t[2]), vec(t[3]))
	if not node.global_transform.is_equal_approx(expected):
		return false
	if node.shape is WorldBoundaryShape3D:
		return node.shape.plane.is_equal_approx(Plane(vec(row.normal), row.distance))
	return node.shape is BoxShape3D and node.shape.size.is_equal_approx(vec(row.size))

static func apply_to(level: Node, path: String) -> bool:
	var walls = JSON.parse_string(FileAccess.get_file_as_string(path))
	if not walls is Array or walls.is_empty():
		push_error("Missing wall selection")
		return false
	for row in walls:
		var node = level.get_node_or_null(NodePath(row.path))
		if not node or str(level.get_path_to(node)) != row.path or not matches(node, row):
			push_error("Selected wall changed or not found: " + str(row.path))
			return false
		node.disabled = true
		print("GREC_IGNORED_WALL ", row.path)
	return true
