extends RefCounted
# Stage native boolean operands only, without adding the captured scene to
# the running tree. Never treat subtraction children as independent bodies.
var copies:Dictionary = {}
var unsupported:Dictionary = {}
var paths:Dictionary = {}
var recover_paths := false

func local_curve(n:CSGPolygon3D) -> bool:
	return (recover_paths and n.mode==CSGPolygon3D.MODE_PATH and n.path_local
		and n.path_node==NodePath("..") and n.get_parent() is Path3D
		and n.get_parent().curve and not n.get_parent().curve.get_script()
		and n.transform==Transform3D.IDENTITY)

func detached_pose(node:Node3D) -> Transform3D:
	var t:=node.transform
	while not node.top_level and node.get_parent() is Node3D:
		node=node.get_parent()
		t=node.transform*t
	return t

func world_curve(n:CSGPolygon3D) -> Path3D:
	if not recover_paths or n.mode!=CSGPolygon3D.MODE_PATH or n.path_local:
		return null
	if n.get_parent() is CSGShape3D or n.path_node.is_empty() or n.path_node.is_absolute():
		return null
	var path:=n.get_node_or_null(n.path_node) as Path3D
	if not path or not path.curve or path.curve.get_script():
		return null
	if abs(detached_pose(n).basis.determinant()) < 1.e-9:
		return null
	return path

func duplicate_geometry(node:CSGShape3D) -> CSGShape3D:
	if node is CSGPolygon3D and node.mode == CSGPolygon3D.MODE_PATH and not local_curve(node) and not world_curve(node):
		return null
	var cls:StringName=node.get_class()
	var result:=ClassDB.instantiate(cls) as CSGShape3D
	if not result:
		return null
	# Copy serialized CSG properties only. Exclude scripts, ownership,
	# animation nodes, signal connections and unrelated descendants.
	while cls!=&"GeometryInstance3D" and not cls.is_empty():
		for prop in ClassDB.class_get_property_list(cls,true):
			if prop.usage & PROPERTY_USAGE_STORAGE and not (prop.usage & PROPERTY_USAGE_READ_ONLY):
				result.set(prop.name,node.get(prop.name))
		if cls==&"CSGShape3D":
			break
		cls=ClassDB.get_parent_class(cls)
	result.transform=node.transform
	result.visible=node.visible
	for child in node.get_children(true):
		if child is CSGShape3D:
			var op:=duplicate_geometry(child)
			if not op:
				result.free()
				return null
			result.add_child(op)
	return result

func stage(node:Node, tree:Window) -> void:
	if node is CSGShape3D and not node.get_parent() is CSGShape3D:
		var clone:=duplicate_geometry(node)
		if clone:
			clone.transform=Transform3D.IDENTITY
			if node is CSGPolygon3D and local_curve(node):
				# Copy just the native curve and its direct sweep. Never add the
				# original parent, scripted children or unrelated nodes to the tree.
				var path:=Path3D.new()
				path.curve=node.get_parent().curve.duplicate(true) as Curve3D
				path.add_child(clone)
				tree.add_child(path)
				paths[node]=path
			elif node is CSGPolygon3D and world_curve(node):
				# Use the path pose relative to the sweep. Do not instantiate
				# the rest of its hierarchy or execute procedural terrain code.
				var native:=world_curve(node)
				var holder:=Node3D.new()
				var path:=Path3D.new()
				path.name="SweepCurve"
				path.curve=native.curve.duplicate(true) as Curve3D
				path.transform=detached_pose(node).affine_inverse()*detached_pose(native)
				clone.path_node=NodePath("../SweepCurve")
				holder.add_child(path)
				holder.add_child(clone)
				tree.add_child(holder)
				paths[node]=holder
			else:
				tree.add_child(clone)
			copies[node]=clone
		else:
			unsupported[node]="CSG external path or unsupported operand. Review a trusted runtime capture."
	for child in node.get_children(true):
		stage(child,tree)

func release() -> void:
	for source in copies:
		paths.get(source,copies[source]).free()
	paths.clear()
	copies.clear()
	unsupported.clear()
