extends RefCounted
# Stage native boolean operands only, without adding the captured scene to
# the running tree. Never treat subtraction children as independent bodies.
var copies:Dictionary = {}
var unsupported:Dictionary = {}

func duplicate_geometry(node:CSGShape3D) -> CSGShape3D:
	if node is CSGPolygon3D and node.mode == CSGPolygon3D.MODE_PATH:
		return null # A NodePath may point outside this CSG tree.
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
			tree.add_child(clone)
			copies[node]=clone
		else:
			unsupported[node]="CSG external path or unsupported operand. Review a trusted runtime capture."
	for child in node.get_children(true):
		stage(child,tree)

func release() -> void:
	for clone in copies.values():
		clone.free()
	copies.clear()
	unsupported.clear()
