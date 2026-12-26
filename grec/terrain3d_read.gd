extends SceneTree
# Load only the public region resources. Preserve bit-exact control data, including holes.
func _initialize() -> void:
	var args=OS.get_cmdline_user_args()
	var regions=[]
	DirAccess.make_dir_recursive_absolute(args[1])
	var r := RegEx.new()
	r.compile("^terrain3d([_-][0-9]+)([_-][0-9]+)[.]res$")
	for file in DirAccess.get_files_at(args[0]):
		var match_data=r.search(file)
		if match_data==null:
			continue
		var reg=load(args[0].path_join(file))
		var h=reg.get_height_map()
		var c=reg.get_control_map()
		if h.get_format()!=Image.FORMAT_RF or c.get_format()!=Image.FORMAT_RF:
			quit(3)
			return
		var raw=FileAccess.open(args[1].path_join(file+".bin"), FileAccess.WRITE)
		for im in [h,c]:
			raw.store_buffer(im.get_data().slice(0,4*h.get_width()*h.get_height()))
		raw.close()
		regions.append({"file":file,"col":int(match_data.get_string(1).replace("_","")),"row":int(match_data.get_string(2).replace("_","")),"n":h.get_width(),"spacing":reg.get_vertex_spacing()})
	var meta=FileAccess.open(args[1].path_join("regions.json"),FileAccess.WRITE)
	meta.store_string(JSON.stringify(regions,"  "))
	meta.close()
	print("GREC_REGIONS ",regions)
	quit(0 if not regions.is_empty() else 1)
