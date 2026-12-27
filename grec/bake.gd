extends SceneTree
# An opt-in render pass over a trusted scene. The headless snapshot stays unchanged.
var scene:Node
var output:String
var cache:Dictionary = {}
var records:Array = []
var max_size:int
var csg:=preload("csg.gd").new()
var csg_meshes:Dictionary={}

func _initialize() -> void:
	call_deferred("collect")

func matches(code:String, pattern:String) -> bool:
	var rx := RegEx.create_from_string(pattern)
	return rx.search(code) != null

func classify(mat:ShaderMaterial) -> Dictionary:
	if not mat.shader or mat.next_pass:
		return {"reason":"missing shader or multiple passes"}
	var comments := RegEx.create_from_string("(?s)/\\*.*?\\*/|//[^\\n]*")
	var code := comments.sub(mat.shader.code,"",true)
	if code.is_empty() or not matches(code,"\\bshader_type\\s+spatial\\b"):
		return {"reason":"not a spatial shader"}
	if matches(code,"\\b(hint_screen_texture|hint_depth_texture|hint_normal_roughness_texture|SCREEN_UV|SCREEN_TEXTURE|DEPTH_TEXTURE|FRAGCOORD|VIEWPORT_SIZE|INV_VIEW_MATRIX|VIEW_MATRIX|PROJECTION_MATRIX|INV_PROJECTION_MATRIX|CAMERA_POSITION_WORLD|CAMERA_DIRECTION_WORLD|VIEW|DEPTH|POSITION|POINT_COORD|INSTANCE_CUSTOM|INSTANCE_ID|UV2)\\b|\\binstance\\s+uniform\\b|#include"):
		return {"reason":"view, depth, UV2, include or instance dependent"}
	var notes:Array = []
	var vertex := RegEx.create_from_string("(?s)\\bvoid\\s+vertex\\s*\\(\\s*\\)\\s*\\{.*?\\}")
	if matches(vertex.sub(code,"",true),"\\bTIME\\b"):
		return {"reason":"time-dependent fragment or shared shader function"}
	if matches(code,"\\bTIME\\b"):
		notes.append("vertex time fixed at zero, no deformation exported")
	if matches(code,"\\b(NODE_POSITION_WORLD|MODEL_MATRIX|MODEL_NORMAL_MATRIX|world_vertex_coords)\\b"):
		notes.append("evaluated on the local mesh, world-dependent values may differ")
	if matches(code,"\\b(discard|ALPHA_HASH_SCALE)\\b"):
		return {"reason":"custom discard or hashed transparency"}
	var flags := {"notes":notes,"alpha":matches(code,"\\bALPHA\\b"),"emission":matches(code,"\\bEMISSION\\b"),"two_sided":matches(code,"\\bcull_disabled\\b")}
	if matches(code,"\\bALPHA_SCISSOR_THRESHOLD\\b"):
		var rx := RegEx.create_from_string("\\bALPHA_SCISSOR_THRESHOLD\\s*=\\s*([0-9]*\\.?[0-9]+)\\s*;")
		var match_result := rx.search(code)
		if not match_result:
			return {"reason":"unknown alpha cutout threshold"}
		var threshold:=match_result.get_string(1).to_float()
		if threshold<0.0 or threshold>1.0:
			return {"reason":"invalid alpha cutout threshold"}
		flags.threshold=threshold
	return flags

func frozen(mat:ShaderMaterial) -> ShaderMaterial:
	var token := RegEx.create_from_string("\\bTIME\\b")
	if not token.search(mat.shader.code):
		return mat
	var copy := ShaderMaterial.new()
	copy.shader = Shader.new()
	copy.shader.code = token.sub(mat.shader.code,"(0.0)",true)
	for uniform in mat.shader.get_shader_uniform_list():
		var value = mat.get_shader_parameter(uniform.name)
		if value != null:
			copy.set_shader_parameter(uniform.name,value)
	return copy

func bake(mesh:Mesh, index:int, mat:ShaderMaterial, key:String) -> Dictionary:
	var status:=classify(mat)
	if status.has("reason"):
		return status
	var arrays:=mesh.surface_get_arrays(index)
	if arrays.is_empty() or arrays[Mesh.ARRAY_NORMAL]==null:
		return {"reason":"missing surface normals"}
	arrays[Mesh.ARRAY_BONES]=null
	arrays[Mesh.ARRAY_WEIGHTS]=null
	var clone:=ArrayMesh.new()
	clone.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES,arrays)
	if clone.get_surface_count()!=1:
		return {"reason":"unable to isolate surface"}
	var material:=frozen(mat)
	clone.surface_set_material(0,material)
	var diameter:=clone.get_aabb().size.length()
	if diameter<0.00001 or not is_finite(diameter):
		return {"reason":"invalid mesh extent"}
	var err:=clone.lightmap_unwrap(Transform3D.IDENTITY,diameter/float(max_size))
	if err!=OK or clone.get_surface_count()!=1:
		return {"reason":"UV2 unwrap failed"}
	var hint:=clone.get_lightmap_size_hint()
	if hint.x<=0 or hint.y<=0:
		return {"reason":"empty UV2 unwrap"}
	var scale:=float(max_size)/maxi(hint.x,hint.y)
	var size:=Vector2i(clampi(roundi(hint.x*scale),4,max_size),clampi(roundi(hint.y*scale),4,max_size))
	var unwrapped:=clone.surface_get_arrays(0)
	if unwrapped[Mesh.ARRAY_TEX_UV2]==null or unwrapped[Mesh.ARRAY_INDEX]==null:
		return {"reason":"missing unwrapped indices or UV2"}
	var overrides:Array[RID]=[material.get_rid()]
	# A detached scene never draws its own frame. Flush pending material
	# uniforms and texture bindings before running the separate UV2 pass.
	RenderingServer.force_draw(false,0.0)
	RenderingServer.force_sync()
	var images:=RenderingServer.bake_render_uv2(clone.get_rid(),overrides,size)
	if images.size()!=4:
		return {"reason":"render backend did not return four channels"}
	for image in images:
		if not image or image.is_empty() or image.get_size()!=size:
			return {"reason":"incomplete render channels"}
	var stem:=output.path_join(key)
	var albedo:Image=images[0]
	albedo.fix_alpha_edges()
	albedo.linear_to_srgb()
	if albedo.save_png(stem+"_color.png")!=OK or images[2].save_png(stem+"_orm.png")!=OK:
		return {"reason":"unable to write color or ORM"}
	if status.emission and images[3].save_exr(stem+"_emission.exr",false)!=OK:
		return {"reason":"unable to write emission"}
	var file:=FileAccess.open(stem+".bin",FileAccess.WRITE)
	if not file:
		return {"reason":"unable to save topology"}
	for slot in [Mesh.ARRAY_VERTEX,Mesh.ARRAY_INDEX,Mesh.ARRAY_TEX_UV2]:
		file.store_buffer(unwrapped[slot].to_byte_array())
	file.close()
	status.merge({"key":key,"size":[size.x,size.y],"nv":unwrapped[Mesh.ARRAY_VERTEX].size(),"nf":int(unwrapped[Mesh.ARRAY_INDEX].size()/3)})
	return status

func resolve(job:Dictionary) -> Dictionary:
	var node:=scene.get_node_or_null(NodePath(job.node))
	var mesh:Mesh
	var mat:Material
	var index:=int(job.surface)
	if node is GridMap and node.mesh_library and job.has("item"):
		mesh=node.mesh_library.get_item_mesh(int(job.item))
	elif node is MultiMeshInstance3D and node.multimesh:
		mesh=node.multimesh.mesh
		mat=node.material_override
	elif node is MeshInstance3D:
		mesh=node.mesh
	elif node is CSGShape3D:
		var evaluated:CSGShape3D=csg.copies.get(node,node)
		if evaluated.is_inside_tree() and evaluated.is_root_shape():
			if not csg_meshes.has(node):
				csg_meshes[node]=evaluated.bake_static_mesh()
			mesh=csg_meshes[node]
			mat=node.material_override
	if not mesh or index<0 or index>=mesh.get_surface_count():
		return {"reason":"source surface unavailable"}
	if node is MeshInstance3D:
		mat=node.get_active_material(index)
	elif not mat:
		mat=mesh.surface_get_material(index)
	if not mat is ShaderMaterial or not mat.shader or mat.shader.resource_path!=job.shader:
		return {"reason":"material changed since capture"}
	var identity:="%d/%d/%d" % [mesh.get_instance_id(),index,mat.get_instance_id()]
	if not cache.has(identity):
		var key:="b%05d" % cache.size()
		cache[identity]=bake(mesh,index,mat,key)
		print("GREC_BAKE ",key," ",job.node," ",cache[identity].get("reason","ok"))
	return cache[identity]

func collect() -> void:
	var args:=OS.get_cmdline_user_args()
	var doc:Dictionary=JSON.parse_string(FileAccess.get_file_as_string(args[0]))
	output=args[0].get_base_dir()
	max_size=int(doc.size_limit)
	var src=load(doc.scene) as PackedScene
	if not src:
		quit(2)
		return
	scene=src.instantiate()
	if doc.frames>0:
		seed(1701)
		root.add_child(scene)
		for i in int(doc.frames):
			await physics_frame
		await process_frame
		scene.process_mode=Node.PROCESS_MODE_DISABLED
	elif doc.get("baked_csg",false):
		csg.stage(scene,root)
	# Gradient textures schedule their upload on the message queue. An
	# immediate UV2 draw can sample the magenta placeholder for their RID.
	await process_frame
	await process_frame
	for job in doc.jobs:
		records.append(resolve(job))
	var result:={"records":records,"unique_jobs":cache.size(),"backend":RenderingServer.get_current_rendering_method(),"engine":Engine.get_version_info().string}
	var f:=FileAccess.open(output.path_join("result.json"),FileAccess.WRITE)
	f.store_string(JSON.stringify(result,"",true,true))
	f.close()
	csg.release()
	scene.free()
	quit()
