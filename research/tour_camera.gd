extends SceneTree
# The camera follows a smoothed base position. Mesh transforms use the recorded physics frames.
var parts: Array[Node3D] = []
var poses: Dictionary
var camera: Camera3D
var animation: PackedFloat32Array
var fill: OmniLight3D
var fill_2: OmniLight3D
var soft_shadows: Array[Decal] = []
var feet: Array[Node3D] = []

# Small projected ambient occlusion terms keep the feet grounded in the shaded arcade.
func setup_contact_occlusion() -> void:
	var gradient := Gradient.new()
	gradient.offsets = PackedFloat32Array([0.0,0.20,0.44,0.68,1.0])
	gradient.colors = PackedColorArray([Color(0.04,0.045,0.052,1.0),Color(0.045,0.05,0.052,0.80),Color(0.04,0.05,0.055,0.43),Color(0.045,0.055,0.06,0.13),Color(0.05,0.06,0.08,0.0)])
	var map := GradientTexture2D.new()
	map.gradient = gradient
	map.width = 128
	map.height = 128
	map.fill = GradientTexture2D.FILL_RADIAL
	map.fill_from = Vector2(0.5,0.5)
	map.fill_to = Vector2(1.0,0.50)
	for k in range(5):
		var d:=Decal.new()
		d.texture_albedo=map
		d.size=Vector3(1.15,0.16,0.69) if k==0 else Vector3(0.18,0.14,0.18)
		d.modulate=Color(1.0,1.0,1.0,0.27 if k==0 else 0.52)
		d.cull_mask=1
		d.normal_fade=0.6
		d.upper_fade=0.1
		d.lower_fade=0.1
		root.add_child(d)
		soft_shadows.append(d)

func contact_occlusion(p: Vector3) -> void:
	soft_shadows[0].position=Vector3(p.x,-0.021,p.z)
	for k in feet.size():
		var foot: Vector3 = feet[k].global_position
		var h:=clampf(foot.y,0.0,0.15)
		var blob:Decal=soft_shadows[k+1]
		blob.position=Vector3(foot.x,-0.021,foot.z)
		blob.modulate=Color(1.0,1.0,1.0,0.58*exp(-18.0*h))
		blob.size=Vector3(0.135+h*2.1,0.14,0.135+h*2.1)


func _initialize() -> void:
	call_deferred("capture")

func strip(node: Node) -> void:
	for child: Node in node.get_children():
		if child is Camera3D or child is Control or child is CanvasLayer or child is AudioStreamPlayer3D or child is AudioStreamPlayer or child is CharacterBody3D:
			node.remove_child(child)
			child.free()
		else:
			strip(child)
	if node.get_script():
		node.set_script(null)

func update_frame(substep: int) -> void:
	var base: int = int(poses.stride) * substep
	var p := Vector3(animation[base+7], animation[base+8], animation[base+9])
	var q := base + 11
	for k in parts.size():
		var rot := Quaternion(animation[q+3],animation[q+4],animation[q+5],animation[q+6]).normalized()
		parts[k].global_transform = Transform3D(Basis(rot),Vector3(animation[q],animation[q+1],animation[q+2]))
		q += 7
	contact_occlusion(p)
	soft_shadows[0].rotation.y=animation[base+10]
	camera.global_position=Vector3(animation[base],animation[base+1],animation[base+2])
	camera.look_at(Vector3(animation[base+3],animation[base+4],animation[base+5]),Vector3.UP)
	camera.fov=animation[base+6]
	# A soft, camera-relative bounce from above the robot in the shaded arcades.
	fill.position=p + Vector3.UP*1.25 + camera.global_basis.z*0.65 - camera.global_basis.x*0.52
	fill_2.position=p+Vector3.UP*1.10-camera.global_basis.z*0.88+camera.global_basis.x*0.62

func capture() -> void:
	var args := OS.get_cmdline_user_args()
	if args.size() != 4:
		quit(2)
		return
	var asset_dir: String = args[0]
	var out: String = args[1]
	var first := int(args[2])
	var last := int(args[3])
	poses = JSON.parse_string(FileAccess.get_file_as_string(asset_dir+"/info.json"))
	animation = FileAccess.get_file_as_bytes(asset_dir+"/frames.bin").to_float32_array()
	if first<0 or last>int(poses.count) or last<=first or animation.size()<(int(poses.count)*4*int(poses.stride)):
		quit(3)
		return
	var packed = load("res://scenes/sponza.scn")
	var scene: Node = packed.instantiate()
	strip(scene)
	root.add_child(scene)
	camera=Camera3D.new()
	camera.near=0.035
	camera.far=130.0
	root.add_child(camera)
	camera.make_current()
	var doc := GLTFDocument.new()
	var state := GLTFState.new()
	if doc.append_from_file(asset_dir+"/robot.glb",state)!=OK:
		quit(4)
		return
	var robot := doc.generate_scene(state)
	root.add_child(robot)
	for name: String in poses.links:
		var part = robot.find_child(name,true,false)
		if part == null or not (part is MeshInstance3D):
			print("Missing part ",name)
			robot.print_tree_pretty()
			quit(5)
			return
		parts.append(part)
		part.layers=2
		part.cast_shadow=GeometryInstance3D.SHADOW_CASTING_SETTING_ON
		if name in ["part019","part031","part043","part055"]:
			feet.append(part)
	setup_contact_occlusion()
	root.msaa_3d=Viewport.MSAA_4X
	root.screen_space_aa=Viewport.SCREEN_SPACE_AA_FXAA
	root.scaling_3d_scale=1.0
	root.use_taa=false
	for node in root.get_children():
		if node is CanvasLayer or node is Control:
			node.visible=false
	if scene is WorldEnvironment:
		var env: Environment=scene.environment
		env.ssao_enabled=true
		env.ssao_radius=0.50
		env.ssao_intensity=1.8
		env.ssao_power=1.25
		env.ssao_light_affect=0.47
		env.ssao_ao_channel_affect=0.58
		env.ssr_enabled=false
	for lamp in scene.find_children("*","Light3D",true,false):
		lamp.light_cull_mask|=2
		lamp.shadow_caster_mask|=2
		if lamp is DirectionalLight3D:
			lamp.directional_shadow_max_distance=27.0
			lamp.shadow_bias=0.035
			lamp.shadow_normal_bias=0.43
			lamp.light_angular_distance=0.7
	fill=OmniLight3D.new()
	fill.light_color=Color(1.0,0.91,0.80)
	fill.light_energy=0.53
	fill.omni_range=3.0
	fill.light_cull_mask=2
	fill.light_specular=0.45
	root.add_child(fill)
	fill_2=OmniLight3D.new()
	fill_2.light_color=Color(0.72,0.85,1.0)
	fill_2.light_energy=0.66
	fill_2.omni_range=3.0
	fill_2.light_cull_mask=2
	fill_2.light_specular=0.6
	root.add_child(fill_2)
	update_frame(first*4)
	# Wait for the actual GPU framebuffer. Startup frames can be empty while the display initializes.
	var stable := 0
	for _k in 300:
		await RenderingServer.frame_post_draw
		var temp := root.get_texture().get_image()
		var samples := 0.0
		for yy in [0.15,0.35,0.55,0.75,0.9]:
			for xx in [0.10,0.30,0.50,0.70,0.90]:
				samples += temp.get_pixel(int(xx*temp.get_width()),int(yy*temp.get_height())).get_luminance()
		if samples>0.75:
			stable+=1
		else:
			stable=0
		if stable>=20:
			print("GREC_PREROLL ",_k+1," ",temp.get_size()," ",samples)
			break
	if stable<20:
		push_error("No valid framebuffer")
		quit(9)
		return
	print("GREC_RENDER ",root.get_texture().get_size()," ",parts.size()," range ",first," ",last)
	var counter := 0
	for frame in range(first, last):
		for j in [0, 1]:
			# The first exposure starts at t=0. No frames from the end wrap around.
			update_frame(maxi(0, 4*frame+int(j)))
			await RenderingServer.frame_post_draw
			var image := root.get_texture().get_image()
			if image.get_format() != Image.FORMAT_RGBA8:
				image.convert(Image.FORMAT_RGBA8)
			var prefix := out+"/%06d"%counter
			var file := FileAccess.open(prefix+".tmp",FileAccess.WRITE)
			if not file:
				quit(7)
				return
			file.store_buffer(image.get_data())
			file.close()
			if DirAccess.rename_absolute(prefix+".tmp",prefix+".rgba") != OK:
				quit(6)
				return
			# Bound the queue to ten RGBA images even on a slow encoder.
			var deadline := Time.get_ticks_msec() + 120000
			while counter>8 and FileAccess.file_exists(out+"/%06d.rgba"%(counter-9)):
				if Time.get_ticks_msec() > deadline:
					quit(10)
					return
				OS.delay_msec(8)
			counter += 1
		if (frame-first)%100 == 0:
			print("GREC_FRAME ",counter," ",frame)
	print("GREC_FINISHED ",counter)
	quit()
