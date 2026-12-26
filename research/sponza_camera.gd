extends SceneTree
# The camera follows a smoothed base position. Mesh transforms use the recorded physics frames.
var parts: Array[Node3D] = []
var poses: Dictionary
var camera: Camera3D
var view := "orbit"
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

func update_frame(frame: int) -> void:
	var pose: Array = poses.poses[frame]
	for k in parts.size():
		var a: Array = pose[k]
		var rotation := Quaternion(a[3],a[4],a[5],a[6]).normalized()
		parts[k].global_transform = Transform3D(Basis(rotation),Vector3(a[0],a[1],a[2]))
	var base: Array = poses.follow[frame]
	var p := Vector3(base[0],base[1],base[2])
	var time := frame / 50.0
	contact_occlusion(p)
	var phase := smoothstep(5.2,19.4,time)
	var intro := 1.0-smoothstep(0.,5.2,time)
	var outro := smoothstep(16.2,21.48,time)
	var azimuth := deg_to_rad(17.0+140.0*phase+56.0*intro)
	var distance := 1.91 - 0.25*smoothstep(1.0,8.0,time) + 0.08*smoothstep(14.,20.,time)-0.37*intro
	var height := 0.72 - 0.50*smoothstep(3.,13.5,time) + 0.21*smoothstep(15.,21.,time)-0.23*intro
	var focus := Vector3(0.17+0.035*sin(azimuth),0.032-0.083*phase,0.0)
	camera.fov = 50.0
	if view == "follow":
		azimuth = deg_to_rad(16.+18.*smoothstep(5.,14.0,time))
		distance = 1.62-0.18*smoothstep(4.,14.0,time)
		height = 0.58-0.14*smoothstep(4.,14.0,time)
		focus = Vector3(0.25,0.095,0)
	if view == "hero":
		var travel := smoothstep(6.5,15.20,time)
		azimuth = deg_to_rad(23.5+13.0*travel)
		distance = 1.66-0.07*travel
		height = 0.53-0.18*travel
		focus = Vector3(0.145,0.052-0.022*travel,0)
		camera.fov=50.
	camera.global_position = p + Vector3(-cos(azimuth)*distance,height,sin(azimuth)*distance)
	if view=="orbit":
		var eye:=camera.global_position
		eye.x=7.16-log(1.0+exp(3.0*(7.16-eye.x)))/3.0
		eye.y+=0.32*outro
		eye.z+=0.94*outro
		camera.global_position=eye
	camera.look_at(p + focus,Vector3.UP)

func capture() -> void:
	var args := OS.get_cmdline_user_args()
	if args.size() < 7:
		quit(2)
		return
	var asset_dir: String = args[0]
	var out: String = args[1]
	view=args[2]
	var first := int(args[3])
	var last := int(args[4])
	var stride := int(args[5])
	var mode: String = args[6]
	poses = JSON.parse_string(FileAccess.get_file_as_string(asset_dir+"/poses.json"))
	if first<0 or last>poses.poses.size() or last<=first or stride<1:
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
	for name: String in poses.names:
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
		print("GREC_ENV ",env," exposure ",env.tonemap_exposure," SSAO ",env.ssao_enabled)
		env.ssao_enabled=true
		env.ssao_radius=0.50
		env.ssao_intensity=1.8
		env.ssao_power=1.25
		env.ssao_light_affect=0.47
		env.ssao_ao_channel_affect=0.58
		env.ssr_enabled=false
	for lamp in scene.find_children("*","Light3D",true,false):
		print("GREC_SCENE_LIGHT ",lamp.name," ",lamp.get_class()," ",lamp.global_position," ",lamp.visible," ",lamp.shadow_enabled," ",lamp.light_cull_mask," ",lamp.shadow_caster_mask," ",lamp.light_energy)
		lamp.light_cull_mask|=2
		lamp.shadow_caster_mask|=2
		if lamp is DirectionalLight3D:
			lamp.directional_shadow_max_distance=27.0
			lamp.shadow_bias=0.035
			lamp.shadow_normal_bias=0.43
			lamp.light_angular_distance=0.7
	update_frame(first)
	# Wait for the actual GPU framebuffer. Startup frames can be empty while the display initializes.
	var stable := 0
	for _k in 300:
		await RenderingServer.frame_post_draw
		var temp := root.get_texture().get_image()
		var samples := 0.0
		for yy in [0.15,0.35,0.55,0.75,0.9]:
			for xx in [0.10,0.30,0.50,0.70,0.90]:
				samples += temp.get_pixel(int(xx*temp.get_width()),int(yy*temp.get_height())).get_luminance()
		if samples>3.0:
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
	print("GREC_RENDER ",root.get_texture().get_size()," ",parts.size()," range ",first," ",last," ",stride," ",view," ",mode)
	var counter:=0
	for frame in range(first,last,stride):
		update_frame(frame)
		for _k in (3 if stride>5 else 1):
			await RenderingServer.frame_post_draw
		var image := root.get_texture().get_image()
		var path:= out+"/%05d"%frame
		if mode == "jpeg":
			if image.save_jpg(path+".jpg",0.99)!=OK:
				quit(7)
				return
		elif mode == "rgb":
			image.convert(Image.FORMAT_RGB8)
			var file := FileAccess.open(path+".rgb",FileAccess.WRITE)
			if not file:
				quit(7)
				return
			file.store_buffer(image.get_data())
			file.close()
		else:
			if image.save_png(path+".png")!=OK:
				quit(8)
				return
		counter+=1
		if counter%50==0:
			print("GREC_FRAME ",counter," ",frame)
	print("GREC_FINISHED ",counter)
	quit()
