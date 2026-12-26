extends SceneTree
func _initialize() -> void:
	var jobs = JSON.parse_string(FileAccess.get_file_as_string(OS.get_cmdline_user_args()[0]))
	for job in jobs:
		var img := Image.load_from_file(job[0])
		if not img or img.save_png(job[1]) != OK:
			quit(2)
			return
	quit()
