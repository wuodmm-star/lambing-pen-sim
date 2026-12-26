# quick contact sheet of candidate models: side view + 3/4 view each
import bpy, sys, os, math, json
from mathutils import Vector
root, out = sys.argv[sys.argv.index("--")+1:][:2]
os.makedirs(out, exist_ok=True)
want = sys.argv[sys.argv.index("--")+3:]
for f in sorted(os.listdir(root+"/glb")):
    u = f[:-4]
    if not any(u.startswith(w) for w in want): continue
    bpy.ops.wm.read_factory_settings(use_empty=True)
    try: bpy.ops.import_scene.gltf(filepath=f"{root}/glb/{f}")
    except Exception as e: print("FAIL", u, e); continue
    ms = [o for o in bpy.data.objects if o.type == "MESH"]
    bpy.context.view_layer.update()
    pts = [o.matrix_world @ Vector(c) for o in ms for c in o.bound_box]
    lo = Vector([min(p[i] for p in pts) for i in range(3)]); hi = Vector([max(p[i] for p in pts) for i in range(3)])
    c = (lo+hi)/2; r = (hi-lo).length/2
    arm = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    print("OK", u, len(ms), "bones", [len(a.data.bones) for a in arm], [a.name for a in bpy.data.actions][:6], [round(v,2) for v in hi-lo])
    sc = bpy.context.scene; sc.render.engine = "BLENDER_WORKBENCH"; sc.display.shading.light = "STUDIO"; sc.display.shading.color_type = "TEXTURE"
    sc.render.resolution_x = sc.render.resolution_y = 300
    cam = bpy.data.objects.new("c", bpy.data.cameras.new("c")); sc.collection.objects.link(cam); sc.camera = cam
    cam.data.type = "ORTHO"; cam.data.ortho_scale = 2*r; cam.data.clip_end = 100*r; cam.data.clip_start = r*0.01
    for i, d in enumerate([Vector((1,0,.15)), Vector((.7,-1,.5))]):
        cam.location = c + d.normalized()*5*r; cam.rotation_euler = (c-cam.location).to_track_quat("-Z","Y").to_euler()
        sc.render.filepath = f"{out}/{u[:8]}_{i}.png"; bpy.ops.render.render(write_still=True)
