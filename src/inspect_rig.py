import bpy, sys, math
from mathutils import Vector
a = sys.argv[sys.argv.index("--")+1:]; glb, out = a[0], a[1]
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=glb)
arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
print("ARM", arm.matrix_world.to_scale(), arm.parent)
for o in bpy.data.objects: print("OBJ", o.type, o.name, o.parent.name if o.parent else None, len(o.data.vertices) if o.type=="MESH" else "", [m.name for m in o.data.materials] if o.type=="MESH" else "", "hide", o.hide_render)
arm.animation_data_clear()
for b in arm.pose.bones: b.matrix_basis.identity()
bpy.context.view_layer.update()
for b in arm.pose.bones:
    h = arm.matrix_world @ b.head; print("B", b.name, "<", b.parent.name if b.parent else None, [round(v,3) for v in h])
ms = [o for o in bpy.data.objects if o.type == "MESH" and o.vertex_groups]
for i in bpy.data.images: print("IMG", i.name, i.size[:])
dg = bpy.context.evaluated_depsgraph_get()
P = [o.evaluated_get(dg).matrix_world @ v.co for o in ms for v in o.evaluated_get(dg).data.vertices]
lo = Vector([min(p[i] for p in P) for i in range(3)]); hi = Vector([max(p[i] for p in P) for i in range(3)]); print("BOX", lo, hi)
for o in bpy.data.objects:
    if o.type=="MESH" and o not in ms: o.hide_render = True
c=(lo+hi)/2; r=(hi-lo).length/2; sc=bpy.context.scene
sc.render.engine="CYCLES"; sc.cycles.samples=24; sc.cycles.device="CPU"; sc.render.resolution_x=700; sc.render.resolution_y=560
w=bpy.data.worlds.new("w"); sc.world=w; w.use_nodes=True; w.node_tree.nodes["Background"].inputs[0].default_value=(.8,.85,1,1)
s=bpy.data.objects.new("s",bpy.data.lights.new("s","SUN")); s.data.energy=3; s.rotation_euler=(.7,.3,0); sc.collection.objects.link(s)
cam=bpy.data.objects.new("c",bpy.data.cameras.new("c")); sc.collection.objects.link(cam); sc.camera=cam
for i,d in enumerate([Vector((1,0,.1)),Vector((.7,-1,.5)),Vector((-.6,1,.6))]):
    cam.location=c+d.normalized()*4*r; cam.data.lens=60; cam.rotation_euler=(c-cam.location).to_track_quat("-Z","Y").to_euler()
    sc.render.filepath=f"{out}_{i}.png"; bpy.ops.render.render(write_still=True)
