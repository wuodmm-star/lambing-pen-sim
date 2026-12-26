import bpy, sys
from mathutils import Vector
a = sys.argv[sys.argv.index("--")+1:]; glb, out, act, fr = a[0], a[1], a[2], int(a[3])
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=glb)
arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
for x in bpy.data.actions: print("ACT", x.name, x.frame_range[:])
sc=bpy.context.scene; sc.frame_set(fr); bpy.context.view_layer.update()
ms = [o for o in bpy.data.objects if o.type == "MESH" and o.vertex_groups]
cnt={}
for o in ms:
    names=[g.name for g in o.vertex_groups]
    for v in o.data.vertices:
        for g in v.groups:
            if g.weight>0.3: cnt[names[g.group]]=cnt.get(names[g.group],0)+1
for b in arm.pose.bones:
    h=arm.matrix_world@b.head
    if b.name in cnt or b.children: print("B",b.name,"<",b.parent.name if b.parent else None,[round(v,2) for v in h],cnt.get(b.name,0))
dg=bpy.context.evaluated_depsgraph_get()
P=[o.evaluated_get(dg).matrix_world@v.co for o in ms for v in list(o.evaluated_get(dg).data.vertices)[::7]]
lo=Vector([min(p[i] for p in P) for i in range(3)]); hi=Vector([max(p[i] for p in P) for i in range(3)]); print("BOX",lo,hi)
for o in bpy.data.objects:
    if o.type=="MESH" and o not in ms and "Ico" in o.name: o.hide_render=True
c=(lo+hi)/2; r=(hi-lo).length/2
sc.render.engine="CYCLES"; sc.cycles.samples=16; sc.cycles.use_denoising=True; sc.render.resolution_x=600; sc.render.resolution_y=480
w=bpy.data.worlds.new("w"); sc.world=w; w.use_nodes=True; w.node_tree.nodes["Background"].inputs[0].default_value=(.5,.55,.65,1)
s=bpy.data.objects.new("s",bpy.data.lights.new("s","SUN")); s.data.energy=3; s.rotation_euler=(.7,.3,0); sc.collection.objects.link(s)
cam=bpy.data.objects.new("c",bpy.data.cameras.new("c")); sc.collection.objects.link(cam); sc.camera=cam; cam.data.clip_start=r*.01; cam.data.clip_end=r*50
for i,d in enumerate([Vector((1,0,.1)),Vector((.7,1,.5)),Vector((.3,.2,1))]):
    cam.location=c+d.normalized()*4*r; cam.data.lens=60; cam.rotation_euler=(c-cam.location).to_track_quat("-Z","Y").to_euler()
    sc.render.filepath=f"{out}_{i}.png"; bpy.ops.render.render(write_still=True)
