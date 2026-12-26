# raw (undeformed) mesh of each source model -> one joined, normalised object: nose to -Y, up +Z, feet on z=0
import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))+"/"
import bpy, sys, math
from mathutils import Vector, Matrix
a = sys.argv[sys.argv.index("--")+1:]
O=ROOT+"assets/"
import glob
for tag in a:
    uid={"sheep":"196bb78e","goat":"6efcfd71","lamb":"67abff74"}[tag]
    bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=glob.glob(O+f"objaverse/glb/{uid}*")[0])
    ms=[o for o in bpy.data.objects if o.type=="MESH" and "Ico" not in o.name]
    for o in ms:
        print("M",tag,o.name,len(o.data.vertices),[ (round(min(v.co[i] for v in o.data.vertices),2),round(max(v.co[i] for v in o.data.vertices),2)) for i in range(3)],[m.name for m in o.data.materials],"rot",[round(math.degrees(x)) for x in o.matrix_world.to_euler()],"sc",round(o.matrix_world.to_scale()[0],4))
    if tag=="lamb":
        for o in ms: o.data.transform(o.matrix_world)
    for o in ms:
        for m in list(o.modifiers): o.modifiers.remove(m)
        o.parent=None; o.matrix_world=Matrix.Identity(4); (o.vertex_groups.clear() if tag!='goat' else None)
    if tag=="goat": ms=[o for o in ms if len(o.data.vertices)>1000]
    for o in bpy.data.objects:
        o.select_set(o in ms)
    bpy.context.view_layer.objects.active=ms[0]; 
    if len(ms)>1: bpy.ops.object.join()
    ob=bpy.context.view_layer.objects.active; ob.name=tag
    for o in list(bpy.data.objects):
        if o is not ob: bpy.data.objects.remove(o)
    P=[v.co for v in ob.data.vertices]
    lo=Vector([min(p[i] for p in P) for i in range(3)]); hi=Vector([max(p[i] for p in P) for i in range(3)]); print("RAW",tag,lo,hi)
    bpy.ops.wm.save_as_mainfile(filepath=O+f"rig/{tag}_raw.blend")
    c=(lo+hi)/2; r=(hi-lo).length/2; sc=bpy.context.scene
    sc.render.engine="CYCLES"; sc.cycles.samples=12; sc.cycles.use_denoising=True; sc.render.resolution_x=600; sc.render.resolution_y=600
    w=bpy.data.worlds.new("w"); sc.world=w; w.use_nodes=True; w.node_tree.nodes["Background"].inputs[0].default_value=(.6,.65,.7,1)
    s=bpy.data.objects.new("s",bpy.data.lights.new("s","SUN")); s.data.energy=3; s.rotation_euler=(.7,.3,0); sc.collection.objects.link(s)
    cam=bpy.data.objects.new("c",bpy.data.cameras.new("c")); sc.collection.objects.link(cam); sc.camera=cam; cam.data.type="ORTHO"; cam.data.ortho_scale=2*r; cam.data.clip_start=r*.01; cam.data.clip_end=r*50
    for i,d in enumerate([Vector((1,0,0)),Vector((0,1,0)),Vector((0,0,1))]):
        cam.location=c+d*4*r; cam.rotation_euler=(-d).to_track_quat("-Z","Y").to_euler(); sc.render.filepath=O+f"rig/raw_{tag}_{i}.png"; bpy.ops.render.render(write_still=True)
