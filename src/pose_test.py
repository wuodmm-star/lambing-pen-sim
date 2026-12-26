import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))+"/"
import bpy, sys, math, importlib
sys.path.insert(0,ROOT+"src"); import poses as P
from mathutils import Vector, Matrix, Euler
O=ROOT+"assets/"; tag=sys.argv[-1]
bpy.ops.wm.open_mainfile(filepath=O+f"rig/{tag}.blend"); sc=bpy.context.scene
ob=bpy.data.objects[tag]; arm=bpy.data.objects[tag+"_rig"]
L=[("stand",{**P.STAND,**P.N_UP},0,None),("walk",P.walk(.6),0,None),("eat",{**P.STAND,**P.N_EAT},0,None),("lookback",{**P.STAND,**P.back(1)},0,None),("paw",P.PAW("L",.5),0,None),("squat",P.SQUAT,0,None),
 ("sternal",P.STERNAL,12,None),("lateral",P.LATERAL,82,None),("latrest",P.LATERAL_REST,84,None),("lamb_stand",{**P.STAND,**P.N_UP},0,P.LAMB_SCALE),("lamb_flat",P.LAMB_FLAT,86,P.LAMB_SCALE),("lamb_dive",P.DIVE,0,P.LAMB_SCALE)]
import bmesh
mat=ob.data.materials[0]; col=0
for i,(n,p,roll,s) in enumerate(L):
    P.apply(arm,p,s); bpy.context.view_layer.update()
    me=bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get())); o=bpy.data.objects.new(n,me); sc.collection.objects.link(o)
    R=Matrix.Rotation(math.radians(roll),4,"Y"); me.transform(R); k=.5 if s else 1; me.transform(Matrix.Scale(k,4)); z=sorted(v.co.z for v in me.vertices)[len(me.vertices)//200]
    c=sum((v.co for v in me.vertices),Vector())/len(me.vertices); o.location=((i//4)*-1.9 if 0 else 0,0,0); r,cc=divmod(i,4)
    me.transform(Matrix.Translation((-c.x,-c.y,-z))); me.transform(Matrix.Rotation(math.radians(-55),4,"Z")); o.location=(cc*1.45,-r*1.75,0)
ob.hide_render=True
bpy.ops.mesh.primitive_plane_add(size=30)
w=bpy.data.worlds.new("w"); sc.world=w; w.use_nodes=True; w.node_tree.nodes["Background"].inputs[0].default_value=(.4,.42,.45,1)
l=bpy.data.objects.new("s",bpy.data.lights.new("s","SUN")); l.data.energy=2.5; l.rotation_euler=(.5,.5,0); sc.collection.objects.link(l)
cam=bpy.data.objects.new("c",bpy.data.cameras.new("c")); sc.collection.objects.link(cam); sc.camera=cam; cam.data.type="ORTHO"; cam.data.ortho_scale=6.1
c=Vector((2.1,-1.6,.2)); cam.location=c+Vector((0,-6,6)); cam.rotation_euler=(c-cam.location).to_track_quat("-Z","Y").to_euler()
sc.render.engine="CYCLES"; sc.cycles.samples=24; sc.cycles.use_denoising=True; sc.render.resolution_x=1400; sc.render.resolution_y=1050; sc.render.filepath=O+f"pose_{tag}.png"
pr=bpy.context.preferences.addons["cycles"].preferences; pr.compute_device_type="OPTIX"; pr.get_devices(); [setattr(x,"use",x.type=="OPTIX") for x in pr.devices]; sc.cycles.device="GPU"
bpy.ops.render.render(write_still=True)
