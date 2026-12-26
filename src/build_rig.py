# one common skeleton for sheep and goat. Output units: metres, nose to -Y, z=0 ground.
import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))+"/"
import bpy, sys, math, glob
from mathutils import Vector, Matrix
O=ROOT+"assets/"
def px(p): return Vector((0,-.025+(p[0]-250)*.000634,.082-(p[1]-1250)*.000634))
J={}
S=dict(pelvis=(352,1190),mid=(285,1200),chest=(205,1200),neckb=(170,1195),neckm=(146,1172),poll=(118,1148),nose=(52,1188),tailb=(402,1168),tailm=(425,1190),tailt=(452,1224),
 shoulder=(188,1240),elbow=(212,1283),carpus=(200,1322),ffet=(194,1360),fhoof=(184,1378),hip=(368,1212),stifle=(346,1280),hock=(379,1318),hfet=(373,1360),hhoof=(362,1378))
J["sheep"]={k:px(v) for k,v in S.items()}
def finish(tag, ob, joints, H):
    """joints: name->Vector or (L,R) pair for limbs. H: wanted height of the withers in metres"""
    sc=bpy.context.scene
    ob.name=tag; k=H/joints["withers_z"]
    M=Matrix.Scale(k,4); ob.data.transform(M)
    j={n:(v*k if isinstance(v,Vector) else tuple(a*k for a in v)) for n,v in joints.items() if n!="withers_z"}
    ad=bpy.data.armatures.new(tag+"_rig"); arm=bpy.data.objects.new(tag+"_rig",ad); sc.collection.objects.link(arm)
    bpy.context.view_layer.objects.active=arm; bpy.ops.object.mode_set(mode="EDIT"); eb=ad.edit_bones
    def B(n,h,t,p=None,con=False):
        b=eb.new(n); b.head=h; b.tail=t; b.roll=0
        if p: b.parent=eb[p]; b.use_connect=con
        return b
    B("root",j["pelvis"]+Vector((0,.01,0)),j["pelvis"]+Vector((0,.01,.08))).use_deform=False
    B("pelvis",j["pelvis"],j["tailb"],"root"); B("spine",j["pelvis"],j["mid"],"root"); B("chest",j["mid"],j["chest"],"spine")
    B("neck0",j["chest"],j["neckb"],"chest"); B("neck1",j["neckb"],j["neckm"],"neck0"); B("neck2",j["neckm"],j["poll"],"neck1"); B("head",j["poll"],j["nose"],"neck2")
    B("tail1",j["tailb"],j["tailm"],"pelvis"); B("tail2",j["tailm"],j["tailt"],"tail1")
    for i,s in enumerate("LR"):
        q=lambda n:j[n][i]
        B("f_up."+s,q("shoulder"),q("elbow"),"chest"); B("f_fore."+s,q("elbow"),q("carpus"),"f_up."+s); B("f_can."+s,q("carpus"),q("ffet"),"f_fore."+s); B("f_hoof."+s,q("ffet"),q("fhoof"),"f_can."+s)
        B("h_fem."+s,q("hip"),q("stifle"),"pelvis"); B("h_tib."+s,q("stifle"),q("hock"),"h_fem."+s); B("h_met."+s,q("hock"),q("hfet"),"h_tib."+s); B("h_hoof."+s,q("hfet"),q("hhoof"),"h_met."+s)
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT"); ob.select_set(True); arm.select_set(True); bpy.context.view_layer.objects.active=arm
    if tag=="goat":
        import collections
        def mp(n):
            side="L" if n.startswith("left") else "R"
            if n.startswith(("left","right")):
                f="f_" if "Leg2" in n else "h_"
                part=dict(Upper=("up","fem"),Lower=("fore","tib"),Foot=("can","met"),Toe=("hoof","hoof"))
                for k,v in part.items():
                    if k in n.split("LoRes")[1]: return f+v[0 if f=="f_" else 1]+"."+side
            for k,v in dict(Spine1="spine",Spine2="chest",Spine3="chest",Pelvis="pelvis",Neck01="neck0",Neck02="neck1",Neck03="neck2",Tail="tail1",World="pelvis").items():
                if k in n: return v
            return "head"
        names=[g.name for g in ob.vertex_groups]; W=[]
        for v in ob.data.vertices:
            d=collections.defaultdict(float)
            for g in v.groups: d[mp(names[g.group])]+=g.weight
            W.append(d)
        ob.vertex_groups.clear(); vg={b.name:ob.vertex_groups.new(name=b.name) for b in ad.bones if b.use_deform}
        for i,d in enumerate(W):
            t=sum(d.values()) or 1
            for k,w in d.items(): vg[k].add([i],w/t,"REPLACE")
        ob.parent=arm; m=ob.modifiers.new("Armature","ARMATURE"); m.object=arm
    else: bpy.ops.object.parent_set(type="ARMATURE_AUTO")
    n0=sum(1 for v in ob.data.vertices if sum(g.weight for g in v.groups)<.01)
    print("RIG",tag,"verts",len(ob.data.vertices),"unweighted",n0,"dims",[round(x,3) for x in ob.dimensions])
    for p in ob.data.polygons: p.use_smooth=True
    ob["withers"]=H
    bpy.ops.wm.save_as_mainfile(filepath=O+f"rig/{tag}.blend")
def merge(ob,d):
    import bmesh
    bm=bmesh.new(); bm.from_mesh(ob.data); n=len(bm.verts); bmesh.ops.remove_doubles(bm,verts=bm.verts,dist=d); print("merge",n,len(bm.verts)); bm.to_mesh(ob.data); bm.free()
    if ob.data.has_custom_normals: 
        bpy.context.view_layer.objects.active=ob; ob.select_set(True); bpy.ops.mesh.customdata_custom_splitnormals_clear()
# sheep
bpy.ops.wm.open_mainfile(filepath=O+"rig/lamb_raw.blend"); ob=bpy.data.objects["lamb"]
for o in list(bpy.data.objects):
    if o is not ob: bpy.data.objects.remove(o)
merge(ob,1e-5)
j=dict(J["sheep"]); X={"shoulder":.017,"elbow":.018,"carpus":.018,"ffet":.018,"fhoof":.018,"hip":.017,"stifle":.020,"hock":.018,"hfet":.018,"hhoof":.018}
for n,x in X.items(): j[n]=(j[n]+Vector((x,0,0)),j[n]+Vector((-x,0,0)))
j["withers_z"]=.129; finish("sheep",ob,j,.68)
# goat: joints from its own skeleton
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=glob.glob(O+"objaverse/glb/6efcfd71*")[0])
arm=[o for o in bpy.data.objects if o.type=="ARMATURE"][0]; g=[o for o in bpy.data.objects if o.name=="Object_64"][0]
# joint position in the raw mesh = weighted region centre, from bind: compare rest bone heads with the mesh box
h={b.name:b.head_local.copy() for b in arm.data.bones}
def H(s): return [v for k,v in h.items() if s in k][0]
for s in ["Pelvis","Spine1","Spine3","Neck01","Head_16","leftLeg2_LoResUpper","leftLeg2_LoResToe","leftLeg1_LoResFoot","Tail"]: print("G",s,[round(x,1) for x in H(s)])
bpy.ops.wm.open_mainfile(filepath=O+"rig/goat_raw.blend"); ob=bpy.data.objects["goat"]
for o in list(bpy.data.objects):
    if o is not ob: bpy.data.objects.remove(o)
merge(ob,1e-3)
V=[v.co for v in ob.data.vertices]
nose=min(V,key=lambda v:v.y).copy(); tail=max(V,key=lambda v:v.y).copy(); print("nose",nose,"tail",tail)
def pair(a,b): return (H("leftLeg"+a+"_LoRes"+b).copy(),H("rightLeg"+a+"_LoRes"+b).copy())
def tip(p): return tuple(Vector((q.x,q.y-5,max(q.z-3,.5))) for q in p)
nb=H("Neck01"); hd=H("Head_16"); 
j=dict(pelvis=H("Pelvis").copy(),mid=H("Spine2").copy(),chest=H("Spine3").copy(),neckb=H("Neck02").copy(),neckm=H("Neck03").copy(),poll=hd.copy(),nose=nose,tailb=H("Tail").copy(),tailm=(H("Tail")+tail)/2,tailt=tail,
 shoulder=pair("2","Upper"),elbow=pair("2","Lower"),carpus=pair("2","Foot"),ffet=pair("2","Toe"),fhoof=tip(pair("2","Toe")),hip=pair("1","Upper"),stifle=pair("1","Lower"),hock=pair("1","Foot"),hfet=pair("1","Toe"),hhoof=tip(pair("1","Toe")))
j["withers_z"]=max(v.z for v in V if abs(v.y-H("Spine3").y)<4); print("goat withers",j["withers_z"])
finish("goat",ob,j,.62)
