"""lamb body for the limp-lamb physics: bones of the render rig (with newborn proportions), flesh radius, and the height of the vulva of a lying / standing ewe"""
import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))+"/"
import bpy,sys,json,math,numpy as np
R=ROOT; sys.path.insert(0,R+"src"); import poses as P
from mathutils import Vector
bpy.ops.wm.read_factory_settings(use_empty=True)
with bpy.data.libraries.load(R+"assets/rig/animals.blend") as (a,b): b.objects=[o for o in a.objects]
for o in b.objects: bpy.context.scene.collection.objects.link(o)
out={}
def shape(o,arm,pose,sc):
    P.apply(arm,pose,sc); bpy.context.view_layer.update(); e=o.evaluated_get(bpy.context.evaluated_depsgraph_get()); m=e.to_mesh(); c=np.zeros(len(m.vertices)*3,np.float32); m.vertices.foreach_get("co",c); e.to_mesh_clear(); return c.reshape(-1,3)
def rot(a): c,s=math.cos(a),math.sin(a); return np.array([[c,0,s],[0,1,0],[-s,0,c]])
for k in("sheep","goatkid","goat"):
    o=bpy.data.objects[k]; arm=bpy.data.objects[("goat" if "goat" in k else k)+"_rig"]; B=arm.data.bones; S=P.LAMB_SCALE
    if k!="goat":
        c=shape(o,arm,{},S); gi={g.index:g.name for g in o.vertex_groups}; W={g:[] for g in gi.values()}
        for v in o.data.vertices:
            if v.groups: g=max(v.groups,key=lambda q:q.weight); W[gi[g.group]].append(v.index)
        d={}; TR={"pelvis","spine","chest"}; NE={"neck0","neck1","neck2"}; dom=np.array([gi[max(v.groups,key=lambda q:q.weight).group] if v.groups else "" for v in o.data.vertices])
        for n in P.ORDER:
            pb=arm.pose.bones[n]; h,t=np.array(pb.head),np.array(pb.tail); l=np.linalg.norm(t-h); ax=(t-h)/l
            grp=TR if n in TR else NE|{"chest"} if n in NE else {n}
            q=c[np.isin(dom,list(grp))]; al=(q-h)@ax; m=(al>-.1*l)&(al<1.1*l); q=q[m] if m.sum()>8 else np.array([h,t]); r=q-h; r=r-(r@ax)[:,None]*ax
            if n in NE: r=r[np.linalg.norm(r,axis=1)<.15] if (np.linalg.norm(r,axis=1)<.15).sum()>8 else r
            lo,hi=np.quantile(r,.04,0),np.quantile(r,.96,0); d[n]=dict(parent=B[n].parent.name,head=h.tolist(),tail=t.tolist(),cen=((lo+hi)/2).tolist(),half=((hi-lo)/2).tolist(),n=int(len(q)))
        ST={}; back=[P.d(-1,-.3),P.d(-1,-.1),P.d(-1,-.1),P.d(-1,-.1)]
        for case in("normal","one_leg_back","both_legs_back","head_back","breech","posterior"):
            q=dict(P.DIVE)
            if case=="one_leg_back": q.update(P.legs(back,[],"L"))
            if case=="both_legs_back": q.update(P.legs(back,[]))
            if case=="head_back": q.update(neck0=P.d(.75,.1,.6),neck1=P.d(0,.1,1),neck2=P.d(-.75,.1,.7),head=P.d(-1,-.05,.1))
            if case=="breech": q.update({b+"."+S:v for S in "LR" for b,v in zip(P.LIMB[4:],[P.d(1,-.35),P.d(.9,-.2),P.d(1,-.1),P.d(1,0)])})
            G=P.solve(arm,q); ST[case]={n:[list(r) for r in G[n]] for n in P.ORDER}
        # a relaxed newborn: half bent legs, straight back = middle of the joint ranges
        rel={**P.legs([P.d(-.3,-1),P.d(.45,-.9),P.d(.1,-1),P.d(.2,-1)],[P.d(.45,-1),P.d(-.55,-.9),P.d(.3,-1),P.d(.1,-1)]),**P.neck((1,.05),(1,.05),(1,.05),(1,-.35)),"tail1":P.d(-.8,-.6),"tail2":P.d(-.4,-1)}
        G=P.solve(arm,rel); ST["relaxed"]={n:[list(r) for r in G[n]] for n in P.ORDER}
        out[k]=dict(bones=d,start=ST,len=float(np.ptp(c[:,1])))
    if k!="goatkid":
        for nm,p,a in(("side",P.LATERAL,84),("side_rest",P.LATERAL_REST,84),("stand",P.STAND,0),("sternal",P.STERNAL,9)):
            c=shape(o,arm,p,{"spine":(1,1.1),"chest":(1,1.05)}); vul=np.array(arm.pose.bones["pelvis"].tail)+[0,.015,-.055]; M=rot(math.radians(a)); vul=vul-np.array([0,0,.58]); c=c-np.array([0,0,.58]); w=c@M.T; z0=np.partition(w[:,2],len(w)//150)[len(w)//150]; v=vul@M.T; print("VUL",k,nm,"behind origin %.3f side %.3f height %.3f"%(v[1],v[0],v[2]-z0),"rear end",round(float(np.quantile(w[:,1],.98)),3)); out.setdefault("vul",{})[k+"_"+nm]=[float(v[0]),float(v[1]),float(v[2]-z0)]
json.dump(out,open(R+"assets/rig/lamb_body.json","w"))
for k in("sheep","goatkid"):
    print("LEN",k,round(out[k]["len"],3)); [print("  ",n,v["parent"],np.round(v["head"],3),np.round(v["tail"],3),"cen",np.round(v["cen"],3),"half",np.round(v["half"],3),v["n"]) for n,v in out[k]["bones"].items() if not n.endswith(".R")]
