"""Blender: render chosen seconds of a simulated pen and write labels. blender -b --python src/render_pen.py -- jobs.json
job: npz, frames [s], out (folder), look (seed), cam (oblique|top|None), light (day|lamp|ir|None), res [w,h], samples"""
import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))+"/"
import bpy, sys, json, math, random, os, time, numpy as np
R=ROOT; sys.path.insert(0,R+"src")
import poses as P
from mathutils import Vector, Matrix
TX=R+"assets/tex/"
POSES=["STAND","WALK","EAT","LOOKBACK","PAW","SQUAT","KNEEL","STERNAL","STERNAL_LOW","LATERAL","LATERAL_REST","HEADUP","LICK","LAMB_FLAT","LAMB_STERNAL","LAMB_STAND","LAMB_WALK","LAMB_TRY","LAMB_NURSE","FEED"]
F={n:i for i,n in enumerate(["x","y","hd","pa","pb","bl","roll","ph","look","strain","part_s","lib","wet","blood","on"])}
import limp_use as LU
LIB={}
def lib(f):
    if f not in LIB: r=json.load(open(R+"runs/lib/"+f)); LIB[f]=(r["case"],r["cols"],np.array(r["T"],float))
    return LIB[f]
# ---------------------------------------------------------------- materials
def img(n,cs="sRGB"): i=bpy.data.images.load(TX+n,check_existing=True); i.colorspace_settings.name=cs; return i
def tiled(name,tex,scale,tint=(1,1,1),bump=1.):
    m=bpy.data.materials.new(name); m.use_nodes=True; N=m.node_tree.nodes; L=m.node_tree.links; b=N["Principled BSDF"]
    co=N.new("ShaderNodeTexCoord"); mp=N.new("ShaderNodeMapping"); mp.inputs["Scale"].default_value=(1/scale,)*3; L.new(co.outputs["UV"],mp.inputs[0])
    d=N.new("ShaderNodeTexImage"); d.image=img(tex+"_d.jpg"); L.new(mp.outputs[0],d.inputs[0]); mx=N.new("ShaderNodeMix"); mx.data_type="RGBA"; mx.blend_type="MULTIPLY"; mx.inputs[0].default_value=1; mx.inputs[7].default_value=(*tint,1); L.new(d.outputs[0],mx.inputs[6]); L.new(mx.outputs[2],b.inputs["Base Color"])
    r=N.new("ShaderNodeTexImage"); r.image=img(tex+"_r.jpg","Non-Color"); L.new(mp.outputs[0],r.inputs[0]); L.new(r.outputs[0],b.inputs["Roughness"])
    n=N.new("ShaderNodeTexImage"); n.image=img(tex+"_n.jpg","Non-Color"); L.new(mp.outputs[0],n.inputs[0]); nm=N.new("ShaderNodeNormalMap"); nm.inputs[0].default_value=bump; L.new(n.outputs[0],nm.inputs[1]); L.new(nm.outputs[0],b.inputs["Normal"])
    return m
def flat(name,c,rough=.6,metal=0.,trans=0.,emit=0.):
    m=bpy.data.materials.new(name); m.use_nodes=True; b=m.node_tree.nodes["Principled BSDF"]; b.inputs["Base Color"].default_value=(*c,1); b.inputs["Roughness"].default_value=rough; b.inputs["Metallic"].default_value=metal; b.inputs["Transmission Weight"].default_value=trans
    if emit: b.inputs["Emission Color"].default_value=(*c,1); b.inputs["Emission Strength"].default_value=emit
    return m
def vcol(name,rough=.85):
    m=bpy.data.materials.new(name); m.use_nodes=True; N=m.node_tree.nodes; a=N.new("ShaderNodeAttribute"); a.attribute_name="col"; m.node_tree.links.new(a.outputs[0],N["Principled BSDF"].inputs["Base Color"]); N["Principled BSDF"].inputs["Roughness"].default_value=rough; return m
def coat(m):
    """coat colour of one animal: dark face / legs, dirt, birth slime, blood at the rear, from the properties of the object"""
    N=m.node_tree.nodes; L=m.node_tree.links; b=next(n for n in N if n.type=="BSDF_PRINCIPLED"); old=next((l.from_socket for l in L if l.to_socket==b.inputs["Base Color"]),None); 
    for l in list(L):
        if l.to_socket in(b.inputs["Roughness"],b.inputs["Metallic"],b.inputs["Alpha"]): L.remove(l)
    b.inputs["Metallic"].default_value=0
    def at(n,t): a=N.new("ShaderNodeAttribute"); a.attribute_type=t; a.attribute_name=n; return a.outputs["Fac"]
    def mth(op,x,y=None,clamp=True):
        q=N.new("ShaderNodeMath"); q.operation=op; q.use_clamp=clamp
        for k,v in enumerate((x,y)):
            if v is None: continue
            if isinstance(v,(int,float)): q.inputs[k].default_value=v
            else: L.new(v,q.inputs[k])
        return q.outputs[0]
    def mix(f,a,c,mode="MIX"):
        q=N.new("ShaderNodeMix"); q.data_type="RGBA"; q.blend_type=mode; L.new(f,q.inputs[0]); L.new(a,q.inputs[6])
        if isinstance(c,tuple): q.inputs[7].default_value=(*c,1)
        else: L.new(c,q.inputs[7])
        return q.outputs[2]
    co=N.new("ShaderNodeTexCoord"); 
    def noise(sc,lo,hi,src="Object"):
        z=N.new("ShaderNodeTexNoise"); z.inputs["Scale"].default_value=sc; z.inputs["Detail"].default_value=4 if src=="Object" else 7; L.new(co.outputs[src],z.inputs["Vector"]); r=N.new("ShaderNodeMapRange"); r.inputs[1].default_value=lo; r.inputs[2].default_value=hi; L.new(z.outputs[0],r.inputs[0]); return r.outputs[0]
    c=mix(at("tintf","OBJECT"),old,(.62,.50,.34),"MULTIPLY")
    c=mix(mth("MULTIPLY",at("dirt","OBJECT"),noise(5,.40,.68)),c,(.16,.11,.065))
    geo=N.new("ShaderNodeNewGeometry"); sx=N.new("ShaderNodeSeparateXYZ"); L.new(geo.outputs["Normal"],sx.inputs[0]); c=mix(mth("MULTIPLY",mth("MULTIPLY",at("dust","OBJECT"),noise(3,.25,.75)),mth("ADD",sx.outputs[2],.25)),c,(.42,.33,.22))      # dust settles on the back
    c=mix(mth("MULTIPLY",at("wet","OBJECT"),at("slime","OBJECT")),c,(.43,.31,.14))                                  # yellow slime
    c=mix(mth("MULTIPLY",at("black","OBJECT"),mth("GREATER_THAN",mth("ADD",at("dark","GEOMETRY"),mth("MULTIPLY",noise(9,.35,.65),at("patch","OBJECT"))),.55)),c,(.022,.018,.016))
    c=mix(mth("MULTIPLY",mth("MULTIPLY",at("wet","OBJECT"),noise(48,.30,.75)),.45),c,(.17,.115,.05))    # wet strands
    c=mix(mth("MULTIPLY",mth("MULTIPLY",at("wet","OBJECT"),noise(15,.50,.68)),at("gore","OBJECT")),c,(.20,.024,.018))   # a little blood
    spots=mth("MULTIPLY",noise(11,.485,.555,"UV"),.92); dung=mth("MULTIPLY",at("dung","OBJECT"),mth("MAXIMUM",spots,mth("MULTIPLY",at("mud","GEOMETRY"),noise(19,.36,.54)))); c=mix(dung,c,(.075,.058,.026)); c=mix(mth("MULTIPLY",dung,noise(41,.50,.62)),c,(.030,.024,.012))       # droppings and wet litter sticking to the side it lies on
    c=mix(mth("MULTIPLY",mth("MULTIPLY",at("blood","OBJECT"),at("rear","GEOMETRY")),noise(9,.36,.52)),c,(.20,.022,.014))
    L.new(c,b.inputs["Base Color"]); L.new(mth("SUBTRACT",.88,mth("MULTIPLY",mth("MULTIPLY",at("wet","OBJECT"),mth("SUBTRACT",1.,dung)),.62)),b.inputs["Roughness"])
def mesh_obj(name,v,f,mat,col=None,uv=None,smooth=False):
    me=bpy.data.meshes.new(name); v=np.asarray(v,np.float32); f=np.asarray(f,np.int32); k=f.shape[1]
    me.vertices.add(len(v)); me.vertices.foreach_set("co",v.ravel()); me.loops.add(f.size); me.loops.foreach_set("vertex_index",f.ravel()); me.polygons.add(len(f)); me.polygons.foreach_set("loop_start",np.arange(0,f.size,k,dtype=np.int32)); me.update(calc_edges=True)
    if col is not None: a=me.attributes.new("col","FLOAT_COLOR","POINT"); a.data.foreach_set("color",np.c_[col,np.ones(len(col))].astype(np.float32).ravel())
    if uv is not None: l=me.uv_layers.new(name="UVMap"); l.data.foreach_set("uv",np.asarray(uv,np.float32).ravel())
    if smooth: me.polygons.foreach_set("use_smooth",np.ones(len(f),bool))
    me.materials.append(mat); o=bpy.data.objects.new(name,me); bpy.context.scene.collection.objects.link(o); return o
def quad(name,a,b,c,d,mat):
    A,B,C,D=[np.array(x,float) for x in(a,b,c,d)]; w=np.linalg.norm(B-A); h=np.linalg.norm(D-A); return mesh_obj(name,[A,B,C,D],[[0,1,2,3]],mat,uv=[[0,0],[w,0],[w,h],[0,h]])
def box(name,lo,hi,mat):
    x0,y0,z0=lo;x1,y1,z1=hi; v=[[x0,y0,z0],[x1,y0,z0],[x1,y1,z0],[x0,y1,z0],[x0,y0,z1],[x1,y0,z1],[x1,y1,z1],[x0,y1,z1]]; f=[[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7],[4,5,6,7],[3,2,1,0]]; V=np.array(v)[np.array(f)].reshape(-1,3); X,Y,Z=x1-x0,y1-y0,z1-z0
    uv=[]; [uv.extend([[0,0],[w,0],[w,h],[0,h]]) for w,h in((X,Z),(Y,Z),(X,Z),(Y,Z),(X,Y),(X,Y))]; return mesh_obj(name,V,np.arange(24).reshape(6,4),mat,uv=uv)
def tube(name,a,b,r,mat): 
    a=Vector(a);b=Vector(b); bpy.ops.mesh.primitive_cylinder_add(vertices=10,radius=r,depth=(b-a).length,location=(a+b)/2,rotation=(b-a).to_track_quat("Z","Y").to_euler()); o=bpy.context.object; o.data.materials.append(mat); o.name=name; return o
def straw(name,g,n,x0,x1,y0,y1,zf,mat,ln=(.05,.20),wd=.0015,hue=0.,dens=None,tilt=.12):
    """n bent stalks; dens: function giving the local probability"""
    c=np.c_[g.uniform(x0,x1,n),g.uniform(y0,y1,n)]
    if dens is not None: c=c[g.random(n)<dens(c)]; n=len(c)
    a=g.uniform(0,2*np.pi,n); l=g.uniform(*ln,n)[:,None]; t=g.normal(0,tilt,n); d=np.c_[np.cos(a),np.sin(a),np.sin(t)]; s=np.c_[-np.sin(a),np.cos(a),0*a]*g.uniform(.6,1.6,n)[:,None]*wd; z=zf(c)+g.uniform(.002,.03,n)+abs(np.sin(t))*l[:,0]/2; m=np.c_[c,z]; bow=np.c_[0*a,0*a,g.uniform(0,.12,n)]*l
    v=np.stack([m-d*l/2-s,m-d*l/2+s,m-s+bow,m+s+bow,m+d*l/2-s,m+d*l/2+s],1).reshape(-1,3); k=np.arange(n)[:,None]*6; f=np.r_[k+[0,1,3,2],k+[2,3,5,4]]
    base=np.array([[.62,.47,.22],[.50,.37,.16],[.72,.60,.34],[.34,.24,.11],[.45,.43,.18]])[g.integers(0,5,n)]*g.uniform(.6,1.15,n)[:,None]; base=base*(1-hue)+np.array([.25,.33,.12])*hue
    return mesh_obj(name,v,f,mat,col=np.repeat(base,6,0))
# ---------------------------------------------------------------- animals
def nk(a,b,c,h,s=0): return P.neck(a,b,c,h,s)
N_HUP=nk((1,.6),(.6,1),(.6,1),(1,.35)); N_GND=nk((1,-.35),(1,-.55),(1,-.35),(1,-.12)); N_NURSE=nk((1,.2),(1,.45),(1,.5),(1,.25))
def base_pose(n,st,v):
    """v: fixed habit of the animal (index % 4), the same number the pen simulation uses for the space the body needs"""
    side=1 if st[F["roll"]]>=0 else -1; ph=float(st[F["ph"]]); lk=float(st[F["look"]]); up=nk((1,.35),(.8,.8),(.6,1),(1,-.55),lk*.6)
    if n in("STAND","LAMB_STAND"): return {**P.STAND,**up}
    if n in("WALK","LAMB_WALK"): return P.walk(ph)
    if n=="EAT": return {**P.STAND,**nk((1,-.55),(.8,-1),(.7,-1),(.45,-1),.25*math.sin(ph*.35))}
    if n=="LOOKBACK": return {**P.STAND,**P.back(1 if v%2==0 else -1)}
    if n=="FEED": return {**P.STAND,**nk((1,-.10),(1,-.45),(.9,-.8),(.55,-1),.2*math.sin(ph*.35))}
    if n=="PAW": return P.PAW("L" if math.sin(ph*.2)>0 else "R",.5+.5*math.sin(ph))
    if n=="SQUAT": return P.SQUAT
    if n in("KNEEL","LAMB_TRY"): return P.KNEEL
    if n=="STERNAL": return {**P.STERNAL,**up}
    if n=="LAMB_STERNAL": return {**P.STERNAL,**nk((1,.2),(1,.5),(.8,.8),(1,-.5),lk*.6)}
    if n=="STERNAL_LOW": return {**P.STERNAL,**(N_GND if v==0 else {**P.back(-1 if v==2 else 1),"head":P.d(-.7,-.9,.6)})}
    if n=="LATERAL": return P.LATERAL
    if n=="LATERAL_REST": return P.LATERAL_REST
    if n=="HEADUP": return {**P.STAND,**N_HUP}
    if n=="LICK": return {**P.STAND,**nk((1,-.6),(.7,-1),(.6,-1),(.8,-1),.3*math.sin(ph*.7))}
    if n=="LAMB_FLAT": q=dict(P.LAMB_FLAT); q.update(nk((1,.1+.5*lk),(1,.1+.8*lk),(1,.1+lk),(1,-.2))); return q
    if n=="LAMB_NURSE": return {**P.STAND,**N_NURSE}
# joints that are written into the labels: (bone, end)
JOINTS=[("head","t"),("head","h"),("neck0","h"),("pelvis","h"),("pelvis","t")]+[(b+"."+q,e) for b,e in(("f_fore","h"),("f_can","h"),("f_hoof","t"),("h_tib","h"),("h_met","h"),("h_hoof","t")) for q in "LR"]
class Rig:
    def __init__(s,o,arm): s.o=o; s.arm=arm; me=o.data; s.n=len(me.vertices); me.calc_loop_triangles(); t=np.zeros(len(me.loop_triangles)*3,np.int32); me.loop_triangles.foreach_get("vertices",t); s.tri=t.reshape(-1,3); tl=np.zeros(len(me.loop_triangles)*3,np.int32); me.loop_triangles.foreach_get("loops",tl); uv=np.zeros(len(me.loops)*2,np.float32); me.uv_layers[0].data.foreach_get("uv",uv); s.uv=uv.reshape(-1,2)[tl.reshape(-1,3)]; w=np.zeros(s.n,np.float32); me.attributes["woolm"].data.foreach_get("value",w); s.wool=w; r=np.zeros(s.n,np.float32); me.attributes["rear"].data.foreach_get("value",r); s.rear=r; d=np.zeros(s.n,np.float32); me.attributes["dark"].data.foreach_get("value",d); s.dark=d; s.ntex=len(me.uv_layers)
    def bones(s,G,H,scale): return s.shape(None,scale,({n:Matrix([list(map(float,r)) for r in g]) for n,g in zip(P.ORDER,G)},H))
    def solve(s,pose): G=P.solve(s.arm,pose); return np.array([[list(r) for r in G[n]] for n in P.ORDER])
    def shape(s,pose,scale,GH=None):
        P.apply(s.arm,pose,scale) if GH is None else P.place(s.arm,GH[0],scale,GH[1]); bpy.context.view_layer.update(); e=s.o.evaluated_get(bpy.context.evaluated_depsgraph_get()); m=e.to_mesh(); c=np.zeros(len(m.vertices)*3,np.float32); m.vertices.foreach_get("co",c); e.to_mesh_clear(); B=s.arm.pose.bones; s.vul=np.array(B["pelvis"].tail); s.cdir=np.array((B["pelvis"].tail-B["pelvis"].head).normalized()); s.jt=np.array([B[b].tail if e=="t" else B[b].head for b,e in JOINTS]); return c.reshape(-1,3)
def rot(ax,a): c,s=math.cos(a),math.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]]) if ax=="x" else np.array([[c,0,s],[0,1,0],[-s,0,c]]) if ax=="y" else np.array([[c,-s,0],[s,c,0],[0,0,1]])
def press(w,tri,f=1.,ground=0.):
    """soft flesh on the ground: the body sinks together a little, flattens where it touches and bulges sideways"""
    w=w.copy(); n=np.zeros_like(w); q=w[tri]; m=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]); [np.add.at(n,tri[:,k],m) for k in range(3)]; n/=np.linalg.norm(n,axis=1)[:,None]+1e-12; z=w[:,2]-ground; low=np.exp(-np.clip(z,0,None)/.030)*f; w[:,:2]+=n[:,:2]*(low*.011)[:,None]; w[:,2]=ground+np.where(z<.16,z*(1-.13*f*np.clip((.16-z)/.10,0,1)),z); w[:,2]=np.maximum(w[:,2],ground+.003+.002*np.sin(w[:,0]*90)*np.cos(w[:,1]*70)); return w
def smears(c,tri,g,n):
    """where dung sticks: the side on the ground, and smears on flanks, belly and legs from struggling in the litter"""
    m=np.clip((.060-c[:,2])/.040,0,1); ar=np.linalg.norm(np.cross(c[tri[:,1]]-c[tri[:,0]],c[tri[:,2]]-c[tri[:,0]]),axis=1); p=c[tri[g.choice(len(tri),n,p=ar/ar.sum())]].mean(1)
    for q in p: d=(c-q)@rot("z",g.uniform(0,3.1)); m=np.maximum(m,np.clip(1.5-np.sqrt((d[:,0]/g.uniform(.035,.095))**2+(d[:,1]/g.uniform(.02,.055))**2+(d[:,2]/.05)**2),0,1)*g.uniform(.6,1))
    return m
def bits(w,tri,mask,seed,n,amount):
    """straw and crumbs of dung on the skin (same points every time)"""
    g=np.random.default_rng(seed); ar=np.linalg.norm(np.cross(w[tri[:,1]]-w[tri[:,0]],w[tri[:,2]]-w[tri[:,0]]),axis=1); p=(mask[tri].mean(1)+.25)*ar; T=tri[g.choice(len(tri),n,p=p/p.sum())]; b=g.dirichlet((1,1,1),n); q=w[T]; c=(q*b[:,:,None]).sum(1); nr=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]); nr/=np.linalg.norm(nr,axis=1)[:,None]+1e-9; t=np.cross(nr,g.normal(0,1,(n,3))); t/=np.linalg.norm(t,axis=1)[:,None]+1e-9; u=np.cross(nr,t); on=(g.random(n)<amount*1.1)[:,None]; straw=g.random(n)<.72
    l=np.where(straw,g.uniform(.018,.055,n),g.uniform(.004,.015,n))[:,None]*on; wd=np.where(straw,.0017,1.)[:,None]*np.where(straw[:,None],on,l*.8); h=np.where(straw,.003,.0035)[:,None]*on; c=c+nr*.0015
    v=np.stack([c-t*l-u*wd,c-t*l*.6+u*wd+nr*h*.6,c+nr*h*1.6,c+t*l-u*wd*.6+nr*h*.5,c+t*l*.7+u*wd],1).reshape(-1,3); v[:,2]=np.maximum(v[:,2],.002); k=np.arange(n)[:,None]*5; f=np.r_[k+[0,1,2],k+[0,2,3],k+[1,4,2],k+[2,4,3]]; col=np.where(straw[:,None],np.array([.52,.40,.18]),np.array([.045,.035,.016]))*g.uniform(.6,1.2,n)[:,None]; return v,f,np.repeat(col,5,0)
class Beast:
    def __init__(s,sc,i,kind,lamb,look):
        r=s.r=random.Random(look*100+i); s.i=i; s.kind=kind; s.lamb=lamb; s.rig=sc.rigs["sheep" if kind!="goat" else ("goatkid" if lamb else "goat")]; me=s.rig.o.data.copy(); s.o=bpy.data.objects.new(f"a{i}",me); sc.c.collection.objects.link(s.o); o=s.o
        o["black"]=1. if kind=="black" else 0.; o["patch"]=r.choice([0.,.0,.5]); o["dirt"]=r.uniform(.15,.95)*(0.3 if lamb else 1); o["tintf"]=r.uniform(.0,.75)*(.4 if lamb else 1); o["dust"]=r.uniform(0,.7)*(.2 if lamb else 1); o["wet"]=0.; o["blood"]=0.; g=random.Random(int(look*131+i)); s.slime=g.choice([g.uniform(.05,.4),g.uniform(.3,.9)]); s.gore=g.choice([0.,g.uniform(.1,.5),g.uniform(.4,.95)]); o["slime"]=s.slime if lamb else 0.; o["gore"]=s.gore if lamb else 0.      # clean pinkish white ... yellow, without ... with much blood
        s.k=r.uniform(.92,1.08)*(r.uniform(.46,.56) if lamb else 1); s.fat=r.uniform(1.0,1.22); sz=sc.m.get("size"); s.k,s.fat=sz[i] if sz else (s.k,s.fat); s.key=None; s.t=None; g=np.random.default_rng(look*77+i); s.wb=r.uniform(60,330); s.plac=r.random()<.6; s.lk=r.uniform(.40,.47); s.seed=r.random()
        # hair: fixed points on the skin
        T=s.rig.tri; nh=0 if lamb else (26000 if kind=="goat" else 24000); w=s.rig.wool[T].min(1)*sc.area(s.rig); 
        if nh: s.hf=g.choice(len(T),nh,p=w/w.sum()); b=g.random((nh,2)); q=b.sum(1)>1; b[q]=1-b[q]; s.hb=np.c_[1-b.sum(1),b]; s.hr=g.normal(0,1,(nh,3)); s.hl=g.uniform(.5,1.3,nh)
        s.parts=None
    def world(s,v,st,z): c=v@rot("y",s.a).T; return c
    def set(s,sc,st):
        o=s.o; n=lambda k:POSES[int(st[F[k]])]; key=tuple(np.round(st,3)); 
        for k in("wet","blood"): o[k]=float(st[F[k]])
        if s.lamb and st[F["blood"]]==0: o["blood"]=0.
        o.update_tag()
        if key==s.key: return
        s.key=key; rr=s.i%4; p=P.mix(base_pose(n("pa"),st,rr),base_pose(n("pb"),st,rr),float(st[F["bl"]])) if n("pa")!=n("pb") else base_pose(n("pa"),st,rr); p=P.jitter(p,random.Random(int(s.seed*9e5)),.035)
        big=1. if st[F["blood"]]>0 else s.fat; sl=dict(P.LAMB_SCALE) if s.lamb else {"spine":(1,big),"chest":(1,(big+1)/2)}
        if s.lamb and int(st[F["lib"]])>=0: s.k=LU.lamb_scale(int(st[F["lib"]]))
        if s.lamb and "LAMB_FLAT" in(n("pa"),n("pb")): s.limp(sc,st,p,sl,n); return
        c=s.rig.shape(p,sl); s.rig_jt=s.rig.jt.copy(); vul=s.rig.vul.copy(); cd=s.rig.cdir.copy(); roll=float(st[F["roll"]])*math.radians(84); a=roll if abs(roll)>.02 else (math.radians(9)*(1 if s.i%2==0 else -1) if "STERNAL" in n("pb") else 0.); Ry=rot("y",a); Rz=rot("z",float(st[F["hd"]])+math.pi/2); M=(Rz@Ry)*s.k; w=c@M.T; z0=np.partition(w[:,2],len(w)//150)[len(w)//150]; ax=M@np.array([0,0,LU.AXIS["goat" if s.kind=="goat" else "sheep"]]); off=np.array([st[F["x"]]-ax[0],st[F["y"]]-ax[1],-z0-.004]); 
        ctr=np.zeros(3); w=w+off; s.o.data.vertices.foreach_set("co",w.astype(np.float32).ravel()); s.o.data.update(); s.w=w; s.M=M; s.off=off; s.jw=s.rig_jt@M.T+off
        if s.lamb: s.stick(sc,st)
        else: s.hair(sc,w)
        s.birth(sc,st,vul,cd,n)
    def limp(s,sc,st,p,sl,n):
        """a lamb lying without muscle tone: bones from the limp-lamb physics, flesh pressed flat on the ground"""
        li=int(st[F["lib"]]); q=li if li>=0 else int(s.seed*1000); side=1 if (st[F["roll"]]>0 or(st[F["roll"]]==0 and s.seed>.5)) else -1; s.side=getattr(s,"side",side) if st[F["roll"]]==0 else side; side=s.side
        r=LU.get("goatkid" if s.kind=="goat" else "sheep","side",LU.case_of(sc.libs[li]) if li>=0 else "normal",side,q); ag=float(st[F["ph"]]) if li>=0 and st[F["wet"]]>.9 else 99.; G,H=LU.at_u(r,.1+(float(r["U"][-1])-.1)*ag) if ag<1 else LU.at_t(r,ag-1); C=r["chest"]          # the hind legs slip out in the first second
        bl=float(st[F["bl"]]) if n("pb")!=n("pa") else 0.; wl=(1-bl) if n("pa")=="LAMB_FLAT" else bl; lk=float(st[F["look"]]) if n("pa")=="LAMB_FLAT" else 0.; H=H-np.array([C[0],C[1],0.])
        if wl<1 or lk>.02:
            a=math.radians(84)*float(st[F["roll"]]); T=rot("z",math.pi)@rot("y",a); Gp=T@s.rig.solve(p); w=np.full(len(P.ORDER),1-wl); 
            for i,b in enumerate(P.ORDER):
                if b[:4] in("neck","head"): w[i]=max(w[i],.7*lk)
            w=w[:,None,None]; G=LU.ortho(G*(1-w)+Gp*w); hp=T@(np.array(s.rig.arm.data.bones["pelvis"].head_local)-np.array([0,0,LU.AXIS["goatkid" if s.kind=="goat" else "sheep"]])); hp[2]=H[2]*.9+.05; H=H*wl+hp*(1-wl)
        c=s.rig.bones(G,H,sl)*s.k; jt=s.rig.jt*s.k; Rz=rot("z",float(st[F["hd"]])-math.pi/2); w=c@Rz.T; s.jw=jt@Rz.T+np.array([st[F["x"]],st[F["y"]],0])
        if wl<.99: lo=np.partition(w[:,2],len(w)//60)[len(w)//60]; w[:,2]-=lo*(1-wl); s.jw[:,2]-=lo*(1-wl)
        w=press(w,s.rig.tri,wl)+np.array([st[F["x"]],st[F["y"]],0]); s.o.data.vertices.foreach_set("co",w.astype(np.float32).ravel()); s.o.data.update(); s.w=w; s.M=Rz*s.k; s.off=np.array([st[F["x"]],st[F["y"]],0.]); s.pv=None; s.stick(sc,st)
    def stick(s,sc,st):
        """droppings on the side the lamb was born on, straw and crumbs glued to the wet coat; the mother licks most of it away"""
        if not hasattr(s,"mud"):
            li=int(st[F["lib"]]); side=1 if st[F["roll"]]>=0 else -1; r=LU.get("goatkid" if s.kind=="goat" else "sheep","side",LU.case_of(sc.libs[li]) if li>=0 else "normal",side,max(li,0)); c=s.rig.bones(*LU.at_t(r,99.),P.LAMB_SCALE)*s.k; g=np.random.default_rng(int(s.seed*1e6)); s.mud=smears(c,s.rig.tri,g,int(g.integers(9,22))); a=s.o.data.attributes.new("mud","FLOAT","POINT"); a.data.foreach_set("value",s.mud.astype(np.float32)); s.dg=s.r.uniform(.6,1.1); s.sk=None
        wet=float(st[F["wet"]]); d=s.dg*min(1,.45+float(st[F["ph"]])/60. if wet>.97 else 1)*(.25+.75*wet); s.o["dung"]=d; s.o.update_tag(); v,f,col=bits(s.w,s.rig.tri,s.mud,int(s.seed*1e6),int(70*s.dg),d)
        if s.sk is None: s.sk=mesh_obj(s.o.name+"_s",v,f,sc.mst,col=col)
        else: s.sk.data.vertices.foreach_set("co",v.astype(np.float32).ravel()); s.sk.data.update()
    def hair(s,sc,w):
        T=s.rig.tri[s.hf]; q=w[T]; pt=(q*s.hb[:,:,None]).sum(1); nr=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]); nr/=np.linalg.norm(nr,axis=1)[:,None]+1e-9; goat=s.kind=="goat"
        dn=np.array([0,0,-1.]); tg=dn-nr*(nr@dn)[:,None]; tg/=np.linalg.norm(tg,axis=1)[:,None]+.15
        L=(.085 if goat else .017)*s.hl[:,None]; d=(tg*1.+nr*.20+s.hr*.10) if goat else (nr*.55+s.hr*.55); d/=np.linalg.norm(d,axis=1)[:,None]; sd=np.cross(nr if goat else d,d if goat else s.hr); sd/=np.linalg.norm(sd,axis=1)[:,None]+1e-9; wd=(.0045 if goat else .0085)
        tip=pt+d*L; tip[:,2]=np.maximum(tip[:,2],.004); v=np.stack([pt-sd*wd-nr*.004,pt+sd*wd-nr*.004,tip],1).reshape(-1,3); 
        if s.t is None:
            uv=(s.rig.uv[s.hf]*s.hb[:,:,None]).sum(1); s.t=mesh_obj(s.o.name+"_h",v,np.arange(len(v)).reshape(-1,3),s.o.data.materials[0],uv=np.repeat(uv,3,0)); me=s.t.data; me.uv_layers[0].name=s.o.data.uv_layers[0].name
            for u in list(s.o.data.uv_layers)[1:]: l=me.uv_layers.new(name=u.name); l.data.foreach_set("uv",np.repeat(uv,3,0).astype(np.float32).ravel())
            for nm in("dark","rear"): a=me.attributes.new(nm,"FLOAT","POINT"); a.data.foreach_set("value",np.repeat(getattr(s.rig,nm)[T].mean(1),3).astype(np.float32))
            for k in("black","patch","dirt","tintf","wet","dust"): s.t[k]=s.o[k]
        else: s.t.data.vertices.foreach_set("co",v.astype(np.float32).ravel()); s.t.data.update()
        s.t["blood"]=s.o["blood"]; s.t.update_tag()
    def birth(s,sc,st,vul,cd,n):
        if s.parts:
            for o in s.parts: bpy.data.objects.remove(o,do_unlink=True)
        s.parts=[]; s.pv=None; ps=float(st[F["part_s"]]); V=vul+np.array([0,.015,-.055]); back=np.array([0,1.,0])   # tail side is +y
        def add(v,f,mat,at=None,uv=None): 
            w=(V+v)@s.M.T+s.off; o=mesh_obj("part",w,f,mat,smooth=True,uv=uv); s.parts.append(o); return o,w
        if ps>=0:
            case,cols,T=lib(sc.libs[int(st[F["lib"]])]); x=min(ps,T[-1,0]); g=lambda c: float(np.interp(x,T[:,0],T[:,cols.index(c)])); rear=case in("posterior","breech"); lead=dict(nose=g("nose"),hoofF=g("hoofF"),hoofH=g("hoofH"),tail=g("tail"),hips=g("hips"))
            rk="goatkid" if s.kind=="goat" else "sheep"; R=sc.rigs[rk]; li=int(st[F["lib"]]); lk=LU.lamb_scale(li); ca=LU.case_of(sc.libs[li])
            if case=="breech": ext=lead["tail"]-.04
            elif rear: ext=max(lead["hoofH"],lead["hips"]+.24)
            else: ext=max(lead["hoofF"],lead["nose"]) if case!="both_legs_back" else lead["nose"]
            if ext>.005:
                # what is outside hangs and lies on the ground as the limp-lamb physics leaves it
                Vw=V@s.M.T+s.off; rl=float(st[F["roll"]]); a=abs(rl); a=a*a*(3-2*a); side=1 if rl>=0 else -1; flat_=LU.get(rk,"side",ca,side,li); G,H=LU.at_u(flat_,ext/lk-float(flat_["L"])); h=float(flat_["h"])
                if a<.98:
                    o_=LU.get(rk,"up" if Vw[2]>.42 else "sternal",ca,1,li); G2,H2=LU.at_u(o_,ext/lk-float(o_["L"])); G=LU.ortho(G*a+G2*(1-a)); H=H*a+H2*(1-a); h=h*a+float(o_["h"])*(1-a)
                c=R.bones(G,H,P.LAMB_SCALE)*lk; dz=Vw[2]-h*lk; Rz=rot("z",float(st[F["hd"]])+math.pi/2); y=c[:,1].copy(); w=c@Rz.T; w[:,:2]+=Vw[:2]; w[:,2]+=dz*(1-a+a*np.exp(-np.clip(y,0,None)/.12)); w=press(w,R.tri,1.)
                T3=R.tri; keep=(y[T3]>-.10).any(1); f=T3[keep]; me=R.o.data; o=mesh_obj("part",w[f].reshape(-1,3),np.arange(f.size).reshape(-1,3),me.materials[0],uv=R.uv[keep].reshape(-1,2),smooth=True); o.data.uv_layers[0].name=me.uv_layers[0].name
                for u in list(me.uv_layers)[1:]: l=o.data.uv_layers.new(name=u.name); l.data.foreach_set("uv",R.uv[keep].reshape(-1).astype(np.float32))
                mud=smears(w,R.tri,np.random.default_rng(li),12)*np.clip(y/.10,0,1)*np.clip((.20-w[:,2])/.05,0,1)
                for nm,val in(("dark",R.dark),("rear",R.dark*0),("mud",mud)): at_=o.data.attributes.new(nm,"FLOAT","POINT"); at_.data.foreach_set("value",val[f].reshape(-1).astype(np.float32))
                for k,v in dict(black=1. if s.kind=="black" else 0.,patch=0.,dirt=0.,tintf=.3,dust=0.,wet=.95,blood=0.,dung=.75,slime=sc.newborn_look(li)[0],gore=sc.newborn_look(li)[1]).items(): o[k]=v
                s.parts.append(o); out=(y>.0); s.pv=w[out]
                if mud.max()>.5: v,f,col=bits(w,T3[keep],mud,li+5,26,.8); s.parts.append(mesh_obj("part_s",v,f,sc.mst,col=col))
            if ps<s.wb and case not in("breech",):
                r=.022+.04*min(1,ps/90.); u=np.linspace(0,2*np.pi,15)[:-1]; h=np.linspace(-1,1,10); v=np.array([[r*math.sqrt(max(0,1-z*z))*math.cos(t),.02+r*.9+r*math.sqrt(max(0,1-z*z))*math.sin(t),-r*1.35*z-r*.8] for z in h for t in u]); f=np.array([[i*14+j,i*14+(j+1)%14,(i+1)*14+(j+1)%14,(i+1)*14+j] for i in range(9) for j in range(14)]); o,w=add(v,f,sc.mbag); s.pv=w if s.pv is None else np.r_[s.pv,w]
        elif st[F["blood"]]>0 and s.plac and not s.lamb:
            m=18; ln=.10+.22*s.seed; stand=abs(st[F["roll"]])<.3; v=[]; 
            for i in range(m):
                q=i/(m-1); rr=.007+.020*math.sin(q*3)*(.6+.4*math.sin(q*17+s.seed*9))
                for j in range(8): t=j/8*2*math.pi; v.append([rr*math.cos(t),.03+(.02 if stand else ln*q)+rr*math.sin(t)*(1 if stand else .5),-(ln*q if stand else .03*q)+(0 if stand else rr*math.sin(t))])
            add(np.array(v),np.array([[i*8+j,i*8+(j+1)%8,(i+1)*8+(j+1)%8,(i+1)*8+j] for i in range(m-1) for j in range(8)]),sc.mblood)
class Scene:
    def area(s,rig):
        if not hasattr(rig,"ar"): c=np.zeros(rig.n*3,np.float32); rig.o.data.vertices.foreach_get("co",c); c=c.reshape(-1,3); q=c[rig.tri]; rig.ar=np.linalg.norm(np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]),axis=1)
        return rig.ar
    def __init__(s,job):
        bpy.ops.wm.read_factory_settings(use_empty=True); s.c=bpy.context.scene; r=s.r=random.Random(job["look"]); g=s.g=np.random.default_rng(job["look"])
        z=np.load(job["npz"],allow_pickle=True); s.S=z["S"]; m=s.m=json.loads(str(z["meta"])); s.libs=m["lib"]; W,D=m["W"],m["D"]; s.job=job
        with bpy.data.libraries.load(R+"assets/rig/animals.blend") as (a,b): b.objects=[o for o in a.objects]
        for o in b.objects:
            s.c.collection.objects.link(o); o.hide_render=True
            if o.type=='ARMATURE': o.location.z-=60                  # the templates must not stand in the pen: they hid animals from the visibility test
        s.rigs={k:Rig(bpy.data.objects[k],bpy.data.objects[("goat" if "goat" in k else k)+"_rig"]) for k in("sheep","goat","goatkid")}
        for mt in {o.data.materials[0] for o in b.objects if o.type=="MESH"}: coat(mt)
        k=r.random(); s.mbag=flat("bag",(.42+.2*k,.13+.17*k,.05+.06*k),.07,trans=.35+.4*k); s.mblood=flat("plac",(.13,.026,.024),.25)
        H=s.H=r.uniform(2.5,3.3); light=s.light=job.get("light") or r.choice(["day","day","lamp","ir","ir"]); wall=r.choice(["brick_wall_003","brick_wall_10","brick_wall_006","clay_plaster","concrete_wall_004","concrete_block_wall_03","clay_block_wall"]); mw=tiled("wall",wall,r.uniform(1.6,2.6),[r.uniform(.6,1)]*3); mf=tiled("floor",r.choice(["brown_mud_dry","brown_mud_02","brown_mud_leaves_01","brown_mud_03","concrete_floor"]),r.uniform(1.2,2.2),[r.uniform(.35,.8)]*3); mm=tiled("roof","box_profile_metal_sheet",1.5,[r.uniform(.4,.9)]*3); mp=tiled("plank",r.choice(["brown_planks_05","brown_planks_08"]),1.2,[r.uniform(.5,1)]*3); ms=flat("steel",[r.uniform(.12,.4)]*3,.45,.8); s.mst=vcol("straw")
        # floor a little uneven
        nx,ny=60,50; X,Y=np.meshgrid(np.linspace(-.3,W+.3,nx),np.linspace(-.3,D+.3,ny)); q=[g.uniform(.6,2.4,4) for _ in range(3)]; fz=lambda x,y: .012*sum(np.sin(a*x*2+b*4)*np.cos(c*y*2+d*3) for a,b,c,d in q)-.02; Z=fz(X,Y); id=np.arange(nx*ny).reshape(ny,nx); f=np.stack([id[:-1,:-1],id[:-1,1:],id[1:,1:],id[1:,:-1]],-1).reshape(-1,4); V=np.c_[X.ravel(),Y.ravel(),Z.ravel()]; mesh_obj("floor",V,f,mf,uv=V[f.ravel()][:,:2],smooth=True)
        # bedding straw in patches
        ph=g.uniform(0,6,4); den=r.uniform(.12,1.); dn=lambda c: np.clip(den*(.55+.6*np.sin(c[:,0]*1.3+ph[0])*np.cos(c[:,1]*1.7+ph[1])+.35*np.sin(c[:,0]*3.1+ph[2])*np.sin(c[:,1]*2.7+ph[3])),.02,1); s.straw=straw("bed",g,int(W*D*2600),0,W,0,D,lambda c:np.maximum(fz(c[:,0],c[:,1]),0)-.004,s.mst,dens=dn)
        # dung pellets
        nd=int(W*D*r.uniform(5,60)); c=np.c_[g.uniform(0,W,nd),g.uniform(0,D,nd)]; v=np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]])*.008; f=np.array([[0,2,4],[2,1,4],[1,3,4],[3,0,4],[2,0,5],[1,2,5],[3,1,5],[0,3,5]]); mesh_obj("dung",(np.c_[c,np.maximum(fz(c[:,0],c[:,1]),0)+.006][:,None]+v).reshape(-1,3),(np.arange(nd)[:,None,None]*6+f).reshape(-1,3),flat("dg",(.035,.024,.014)),smooth=True)
        t=.12; hb=r.uniform(.8,1) ; openfront=r.random()<.65; s.walls=[]
        def wallbox(a,b,win):
            """a->b along the floor, optionally with a window"""
            a=np.array(a,float);b=np.array(b,float); L=np.linalg.norm(b-a); u=(b-a)/L; nrm=np.array([u[1],-u[0]])*t
            def seg(p,q,z0,z1):
                A=a+u*p;B=a+u*q; lo=np.minimum(np.minimum(A,B),np.minimum(A+nrm,B+nrm)); hi=np.maximum(np.maximum(A,B),np.maximum(A+nrm,B+nrm)); box("w",(*lo,z0),(*hi,z1),mw)
            if win and L>2.5: p=r.uniform(.8,L-1.8); w=r.uniform(.6,1.1); z0=r.uniform(1.2,1.6); seg(0,p,0,H); seg(p+w,L,0,H); seg(p,p+w,0,z0); seg(p,p+w,min(z0+.7,H-.1),H)
            else: seg(0,L,0,H)
        wallbox((W,D),(0,D),r.random()<.5); wallbox((0,D),(0,0),r.random()<.4); wallbox((W,0),(W,D),r.random()<.4)
        def fence(a,b):
            for z in np.linspace(.18,1.1,5): tube("rail",(*a,z),(*b,z),.018,ms if s.steel else mp)
            k=max(2,int(math.dist(a,b)/1.6)); [tube("post",(a[0]+(b[0]-a[0])*i/k,a[1]+(b[1]-a[1])*i/k,0),(a[0]+(b[0]-a[0])*i/k,a[1]+(b[1]-a[1])*i/k,1.2),.03,ms if s.steel else mp) for i in range(k+1)]
        s.steel=r.random()<.6
        if openfront: fence((0,-.03),(W,-.03)); box("lintel",(0,-.15,H-.25),(W,-.03,H),mp); quad("yard",(-20,-20,-.05),(W+20,-20,-.05),(W+20,-.1,-.05),(-20,-.1,-.05),mf)
        else: wallbox((0,0),(W,0),True)
        # roof with light strips
        y=-.5; 
        while y<D+.3:
            w=r.uniform(.9,1.3); strip=light=="day" and r.random()<.22
            if strip: quad("strip",(-.3,y,H),(W+.3,y,H),(W+.3,y+w,H),(-.3,y+w,H),flat("pl",(.85,.88,.85),.3,trans=.0,emit=0) if False else sheet(s))
            else: quad("roof",(-.3,y,H+.01),(W+.3,y,H+.01),(W+.3,y+w,H+.01),(-.3,y+w,H+.01),mm)
            y+=w
        for y in np.arange(.8,D,1.6): tube("beam",(-.1,y,H-.08),(W+.1,y,H-.08),.05,mp)
        # hay rack + trough + bucket
        hue=r.uniform(.1,.7); s.obst=[]
        for k in m["rack"].split(","):
         if k=="back": x0,x1,y0,y1=.4,W-.4,D-.42,D-.08
         elif k=="left": x0,x1,y0,y1=.08,.42,.6,D-.4
         else: x0,x1,y0,y1=W-.42,W-.08,.6,D-.4
         s.obst.append(("trough",x0,x1,y0,y1,.20)); box("trough",(x0,y0,0.0),(x1,y1,.20),mp if r.random()<.5 else flat("cem",[r.uniform(.2,.4)]*3,.9)); hh=lambda c: .22+.13*np.clip(np.sin(c[:,0]*2.3+ph[0])*np.cos(c[:,1]*2.1)+.6,0,1); straw("hay",g,int((x1-x0)*(y1-y0)*9000),x0+.02,x1-.02,y0+.02,y1-.02,lambda c:hh(c)*g.random(len(c))**.3,s.mst,ln=(.08,.28),wd=.0018,hue=hue,tilt=.5)
        w=m["water"]; bx=min(max(w[0],.25),W-.25); s.obst.append(("bucket",bx-.17,bx+.17,.11,.45,.30)); bpy.ops.mesh.primitive_cylinder_add(vertices=24,radius=.2,depth=.3,location=(min(max(w[0],.25),W-.25),.28,.15)); bpy.context.object.data.materials.append(flat("bucket",r.choice([(.03,.03,.03),(.05,.12,.35),(.4,.08,.05),(.3,.3,.3)]),.4)); bpy.ops.mesh.primitive_cylinder_add(vertices=24,radius=.185,depth=.01,location=(min(max(w[0],.25),W-.25),.28,.302)); bpy.context.object.data.materials.append(flat("water",(.03,.035,.03),.05))
        s.lights(W,D,H); s.camera(W,D,H)
        s.libof=np.where(s.S[...,F["on"]]>0,s.S[...,F["lib"]],-1).max(0).astype(int).tolist(); s.B=[Beast(s,i,k,l,job["look"]) for i,(k,l) in enumerate(zip(m["kinds"],m["is_lamb"]))]
    def lights(s,W,D,H):
        r=s.r; w=bpy.data.worlds.new("w"); s.c.world=w; w.use_nodes=True; N=w.node_tree.nodes; bg=N["Background"]; e=N.new("ShaderNodeTexEnvironment"); e.image=img(r.choice(["dry_hay_field","farmland_overcast","horn-koppe_snow","hausdorf_clear_sky","farm_sunset"])+".hdr","Linear Rec.709"); w.node_tree.links.new(e.outputs[0],bg.inputs[0]); mp=N.new("ShaderNodeMapping"); tc=N.new("ShaderNodeTexCoord"); w.node_tree.links.new(tc.outputs["Generated"],mp.inputs[0]); w.node_tree.links.new(mp.outputs[0],e.inputs[0]); mp.inputs["Rotation"].default_value[2]=r.uniform(0,6.28)
        bg.inputs[1].default_value=dict(day=1.,lamp=.0015,ir=.0008)[s.light]
        def lamp(kind,loc,en,col=(1,1,1),size=.05,rotv=None,**k):
            l=bpy.data.lights.new("l",kind); l.energy=en; l.color=col; o=bpy.data.objects.new("l",l); o.location=loc; s.c.collection.objects.link(o)
            if kind in("POINT","SPOT"): l.shadow_soft_size=size
            if rotv is not None: o.rotation_euler=rotv
            for a,b in k.items(): setattr(l,a,b)
            return o
        if s.light=="day":
            if r.random()<.7: lamp("SUN",(0,0,9),r.uniform(2,6),(1,.93,.82),rotv=(r.uniform(.5,1.2),0,r.uniform(-1.1,1.1)),angle=.01)
            lamp("AREA",(W/2,-.6,H*.6),r.uniform(20,90),(.9,.95,1),rotv=(math.radians(-90)*-1,0,0),shape="RECTANGLE",size=W,size_y=1.6)
        if s.light=="lamp" or (s.light=="day" and r.random()<.2):
            warm=r.random()<.55
            for _ in range(max(1,round(W*D/r.uniform(22,45)))):
                p=(r.uniform(.25,.75)*W,r.uniform(.25,.8)*D,H-r.uniform(.25,.6)); lamp("POINT",p,r.uniform(25,70),(1,.62,.32) if warm else (.86,.94,1),.04); bpy.ops.mesh.primitive_uv_sphere_add(segments=12,ring_count=8,radius=.035,location=p); o=bpy.context.object; o.data.materials.append(flat("bulb",(1,.75,.45) if warm else (.9,.95,1),emit=30)); o.visible_shadow=False
    def camera(s,W,D,H):
        """one or several cameras. net: list of [x,y,z, tx,ty,tz, fov] or the name of a layout"""
        r=s.r; s.cams=[]; net=s.job.get("net")
        if net:
            L=layout(net,W,D,H,r,s.job.get("focus",[])) if isinstance(net,str) else net; s.cam=net if isinstance(net,str) else "net"
            for k,(x,y,z,tx,ty,tz,fov) in enumerate(L):
                cam=bpy.data.cameras.new("c"); o=bpy.data.objects.new("c",cam); s.c.collection.objects.link(o); cam.angle=math.radians(fov); cam.clip_start=.02; o.location=(x,y,z); o.rotation_euler=(Vector((tx,ty,tz))-o.location).to_track_quat("-Z","Y").to_euler(); s.cams.append((f"c{k}",o,fov))
                if s.light=="ir": s.irlamp(o,fov,1. if len(L)<3 else .7)
            s.co=s.cams[0][1]; s.fov=s.cams[0][2]; s.c.camera=s.co; return
        mode=s.cam=s.job.get("cam") or r.choice(["oblique","oblique","top"]); cam=bpy.data.cameras.new("c"); o=s.co=bpy.data.objects.new("c",cam); s.c.collection.objects.link(o); s.c.camera=o; s.fov=r.uniform(82,104) if mode=="oblique" else r.uniform(92,112); cam.angle=math.radians(s.fov); cam.clip_start=.02
        if mode=="oblique":
            c=r.choice([(.12,.12),(W-.12,.12),(.12,D-.15),(W-.12,D-.15),(W/2,.12),(W/2,D-.15)]); o.location=(c[0],c[1],r.uniform(2.1,H-.12)); t=Vector((W/2+r.uniform(-.6,.6),D/2+r.uniform(-.5,.5),r.uniform(.0,.4)))
        elif mode=="close":
            q=s.S[int(s.job.get("at",s.job["frames"][0])),s.job["target"]]; a=q[2]+math.pi+s.job.get("ang",.5); V=Vector((q[0]-math.cos(q[2])*.45,q[1]-math.sin(q[2])*.45,.2)); o.location=(min(W-.1,max(.1,V.x+s.job.get("dist",1.15)*math.cos(a))),min(D-.1,max(.1,V.y+s.job.get("dist",1.15)*math.sin(a))),s.job.get("up",.95)); t=V; cam.angle=math.radians(62); s.fov=62
        else: o.location=(W/2+r.uniform(-.5,.5),D/2+r.uniform(-.4,.4),H-.12); t=Vector((o.location.x+r.uniform(-.25,.25),o.location.y+r.uniform(-.25,.25),0))
        o.rotation_euler=(t-o.location).to_track_quat("-Z","Y").to_euler()
        s.cams=[("",o,s.fov)]
        if s.light=="ir": s.irlamp(o,s.fov,1.)
    def irlamp(s,o,fov,f):
            r=s.r; bpy.context.view_layer.update(); l=bpy.data.lights.new("ir","SPOT"); l.energy=f*r.uniform(150,420); l.spot_size=math.radians(min(170,fov*r.uniform(.95,1.3))); l.spot_blend=r.uniform(.5,1); l.shadow_soft_size=.02; q=bpy.data.objects.new("ir",l); q.location=o.matrix_basis@Vector((.03,.03,.01)); q.rotation_euler=o.rotation_euler; s.c.collection.objects.link(q)
    def render(s,t,name):
        S=s.S[min(int(t),len(s.S)-1)]; c=s.c; q=float(t)-int(t)
        if q>0:                                     # film: move smoothly between two stored seconds
            A=S; B=s.S[min(int(t)+1,len(s.S)-1)]; S=A.copy()
            for i in range(len(S)):
                if A[i,F["on"]]<=0 or B[i,F["on"]]<=0: continue
                a=A[i].copy(); b=B[i]
                if a[F["bl"]]>=.999 or a[F["pa"]]==a[F["pb"]]: a[F["pa"]]=a[F["pb"]]; a[F["bl"]]=0.
                if a[F["pa"]]==b[F["pa"]]: a[F["pb"]]=b[F["pb"]] if a[F["bl"]]==0 else a[F["pb"]]; same=a[F["pb"]]==b[F["pb"]]
                else: a[F["pb"]]=b[F["pb"]] if b[F["pa"]]==b[F["pb"]] else b[F["pa"]]; same=False
                for k in("x","y","roll","look","strain","part_s","wet"):
                    if not(k=="part_s" and (a[F[k]]<0 or b[F[k]]<0)): S[i,F[k]]=a[F[k]]*(1-q)+b[F[k]]*q
                dh=(b[F["hd"]]-a[F["hd"]]+math.pi)%(2*math.pi)-math.pi; S[i,F["hd"]]=a[F["hd"]]+dh*q
                if abs(b[F["ph"]]-a[F["ph"]])<9: S[i,F["ph"]]=a[F["ph"]]*(1-q)+b[F["ph"]]*q
                S[i,F["pa"]],S[i,F["pb"]]=a[F["pa"]],a[F["pb"]]; S[i,F["bl"]]=a[F["bl"]]*(1-q)+(b[F["bl"]] if same else 1.)*q
        res=s.job.get("res",[1280,720])
        for i,b in enumerate(s.B):
            on=S[i,F["on"]]>0
            for o in [b.o]+([b.t] if b.t else [])+([b.sk] if getattr(b,'sk',None) else [])+(b.parts or []): o.hide_render=o.hide_viewport=not on
            if on: b.set(s,S[i])
            elif b.parts: [bpy.data.objects.remove(o,do_unlink=True) for o in b.parts]; b.parts=[]
        bpy.context.view_layer.update(); dg=bpy.context.evaluated_depsgraph_get()
        for cn_,co,fov in reversed(s.cams): s.shot(t,name.replace("_",cn_+"_",1) if cn_ else name,S,co,fov,res,dg)
    def newborn_look(s,li):
        """the part that hangs out has the colours of the lamb that will lie there"""
        for b,l in zip(s.B,s.libof):
            if b.lamb and l==li: return b.slime,b.gore
        return .5,.4
    def shot(s,t,name,S,co,fov,res,dg):
        c=s.c; lab=[]; c.camera=co; C=np.array(co.matrix_world); eye=Vector(C[:3,3]); f=.5*res[0]/math.tan(co.data.angle/2)
        def proj(p): q=(p-C[:3,3])@C[:3,:3]; zc=-q[:,2]; return np.c_[res[0]/2+f*q[:,0]/np.maximum(zc,1e-3),res[1]/2-f*q[:,1]/np.maximum(zc,1e-3)],zc
        g=np.random.default_rng(int(t))
        def vis(p,n,tol):
            q=p[g.choice(len(p),min(n,len(p)),replace=False)]; uv,z=proj(q); ok=[]
            for k,x in enumerate(q):
                if z[k]<.05 or not(0<=uv[k,0]<res[0] and 0<=uv[k,1]<res[1]): ok.append(False); continue
                d=Vector(x)-eye; L=d.length; h,loc,_,_,ob,_=c.ray_cast(dg,eye,d/L,distance=L); ok.append((not h) or (loc-eye).length>L-tol)
            ok=np.array(ok); return uv[ok],ok.mean()
        def joints(p):
            """x, y, 2 = seen / 1 = hidden behind something / 0 = outside the picture"""
            uv,z=proj(p); o=[]
            for k,x in enumerate(p):
                if z[k]<.05 or not(0<=uv[k,0]<res[0] and 0<=uv[k,1]<res[1]): o.append([0,0,0]); continue
                d=Vector(x)-eye; h,loc,_,_,_,_=c.ray_cast(dg,eye,d/d.length,distance=d.length); o.append([round(float(uv[k,0]),1),round(float(uv[k,1]),1),2 if not h or (loc-Vector(x)).length<.13 else 1])
            return o
        # which animal is seen at every 6th pixel (wool, skin, everything counts): the visible area decides what gets a label
        who={}; ST=6; GW,GH=res[0]//ST,res[1]//ST; grid=np.full((GH,GW),-1,int)
        for i,b in enumerate(s.B):
            for o in [b.o]+([b.t] if b.t else [])+([b.sk] if getattr(b,"sk",None) else []): who[o.name]=i
            for o in (b.parts or []): who[o.name]=1000+i
        M=C[:3,:3]; u=(np.arange(GW)+.5)*ST; far=60.
        for y in range(GH):
            dy=-((y+.5)*ST-res[1]/2)/f; D=np.stack([(u-res[0]/2)/f,np.full(GW,dy),np.full(GW,-1.)],1); D/=np.linalg.norm(D,axis=1)[:,None]; D=D@M.T
            for x in range(GW):
                h,_,_,_,ob,_=c.ray_cast(dg,eye,D[x],distance=far)
                if h: grid[y,x]=who.get(ob.name,-1)
        def area(k,mid):
            m=np.argwhere(grid==k); z=max(.05,float(-((mid-C[:3,3])@C[:3,:3])[2])); return len(m)*ST*ST,(f/z)**2,([float(m[:,1].min()*ST),float(m[:,0].min()*ST),float((m[:,1].max()+1)*ST),float((m[:,0].max()+1)*ST)] if len(m) else None)
        for i,b in enumerate(s.B):
            if S[i,F["on"]]<=0: continue
            n=POSES[int(S[i,F["pb"] if S[i,F["bl"]]>.5 else F["pa"]])]; cls=3 if b.lamb else 2 if abs(S[i,F["roll"]])>.5 else 1 if "STERNAL" in n else 0
            for k,pts,cn in((i,b.w,cls),(1000+i,b.pv,4)):
                if pts is None or (cn==4 and len(pts)<8): continue
                uv,v=vis(pts,260 if cn!=4 else 120,.05 if cn!=4 else .03)
                ar,m2,cell=area(k,pts.mean(0))
                if len(uv)<5 and ar<200: continue
                if len(uv)>=5: lo,hi=np.percentile(uv,0.5,0),np.percentile(uv,99.5,0)
                if len(uv)<5 or (cell and cn!=4): B_=np.array(cell or [*lo,*hi]); lo,hi=(np.minimum(lo,B_[:2]),np.maximum(hi,B_[2:])) if len(uv)>=5 else (B_[:2],B_[2:])
                lab.append(dict(area=ar,share=round(ar/m2,4),id=k,cls=cn,box=[round(float(x),1) for x in(*lo,*hi)],vis=round(float(v),3),**({"kp":joints(b.jw)} if cn!=4 else {})))
        c.render.filepath=s.job["out"]+"/"+name+".png"; s.job.get("relabel") or bpy.ops.render.render(write_still=True); json.dump(dict(v=4,labels=lab,light=s.light,cam=s.cam,t=int(t),fov=fov,res=res,C=C[:3].round(5).tolist()),open(s.job["out"]+"/"+name+".json","w"))
def layout(n,W,D,H,r,focus=()):
    """roof: looking straight down from under the roof, one per cell; wall: on the long walls looking down across the pen; corner: four corners;
    mix: anywhere a farmer could screw one on (for training); the first cameras hang near the places in focus"""
    z=H-.14
    if n=="roof": nx,ny=max(1,round(W/4.6)),max(1,round(D/3.6)); return [[W*(i+.5)/nx,D*(j+.5)/ny,z,W*(i+.5)/nx+.02,D*(j+.5)/ny+.15,0,103] for j in range(ny) for i in range(nx)]
    if n=="wall": nx=max(2,round(W/4.6)); return [[W*(i+.5)/nx,.15 if (i+k)%1==0 and k==0 else D-.15,min(z,2.6),W*(i+.5)/nx,D*(.33 if k==0 else .67),0,100] for k in range(2) for i in range(nx)]
    if n=="corner": return [[x,y,min(z,2.6),W/2+(x-W/2)*.35,D/2+(y-D/2)*.35,0,96] for x in(.15,W-.15) for y in(.15,D-.15)]
    L=[]
    for i in range(int(n[3:] or 3)):
        u=r.random()
        if i<len(focus):
            fx,fy=focus[i]; wd=[(fy,0),(D-fy,1),(fx,2),(W-fx,3)]; near=[k for d,k in wd if d<4.6]; tx,ty=fx+r.uniform(-.8,.8),fy+r.uniform(-.8,.8)
            if u<.5 or not near: L.append([min(W-.3,max(.3,fx+r.uniform(-2.2,2.2))),min(D-.3,max(.3,fy+r.uniform(-1.7,1.7))),z-r.uniform(0,.25),0,0,0,r.uniform(88,112)]); k=r.uniform(0,1); L[-1][3:5]=[L[-1][0]+(tx-L[-1][0])*k+.01,L[-1][1]+(ty-L[-1][1])*k+.01]
            else: k=r.choice(near); q=r.uniform(-1.8,1.8); x,y=[(fx+q,.13),(fx+q,D-.13),(.13,fy+q),(W-.13,fy+q)][k]; L.append([min(W-.13,max(.13,x)),min(D-.13,max(.13,y)),r.uniform(2.1,z),tx,ty,0,r.uniform(78,106)])
            continue
        if u<.45: x,y=r.uniform(1,W-1),r.uniform(1,D-1); tl=r.uniform(0,.9)*r.choice([0,1,1]); a=r.uniform(0,6.28); L.append([x,y,z-r.uniform(0,.25),x+tl*z*math.cos(a)+.01,y+tl*z*math.sin(a),0,r.uniform(88,112)])
        else:
            k=r.randrange(4); q=r.uniform(.06,.94); x,y=[(q*W,.13),(q*W,D-.13),(.13,q*D),(W-.13,q*D)][k]; d=r.uniform(1.,4.5); tx,ty=[(x+r.uniform(-1.5,1.5),y+d),(x+r.uniform(-1.5,1.5),y-d),(x+d,y+r.uniform(-1.5,1.5)),(x-d,y+r.uniform(-1.5,1.5))][k]; L.append([x,y,r.uniform(2.1,z),tx,ty,0,r.uniform(78,106)])
    return L
def sheet(s):
    m=bpy.data.materials.new("sheet"); m.use_nodes=True; N=m.node_tree.nodes; L=m.node_tree.links; N.clear(); o=N.new("ShaderNodeOutputMaterial"); a=N.new("ShaderNodeBsdfTranslucent"); a.inputs[0].default_value=(.8,.85,.8,1); b=N.new("ShaderNodeBsdfTransparent"); x=N.new("ShaderNodeMixShader"); x.inputs[0].default_value=.45; L.new(a.outputs[0],x.inputs[1]); L.new(b.outputs[0],x.inputs[2]); L.new(x.outputs[0],o.inputs[0]); return m
def setup(sc,job):
    c=sc.c; c.render.engine="CYCLES"; pr=bpy.context.preferences.addons["cycles"].preferences; pr.compute_device_type="OPTIX"; pr.get_devices(); [setattr(x,"use",x.type=="OPTIX") for x in pr.devices]; cy=c.cycles; cy.device="GPU"; cy.samples=job.get("samples",24); cy.use_denoising=True; cy.denoiser="OPTIX"; cy.max_bounces=5; cy.diffuse_bounces=3; cy.transparent_max_bounces=6; cy.caustics_reflective=cy.caustics_refractive=False
    c.render.resolution_x,c.render.resolution_y=job.get("res",[1280,720]); c.render.image_settings.file_format="PNG"; c.render.image_settings.color_mode="RGB"; c.render.image_settings.color_depth="16"; c.render.image_settings.compression=15; c.view_settings.view_transform="Raw"; c.view_settings.exposure=0; c.render.use_persistent_data=True
def ver(job,n):
    f=job["out"]+"/"+n+".json"
    try: return json.load(open(f)).get("v",1)
    except Exception: return 0
if __name__=="__main__":
    bpy.ops.preferences.addon_enable(module="cycles") if "cycles" not in bpy.context.preferences.addons else None
    for job in json.load(open(sys.argv[sys.argv.index("--")+1])):
        os.makedirs(job["out"],exist_ok=True); todo=[(t,f"{job.get('tag','f')}_{(round(t*100) if job.get('film') else t):06d}") for t in job["frames"]]; todo=[x for x in todo if ver(job,x[1].replace("_","c0_",1) if job.get("net") else x[1]) in((1,2,3) if job.get("relabel") else (0,))]
        if not todo: continue
        t0=time.time()
        try:
            sc=Scene(job); setup(sc,job); t1=time.time()
            for t,n in todo: sc.render(t,n)
            print("JOB",job.get("tag"),sc.light,sc.cam,"scene %.1fs"%(t1-t0),"per frame %.1fs"%((time.time()-t1)/len(todo)),flush=True)
        except Exception as e:
            import traceback; traceback.print_exc(); print("JOBFAIL",job.get("tag"),e,flush=True)
