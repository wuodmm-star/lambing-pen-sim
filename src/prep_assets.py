import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))+"/"
import bpy, numpy as np
from mathutils import Vector
R=ROOT+"assets/rig/"
bpy.ops.wm.read_factory_settings(use_empty=True)
for tag in ("sheep","goat"):
    with bpy.data.libraries.load(R+tag+".blend") as (a,b): b.objects=[tag,tag+"_rig"]
    for o in b.objects: bpy.context.scene.collection.objects.link(o)
    ob=bpy.data.objects[tag]; me=ob.data; n=len(me.vertices); co=np.zeros(n*3); me.vertices.foreach_get("co",co); co=co.reshape(-1,3)
    gi={g.index:g.name for g in ob.vertex_groups}; W={g:np.zeros(n) for g in gi.values()}
    for v in me.vertices:
        for g in v.groups: W[gi[g.group]][v.index]=g.weight
    s=lambda *k: sum(W.get(x,0) for x in k)
    legs=s("f_can.L","f_can.R","f_hoof.L","f_hoof.R","h_met.L","h_met.R","h_hoof.L","h_hoof.R")+.7*s("f_fore.L","f_fore.R")+.35*s("h_tib.L","h_tib.R")
    head=np.clip(s("head")+.25*s("neck2"),0,1); parent=list(range(n))
    def f(x):
        while parent[x]!=x: parent[x]=parent[parent[x]]; x=parent[x]
        return x
    # islands (merge equal positions, UV seams split vertices)
    key={}
    for i,c in enumerate(co.round(5)): 
        k=tuple(c); 
        if k in key: parent[f(i)]=f(key[k])
        else: key[k]=i
    for e in me.edges: parent[f(e.vertices[0])]=f(e.vertices[1])
    r=np.array([f(i) for i in range(n)]); u,cn=np.unique(r,return_counts=True)
    print(tag,"verts",n,"faces",len(me.polygons),"withers",co[:,2].max().round(3),"materials",[m.name for m in me.materials],"uv",[l.name for l in me.uv_layers])
    for a,c in sorted(zip(u,cn),key=lambda t:-t[1])[:14]:
        q=co[r==a]; print("  island",a,c,"min",q.min(0).round(3),"max",q.max(0).round(3),"head",head[r==a].mean().round(2))
    y=co[:,1]; z=co[:,2]; rear=np.clip((y-(y[s('tail2')<.1].max()-.13))/.10,0,1)*np.clip(1-abs(z-.42)/.28,0,1)
    wool=np.clip(1-1.6*head-1.3*legs,0,1)
    for nm,v in (("dark",np.clip(head+legs,0,1)),("rear",rear),("woolm",wool),("isl",r.astype(float))):
        at=me.attributes.new(nm,"FLOAT","POINT"); at.data.foreach_set("value",v.astype(np.float32))
    if tag=="goat":
        im=bpy.data.images["Image_0.001"] if "Image_0.001" in bpy.data.images else bpy.data.images["Image_0"]; w,h=im.size; px=np.zeros(w*h*4,np.float32); im.pixels.foreach_get(px); px=px.reshape(h,w,4)
        uv=np.zeros(len(me.loops)*2,np.float32); me.uv_layers[0].data.foreach_get("uv",uv); uv=uv.reshape(-1,2)%1; li=np.zeros(len(me.loops),int); me.loops.foreach_get("vertex_index",li); vu=np.zeros((n,2)); vu[li]=uv
        c=px[(vu[:,1]*(h-1)).astype(int),(vu[:,0]*(w-1)).astype(int),:3]
        arm=bpy.data.objects[tag+"_rig"]; b=arm.data.bones["head"]; H=np.array(b.head_local); T=np.array(b.tail_local); ax=(T-H)/np.linalg.norm(T-H); up=np.array([0,0,1.])-ax*ax[2]; up/=np.linalg.norm(up); rel=co-H; al=rel@ax; ht=rel@up; sd=rel@np.cross(ax,up)
        hd=(head>.9); print("  head frame len",np.linalg.norm(T-H).round(3),"height range",ht[hd].min().round(3),ht[hd].max().round(3))
        for nm,k in (("goatkid",.10),("goat",.10)):
            q=hd&(ht>.06)&(al<.135); al0=.02; a2=al.copy(); h2=ht.copy(); a2[q]=al0+(al[q]-al0)*(k+.12 if k<.3 else k); h2[q]=.06+(ht[q]-.06)*k
            c2=co+(a2-al)[:,None]*ax+(h2-ht)[:,None]*up
            if nm=="goatkid":
                m2=me.copy(); m2.vertices.foreach_set("co",c2.ravel()); o2=ob.copy(); o2.data=m2; o2.name=nm; bpy.context.scene.collection.objects.link(o2)
            else: me.vertices.foreach_set("co",c2.ravel())
    for m in me.materials: print("  ",m.name,[ (x.type,getattr(getattr(x,'image',None),'name',None)) for x in m.node_tree.nodes])
bpy.ops.file.pack_all(); bpy.ops.wm.save_as_mainfile(filepath=R+"animals.blend")
