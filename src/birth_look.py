import sys; sys.path.insert(0,"src")
import birth_sim as B, mujoco, numpy as np
from PIL import Image
ims=[]
for c in sys.argv[2:]:
    r,m,d,f=B.run(c,0,None,tmax=float(sys.argv[1]))
    for g in range(m.ngeom):
        if m.geom_contype[g]==2: m.geom_rgba[g][3]=.16
    from collections import Counter
    C=Counter()
    for i in range(d.ncon):
        a,b=d.contact[i].geom; fr=np.zeros(6); mujoco.mj_contactForce(m,d,i,fr); g,h=(a,b) if m.geom_contype[a]==1 else (b,a); C[(m.body(m.geom_bodyid[g]).name,m.geom(h).name[:3])]+=round(float(fr[0]),1)
    print('   contact N:',[(k,round(v,1)) for k,v in C.most_common(8)])
    rr=mujoco.Renderer(m,480,1000); cam=mujoco.MjvCamera(); cam.lookat[:]=[0,-.18,0]; cam.distance=.75; cam.elevation=-6; op=mujoco.MjvOption(); op.geomgroup[:]=0; op.geomgroup[0]=op.geomgroup[1]=1
    row=[]
    for az in (180,90.01):
        cam.azimuth=az; cam.elevation=-6 if az==180 else -88
        rr.update_scene(d,cam,op); row.append(rr.render().copy())
    ims.append(np.hstack(row)); h=d.xpos[m.body("f_head").id]; ax=d.xmat[m.body("f_head").id].reshape(3,3)@f.vec["head"]; print(c,"head at",h.round(3),"nose dir",(ax/np.linalg.norm(ax)).round(2),"mc.L",(d.xmat[m.body("f_mc.L").id].reshape(3,3)@f.vec["mc.L"]).round(3), "hum",(d.xmat[m.body("f_hum.L").id].reshape(3,3)@f.vec["hum.L"]).round(3))
    print({n:round(float(np.degrees(d.qpos[m.jnt_qposadr[m.joint("f_"+n).id]])),0) for n in ["C7_x","C5_x","C3_x","C1_x","head_x","scap.L_glide","hum.L_flex","rad.L_flex","mc.L_flex"]})
Image.fromarray(np.vstack(ims)).save("assets/bl.png")
