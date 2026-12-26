import sys; sys.path.insert(0,"src")
import mujoco, numpy as np, anatomy as A
from PIL import Image
e=A.Model("e"); x=e.xml()
f=A.Model("f",scale=.52,mass=4.85,lamb=True); y=f.xml(pos=(0.55,-.1,0))
open("assets/ewe.xml","w").write(A.wrap(x+y,e.act+f.act)); m=mujoco.MjModel.from_xml_path("assets/ewe.xml"); d=mujoco.MjData(m); mujoco.mj_forward(m,d)
print("bodies",m.nbody,"joints",m.njnt,"dof",m.nv,"ewe mass",round(sum(m.body_mass[i] for i in range(m.nbody) if m.body(i).name.startswith("e_")),1),"lamb",round(sum(m.body_mass[i] for i in range(m.nbody) if m.body(i).name.startswith("f_")),2))
for k,v in e.rest.items():
    if k.endswith("L"): print(k,v,"limits",A.ROM[v[0]])
r=mujoco.Renderer(m,900,1500); c=mujoco.MjvCamera(); c.lookat[:]=[.2,.0,.36]; opt=mujoco.MjvOption(); opt.geomgroup[:]=0; opt.geomgroup[0]=opt.geomgroup[1]=1
ims=[]
for az,el,flesh in ((180,-8,0),(215,-22,1)):
    c.azimuth=az;c.elevation=el;c.distance=1.75; opt.geomgroup[3]=flesh; r.update_scene(d,c,opt); ims.append(r.render().copy())
Image.fromarray(np.vstack(ims)).save("assets/anat.png")
