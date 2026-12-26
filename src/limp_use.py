"""the limp-lamb library as seen by the pen simulation and by the renderer (no Blender needed here)"""
import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))+"/"
import numpy as np, math, json, os
R=ROOT; Z=None
AXIS=dict(sheep=.604,goat=.515,goatkid=.515); VUL=dict(sheep=(.047,.391),goat=(-.029,.360))       # height of the trunk axis; vulva of a ewe flat on her side: sideways, behind
def lamb_scale(lib): return .45+.06*((lib*7)%11)/10
def case_of(f): c=f.replace("birth_","").rsplit("_",1)[0]; return c if c in("one_leg_back","both_legs_back","head_back","breech","posterior") else "normal"
C={}
def get(rig,setup,case,side,lib):
    global Z
    if Z is None: Z=np.load(R+"assets/rig/limp.npz")
    k=f"{rig}|{setup}|{case}|{side if setup=='side' else 1}|{lib%(3 if setup=='side' else 2)}"
    if k not in C: C[k]={q:Z[k+"|"+q] for q in("U","G","H","L","h","tG","tH","chest")}
    return C[k]
def ortho(M): u,_,v=np.linalg.svd(M); return u@v
def at_u(r,u):
    """bones when the pelvis is u (rig units) past the vulva"""
    U=r["U"]; i=int(np.clip(np.searchsorted(U,u)-1,0,len(U)-2)); q=float(np.clip((u-U[i])/(U[i+1]-U[i]+1e-9),0,1)); H=r["H"][i]*(1-q)+r["H"][i+1]*q; G=ortho(r["G"][i]*(1-q)+r["G"][i+1]*q)
    if u<U[0]: H=H+np.array([0,u-U[0],0])
    return G,H
def at_t(r,t):
    """bones t seconds after the lamb has left the canal"""
    n=len(r["tG"]); x=min(max(t,0)*25,n-1.001); i=int(x); q=x-i; return ortho(r["tG"][i]*(1-q)+r["tG"][i+1]*q),r["tH"][i]*(1-q)+r["tH"][i+1]*q
def drop(x,y,hd,side,kind,lib,libname):
    """where the lamb comes to rest behind a ewe lying at x,y: position of its chest joint"""
    rig="goatkid" if kind=="goat" else "sheep"; r=get(rig,"side",case_of(libname),side,lib); k=lamb_scale(lib); v=VUL["goat" if kind=="goat" else "sheep"]; q=np.array([v[0]*side,v[1]])+r["chest"][:2]*k; a=hd+math.pi/2; c,s=math.cos(a),math.sin(a); return x+c*q[0]-s*q[1],y+s*q[0]+c*q[1]
