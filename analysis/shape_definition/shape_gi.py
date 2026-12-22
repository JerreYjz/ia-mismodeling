"""Independent check of the shape-definition effect on the matter-shape signal (sn 58, 38).
A = <P_mE>/(2R) / [(1-mu^2) P_mm], least squares over modes; A1 = -A D(z)/(0.01389*0.306).
The matter and shape fields share the same grid cells, so the NGP window cancels in the ratio.
Errors: 64-block jackknife of the galaxies (paired between shape definitions)."""
import h5py, numpy as np, sys, json
from scipy.fft import rfftn, irfftn
from scipy.integrate import quad
B="/Users/yijiezhu/ia_power_flamingo/run_L1_m8_particles/results/"
sn=int(sys.argv[1]); n=256
def D(z,Om=.306):
    f=lambda a:(a*np.sqrt(Om/a**3+1-Om))**-3
    g=lambda a:np.sqrt(Om/a**3+1-Om)*quad(f,1e-6,a)[0]
    return g(1/(1+z))/g(1)
dm=np.load(B+f"DM_Field/dm_counts_sn{sn}_nfold1_ng1024.npy",mmap_mode="r")
dm=dm.reshape(1024,1024,1024)
grid=np.empty((n,n,n),"f4")
for i in range(n): grid[i]=dm[4*i:4*i+4].astype("f4").sum(0).reshape(n,4,n,4).sum((1,3))
grid=grid/grid.mean()-1; F=rfftn(grid,workers=4); del grid
with h5py.File(B+f"Galaxies/galaxies_{sn}.hdf5") as g, h5py.File(B+f"SOAP_halos/halos_{sn}.hdf5") as hf:
    L=g.attrs["BoxSize"]; z=g.attrs["Redshift"]; h=g.attrs["h"]
    pos=g["Position"][:]; cen=g["IsCentral"][:]==1; N=g["NStarsUsed"][:]; n2=g["NStars2re"][:]
    T={k:g["Tensor_"+k][:] for k in("all","red","2re")}; lm=np.log10(g["Mass"][:]*1e10/h)
    mh=np.log10(hf["halos/M200m"][:][hf["galaxies/host_row"][:]]/h) if hf["halos/M200m"].shape!=hf["galaxies/host_row"].shape else np.log10(hf["halos/M200m"][:]/h)
c=tuple((np.floor(pos*n/L).astype(int)%n).T)
q=np.floor(pos*4/L).astype(int)%4; blk=q[:,0]*16+q[:,1]*4+q[:,2]
outer=T["all"]*N[:,None]-T["2re"]*n2[:,None]          # stars outside 2 R_half (equal star masses)
inner=T["2re"]*n2[:,None]
T.update(outer=outer, f01=inner+.1*outer, f03=inner+.3*outer)
kf=2*np.pi/L; k1=np.fft.fftfreq(n,1/n)*kf; kz=np.arange(n//2+1)*kf
K=(k1[:,None,None],k1[None,:,None],kz[None,None,:]); k2=K[0]**2+K[1]**2+K[2]**2; k2[0,0,0]=1
idx={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
def ell(t,a,b):
    s=t[:,a]+t[:,b]; i=idx[tuple(sorted((a,b)))]
    with np.errstate(all="ignore"): e=(t[:,a]-t[:,b]+2j*t[:,i])/s
    e[~np.isfinite(e)]=0; return e
F1=-D(z)/(0.01389*.306); rng=np.random.default_rng(1); out={}
subs={"all":np.ones(len(N),bool),"cen":cen,"sat":~cen}
for a,b in((10,10.3),(10.3,10.6),(10.6,11.3)): subs[f"M* {a}-{b}"]=(lm>=a)&(lm<b)
for a,b in((11.5,12),(12,12.5),(12.5,13.5)): subs[f"cen Mh {a}-{b}"]=cen&(mh>=a)&(mh<b)
subs["N2re>500"]=n2>500
for kr in((.02,.2),(.2,.6)):
    mask=(k2>kr[0]**2)&(k2<=kr[1]**2); num={}; den=0
    for a,b in((0,1),(1,2),(2,0)):
        G1=irfftn(F*mask*(K[a]**2-K[b]**2)/k2,s=(n,)*3,workers=4)[c]
        G2=irfftn(F*mask*2*K[a]*K[b]/k2,s=(n,)*3,workers=4)[c]
        den+=np.mean(irfftn(F*mask*(K[a]**2+K[b]**2)/k2,s=(n,)*3,workers=4)**2)/3
        E={t:ell(T[t],a,b) for t in T}
        ph=lambda e:np.where(abs(e)>0,e/np.maximum(abs(e),1e-9),0)
        E["amp all, ori 2re"]=abs(E["all"])*ph(E["2re"]); E["amp 2re, ori all"]=abs(E["2re"])*ph(E["all"])
        E["2re rotated"]=E["2re"]*np.exp(2j*np.pi*rng.random(len(N)))
        for t,e in E.items():
            v=e.real*G1+e.imag*G2; r=abs(e)**2/2
            for s,m in subs.items():
                w=[np.bincount(blk[m],x[m],64) for x in(v,r)]+[np.bincount(blk[m],minlength=64)/1.]
                key=(s,t); num[key]=num.get(key,0)+np.array(w)/3
    amp=lambda w:F1*w[0]/w[2]/den/(2*(1-w[1]/w[2]))
    print(f"\nsn{sn} z={z:.0f}  k {kr}: A1 (jackknife error)")
    for s in subs:
        A={}
        for t in E:
            w=num[s,t]; tot=w.sum(1); jk=amp(tot[:,None]-w); A[t]=(amp(tot),np.sqrt(63/64*np.sum((jk-jk.mean())**2)),jk)
        r=A["2re"][2]/A["all"][2]; r0=A["2re"][0]/A["all"][0]
        print(f"{s:16s} n={subs[s].mean():.2f} "+"  ".join(f"{t} {A[t][0]:.2f}({A[t][1]:.2f})" for t in E)+f" | 2re/all {r0:.3f}({np.sqrt(63/64*np.sum((r-r.mean())**2)):.3f})",flush=True)
