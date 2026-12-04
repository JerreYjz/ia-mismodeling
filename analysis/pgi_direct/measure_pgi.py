"""Direct dark-matter x shape cross spectrum P_mE (NGP, same grids, galaxies and binning as matter_cross.py and ia_power.py),
with P_hE, P_mm, P_gm, P_gg of the same run. Mode-scatter sums of hE and mE for the error of their ratio.
    python measure.py <sn> <fold,fold,...>"""
import sys, os, json, time
import numpy as np, h5py
TMP='/tmp/pgi_grids/'; os.makedirs(TMP,exist_ok=True); X=os.path.expanduser('~/cocoa/ia_mismodeling/flamingo/extraction')
W=os.path.dirname(os.path.abspath(__file__))+'/data/'     # spectra; the scratch grids (17 GB) go to TMP
sys.path.insert(0,X)
import matter_cross as MC
from binned import BinnedData
from common import fft_r2c_inplace, new_grid, periodic_index
NB=MC.NBIN; KMIN,KMAX=MC.KMIN,MC.KMAX
SUB={1:1024,4:1024,16:512}
def load_gal(sn):
    with h5py.File(os.path.join(MC.GAL_DIR,f'galaxies_{sn}.hdf5'),'r') as f:
        e1,e2=f['e1z'][()],f['e2z'][()]; u=np.isfinite(e1)&np.isfinite(e2)
        return f['Position'][()][u].astype(np.float64),e1[u].astype(np.float32),e2[u].astype(np.float32),float(f.attrs['BoxSize']),float(f.attrs['Redshift']),{k:str(v) for k,v in f.attrs.items()}
def put(cells,vals,ng,norm,sub):
    g=new_grid(ng); row=2*(ng//2+1); idx=(cells[:,0]*ng+cells[:,1])*row+cells[:,2]
    f=np.bincount(idx,weights=vals,minlength=g.size) if ng<=512 else None
    if f is not None: g.reshape(-1)[:]=f.astype(np.float32)
    else: np.add.at(g.reshape(-1),idx,vals if vals is not None else np.float32(1.))
    r=g[...,:ng]; r*=np.float32(norm)
    if sub: r-=np.float32(1.)
    return fft_r2c_inplace(g)
def dump(c,name):
    c.tofile(TMP+name+'.part'); os.replace(TMP+name+'.part',TMP+name); return c.shape
def run(sn,fo):
    t0=time.time(); ng=SUB[fo]
    info=json.load(open(os.path.join(MC.GRID_DIR,f'dm_info_sn{sn}.json')))
    pos,e1,e2,box,z,att=load_gal(sn); n=len(e1); L=box/fo
    cells=periodic_index(pos*(ng/L)+1e-10,ng); ones=np.ones(n,np.float32)
    counts=np.load(MC.grid_name(sn,fo,ng,''),mmap_mode='r').reshape(ng,ng,ng)
    def dep(g):
        for i in range(ng): g[i,:,:ng]=counts[i]
        return float(info['N_dm'])
    cm,ndm=MC.contrast_grid(ng,dep); shp=dump(cm,'m'); del cm
    dump(put(cells,ones,ng,ng**3/n,True),'h'); dump(put(cells,e1,ng,ng**3/n,False),'e1'); dump(put(cells,e2,ng,ng**3/n,False),'e2')
    F={q:np.memmap(TMP+q,dtype=np.complex64,mode='r',shape=(ng,ng,ng//2+1)) for q in ('m','h','e1','e2')}
    kf=2*np.pi/L; vol=(L*fo)**3
    names=('mm','gm','gg','hE','mE','mB','hB')
    out={q:BinnedData(NB,KMIN,KMAX,True) for q in names}
    S={q:np.zeros(NB) for q in ('hE2','mE2','hEmE','w')}
    sg=MC.signed
    jidx=np.arange(ng); jidx=jidx[np.abs(sg(jidx,ng))*kf<=KMAX]; kidx=np.arange(ng//2); kidx=kidx[kidx*kf<=KMAX]
    jj=sg(jidx,ng)[:,None]; kk=kidx.astype(float)[None,:]
    wt=np.broadcast_to(np.where(kk==0,.5,1.),(len(jidx),len(kidx))).ravel()
    for i in range(ng):
        ii=float(sg(i,ng))
        if abs(ii)*kf>KMAX: continue
        kp=ii*ii+jj*jj; k2=(kp+kk*kk).ravel(); kp=np.broadcast_to(kp,(len(jidx),len(kidx))).ravel()
        ok=k2>0; k=kf*np.sqrt(k2[ok]); w=wt[ok]; kp=kp[ok]
        jf=np.broadcast_to(jj,(len(jidx),len(kidx))).ravel()[ok]
        with np.errstate(invalid='ignore',divide='ignore'):
            fe=np.where(kp==0,1.,(ii*ii-jf*jf)/kp); fb=np.where(kp==0,0.,2*ii*jf/kp)
        g=lambda q: np.asarray(F[q][i][np.ix_(jidx,kidx)],dtype=np.complex128).ravel()[ok]
        m,h,a1,a2=g('m'),g('h'),g('e1'),g('e2')
        E=a1*fe+a2*fb; B=-a1*fb+a2*fe
        rd=lambda a,b: vol*(a.real*b.real+a.imag*b.imag)
        hE,mE=rd(h,E),rd(m,E); b=out['mm'].get_bin(k)
        for q,v in dict(mm=rd(m,m),gm=rd(h,m),gg=rd(h,h),hE=hE,mE=mE,mB=rd(m,B),hB=rd(h,B)).items(): out[q].push_data(k,v,w,bins=b)
        g0=b>=0
        for q,v in (('hE2',hE*hE),('mE2',mE*mE),('hEmE',hE*mE),('w',np.ones_like(hE))): S[q]+=np.bincount(b[g0],weights=(w*v)[g0],minlength=NB)
    r=dict(sn=sn,z=z,fold=fo,box=box,N=n,ndm=ndm,ng=ng,kcen=out['mm'].xcen.tolist(),num=out['mm'].num.tolist(),attrs=att)
    for q in names: r[q]=(out[q].ysum/(out[q].num+1e-300)).tolist()
    r['k']=(out['mm'].xsum/(out['mm'].num+1e-300)).tolist()
    for q in S: r[q]=S[q].tolist()
    r['shot_dm']=box**3/ndm; r['shot_gal']=box**3/n
    json.dump(r,open(W+f'pgi_sn{sn}_f{fo}.json','w'))
    for q in ('m','h','e1','e2'): os.remove(TMP+q)
    print('done',sn,fo,'%.0f s'%(time.time()-t0),flush=True)
for fo in map(int,sys.argv[2].split(',')): run(int(sys.argv[1]),fo)
