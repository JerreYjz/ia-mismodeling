"""P_gI/b against the direct dark-matter P_GI. Stitch: fold 1 for k < 1.2, fold 4 for 1.2 <= k < 9."""
import sys, json, numpy as np, os
A='/Users/yijiezhu/cocoa/ia_mismodeling/analysis/'; S=os.path.dirname(os.path.abspath(__file__))+'/data/'
sys.path.insert(0,A+'tatt_fit')
import fit_tatt_flamingo as F
Z={48:1.5,38:2.,18:3.}
ROWS=json.load(open(A+'cut_validation/galaxy_bias/plots/beta/data.json'))['rows']
model=F.TATTModel(halofit='takahashi')
def load(sn):
    o={}
    for fo,lo,hi in ((1,.02,1.2),(4,1.2,9.)):
        d=json.load(open(S+f'pgi_sn{sn}_f{fo}.json')); k=np.array(d['k']); n=np.array(d['num']); s=(n>0)&(k>=lo)&(k<hi)
        W2=F.ngp_w2_avg(k[s],F.BOX_HMPC/(fo*d['ng']))
        c=dict(k=k[s],n=n[s],W2=W2)
        for q in ('mm','gm','gg','hE','mE','hB','mB','hE2','mE2','hEmE','w'): c[q]=np.array(d[q])[s]
        c['mm']=c['mm']-d['shot_dm']; c['gg']=c['gg']-d['shot_gal']
        for q in c: o.setdefault(q,[]).append(c[q])
    o={q:np.concatenate(v) for q,v in o.items()}; i=np.argsort(o['k']); o={q:v[i] for q,v in o.items()}; o['sn']=sn; return o
res={}
for sn,z in Z.items():
    if not all(os.path.exists(S+f'pgi_sn{sn}_f{f}.json') for f in (1,4)): continue
    d=load(sn); k=d['k']; w=d['w']
    R=d['hE']/d['mE']; var=(d['hE2']-2*R*d['hEmE']+R**2*d['mE2'])/w; eR=np.sqrt(np.maximum(var,0)/w)/np.abs(d['mE'])
    b=np.sqrt(d['gg']/d['mm']); r=d['gm']/np.sqrt(d['gg']*d['mm'])
    rg=R/b                                              # method: (P_gI/b)/P_GI, all in this run's dark matter
    kb=np.array(ROWS['%g'%z]['k']); bary=np.interp(np.log(k),np.log(kb),ROWS['%g'%z]['bary'])
    P=model.Pnl(z,k); bc=F.scale_bias({'hh':(d['gg'],None)},P)
    direct=d['mE']/d['W2']/np.sqrt(bary)                # total matter, window corrected
    pipe=(d['hE']/bc)/direct                            # what the truth uses / the direct one
    res[sn]=dict(z=z,k=k.tolist(),r=r.tolist(),method=rg.tolist(),err=(eR/np.abs(b)).tolist(),pipe=pipe.tolist(),epipe=(eR*pipe/R).tolist(),b=b.tolist(),bc=bc.tolist(),bary=bary.tolist(),
                   mB=(d['mB']/d['mE']).tolist())
    print(f'z={z}'); print('  k      ',np.round(k,3)[::2]); print('  method ',np.round(rg,3)[::2]); print('  err    ',np.round(eR/np.abs(b),3)[::2]); print('  r_gm   ',np.round(r,3)[::2]); print('  pipe   ',np.round(pipe,3)[::2])
    for lo,hi in ((.05,.1),(.1,.3),(.05,.3),(.3,.6),(.6,1.2)):
        s=(k>=lo)&(k<hi); e=eR[s]/np.abs(b[s]); x=1/e**2
        m=(rg[s]*x).sum()/x.sum(); p=(pipe[s]*x).sum()/x.sum()
        print('   k %.2f-%.2f method-1 %+.2f%% +- %.2f  pipe-1 %+.2f%%'%(lo,hi,100*(m-1),100/np.sqrt(x.sum()),100*(p-1)))
json.dump(res,open(S+'compare.json','w'))
