# Where does the all-star vs 2Rhalf difference come from? catalog-level statistics at z=1, 2
import h5py, numpy as np
P="/Users/yijiezhu/ia_power_flamingo/run_L1_m8_particles/results/Galaxies/galaxies_%d.hdf5"
for sn in (58,38):
    g=h5py.File(P%sn); h=g.attrs['h']; z=g.attrs['Redshift']
    if sn==58: print({k:g[k].shape for k in g})
    e={s:g['e1z'+s][:]+1j*g['e2z'+s][:] for s in('_all','_2re','_red')}
    N=g['NStarsUsed'][:]; n2=g['NStars2re'][:]; M=g['Mass'][:]; c=g['IsCentral'][:]==1
    rh=g['RHalf'][:]/h*1e3            # comoving kpc
    eps=min(5.7,11.4/(1+z))            # not used for conclusions beyond ratio; proper kpc guess
    rp=rh/(1+z)
    print(f"\nsn{sn} z={z:.1f} N*: pct 10/50/90 {np.percentile(N,[10,50,90])}, n2 median {np.median(n2)}")
    print(" Rhalf proper kpc 10/50/90",np.round(np.percentile(rp,[10,50,90]),2)," comoving median",round(np.median(rh),2))
    for s in e: print(s,"rms per comp",round(np.sqrt(np.mean(abs(e[s])**2)/2),4))
    lm=np.log10(M*1e10/h)
    for lo,hi in((10,10.3),(10.3,10.6),(10.6,11),(11,12.5)):
        m=(lm>=lo)&(lm<hi)
        if m.sum()<100: continue
        x=e['_all'][m]; y=e['_2re'][m]; r=e['_red'][m]
        cs=lambda a,b: np.mean(np.cos(np.angle(a*b.conj())))
        print(f" logM {lo}-{hi}: n {m.sum()}, N2re {np.median(n2[m]):.0f}, Rh/pkpc {np.median(rp[m]):.2f}, rms all/2re/red "
              f"{np.sqrt(np.mean(abs(x)**2)/2):.3f}/{np.sqrt(np.mean(abs(y)**2)/2):.3f}/{np.sqrt(np.mean(abs(r)**2)/2):.3f}, "
              f"<cos2dphi> all-2re {cs(x,y):.3f} all-red {cs(x,r):.3f}")
    # share of the all-star trace that sits outside 2Rhalf
    t=g['Tensor_all'][:,:3].sum(1)*N; t2=g['Tensor_2re'][:,:3].sum(1)*n2
    print(" share of all-star trace from outside 2Rhalf: 16/50/84",np.round(np.percentile(1-t2/t,[16,50,84]),2))
