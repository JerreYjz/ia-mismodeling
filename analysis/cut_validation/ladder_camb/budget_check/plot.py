"""Make the three report figures from the small portable response package."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from score import *

out=HERE/'cache'
out.mkdir(exist_ok=True)
blue,orange,green,gray='#1559ab','#bd4b21','#007665','#6b7887'
mpl.rcParams.update({'axes.spines.right':False,'axes.spines.top':False,
                     'axes.spines.left':False,'axes.edgecolor':'#bdcad3',
                     'axes.titleweight':'bold','axes.titlelocation':'left',
                     'font.size':10,'legend.frameon':False,'axes.grid':True,
                     'grid.color':'#e1e9ed','axes.grid.axis':'y','text.color':'#173245'})
def finish(fig,name):
    fig.tight_layout(pad=.6)
    fig.savefig(out/(name+'.png'),dpi=190)
    plt.close(fig)

s=json.loads((HERE/'scores.json').read_text())
fig,axes=plt.subplots(1,2,figsize=(8.8,3.45))
for p,title,ax in zip(PROBES,['Cosmic shear','3 × 2pt'],axes):
    for i,(name,col) in enumerate([('GI',blue),('II',orange)]):
        y=100*readbands('checked_nocut_band.json')[p][i]
        ax.plot(K,y,color=col,marker='o',ms=3,label=name+'   recalibrated')
        ax.axhline(100*(i+1)*s['joint'][p]['amp']['scale'],color=col,ls='--',label=name+'   fixed RMS')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_yticks([1,2,4,8,16,32,64],[1,2,4,8,16,32,64])
    ax.set_ylim(.89,65)
    ax.minorticks_off()
    ax.set_title(title)
    ax.set_xlabel('k  [h/Mpc]')
    ax.set_ylabel('Fractional RMS (%)')
    ax.legend(fontsize=8,loc='upper left',ncol=1)
finish(fig,'bands')

fig,axes=plt.subplots(1,2,figsize=(8.8,3.3))
for p,title,ax in zip(PROBES,['Cosmic shear','3 × 2pt'],axes):
    for m,col in zip(MODELS,[blue,orange]):
        X=np.array(CUTS[1:],float)
        d=[s['rows'][f'{p}_{m}_{c}']['amp'] for c in CUTS[1:]]
        ax.plot(X,[100*r['zero'] for r in d],':',color=col,label=m+'   zero drift')
        ax.plot(X,[100*(r['left'] or 0) for r in d],color=col,label=m+'   with drift',marker='o',ms=4)
    ax.set_title(title)
    ax.set_xlabel('Shear cut $K_0$  [h/Mpc]')
    ax.set_ylabel('GI fractional RMS (%)')
    ax.legend(fontsize=8)
    ax.set_ylim(bottom=-.5)
finish(fig,'cuts')

fig,axes=plt.subplots(1,2,figsize=(8.8,3.3))
for p,title,ax in zip(PROBES,['Cosmic shear','3 × 2pt'],axes):
    centers=np.geomspace(.01,10,151)
    weights=np.exp(-.5*(np.log10(K[:,None]/centers)/.2)**2)
    a=operator(f'{p}_NLA_none')
    for i,(name,col) in enumerate([('GI',blue),('II',orange)]):
        v=.01*weights.T@a[i].sum(axis=1)
        for j,par in enumerate(['$\\Omega_m$','$S_8$']):
            ax.plot(centers,v[:,j],color=col,ls=['-','--'][j],label=name+'  '+par)
    ax.set_title(title)
    ax.set_xscale('log')
    ax.axhline(0,color=gray,lw=.7)
    ax.set_ylabel('Signed shift  [σ]')
    ax.set_xlabel('Window center  [h/Mpc]')
    ax.legend(fontsize=8,loc='upper right',ncol=2)
    ax.set_ylim(-.14,.19)
finish(fig,'signed')
