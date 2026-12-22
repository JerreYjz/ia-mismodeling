"""Single-window sensitivity table. Every row is a separate perturbation."""
import csv
import numpy as np
from score import HERE,K,BAR,PROBES,MODELS,operator

def main():
    centers=np.geomspace(.01,10,151)
    # The positive window has peak one before interpolation on the 19 nodes.
    win=np.exp(-.5*(np.log10(K[:,None]/centers)/.20)**2)
    with (HERE/'windows.csv').open('w',newline='') as fh:
        writer=csv.writer(fh,lineterminator='\n')
        writer.writerow(['probe','mask','fit','spectrum','center_h_per_Mpc','Omega_m_sigma_at_1pct',
                         'S8_sigma_at_1pct','single_peak_fraction_zero_drift'])
        for p in PROBES:
            for cut in ('none','0.35'):
                for m in MODELS:
                    key=f'{p}_{m}_{cut}'
                    A=operator(key)
                    for name,a in zip(['GI','II','GI_plus_twice_II'],[A[0],A[1],A[0]+2*A[1]]):
                        response=win.T@a.sum(axis=1)
                        for k,v in zip(centers,response):
                            values=[k,*list(v*.01),BAR/np.max(abs(v))]
                            writer.writerow([p,cut,m,name,*[f'{x:.10g}' for x in values]])
if __name__=='__main__':
    main()
