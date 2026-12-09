"""Data for sqrt_ptot_pdm_vs_z: sqrt(P_tot/P_dm) - 1, the relative difference of the total-matter and the
dark-matter-only P_GI, at z = 0 to 3 (the twelve FLAMINGO L1_m8 snapshots of the IA analysis in that range).

Same recipe as sqrt_ptot_pdm_z0: raw SWIFT on-the-fly spectra, power_matter and power_cdm, shot-noise subtracted;
P_cdm times (Omega_m/Omega_c)^2 to put it in the cdm's own density; ratio bin by bin on the shared k grid.
Also stores the first k (above 0.1 h/Mpc) where the difference passes -1%.
    ~/cocoa/Cocoa/.local/bin/python make_data.py
"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PMM = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..', 'flamingo', 'data', 'flamingo_pmm'))
H, OM, OB, MNU = 0.681, 0.306, 0.0486, 0.06
OC = OM - OB - MNU/(93.14*H**2)                       # cdm only: no baryons, no neutrinos
# SWIFT power-spectrum output of each snapshot redshift (as flamingo_beta.SWIFT)
SWIFT = {0.0: "0122", 0.1: "0120", 0.2: "0118", 0.3: "0116", 0.4: "0114", 0.5: "0112", 0.6: "0110",
         0.75: "0107", 1.0: "0102", 1.5: "0092", 2.0: "0082", 3.0: "0062"}

out = dict(about='Producer: analysis/pgi_direct/plots/sqrt_ptot_pdm_vs_z/make_data.py. SWIFT spectra of FLAMINGO '
                 'L1_m8; k in h/Mpc, rel = sqrt(P_tot/P_dm) - 1, k1pc = k where rel first passes -0.01 above k = 0.1.',
           z={})
for z, o in SWIFT.items():
    cdm = np.loadtxt(os.path.join(PMM, f'power_cdm_{o}.txt'))
    tot = np.loadtxt(os.path.join(PMM, f'power_matter_{o}.txt'))
    assert np.allclose(cdm[:, 1], tot[:, 1]) and abs(cdm[0, 0] - z) < 0.01, (z, cdm[0, 0])
    k = cdm[:, 1]/H
    rel = np.sqrt(tot[:, 2]/(cdm[:, 2]*(OM/OC)**2)) - 1
    i = np.argmax((rel < -0.01) & (k > 0.1))
    k1 = float(np.exp(np.interp(0.01, [-rel[i - 1], -rel[i]], np.log([k[i - 1], k[i]]))))
    out['z']['%g' % z] = dict(k=k.tolist(), rel=rel.tolist(), k1pc=k1)
    s = lambda kk: rel[np.argmin(abs(np.log(k/kk)))]
    print('z %.2f  k(1%%) = %.3f   rel at k=0.05 %+.4f  k=1 %+.4f  k=3 %+.4f  k=8 %+.4f'
          % (z, k1, s(.05), s(1), s(3), s(8)))
json.dump(out, open(os.path.join(HERE, 'data.json'), 'w'))
