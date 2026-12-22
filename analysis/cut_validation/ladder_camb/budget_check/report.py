from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import ImageReader,simpleSplit
from pathlib import Path
import json
import os
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
REPORT=ROOT/'notes/ia_budget_checked'
REPORT.mkdir(parents=True, exist_ok=True)
fonts=Path(os.environ['IA_FONTS'])
summary=json.loads((HERE/'scores.json').read_text())
rows=summary['rows']
for name,font in [('r','DejaVuSans'),('b','DejaVuSans-Bold'),('s','DejaVuSerif')]:
 pdfmetrics.registerFont(TTFont(name,str(fonts/(font+'.ttf'))))
c=Canvas(str(REPORT/'ia_budget_checked.pdf'),pagesize=(612,792))
c.setTitle('Roman IA error budget | From a data error to a cosmological shift')
navy='#16334A';teal='#00776A';grey='#4D6778';orange='#AD441B'
def txt(x,y,t,font='r',size=10,col=navy,align='left'):
 c.setFont(font,size);c.setFillColor(HexColor(col));(c.drawString if align=='left' else c.drawRightString)(x,y,t)
def box(x,y,w,h,col):
 c.setFillColor(HexColor(col));c.rect(x,y,w,h,fill=1,stroke=0)
def page(lab,title):
 global y
 box(0,784,612,8,teal)
 txt(39,752,'ROMAN    /    INTRINSIC ALIGNMENTS', 'b',9,teal)
 txt(573,752,lab.upper(),'b',9,grey,'right')
 txt(39,710,title,'s',22)
 box(39,43,534,1,'#d9e5e8')
 txt(39,26,'LOCAL AUDIT     /     kₛ = 0.1 h/Mpc     /     ia-mismodeling  base 2a229c5','b',8,grey)
 txt(573,26,str(c.getPageNumber()).zfill(2),'b',9,teal,'right')
 y=682
def end():
 print(c.getPageNumber(),round(y));assert y>42
 c.showPage()
def para(t,font='r',size=10.4,color=navy,step=15):
 global y
 for l in simpleSplit(t,font,size,532):
  txt(39,y,l,font,size,color);y-=step
 y-=8
def h(t):
 global y
 y-=4;txt(39,y,t,'b',12,teal);y-=20
def tip(t):para(t,'b',10,orange,15)
def table(rows,widths,sz=9.6):
 global y
 for i,row in enumerate(rows):
  box(39,y-6,534,20,navy if i==0 else ('#eaf2f4' if i%2 else '#f5f8f9'))
  x=39
  for j,(w,t) in enumerate(zip(widths,row)):
   f='b' if i==0 or j==0 else 'r'
   if pdfmetrics.stringWidth(t,f,sz)>w-9:print('WIDTH',t)
   txt(x+5 if not j else x+w-6,y,t,f,sz,'#ffffff' if not i else navy,'left' if not j else 'right');x+=w
  y-=20
 y-=8
def pic(n):
 global y
 im=ImageReader(str(HERE/'cache'/(n+'.png')));w,l=im.getSize();height=534*l/w
 c.drawImage(im,39,y-height+6,534,height);y-=height+8
page('01    Decision','What does a 0.3σ budget buy?')
para('The revised calculation spends slightly more than its stated allowance. More importantly, the fitted models already exceed that allowance before any extra random error is added. Separate these two questions when choosing cuts.','b',11,navy,16)
h('1    Calibration on matched, noiseless mock data')
para('I kept the revised memo’s spectral shapes and recalibrated them after combining the NLA and TATT fits. The target is the largest marginal root mean square (RMS) systematic shift among Ωₘ and S₈ in either fit. The entries below are computed by covariance propagation. They carry no Monte Carlo sampling error.')
table([['No angular cuts','Old Ωₘ','Old S₈','Fixed Ωₘ','Fixed S₈']]+[
 [p+'   '+m,*[f'{x:.3f}σ' for tag in ['old','checked'] for x in rows[key][tag]['rms']]]
 for p,q in [('Shear','cs'),('3 × 2pt','3x2')] for m in ['NLA','TATT'] for key in [q+'_'+m+'_none']],[154,95,95,95,95])
para('The old inverse-variance average changed the two individual calibrations. Multiplying the merged envelopes by 0.9615 for shear and 0.9425 for 3 × 2pt restores the target. The corrected band passes an independent dense-covariance calculation. It remains one choice of error shape.')
h('2    Remaining allowance on FLAMINGO')
para('All four uncut fits already have at least one linear shift larger than 0.3σ. Additional independent zero-mean scatter can only increase the mean squared shift. There is no feasible remaining budget at these references. Large Fisher shifts are warnings, not reliable estimates of the nonlinear best fit.')
h('3    Recommended use')
para('For an actual modeling residual, multiply its signed data-vector difference by the supplied response map. For uncertain future modeling errors, state the covariance first, propagate it, and quote a joint normalization. Use signed perturbations to locate sensitive scales. Keep the measured model discrepancy separate from the stochastic error model.')
tip('My primary calculation starts with the data vector. The spectrum percentages on pages 3–5 require extra assumptions. A separate numerical test on pages 7–8 checks the 3 × 2pt refits.')
end()
page('02    Direct budget','Start with the measured data vector')
para('Let e be a difference in the original data units, ordered as ξ₊, ξ₋, γₜ and w for 3 × 2pt. Apply the same row mask to e, the model derivatives D and the covariance C before inversion. Write G for the two derived-parameter gradients and P for the prior precision.')
para('F = Dᵀ C⁻¹ D + P       M = diag(1/σ) G F⁻¹ Dᵀ C⁻¹       σ² = diag(G F⁻¹ Gᵀ)','b',10.8,teal)
para('Use the data-minus-model sign. For an extra error t e about a known standardized drift μ, the exact linear test is |μᵢ + t (M e)ᵢ| ≤ 0.3 for both rows. Intersect the two intervals with t ≥ 0. With zero drift the largest t is 0.3 / max |M e|. A coherent correction can offset a drift. Independent random scatter cannot do this on average.')
h('A guarantee without a spectral prior')
para('For every direction with eᵀ C⁻¹ e ≤ r², the largest possible shift of row i is r √(M C Mᵀ)ᵢᵢ. This follows by whitening e and applying Cauchy–Schwarz. The following radii guarantee the marginal threshold at zero drift. A residual outside the ball may still pass. The exact signed test above decides.')
table([['Fit','Rows','Safe radius','Δχ² radius²','Worst bin*'],
['Shear NLA','1,080','0.357','0.127','0.082σ'],
['Shear TATT','1,080','0.352','0.124','0.086σ'],
['3 × 2pt NLA','1,620','0.360','0.129','0.122σ'],
['3 × 2pt TATT','1,620','0.358','0.128','0.121σ']],[154,70,100,110,100])
para('* Largest individual data-bin residual divided by its marginal data error in the minimum-norm vector that reaches the threshold. I constructed e proportional to C Mᵢᵀ for the limiting row and verified saturation for all 32 maps. These are general data-space directions. They may not come from any physical IA perturbation.',size=9.5,color=grey,step=13)
h('How to use the package')
para('The companion evaluate.py accepts a full or masked .npy residual and returns the two shifts and allowed multiplier interval for each fit. For the full truth-minus-model residual, use the default zero origin. Add the saved drift only for incremental errors. The matrices use the same covariance and prior conventions as the original fits.')
para('For example, a residual with a 0.51σ shift in S₈ and smaller shift in Ωₘ can be multiplied by at most 0.3/0.51 = 0.59 when starting at zero drift. The companion windows.csv supplies this calculation for one spectral window at a time.',size=9.5,color=grey,step=13)
end()
page('03    Spectral model','A spectrum budget needs a prior')
pic('bands')
para('Solid curves show the recalibrated allocation at the 19 injection nodes. Dashed lines show another admissible allocation with a common RMS for the two alignment amplitudes. Each pair of curves spends the same 0.3σ budget. The implied accuracy at any single scale can be very different.',size=9.5,color=grey,step=13)
h('What the original low-k statement misses')
para('If one alignment amplitude sets GI ∝ A and II ∝ A², a small common perturbation gives δII/II = 2 δGI/GI. Correlating two standardized random fields does not enforce that relation after their widths are scaled separately. At k = 0.01 the memo gives II/GI width ratios of 1.06 for shear and 1.58 for 3 × 2pt. A common normalization leaves those ratios unchanged.')
h('A simple reference experiment')
para('Set the GI fractional RMS to s and the II fractional RMS to 2s at every node. The fields share the same large-scale mode in the k → 0 limit and decorrelate at higher k as in the revised memo. I vary full II, including compact pairs, with E and B linked. This tests an amplitude hypothesis. Stochastic and compact terms need not obey it.')
table([['Zero drift, both fits','GI RMS','II RMS','Both fits pass*','GI for 95%*'],
['Shear','1.352%','2.705%','58.4%','0.654%'],['3 × 2pt','2.363%','4.726%','64.7%','1.200%']],[149,80,80,125,100])
para('* Each draw is the same sky error for NLA and TATT. All four marginal shifts must pass. I sampled their joint Gaussian distribution 200,000 times per probe and allocation with seed 1222. The last column changes the criterion to 95% simultaneous probability. These are systematic errors alone, without survey noise.',size=9.5,color=grey,step=13)
end()
page('04    Injection tests','Which scales move the parameters?')
pic('signed')
para('Each perturbation is a positive Gaussian in log₁₀ k, width 0.20 dex and peak 1%, sampled on the response nodes and applied at all z. The NLA map is held fixed. A sign change means that neighboring contributions can cancel. Inverting these curves can create peaks around small responses.',size=9.5,color=grey,step=13)
h('Vary the range before choosing a pointwise precision')
para('I switched on subsets of the same correlated amplitude model from page 3. Values below are GI RMS in percent, with twice that fractional RMS in II. Column labels denote active node ranges. The linear tents extend to adjacent nodes and the two outermost tents are held beyond the grid. The endpoints are not sharp physical cutoffs.')
table([['Fit','0.2–2','0.01–2','0.2–10','All nodes']]+[
 [p+'   '+m,*[f"{100*r['controls'][v]:.2f}" for v in ('core','low','high')],f"{100*r['amp']['zero']:.2f}"]
 for p,q in [('Shear','cs'),('3 × 2pt','3x2')] for m in ['NLA','TATT'] for r in [rows[q+'_'+m+'_none']]],[154,95,95,95,95])
para('Including low k tightens the allowance substantially in all four fits. In the full 3 × 2pt NLA test, making GI and II independent changes the allowance from 2.36% to 1.41%. This control changes the inter-field coupling and restores the unmixed II correlation kernel. Coherence in z instead gives 1.68%. A positive cross-correlation can suppress a shift when responses have opposite signs.')
tip('I would show this signed diagnostic alongside a joint normalization. A pointwise limit inferred from a single window cannot be spent independently at every scale.')
end()
page('05    Existing error','How much extra scatter is allowed?')
pic('cuts')
para('The dashed curves assume a matched model. Solid lines include the signed shift already present in the FLAMINGO test. A point at zero denotes an infeasible drift. The plots use the original cut-specific maps, with all II terms varied. They join discrete tests and do not interpolate a recommended cut.',size=9.5,color=grey,step=13)
h('One criterion, two experiments')
para('Let R map the fractional spectrum coefficients to the data vector. With A = M R and error covariance s² K, the systematic second moment of parameter i is μᵢ² + s² (A K Aᵀ)ᵢᵢ. Require each to be at most 0.09. With the fit already biased, divide the remaining variance by the corresponding response variance before taking the square root and the minimum across parameters.')
table([['K₀ = 0.35','Drift Ωₘ','Drift S₈','Zero drift','Remaining']]+[
 [p+'   '+m,*[f'{d:+.3f}σ' for d in r['drift']],f"{100*r['amp']['zero']:.2f}%",f"{100*r['amp']['left']:.2f}%" if r['amp']['left'] else 'Infeasible']
 for p,q in [('Shear','cs'),('3 × 2pt','3x2')] for m in ['NLA','TATT'] for r in [rows[q+'_'+m+'_0.35']]],[154,87,87,100,106])
para('At 0.35 the 3 × 2pt TATT drift in S₈ is already 0.291σ. A 0.01σ change can reverse the decision. The cut maps have not been recomputed at the tighter Halofit setting. The remaining allowance of 1.93% is therefore illustrative.')
para('Varying compact pairs locally in k breaks the cancellation of an overall compact contribution. For the cut analysis I would hold that component fixed and add independent physical pair templates. The alternative with compact pairs held fixed is provided for every map under “held” in scores.json.')
end()
page('06    Independent checks','Where the calculation was going wrong')
h('The last operation changed the normalization')
para('In tol_nocut_band.py the two fits each produced calibrated bands. The code took their inverse-square mean to the power −1/2 at each k. This produces a new function. The data response is nonlocal, so there is no identity taking that mean into a fixed shift. I now recompute each covariance on the final merged profile and multiply both spectra by 0.3 divided by the largest RMS across fits and rows. Each of eight scenarios per probe is calibrated independently.')
para('The smoothing code also used the fiducial correlation length for the alternate k lengths. I replaced it with the active scenario length and reject an impossible smoothing width. In tol_nocut_refit.py the reported χ² belonged to the previous parameter point. I recompute it at the returned point and record iteration count and the step test explicitly.')
h('Tests independent of the original covariance contraction')
para('I formed a dense 304 × 304 covariance for two fields on 19 k and eight z nodes. Its contraction agrees with the factorized code. For a random sky realization I propagate all four parameter shifts from the same field, preserving their cross-covariance. I also tested signed data-vector multipliers, zero response, drift beyond the bound and a correction that cancels drift.')
h('Fresh projections on the local machine')
para('I projected four modes separately in GI and full II at the 161 × 324 truth-table resolution. A constant, a signed cosine and two Gaussian bumps test both the stored interpolation and the continuous profile. For identical interpolants the largest relative vector discrepancy was 8.1 × 10⁻¹⁰ or less. The table below shows how much the continuous field differs from its tent approximation at a 1% coefficient.')
table([['Input profile','Largest shift change','Largest continuous shift'],
       ['Constant','0.0000σ','0.2336σ'],['Cosine','0.0050σ','0.0993σ'],
       ['Bump, width 0.230','0.0041σ','0.0716σ'],['Bump, width 0.115','0.0023σ','0.0426σ']],[208,156,170])
para('Maxima span spectra, probes, models and parameters. The cosine phase is 2 log₁₀ k + 3 ln(1+z). Bumps are centered at log₁₀ k = −0.6 and ln(1+z) = 0.70, with 0.30 dex width and the listed redshift widths. These controls test a few profiles. They do not establish convergence for arbitrary functions.',size=9.5,color=grey,step=13)
end()
page('07    Controlled experiment','Halofit and the unstable refits')
para('A step-size test isolated a numerical effect in the no-cut 3 × 2pt NLA calculation. The Takahashi Halofit implementation bisects in smoothing radius to find σ(R) = 1. The local CAMB source stops at |σ(R) − 1| ≤ 0.001. An accepted radius can remain fixed and then jump as cosmological parameters change.')
h('Paired builds on the same Mac')
para('I rebuilt two isolated copies of the same CAMB source with the same compiler. Only the three comparisons defining this tolerance differed, 10⁻³ versus 10⁻⁷. The rebuilt stock model matched the installed prediction at the reference. Tightening the search changed the reference by 0.201 in whitened data norm. The installed library and the original truth tables were left untouched.')
para('Using the first original NLA mock, I evaluated the whitened residual r at ±h times the original Fisher parameter step. The slope is [r(+h) − r(−h)]/(2h). I compare it to h = 1 in each build. The even part is the norm of [r(+h) + r(−h)]/2 − r(0). A smooth leading quadratic term shrinks by four at each halving.')
table([['Step fraction','Stock slope Δ','Tight slope Δ','Stock even','Tight even'],
       ['1','reference','reference','0.2300','0.02746'],
       ['1/2','3.361%','0.0355%','0.1031','0.00682'],
       ['1/4','8.444%','0.0359%','0.1763','0.00183']],[108,115,115,98,98],9.2)
h('Paired nonlinear checks on two original draws')
def pair(z):
    return ' / '.join(f'{v:+.3f}' for v in z)
rr=[['Model / build','Fisher Ωₘ / S₈','Refit Ωₘ / S₈','Max |Δ|']]
for m in ('NLA','TATT'):
    for lab,suffix in [('stock',''),('tight','_tight')]:
        f=json.loads((HERE/f'finite_3x2_{m}_0{suffix}.json').read_text())
        a,b=f['linear'],f['calls'][-1]['shift']
        rr.append([m+'  '+lab,pair(a),pair(b),f'{max(abs(u-v) for u,v in zip(a,b)):.4f}σ'])
table(rr,[124,151,151,108])
para('Each model uses its own original draw 0, held fixed across builds. I recentered the mock on each build’s predicted vector and updated all parameters with a bounded trust-region solver. I used fresh model values, a fresh initial Jacobian and secant updates. Step termination does not prove an optimum. The tests support a numerical contribution to the original mismatch. Two draws cannot validate an ensemble.',size=9.5,color=grey,step=13)
end()
page('08    Sensitivity to numerics','Does tighter Halofit change the budget?')
para('I recomputed all four no-cut Fisher maps at the same physical reference parameters with the tighter search. I kept the sky perturbation, the projected IA response tables and the prior convention fixed. This isolates the change in the fitted response. The baseline model moves slightly between builds.')
comp=json.loads((HERE/'comparison.json').read_text())
table([['Model','ΔM / M','Stock peak','Tight peak','Tight s*']]+[
 [p+'   '+m,f"{100*r['relative_map']:.1f}%",f"{max(r['stock']['checked_rms']):.4f}σ",f"{max(r['tight']['checked_rms']):.4f}σ",f"{100*r['tight']['amp_limit']:.3f}%"]
 for p,q in [('Shear','cs'),('3 × 2pt','3x2')] for m,r in comp[q]['fits'].items()],[138,80,107,106,103])
para('ΔM / M is a relative Frobenius norm. Peaks use the same corrected band on each map. * Tight s is the largest GI RMS for that individual fit in the fixed-amplitude experiment, with II at twice the width. The original NLA map is limiting for both probes and both allocation rules. The reported common calibrations already pass the tight-map checks.',size=9.5,color=grey,step=13)
h('How to interpret this test')
para('The derivative map changes by 8–11% in matrix norm. A particular correlated sky error samples only a few directions of that map, so the aggregate RMS can change much less. Stable aggregate RMS alone would have missed the numerical issue in the individual 3 × 2pt mock fits.')
para('The original 3 × 2pt draw-0 runs stopped at their six-step limit. Their maximum Fisher discrepancies were 0.143σ for NLA and 0.176σ for TATT. The stock trust-region rerun improves those values. Comparing the two builds with that same optimizer isolates a further improvement. The tighter TATT run still has a 0.134 projected correction norm when judged using the reference Jacobian.')
if not (HERE/'refresh.json').exists():
    raise RuntimeError('Missing refreshed fit')
else:
    rr=json.loads((HERE/'refresh.json').read_text())
    para('In a second tight TATT check I refreshed all 21 nuisance columns at accepted iterates and held the five cosmology columns at the tight reference. The returned Ωₘ / S₈ shifts were '+pair(rr['calls'][-1]['shift'])+'σ. The projected correction norm with this mixed Jacobian was %.3g. This tests the optimizer independently of the secant update.'%rr['projected_step'])
h('Decision for production')
tip('Use the tighter nonlinear-radius search for derivative work, test an intermediate tolerance, and rebuild the cut-specific references before treating a shift close to 0.3σ as decisive. This experiment leaves the production CAMB installation unchanged.')
end()
page('09    Reproducibility','Assumptions and local run record')
h('Inputs and conventions')
para('The base was ia-mismodeling 2a229c5, branch cp-truth-rerun. All numerical work ran on the local Mac. I reused the stored kₛ = 0.1 FLAMINGO tables, Roman covariance and masks, cut references and original no-cut draws. Shear uses 1,080 points. The no-cut 3 × 2pt mask has 1,620 points, including the original behind-lens selection. The cut scan changes shear K₀ and retains each stored galaxy mask.')
para('The CAMB run used Takahashi Halofit, AccuracyBoost 2, 15 k samples per log interval, kmax 7.5, likelihood accuracyboost 2.5 and integration_accuracy 4. The two tested builds use the same Cocoa installation and forutils objects. Photo-z shifts have width 0.002, shear calibration is fixed, and the CMB and Gaussian-equivalent box rows match the ladder convention. Box rows are centered on the matched reference for the nonlinear tests.')
h('What was assumed about IA errors')
para('On 19 log-spaced nodes from 0.01 to 10 h/Mpc and redshift nodes 0, 0.3, 0.6, 1, 1.5, 2, 3, 4, define u = log₁₀[1 + (k/kₙₗ)²]/2 and x = ln(1+z). Two independent standardized Gaussian fields g and h have covariance [a + (1−a) exp(−Δu²/2Lᵤ²)] exp(−Δx²/2Lₓ²). Use g for GI and c g + √(1−c²) h for II, with c = ρ + (1−ρ)/[1+(k/kₙₗ)²]. Multiply each by its assigned fractional width before projection.')
para('I retained the memo’s kₙₗ = 0.03679, Lᵤ = 0.40774, a = 0.32701, ρ = 0.68795 and Lₓ = 0.23. These are scenario inputs inferred from a few related model residuals and a grid floor. The fitted Lₓ of 0.114 is below the node spacing. There is no independent empirical estimate of the ensemble covariance here.')
h('Code and references')
para('The budget_check directory contains the portable matrices, signed evaluator, injections, mocks, regression tests, build recipe and run instructions. The two solver tolerances differ only at the σ(R) search comparisons in fortran/halofit.f90, lines 322–329. No posterior chains or new hydrodynamic simulations were run.',size=9.5,step=13)
for label,url in [('Miranda, Hu & Dvorkin, Eq. 13    /    basis expansion','https://arxiv.org/pdf/1411.5956'),('Fisher machinery, §§6–8    /    derivative columns and linear shifts','https://github.com/SBU-COSMOLIKE/lssty1xdesi/blob/main/notes/fisher_machinery/fisher_machinery.pdf'),('Correlated bias prior v2, Appendix K    /    drift and scatter','https://github.com/SBU-COSMOLIKE/lssty1xdesi/blob/main/notes/correlated_bias_prior_v2/correlated_bias_prior_v2.pdf'),('Original no-cut memo and figure    /    2a229c5','https://github.com/JerreYjz/ia-mismodeling/blob/2a229c5abb51206e7bfcbdce5331f38d74deced8/notes/ks01_error_budget/ks01_error_budget.pdf')]:
 txt(39,y,label,'b',9,teal);c.linkURL(url,(39,y-2,570,y+10));y-=16
end()
c.save()
