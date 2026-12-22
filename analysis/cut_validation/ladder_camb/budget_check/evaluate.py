"""Evaluate a data-minus-model residual or an additive error on a stored fit."""
import argparse
import json
import numpy as np
from score import F, MODELS, PROBES, CUTS, BAR


def evaluate(key, delta, include_drift=False):
    mask, M = F[key+'_mask'], F[key+'_M']
    if delta.shape == mask.shape:
        delta = delta[mask]
    if delta.shape != (M.shape[1],) or not np.isfinite(delta).all():
        raise ValueError('Expected one finite residual vector in Roman ordering')
    drift = F[key+'_mu'] if include_drift else np.zeros(2)
    x = M@delta
    # Solve both sides of |mu + t*x| <= BAR for a nonnegative multiplier.
    lo,hi = 0.,np.inf
    for mu,a in zip(drift,x):
        if a == 0:
            if abs(mu)>BAR:
                return dict(shift=(drift+x).tolist(),interval=None)
            continue
        ends = sorted([(-BAR-mu)/a,(BAR-mu)/a])
        lo,hi = max(lo,ends[0]),min(hi,ends[1])
    interval = None if hi<lo else [float(lo),float(hi) if np.isfinite(hi) else 'unbounded']
    return dict(shift=(drift+x).tolist(),interval=interval)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('probe',choices=PROBES)
    parser.add_argument('cut',choices=CUTS)
    parser.add_argument('path',help='1D .npy in original data units, full vector or masked')
    parser.add_argument('--add-to-drift',action='store_true',help='only for extra perturbations')
    args=parser.parse_args()
    v=np.load(args.path,allow_pickle=False)
    print(json.dumps({m:evaluate(f'{args.probe}_{m}_{args.cut}',v,args.add_to_drift)
                      for m in MODELS},indent=2))
