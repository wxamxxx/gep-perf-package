"""Fit or apply a CellTower residual after the baseline jet energy scale."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Optional

import awkward as ak
import numpy as np
from scipy.optimize import minimize_scalar


NOMINAL_CELLTOWER = 'AntiKt4GEPCellsTowerAlgJets'
RESIDUAL_PT_EDGES = (20., 25., 30., 40., 50., 60., 80., 100., 150., 250., 500.)
MIN_RESIDUAL_EVENTS = 100
MIN_FRACTION_SPAN = .10


@dataclass(frozen=True)
class ResidualJESConfig:
    coefficients: Optional[Path] = None
    mode: str = 'fraction'
    geometry: Optional[Path] = None

    def __post_init__(self):
        if self.mode not in ('published', 'pt_eta', 'fraction'):
            raise ValueError(f'Unknown residual JES mode {self.mode!r}')
        if self.mode == 'fraction' and self.geometry is None:
            raise ValueError('The fraction JES requires a CellTower geometry file')


def fit_residual(pairs, baseline, mode, cache_path):
    """Fit unweighted median residuals using matched background jets."""
    def flat(array):
        return np.asarray(ak.to_numpy(ak.flatten(array)), dtype=float)

    matched = (pairs['reco_pt'] >= RESIDUAL_PT_EDGES[0]) & (pairs['truth_pt'] > 0.)
    raw_pt = pairs['reco_pt'][matched]
    reco_eta = pairs['reco_eta'][matched]
    calibrated = {'reco_pt': raw_pt, 'reco_eta': reco_eta}
    baseline(calibrated)
    raw, eta = flat(raw_pt), flat(reco_eta)
    truth, truth_eta = (flat(pairs[k][matched]) for k in ('truth_pt', 'truth_eta'))
    old = flat(calibrated['reco_pt'])
    usable = np.isfinite(raw) & np.isfinite(eta) & np.isfinite(truth) & np.isfinite(truth_eta)
    usable &= np.isfinite(old) & (old > 0.)
    event = np.repeat(np.arange(len(raw_pt)), ak.to_numpy(ak.num(raw_pt)))[usable]
    raw, eta, truth, truth_eta, old = [v[usable] for v in (raw, eta, truth, truth_eta, old)]
    target = (truth*np.cosh(truth_eta))/(old*np.cosh(eta))
    frac = flat(pairs['reco_f_em'][matched])[usable] if mode == 'fraction' else None
    pt_bin = np.searchsorted(RESIDUAL_PT_EDGES, raw, side='right') - 1
    eta_bin = np.searchsorted(baseline.eta_bins, eta, side='right') - 1

    rows = []
    for i, lo in enumerate(RESIDUAL_PT_EDGES):
        hi = RESIDUAL_PT_EDGES[i + 1] if i + 1 < len(RESIDUAL_PT_EDGES) else None
        for j, (eta_lo, eta_hi) in enumerate(zip(baseline.eta_bins[:-1], baseline.eta_bins[1:])):
            select = (pt_bin == i) & (eta_bin == j) & np.isfinite(target) & (target > 0.)
            events = np.unique(event[select]).size
            constant = float(np.median(target[select])) if events >= MIN_RESIDUAL_EVENTS else 1.
            row = dict(raw_pt_lo=lo, raw_pt_hi=hi, eta_lo=float(eta_lo), eta_hi=float(eta_hi),
                       train_jets=int(select.sum()), train_events=int(events), constant=constant,
                       a=constant, b=constant, active=False)
            rows.append(row)
            if frac is None or events < MIN_RESIDUAL_EVENTS:
                continue

            select &= np.isfinite(frac)
            if np.unique(event[select]).size < MIN_RESIDUAL_EVENTS:
                continue
            f_lo, q10, f0, q90, f_hi = np.percentile(frac[select], [1, 10, 50, 90, 99])
            if q90 - q10 < MIN_FRACTION_SPAN:
                continue
            x = np.clip(frac[select], f_lo, f_hi) - f0
            y = target[select]

            def loss(slope):
                residual = y - slope*x
                return float(np.abs(residual - np.median(residual)).sum())

            fit = minimize_scalar(loss, bounds=(-2., 2.), method='bounded', options={'xatol': 2e-5})
            slope = float(fit.x)
            center = float(np.median(y - slope*x))
            if not fit.success or min(center + slope*(f_lo - f0), center + slope*(f_hi - f0)) <= 0.:
                continue
            row.update(active=True, A=center, B=slope, f0=float(f0), f_lo=float(f_lo), f_hi=float(f_hi),
                       a=float(center + slope*(1. - f0)), b=float(center - slope*f0))

    cache_hash = hashlib.sha256(Path(cache_path).read_bytes()).hexdigest()
    return dict(baseline_jes_sha256=cache_hash, mode=mode, training='configured background matches',
                min_distinct_events=MIN_RESIDUAL_EVENTS, min_f90_minus_f10=MIN_FRACTION_SPAN, fit=rows)


class JetResidual:
    """A table indexed by uncalibrated pT in GeV and signed reco eta."""

    def __init__(self, config, cache_path):
        self.mode = config.mode
        fit = json.loads(config.coefficients.read_text())
        cache_hash = hashlib.sha256(Path(cache_path).read_bytes()).hexdigest()
        if fit['baseline_jes_sha256'] != cache_hash:
            raise ValueError('Residual coefficients were fitted with a different JES cache')
        rows = fit['fit']
        self.pt_edges = np.array(sorted({r['raw_pt_lo'] for r in rows}), dtype=float)
        self.eta_edges = np.array(sorted({r[k] for r in rows for k in ('eta_lo', 'eta_hi')}), dtype=float)
        shape = (len(self.pt_edges), len(self.eta_edges) - 1)
        self.base = np.full(shape, np.nan)
        self.a = np.full(shape, np.nan)
        self.b = np.full(shape, np.nan)
        self.fmin = np.full(shape, -np.inf)
        self.fmax = np.full(shape, np.inf)
        if (not self.pt_edges.size or shape[1] < 1 or self.pt_edges[0] <= 0
                or not np.isfinite(self.pt_edges).all() or not np.isfinite(self.eta_edges).all()):
            raise ValueError('Invalid residual JES calibration grid')
        for r in rows:
            i = np.searchsorted(self.pt_edges, r['raw_pt_lo'])
            j = np.searchsorted(self.eta_edges, r['eta_lo'])
            pt_hi = self.pt_edges[i + 1] if i + 1 < shape[0] else None
            if (j >= shape[1] or np.isfinite(self.base[i, j])
                    or r['raw_pt_hi'] != pt_hi or r['eta_hi'] != self.eta_edges[j + 1]):
                raise ValueError('Inconsistent or duplicate residual JES bin')
            self.base[i, j] = r['constant']
            self.a[i, j], self.b[i, j] = r['a'], r['b']
            if r['active']:
                lo, hi = r['f_lo'], r['f_hi']
                if not np.isfinite([lo, hi]).all() or lo > hi:
                    raise ValueError('Invalid fitted EM fraction range')
                self.fmin[i, j], self.fmax[i, j] = lo, hi
                if min(r['b'] + (r['a'] - r['b']) * f for f in (lo, hi)) <= 0:
                    raise ValueError('Nonpositive residual JES scale in fitted range')
            elif r['a'] != r['constant'] or r['b'] != r['constant']:
                raise ValueError('An inactive fraction bin must equal the constant scale')
        if not np.isfinite([self.base, self.a, self.b]).all() or np.any(self.base <= 0):
            raise ValueError('Incomplete or invalid residual JES coefficients')

    def apply(self, pairs, baseline):
        if not np.array_equal(self.eta_edges, baseline.eta_bins):
            raise ValueError('The residual and original JES eta bands differ')
        if self.mode == 'published':
            baseline(pairs)
            return

        raw = np.asarray(ak.to_numpy(ak.flatten(pairs['reco_pt'])), dtype=float)
        eta = np.asarray(ak.to_numpy(ak.flatten(pairs['reco_eta'])), dtype=float)
        pt_bin = np.searchsorted(self.pt_edges, raw, side='right') - 1
        eta_bin = np.searchsorted(self.eta_edges, eta, side='right') - 1
        supported = np.isfinite(raw) & (pt_bin >= 0) & (eta_bin >= 0) & (eta_bin < self.base.shape[1])
        i, j = pt_bin[supported], eta_bin[supported]
        scale = np.ones_like(raw)
        scale[supported] = self.base[i, j]
        if self.mode == 'fraction':
            f = np.asarray(ak.to_numpy(ak.flatten(pairs['reco_f_em'])), dtype=float)[supported]
            valid = np.isfinite(f)
            f[valid] = np.clip(f[valid], self.fmin[i[valid], j[valid]], self.fmax[i[valid], j[valid]])
            slope = self.a[i[valid], j[valid]] - self.b[i[valid], j[valid]]
            fitted = self.base[i, j].copy()
            fitted[valid] = self.b[i[valid], j[valid]] + slope * f[valid]
            scale[supported] = fitted

        baseline(pairs)
        pt = pairs['reco_pt']
        pairs['reco_pt'] = ak.unflatten(ak.to_numpy(ak.flatten(pt)) * scale, ak.num(pt))
