"""Apply a frozen CellTower residual after the published jet energy scale."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Optional

import awkward as ak
import numpy as np


NOMINAL_CELLTOWER = 'AntiKt4GEPCellsTowerAlgJets'


@dataclass(frozen=True)
class ResidualJESConfig:
    coefficients: Path
    mode: str = 'fraction'
    geometry: Optional[Path] = None

    def __post_init__(self):
        if self.mode not in ('published', 'pt_eta', 'fraction'):
            raise ValueError(f'Unknown residual JES mode {self.mode!r}')
        if self.mode == 'fraction' and self.geometry is None:
            raise ValueError('The fraction JES requires a CellTower geometry file')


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
