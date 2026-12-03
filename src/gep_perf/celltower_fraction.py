"""Derive the nominal CellTower jet EM fraction from the saved cell links."""

import awkward as ak
import numpy as np
import uproot
from uproot.source.file import MemmapSource

from .jet_residual import NOMINAL_CELLTOWER


TOWER = 'GEPCellsTower'
CELL_BRANCHES = ('GEPCells_ID', 'GEPCells_et', 'GEPCells_isBad')
TOWER_BRANCHES = tuple(f'{TOWER}_{v}' for v in ('et', 'eta', 'phi', 'Ncells', 'cell_ids'))
CONSTITUENTS = tuple(f'{NOMINAL_CELLTOWER}_{v}' for v in ('constituentPt', 'constituentEta', 'constituentPhi'))
FRACTION_BRANCHES = (*CELL_BRANCHES, *TOWER_BRANCHES, *CONSTITUENTS)
FRACTION_FIELD = '_nominal_celltower_f_em'
GRID_SIZE = 98 * 64
DPHI = 2 * np.pi / 64


def grid_index(eta, phi):
    """Map saved CellTower axes to the validated 98 × 64 grid."""
    finite = np.isfinite(eta) & np.isfinite(phi)
    eta = np.where(finite, eta, 0.)
    phi = np.where(finite, phi, 0.)
    ei = np.rint((eta + 4.85) / .1).astype(int)
    wrapped = (phi + np.pi) % (2 * np.pi) - np.pi
    pi = np.rint((wrapped + np.pi) / DPHI - .5).astype(int) % 64
    dphi = (wrapped - (-np.pi + (pi + .5) * DPHI) + np.pi) % (2 * np.pi) - np.pi
    valid = finite & (ei >= 0) & (ei < 98) & (np.abs(eta - (ei * .1 - 4.85)) < 1e-4)
    valid &= np.abs(dphi) < 1e-4
    return np.clip(ei, 0, 97) * 64 + pi, valid


def lookup_ids(ids, query):
    if len(ids) == 0:
        return np.full(len(query), -1, dtype=int)
    row = np.minimum(np.searchsorted(ids, query), len(ids) - 1)
    return np.where(ids[row] == query, row, -1)


class CellTowerFraction:
    def __init__(self, geometry, pt_min):
        with uproot.open(geometry, handler=MemmapSource) as f:
            t = f['caloCellsMap']
            a = t.arrays(['cells_ID', 'cells_sampling'], entry_stop=1, library='ak', how=dict)
        ids = np.asarray(a['cells_ID'][0], dtype=np.uint32)
        order = np.argsort(ids)
        self.ids = ids[order]
        self.sampling = np.asarray(a['cells_sampling'][0], dtype=int)[order]
        if len(ids) == 0 or np.any(np.diff(self.ids) == 0):
            raise ValueError('Expected a nonempty geometry with unique cell IDs')
        self.pt_min = pt_min

    def tower_energies(self, chunk, event):
        et, eta, phi = (np.asarray(chunk[k][event], dtype=float) for k in TOWER_BRANCHES[:3])
        grid, valid = grid_index(eta, phi)
        if not valid.all() or len(np.unique(grid)) != len(et):
            raise ValueError('Invalid or duplicate nominal CellTower grid coordinates')
        links = chunk[TOWER + '_cell_ids'][event]
        counts = np.asarray(ak.num(links, axis=1))
        saved_counts = np.asarray(chunk[TOWER + '_Ncells'][event])
        if len(counts) != len(et) or not np.array_equal(counts, saved_counts):
            raise ValueError('CellTower cell link counts differ')
        link_ids = np.asarray(ak.flatten(links), dtype=np.uint32)
        cell_id, cell_et, bad = (np.asarray(chunk[k][event], dtype=t)
                                for k, t in zip(CELL_BRANCHES, (np.uint32, float, bool)))
        order = np.argsort(cell_id)
        ids = cell_id[order]
        if np.any(np.diff(ids) == 0) or len(np.unique(link_ids)) != len(link_ids):
            raise ValueError('Duplicate event cell IDs or CellTower cell links')
        energy_row = lookup_ids(ids, link_ids)
        geo_row = lookup_ids(self.ids, link_ids)
        if np.any(energy_row < 0) or np.any(geo_row < 0) or np.any(bad[order[energy_row]]):
            raise ValueError('CellTower link lacks valid event energy or geometry')
        sampling = self.sampling[geo_row]
        if np.any((sampling < 0) | (sampling >= 24)):
            raise ValueError('CellTower link has unknown sampling')
        tower_index = np.repeat(np.arange(len(et)), counts)
        layers = np.bincount(tower_index * 24 + sampling, weights=cell_et[order[energy_row]],
                             minlength=24 * len(et)).reshape(-1, 24).T
        em = layers[:8].sum(axis=0) + layers[21]
        had = layers[12:21].sum(axis=0) + layers[8:12].sum(axis=0) + layers[22:24].sum(axis=0)
        if not np.allclose(em + had, et, rtol=1e-5, atol=.02):
            raise ValueError('CellTower energy does not close against its cell links')
        return grid, et / 1000., em / 1000., had / 1000.

    def event_fraction(self, chunk, event):
        pt = (np.asarray(chunk[NOMINAL_CELLTOWER + '_pt'][event]) / 1000.).astype(np.float32)
        eta = np.asarray(chunk[NOMINAL_CELLTOWER + '_eta'][event])
        use = (pt >= self.pt_min) & (np.abs(eta) < 4.9)
        out = np.full(len(pt), np.nan, dtype=np.float32)
        if not np.any(use):
            return out

        grid, et, em, had = self.tower_energies(chunk, event)
        records = [chunk[k][event][use] for k in CONSTITUENTS]
        n = np.asarray(ak.num(records[0], axis=1))
        if any(not np.array_equal(n, np.asarray(ak.num(r, axis=1))) for r in records[1:]):
            raise ValueError('Jet constituent arrays differ in length')
        p, e, f = (np.asarray(ak.flatten(r), dtype=float) for r in records)
        ids, valid = grid_index(e, f)
        table = np.full(GRID_SIZE, -1, dtype=int)
        table[grid] = np.arange(len(grid))
        rows = table[ids]
        index = np.repeat(np.arange(len(n)), n)
        found = rows >= 0
        same_et = np.zeros(len(rows), dtype=bool)
        same_et[found] = np.isclose(et[rows[found]], p[found] / 1000., rtol=1e-5, atol=2e-5)
        invalid = np.bincount(index[~(valid & same_et)], minlength=len(n))
        key = index * GRID_SIZE + ids
        order = np.argsort(key)
        duplicates = order[1:][key[order][1:] == key[order][:-1]]
        invalid += np.bincount(index[duplicates], minlength=len(n))
        numerator = np.bincount(index[found], weights=em[rows[found]], minlength=len(n))
        denominator = numerator + np.bincount(index[found], weights=had[rows[found]], minlength=len(n))
        good = (n > 0) & (invalid == 0) & (denominator >= 1.)
        out[use] = np.divide(numerator, denominator, out=np.full(len(n), np.nan), where=good)
        return out

    def __call__(self, chunk):
        rows = [self.event_fraction(chunk, i) for i in range(len(chunk))]
        flat = np.concatenate(rows) if rows else np.empty(0, dtype=np.float32)
        return ak.unflatten(flat, np.array([len(row) for row in rows], dtype=np.int64))
