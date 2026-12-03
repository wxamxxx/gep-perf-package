import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import awkward as ak
import numpy as np

from gep_perf.core import match_chunk_vectorized
from gep_perf.jet_residual import JetResidual, ResidualJESConfig, fit_residual


class ResidualJESTest(unittest.TestCase):
    def test_fit_recovers_fraction_slope_and_counts_distinct_events(self):
        frac = np.linspace(.2, .8, 120)
        target = .95 + .4 * frac
        pairs = ak.Array({
            'reco_pt': [[27.]] * 120 + [[35.] * 120],
            'reco_eta': [[.2]] * 120 + [[.2] * 120],
            'truth_pt': (2. * 27. * target * np.cosh(.2) / np.cosh(.3))[:, None].tolist() + [[53.] * 120],
            'truth_eta': [[.3]] * 120 + [[.2] * 120],
            'reco_f_em': frac[:, None].tolist() + [frac.tolist()],
        })

        def baseline(data):
            data['reco_pt'] = 2. * data['reco_pt']

        baseline.eta_bins = np.array([-1., 1.])
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            cache = folder / 'base.pkl'
            cache.write_bytes(b'baseline')
            fit = fit_residual(pairs, baseline, 'fraction', cache)
            row = next(row for row in fit['fit'] if row['raw_pt_lo'] == 25.)
            self.assertTrue(row['active'])
            self.assertEqual(row['train_events'], 120)
            self.assertAlmostEqual(row['constant'], 1.15)
            self.assertAlmostEqual(row['a'], 1.35, places=5)
            self.assertAlmostEqual(row['b'], .95, places=5)
            sparse = next(row for row in fit['fit'] if row['raw_pt_lo'] == 30.)
            self.assertEqual((sparse['train_events'], sparse['train_jets']), (1, 120))
            self.assertFalse(sparse['active'])
            self.assertEqual(sparse['constant'], 1.)
            np.testing.assert_array_equal(pairs['reco_pt'][:120], np.full((120, 1), 27.))

    def test_original_scale_and_residual_modes(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            cache = folder / 'base.pkl'
            cache.write_bytes(b'base JES identity for the test')
            path = folder / 'fit.json'
            path.write_text(json.dumps({
                'baseline_jes_sha256': hashlib.sha256(cache.read_bytes()).hexdigest(),
                'fit': [{
                    'raw_pt_lo': 20., 'raw_pt_hi': None, 'eta_lo': -1., 'eta_hi': 1.,
                    'constant': .95, 'a': 1.2, 'b': .8, 'active': True, 'f_lo': .2, 'f_hi': .8,
                }],
            }))

            def baseline(pairs):
                pairs['reco_pt'] = pairs['reco_pt'] * 2.

            baseline.eta_bins = np.array([-1., 1.])
            expected = {
                'published': [38., 60., 60., 60., 60.],
                'pt_eta': [38., 57., 57., 57., 60.],
                'fraction': [38., 52.8, 67.2, 57., 60.],
            }
            for mode, result in expected.items():
                with self.subTest(mode=mode):
                    model = JetResidual(ResidualJESConfig(path, mode, folder / 'geometry.root'), cache)
                    pairs = {'reco_pt': ak.Array([[19., 30.], [30., 30., 30.]]),
                             'reco_eta': ak.Array([[0., 0.], [0., 0., 1.1]]),
                             'reco_f_em': ak.Array([[0., 0.], [1., np.nan, .5]])}
                    model.apply(pairs, baseline)
                    np.testing.assert_allclose(ak.to_numpy(ak.flatten(pairs['reco_pt'])), result)
                    self.assertEqual(ak.to_list(ak.num(pairs['reco_pt'])), [2, 3])

    @staticmethod
    def match(chunk, full):
        return match_chunk_vectorized(
            chunk, ['Reco'], {'Reco': ['rpt', 'reta', 'rphi']}, ['tpt', 'teta', 'tphi'],
            .2, reco_iso_dr=0., truth_iso_dr=0., pt_min=5., full_candidate_prefixes=('Reco',) if full else (),
        )['Reco']

    def test_full_candidate_pool_keeps_fifth_jet_and_fiducial_boundary(self):
        chunk = ak.Array({'rpt': [[9000., 8000., 7000., 6000., 5000., 20000.]],
                          'reta': [[0., .8, 1.6, 2.4, 3.2, 5.]], 'rphi': [[0.] * 6],
                          'tpt': [[]], 'teta': [[]], 'tphi': [[]]})
        np.testing.assert_array_equal(self.match(chunk, True)['reco_pt'], [9., 8., 7., 6., 5.])
        np.testing.assert_array_equal(self.match(chunk, False)['reco_pt'], [20., 9., 8., 7.])

    def test_full_candidate_pool_counts_a_matched_reco_jet_once(self):
        chunk = ak.Array({'rpt': [[30000., 10000.]], 'reta': [[0., 2.]], 'rphi': [[0., 0.]],
                          'tpt': [[40000., 35000.]], 'teta': [[.02, .1]], 'tphi': [[0., 0.]]})
        result = self.match(chunk, True)
        np.testing.assert_array_equal(result['reco_pt'], [30., np.nan, 10.])
        np.testing.assert_array_equal(result['counts'], [3])


if __name__ == '__main__':
    unittest.main()
