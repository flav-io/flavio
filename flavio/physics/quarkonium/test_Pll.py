import unittest
import flavio
from wilson import Wilson
from .Pll import *

### implement test
class TestPll(unittest.TestCase):
    def test_np(self):
        wc,br=Wilson({'CVRR_muecc' : 1e-2},scale=2.,eft='WET',basis='flavio'),8.2511e-8
        self.assertAlmostEqual(flavio.np_prediction('BR(eta_c(1S)->mue)',wc), br,delta=0.001*br)

        wc,br=Wilson({'CSRR_muecc' : 1e-2},scale=2.,eft='WET',basis='flavio'),9.0412e-5
        self.assertAlmostEqual(flavio.np_prediction('BR(eta_c(1S)->mue)',wc), br,delta=0.001*br)

        wc,br=Wilson({'CVRR_tauecc' : 1e-2},scale=2.,eft='WET',basis='flavio'),9.7455e-6
        self.assertAlmostEqual(flavio.np_prediction('BR(eta_c(1S)->taue)',wc), br,delta=0.001*br)
        
        wc,br=Wilson({'CSRR_tauecc' : 1e-2},scale=2.,eft='WET',basis='flavio'),3.7757e-5
        self.assertAlmostEqual(flavio.np_prediction('BR(eta_c(1S)->taue)',wc), br,delta=0.001*br)

    def test_interference(self):
        # reference values: sum over spins of the amplitude from explicit Dirac traces
        for wcs, br in [
            ({'CVLL_tauecc': 1e-2, 'CSRR_tauecc': 1e-2}, 9.1378e-6),
            ({'CVRR_tauecc': 1e-2, 'CSRR_tauecc': 1e-2}, 4.7479e-5),
        ]:
            wc = Wilson(wcs, scale=2., eft='WET', basis='flavio')
            for ll in ['taue', 'etau']:
                with self.subTest(wcs=wcs, ll=ll):
                    self.assertAlmostEqual(flavio.np_prediction('BR(eta_c(1S)->' + ll + ')', wc), br, delta=0.001*br)

    def test_lepton_vector_axialvector(self):
        # The amplitude is proportional to m1-m2 for a leptonic vector current
        # and to m1+m2 for a leptonic axial-vector current
        par = flavio.default_parameters.get_central_all()
        m1, m2, M = par['m_mu'], par['m_tau'], par['m_eta_b(1S)']
        wc_V = Wilson({'CVLL_taumubb': -1e-6, 'CVRR_taumubb': 1e-6}, scale=4.8, eft='WET', basis='flavio')
        wc_A = Wilson({'CVLL_taumubb': 1e-6, 'CVRR_taumubb': 1e-6}, scale=4.8, eft='WET', basis='flavio')
        ratio = (m1 - m2)**2 * (M**2 - (m1 + m2)**2) / ((m1 + m2)**2 * (M**2 - (m1 - m2)**2))
        for ll in ['taumu', 'mutau']:
            obs = 'BR(eta_b(1S)->' + ll + ')'
            self.assertAlmostEqual(flavio.np_prediction(obs, wc_V) / flavio.np_prediction(obs, wc_A), ratio, places=3)

    def test_combined(self):
        for l1, l2 in [('e', 'mu'), ('e', 'tau'), ('mu', 'tau')]:
            sector = {'emu': 'mue', 'etau': 'taue', 'mutau': 'taumu'}[l1 + l2]
            wc = Wilson({'CSRR_' + sector + 'cc': 1e-2}, scale=2., eft='WET', basis='flavio')
            br = sum(flavio.np_prediction('BR(eta_c(1S)->' + ll + ')', wc) for ll in [l1 + l2, l2 + l1])
            for ll in [l1 + l2 + ',' + l2 + l1, l2 + l1 + ',' + l1 + l2]:
                self.assertAlmostEqual(flavio.np_prediction('BR(eta_c(1S)->' + ll + ')', wc) / br, 1, places=6)
