import unittest
from .running import *
import numpy as np
import flavio
from flavio.config import config

par = {}
par['alpha_s'] = 0.1185
par['alpha_e'] = 1/127.
par['m_Z'] = 91.1876
par['m_b'] = 4.18
par['m_d'] = 4.8e-3
par['m_s'] = 0.095
par['m_t'] = 173.21
par['m_c'] = 1.275
par['m_u'] = 2.3e-3

par_pdg = par.copy()
par_pdg['alpha_s'] = 0.1193
par_pdg['alpha_e'] = 1/127.94
par_pdg['m_Z'] = 91.1876
par_pdg['m_b'] = 4.18

# to compare to RunDec
par_noqed = par.copy()
par_noqed['alpha_e'] = 0.

# to compare to 1107.3100
par_ks = par.copy()
par_ks['m_c'] = 1.329
par_ks['m_b'] = 4.183

class TestRunning(unittest.TestCase):

    def test_alphae(self):
        # compare to alpha_em at m_tau as given on p. 4 of
        # http://pdg.lbl.gov/2015/reviews/rpp2014-rev-standard-model.pdf
        alpha_tau = get_alpha_e(par_pdg, 1.777)
        self.assertAlmostEqual(1/alpha_tau/133.465,1.,places=3)
        # check at thresholds
        mc = config['RGE thresholds']['mc']
        self.assertEqual(get_alpha_e(par_pdg, mc),
                         get_alpha_e(par_pdg, mc, nf_out=4))
        self.assertEqual(get_alpha_e(par_pdg, mc, nf_out=3),
                         get_alpha_e(par_pdg, mc, nf_out=4))
        mb = config['RGE thresholds']['mb']
        self.assertEqual(get_alpha_e(par_pdg, mb),
                         get_alpha_e(par_pdg, mb, nf_out=5))
        self.assertEqual(get_alpha_e(par_pdg, mb, nf_out=4),
                         get_alpha_e(par_pdg, mb, nf_out=5))
        mt = config['RGE thresholds']['mt']
        self.assertEqual(get_alpha_e(par_pdg, mt),
                         get_alpha_e(par_pdg, mt, nf_out=6))
        self.assertEqual(get_alpha_e(par_pdg, mt, nf_out=5),
                         get_alpha_e(par_pdg, mt, nf_out=6))


    def test_alphas(self):
        alpha_b = get_alpha(par_noqed, 4.2)
        # compare to 3-loop alpha_s at 4.2 GeV according to RunDec
        self.assertAlmostEqual(alpha_b['alpha_s']/0.225911,1.,places=4)


    def test_runningmasses(self):
        # compare to RunDec
        np.testing.assert_almost_equal(get_mb(par, 120.)/2.79211, 1,decimal=2)
        np.testing.assert_almost_equal(get_mt(par, 120.)/167.225, 1,decimal=2)

    def test_polemasses(self):
        np.testing.assert_almost_equal(get_mb_pole(par, nl=2)/4.78248, 1,decimal=2)
        np.testing.assert_almost_equal(get_mc_pole(par, nl=2)/1.68375, 1,decimal=2)
        np.testing.assert_almost_equal(get_mb_pole(par, nl=3)/4.92987, 1,decimal=2)

    def test_ksmass(self):
        # compare to 1107.3100
        # KS -> MSbar conversion
        self.assertAlmostEqual(
            flavio.physics.running.masses.mKS2mMS(4.55, 4, get_alpha(par_ks, 4.55)['alpha_s'], Mu=1, nl=2),
            4.20, delta=0.01)
        self.assertAlmostEqual(
            flavio.physics.running.masses.mKS2mMS(1.15, 3, get_alpha(par_ks, 1.15)['alpha_s'], Mu=1, nl=2),
            1.329, delta=0.01)
        # MSbar -> KS conversion
        self.assertAlmostEqual(
            flavio.physics.running.masses.mMS2mKS(4.183, 4, get_alpha(par_ks, 4.55)['alpha_s'], Mu=1, nl=3),
            4.553, delta=0.005)
        self.assertAlmostEqual(get_mb_KS(par_ks, 1.), 4.553, delta=0.015)
        self.assertAlmostEqual(get_mc_KS(par_ks, 1.), 1.091, delta=0.13) # this is satisfied poorly!

    def test_ksmass_inversion_order(self):
        # Verify mMS2mKS inverts mKS2mMS to O(alpha_s^nl), so the round-trip
        # residual scales as O(alpha_s^(nl+1)) for nl = 1, 2, 3.
        for m, nf in ((4.18, 4), (1.275, 3)):
            m_ks0 = flavio.physics.running.masses.mMS2mKS(m, nf, 0.2, Mu=1.0, nl=0)
            self.assertEqual(m_ks0, m)
            self.assertEqual(
                flavio.physics.running.masses.mKS2mMS(m_ks0, nf, 0.2, Mu=1.0, nl=0),
                m,
            )
            for nl in (1, 2, 3):
                errs = []
                for a in (0.05, 0.025):
                    m_ks = flavio.physics.running.masses.mMS2mKS(m, nf, a, Mu=1.0, nl=nl)
                    m_back = flavio.physics.running.masses.mKS2mMS(m_ks, nf, a, Mu=1.0, nl=nl)
                    errs.append(abs(m_back / m - 1.0))
                order = np.log2(errs[0] / errs[1])
                self.assertAlmostEqual(order, nl + 1, delta=0.15)
        # Bidirectional round-trip accuracy at physical b-quark scale (nl=3)
        m_ms_back = flavio.physics.running.masses.mKS2mMS(
            flavio.physics.running.masses.mMS2mKS(4.18, 4, 0.226, Mu=1.0, nl=3),
            4, 0.226, Mu=1.0, nl=3,
        )
        self.assertAlmostEqual(m_ms_back / 4.18, 1.0, delta=1.5e-3)
        m_ks_back = flavio.physics.running.masses.mMS2mKS(
            flavio.physics.running.masses.mKS2mMS(4.55, 4, 0.226, Mu=1.0, nl=3),
            4, 0.226, Mu=1.0, nl=3,
        )
        self.assertAlmostEqual(m_ks_back / 4.55, 1.0, delta=1.5e-3)

    def test_mb1S(self):
        par = flavio.default_parameters.get_central_all()
        par['m_b'] = 4.18
        par['alpha_s'] = 0.1185
        alpha_s = get_alpha(par, par['m_b'], nf_out=5)['alpha_s']
        mb1S = get_mb_1S(par, nl=3)
        self.assertAlmostEqual(mb1S, 4.67, delta=0.005)

    def test_f_perp(self):
        par = flavio.default_parameters.get_central_all()
        self.assertEqual(par['f_perp_K*0'], get_f_perp(par, 'K*0', 2))
        self.assertEqual(par['f_perp_K*0'], get_f_perp(par, 'K*0', 2, nf_out=3))
        self.assertEqual(par['f_perp_K*0'], get_f_perp(par, 'K*0', 2, nf_out=4))
        # rough comparison of 1503.05534 and 0804.0473
        self.assertAlmostEqual(get_f_perp(par, 'K*0', 1) / par['f_perp_K*0'],
                               0.159 / (0.712 * 0.204),
                               delta=0.025)
        self.assertAlmostEqual(get_f_perp(par, 'K*0', 1) / par['f_perp_K*0'],
                               0.159 / (0.712 * 0.204),
                               delta=0.025)
        # just check this doesn't raise
        get_f_perp(par, 'phi', 100, nf_out=6)
