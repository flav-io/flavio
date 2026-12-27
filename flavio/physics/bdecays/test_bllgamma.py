import unittest
import numpy as np
from scipy.integrate import quad
from .bllgamma import *
from flavio.physics.eft import WilsonCoefficients
from flavio.physics.bdecays.wilsoncoefficients import wctot_dict
from flavio.parameters import default_parameters
import flavio
import copy

c = copy.deepcopy(default_parameters)
c.set_constraint('f_Bs', '0.2303')
c.set_constraint('f_B0', '0.192')
par = c.get_central_all()

wc_obj = WilsonCoefficients()

class TestBllgamma(unittest.TestCase):
    def test_bllgamma(self):
        # numerical comparison to the code used for 1708.02649
        #self.assertAlmostEqual(bllg_dbrdq2_int(0.04465, 8.641, wc_obj, par, 'Bs', 'mu')*10**9, 8.4, places=0)
        self.assertAlmostEqual(bllg_dbrdq2_int(15.84, 28.27, wc_obj, par, 'Bs', 'mu')*10**9, 1.7, places=0)
        #self.assertAlmostEqual(bllg_dbrdq2_int(0.04465, 8.641, wc_obj, par, 'Bs', 'e')*10**9, 9.0, places=0)
        self.assertAlmostEqual(bllg_dbrdq2_int(15.84, 28.27, wc_obj, par, 'Bs', 'e')*10**9, 1.4, places=0)

    def test_bllgamma_double_differential(self):
        # compare the analytic dGamma/ds to the numerical integral of
        # d^2Gamma/(ds dt) in eqs. (3.1)-(3.3) of hep-ph/0410146, with the
        # sign of the interference term corrected as in arXiv:1712.07926
        scale = config['renormalization scale']['bllgamma']
        mb = running.get_mb(par, scale, nf_out=5)
        for B, lep, q2 in [('Bs', 'mu', 2.), ('Bs', 'mu', 5.), ('Bs', 'mu', 16.),
                           ('Bs', 'mu', 26.), ('B0', 'mu', 26.), ('Bs', 'e', 5.)]:
            bq = meson_quark[B]
            mB = par['m_' + B]
            s, x = q2 / mB**2, 1 - q2 / mB**2
            mbh, m2 = mb / mB, (par['m_' + lep] / mB)**2
            fBh = par['f_' + B] / mB
            wc = wctot_dict(wc_obj, bq + lep + lep, scale, par)
            C7, C9, C10 = wc['C7_' + bq], wc['C9_' + bq + lep + lep], wc['C10_' + bq + lep + lep]
            ff, ff0 = get_ff(q2, par, B), get_ff(0, par, B)
            fftv, ffta = getfft(s, par, B, ff, ff0, lep, wc)
            F12 = sum(abs(C9 * f + 2 * mbh / s * C7 * fft)**2 + abs(C10 * f)**2
                      for f, fft in [(ff['v'], fftv), (ff['a'], ffta)])

            def d2G(xi):
                # terms odd in xi = u - t drop out in the integral
                D = (x**2 - xi**2) / 4  # (u - m2) * (t - m2)
                G1 = (x**2 * ((s + 4 * m2) * F12 - 8 * m2 * abs(C10)**2 * (ff['v']**2 + ff['a']**2))
                      + xi**2 * s * F12)
                G2 = 64 * fBh**2 * m2 * abs(C10)**2 * ((s + x**2 / 2) / D - x**2 * m2 / D**2)
                G12 = -16 * fBh * m2 * x**3 / D * (
                    C10.conjugate() * (2 * mbh / s * C7 * fftv + C9 * ff['v'])).real
                return (G1 + G2 + G12) / 2  # dt = dxi / 2

            # substitute xi = ximax * tanh(y) to resolve the peaks at the edges
            ximax = x * np.sqrt(1 - 4 * m2 / s)
            integral = quad(lambda y: d2G(ximax * np.tanh(y)) * ximax / np.cosh(y)**2,
                            -20, 20, epsabs=0, epsrel=1e-8, limit=200)[0]
            with self.subTest(B=B, lep=lep, q2=q2):
                self.assertAlmostEqual(
                    dGdsMN(s, par, B, ff, ff0, lep, wc)
                    / (prefactor(s, par, B, ff, lep, wc) * integral), 1, places=6)
