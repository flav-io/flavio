import unittest
import numpy as np
import flavio

par = flavio.default_parameters.get_central_all()
wc_obj = flavio.WilsonCoefficients()
wc = flavio.physics.bdecays.wilsoncoefficients.wctot_dict(wc_obj, 'bsmumu', flavio.config['renormalization scale']['bvll'], par)

class TestQCDFInterpolate(unittest.TestCase):
    def test_qcdf_interpolate(self):
        q2 = 3.33333
        B = 'B0'
        V = 'K*0'
        lep = 'mu'
        amps_in = flavio.physics.bdecays.bvll.qcdf_interpolate.helicity_amps_qcdf(q2, par, B, V)
        amps_ex = flavio.physics.bdecays.bvll.qcdf.helicity_amps_qcdf(q2, wc, par, B, V)
        for i in amps_in.keys():
            if not amps_ex[i] == 0:
                self.assertAlmostEqual(amps_in[i]/(amps_ex[i]), 1, places=2)
            else:
                self.assertEqual(amps_in[i], 0)

        # and the same game again for different q2 and process
        q2 = 0.15
        B = 'B+'
        V = 'K*+'
        lep = 'e'
        amps_in = flavio.physics.bdecays.bvll.qcdf_interpolate.helicity_amps_qcdf(q2, par, B, V)
        amps_ex = flavio.physics.bdecays.bvll.qcdf.helicity_amps_qcdf(q2, wc, par, B, V)
        for i in amps_in.keys():
            if not amps_ex[i] == 0:
                self.assertAlmostEqual(amps_in[i]/(amps_ex[i]), 1, places=0)
            else:
                self.assertEqual(amps_in[i], 0)

        # and the same game again for different q2 and process
        q2 = 5.935
        B = 'Bs'
        V = 'phi'
        lep = 'mu'
        amps_in = flavio.physics.bdecays.bvll.qcdf_interpolate.helicity_amps_qcdf(q2, par, B, V)
        amps_ex = flavio.physics.bdecays.bvll.qcdf.helicity_amps_qcdf(q2, wc, par, B, V)
        for i in amps_in.keys():
            if not amps_ex[i] == 0:
                self.assertAlmostEqual(amps_in[i]/(amps_ex[i]), 1, places=0)
            else:
                self.assertEqual(amps_in[i], 0)

    def test_qcdf_interpolate_all_tables(self):
        # compare all interpolation tables, including the CP-conjugate ones,
        # with the exact QCDF result, using the same functions as the
        # spectator scattering implementations
        from flavio.physics.bdecays.bvll.nonfactorizable import (
            ha_qcdf_function, ha_qcdf_interpolate_function)
        q2 = 3.33333
        for B, V in [('B0', 'K*0'), ('B+', 'K*+'), ('Bs', 'phi'), ('Bs', 'K*0')]:
            for cp_conjugate in [False, True]:
                amps_in = ha_qcdf_interpolate_function(B, V)(wc_obj, par, q2, cp_conjugate)
                amps_ex = ha_qcdf_function(B, V)(wc_obj, par, q2, cp_conjugate)
                for i in amps_in.keys():
                    msg = "{}->{}, cp_conjugate={}, {}".format(B, V, cp_conjugate, i)
                    if not amps_ex[i] == 0:
                        self.assertAlmostEqual(amps_in[i]/amps_ex[i], 1, places=2, msg=msg)
                    else:
                        self.assertEqual(amps_in[i], 0, msg=msg)

    def test_qcdf_contributions(self):
        # check that the individual contributions sum to the total contribution
        q2 = 4.679
        B = 'B0'
        V = 'K*0'
        lep = 'mu'
        amps_all = flavio.physics.bdecays.bvll.qcdf_interpolate.helicity_amps_qcdf(q2, par, B, V)
        amps_WA = flavio.physics.bdecays.bvll.qcdf_interpolate.helicity_amps_qcdf(q2, par, B, V, contribution='WA')
        amps_O8 = flavio.physics.bdecays.bvll.qcdf_interpolate.helicity_amps_qcdf(q2, par, B, V, contribution='O8')
        amps_QSS = flavio.physics.bdecays.bvll.qcdf_interpolate.helicity_amps_qcdf(q2, par, B, V, contribution='QSS')
        for i in amps_all.keys():
            if not amps_all[i] == 0:
                self.assertAlmostEqual(amps_all[i]/(amps_WA[i]+amps_O8[i]+amps_QSS[i]), 1, places=5)
