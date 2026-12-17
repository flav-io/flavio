import unittest
import flavio
from flavio.physics.kdecays import kpipi
from flavio.statistics.probability import MultivariateNormalDistribution


class TestEpsPrime(unittest.TestCase):
    def test_epspsm(self):
        # check the SM prediction is in the right ball park
        # (arXiv:2005.05978 finds 13.9 for the nonet value of Omegahat_eff,
        # which is the flavio default, and 17.4 for the octet value)
        self.assertAlmostEqual(1e4 * flavio.sm_prediction('epsp/eps'),
                               13.9,
                               delta=3)

    def test_epspsm_delta(self):
        # delta_epsp_SM is a common relative factor on y3-y10,
        # i.e. on the SM prediction
        par = flavio.default_parameters.get_central_all()
        par_d = par.copy()
        par_d['delta_epsp_SM'] = 0.1
        self.assertAlmostEqual(kpipi.epsprime_SM(par_d) / kpipi.epsprime_SM(par),
                               1.1, delta=1e-10)

    def test_matrixelements_sm(self):
        par = flavio.default_parameters.get_central_all()
        me = kpipi.Kpipi_matrixelements_SM(par, 1.3)
        # dependent I=0 matrix elements vs. the NLO QCD column of table 5 of
        # arXiv:2005.05978; <Q2>_0 and <Q10>_0 require the evanescent term
        for i, v in [('1', -0.065), ('2', 0.087), ('10', 0.092)]:
            self.assertAlmostEqual(me[0][i] / v, 1, delta=0.03, msg=f"<Q{i}>_0")
        # exact I=2 relations
        self.assertEqual(me[2]['1'], 2 / 3 * me[2]['9'])
        self.assertEqual(me[2]['10'], me[2]['9'])
        self.assertEqual(me[2]['6'], 0)

    def test_matrixelements_correlated(self):
        names = ['Kpipi M0 {}'.format(i) for i in range(3, 10)]
        names += ['Kpipi M2 {}'.format(i) for i in range(7, 10)]
        constraints = {flavio.default_parameters._parameters[n][1] for n in names}
        self.assertEqual(len(constraints), 1)
        constraint = constraints.pop()
        self.assertIsInstance(constraint, MultivariateNormalDistribution)
        self.assertEqual(len(constraint.central_value), 10)
