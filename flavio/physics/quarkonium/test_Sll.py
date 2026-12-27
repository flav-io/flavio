import unittest
import flavio
from wilson import Wilson
from .Sll import *

### implement test
class TestSll(unittest.TestCase):
    def test_np(self):
        wc,br=Wilson({'CSRR_muecc' : 1e-2},scale=2.,eft='WET',basis='flavio'),0.0012550
        self.assertAlmostEqual(flavio.np_prediction('BR(chi_c0(1P)->mue)',wc), br,delta=0.001*br)

        wc,br=Wilson({'CSRR_tauecc' : 1e-2},scale=2.,eft='WET',basis='flavio'),0.00066883
        self.assertAlmostEqual(flavio.np_prediction('BR(chi_c0(1P)->taue)',wc), br,delta=0.001*br)

    def test_combined(self):
        for l1, l2 in [('e', 'mu'), ('e', 'tau'), ('mu', 'tau')]:
            sector = {'emu': 'mue', 'etau': 'taue', 'mutau': 'taumu'}[l1 + l2]
            wc = Wilson({'CSRR_' + sector + 'cc': 1e-2}, scale=2., eft='WET', basis='flavio')
            br = sum(flavio.np_prediction('BR(chi_c0(1P)->' + ll + ')', wc) for ll in [l1 + l2, l2 + l1])
            for ll in [l1 + l2 + ',' + l2 + l1, l2 + l1 + ',' + l1 + l2]:
                self.assertAlmostEqual(flavio.np_prediction('BR(chi_c0(1P)->' + ll + ')', wc) / br, 1, places=6)
