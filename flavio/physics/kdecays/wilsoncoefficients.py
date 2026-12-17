r"""Functions for SM Wilson coefficients in kaon decays."""

import scipy.interpolate
import flavio
from flavio.physics import ckm


# SM Wilson coefficients at mu = 1.3 GeV (N_f = 3, NDR-MSbar)
# for alpha_s(M_Z) = [0.1176, 0.1183, 0.1190].
# NLO in QCD x QED as in hep-ph/9512380 and arXiv:2005.05978
# (mu_W = mu_t = M_W, mu_b = 4.2 GeV, mu_c = 1.3 GeV), with the running of
# alpha_s as in flavio, m_t(M_W) = 172.55 GeV, M_W = 80.362 GeV and
# s2w = 0.23121. y7-y10 include the NNLO QCD matching corrections in the
# form of the factors NNLO'/NLO of table 7 of arXiv:2005.05978.
# At the inputs of arXiv:2005.05978, the NLO values of its table 7 are
# reproduced within 1%.
# y7-y10 are given as y_i/alpha, which do not depend on alpha at this order.
_yz = [[-0.39307, -0.399045, -0.405159],
[1.20151, 1.2053, 1.2092],
[0.0268325, 0.0273768, 0.0279396],
[-0.0543614, -0.0552247, -0.0561107],
[0.00561436, 0.00539737, 0.00516041],
[-0.0821997, -0.0841667, -0.0862156],
[-0.0270454, -0.0268814, -0.0267178],
[0.138079, 0.141397, 0.144845],
[-1.31107, -1.31551, -1.3201],
[0.397664, 0.404125, 0.410765]]
_yz_rows = ["z1", "z2", "y3", "y4", "y5", "y6", "y7/al", "y8/al", "y9/al", "y10/al",]
# inter- & extrapolating alpha_s dependence
wcsm = scipy.interpolate.interp1d([0.1176, 0.1183, 0.1190], _yz, fill_value="extrapolate")


def wilsoncoefficients_sm_fourquark(par, scale):
    r"""Return the $\Delta S=1$ Wilson coefficients of four-quark operators
    in the SM at the scale `scale`.

    Currently only implemented for `scale=1.3`."""
    if scale != 1.3:
        raise ValueError("Wilson coefficients only implemented for scale=1.3")
    flavio.citations.register("Buchalla:1995vs")
    flavio.citations.register("Aebischer:2020jto")
    wcarr = wcsm(par['alpha_s'])
    wc_dict = dict(zip(["z1", "z2", "y3", "y4", "y5", "y6",
                        "y7/al", "y8/al", "y9/al", "y10/al",], wcarr))
    # alpha_e at mu = 1.3 GeV in the N_f = 3 theory, as in arXiv:2005.05978
    alpha_e = flavio.physics.running.running.get_alpha_e(par, scale, nf_out=3)
    for k in ['y7', 'y8', 'y9', 'y10']:
        wc_dict[k] = wc_dict.pop('{}/al'.format(k)) * alpha_e
    # uncertainty due to higher-order corrections to y3-y10: a common relative factor.
    # The variations of the individual y_i with the matching scales are
    # strongly correlated, so they must not be varied independently.
    for k in ['y3', 'y4', 'y5', 'y6', 'y7', 'y8', 'y9', 'y10']:
        wc_dict[k] = wc_dict[k] * (1 + par['delta_epsp_SM'])
    return wc_dict


def wilsoncoefficients_sm_sl(par, scale):
    r"""Return the $\Delta S=1$ Wilson coefficients of semi-leptonic operators
    in the SM at the scale `scale`.

    Currently only $C_{10}$ (top and charm contributions) is implemented."""
    wc_dict = {}
    # fold in approximate m_t-dependence of C_10 (see eq. 4 of arXiv:1311.0903)
    flavio.citations.register("Bobeth:2013uxa")
    wc_dict['C10_t'] = -4.10  * (par['m_t']/173.1)**1.53
    Vus = abs(ckm.get_ckm(par)[0, 1])
    Pc = 0.115 # +-0.011, arXiv:hep-ph/0605203
    flavio.citations.register("Gorbahn:2006bm")
    wc_dict['C10_c'] = -Pc / par['s2w'] * Vus**4
    return wc_dict
