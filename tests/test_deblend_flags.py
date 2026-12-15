"""
the deblend_flags column stores the kdeblend flag word as is, and
g_flags stores the kdeblend e_flags word (zero iff the shape and
its errors are usable), with stars kept at NO_ATTEMPT.  The
columns initialize to NO_ATTEMPT like every flags column, and the
kdeblend bits are defined in the same ngmix convention, clear of it
"""
import numpy as np
import pytest

from lsst_mdet.defaults import NO_ATTEMPT
from lsst_mdet.structs import get_struct


def test_column_initializes_to_no_attempt():
    st = get_struct(['r', 'i'], 3)
    assert np.all(st['deblend_flags'] == NO_ATTEMPT)
    assert np.all(st['flags'] == NO_ATTEMPT)
    assert np.all(st['g_flags'] == NO_ATTEMPT)


def test_kdeblend_convention():
    kdeblend = pytest.importorskip('kdeblend')
    assert kdeblend.NO_ATTEMPT is NO_ATTEMPT
    for bit in (
        kdeblend.DEBLENDED_AS_PSF, kdeblend.RESTARTED,
        kdeblend.EXTERNALS_SUBTRACTED, kdeblend.WEIGHT_BOUNDED,
    ):
        assert bit & NO_ATTEMPT == 0


def make_obj_res(otype, e_flags, nband=2):
    """a minimal kdeblend per-object result for the packer"""
    usable = otype != 'star' and e_flags == 0
    return {
        'type': otype,
        'deblend_flags': 0,
        'e_flags': e_flags,
        'e1': 0.1 if usable else np.nan,
        'e2': -0.05 if usable else np.nan,
        'e1_err': 0.02 if usable else np.nan,
        'e2_err': 0.02 if usable else np.nan,
        'e1e2_cov': -1.0e-4 if usable else np.nan,
        'T': 0.0 if otype == 'star' else 0.4,
        'T_err': 0.05,
        'flux': np.full(nband, 100.0),
        'flux_err': np.full(nband, 3.0),
        'flux_cov': np.diag(np.full(nband, 9.0)),
        's2n': 30.0,
        'cen': np.array([0.0, 0.0]),
    }


@pytest.mark.parametrize('otype,e_flags,expected', [
    ('exp', 0, 0),
    ('star', 0, NO_ATTEMPT),
])
def test_g_flags_from_e_flags(otype, e_flags, expected):
    import ngmix

    from lsst_mdet.deblend import pack_deblend_object

    bands = ['r', 'i']
    jacobian = ngmix.DiagonalJacobian(scale=0.2, row=0, col=0)

    st = get_struct(bands, 1)
    pack_deblend_object(
        st=st[0],
        obj_res=make_obj_res(otype, e_flags),
        bands=bands,
        jacobian=jacobian,
    )
    assert st['g_flags'][0] == expected

    # a degenerate galaxy shape carries the e_flags bits as is
    st = get_struct(bands, 1)
    pack_deblend_object(
        st=st[0],
        obj_res=make_obj_res('exp', ngmix.flags.NONPOS_SHAPE_VAR),
        bands=bands,
        jacobian=jacobian,
    )
    assert st['g_flags'][0] == ngmix.flags.NONPOS_SHAPE_VAR
    assert st['g_flags'][0] & NO_ATTEMPT == 0


def test_e2g_covariance():
    """
    the conversion of the distortion and its covariance to reduced
    shear against a numerical propagation of the full 2x2 covariance
    """
    from lsst_mdet.deblend import _e2g

    def gfun(e):
        return e / (1.0 + np.sqrt(1.0 - e @ e))

    for e, cov in [
        (np.array([0.495, 0.495]),
         np.array([[1.8e-3, -4.0e-4], [-4.0e-4, 1.8e-3]])),
        (np.array([0.7, 0.0]),
         np.array([[1.1e-3, 0.0], [0.0, 1.9e-3]])),
        (np.array([-0.3, 0.8]),
         np.array([[2.0e-3, 9.0e-4], [9.0e-4, 1.5e-3]])),
    ]:
        jac = np.zeros((2, 2))
        for j in range(2):
            h = np.zeros(2)
            h[j] = 1.0e-6
            jac[:, j] = (gfun(e + h) - gfun(e - h)) / 2.0e-6
        want = jac @ cov @ jac.T

        g1, g2, g1_err, g2_err, g1g2_cov = _e2g(
            e1=e[0], e2=e[1], e1_err=np.sqrt(cov[0, 0]),
            e2_err=np.sqrt(cov[1, 1]), e1e2_cov=cov[0, 1],
        )
        assert np.allclose([g1, g2], gfun(e))
        assert np.allclose(g1_err ** 2, want[0, 0], rtol=1.0e-6)
        assert np.allclose(g2_err ** 2, want[1, 1], rtol=1.0e-6)
        assert np.allclose(g1g2_cov, want[0, 1], rtol=1.0e-6, atol=1.0e-12)

    # for an object between the axes the errors without the covariance
    # are too large
    e, cov = np.array([0.495, 0.495]), -4.0e-4
    with_cov = _e2g(e[0], e[1], 0.0424, 0.0424, cov)
    without = _e2g(e[0], e[1], 0.0424, 0.0424, 0.0)
    assert with_cov[2] < 0.97 * without[2]


def test_pack_requires_e1e2_cov():
    """a deblender result without the covariance of e1 and e2 is an error"""
    import ngmix

    from lsst_mdet.deblend import pack_deblend_object

    bands = ['r', 'i']
    obj_res = make_obj_res('exp', 0)
    del obj_res['e1e2_cov']
    st = get_struct(bands, 1)
    with pytest.raises(KeyError):
        pack_deblend_object(
            st=st[0], obj_res=obj_res, bands=bands,
            jacobian=ngmix.DiagonalJacobian(scale=0.2, row=0, col=0),
        )
