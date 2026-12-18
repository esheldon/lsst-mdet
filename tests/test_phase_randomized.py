"""
tests of the phase randomized copies of a noise field
"""
import numpy as np
import pytest

from lsst_mdet.extra_detect import _phase_randomized


def make_noise(rng, shape):
    """correlated noise: white noise averaged over 3x3 pixels, wrapped"""
    n = rng.normal(size=shape)
    return sum(
        np.roll(n, (i, j), axis=(0, 1)) for i in range(3) for j in range(3)
    ) / 3


@pytest.mark.parametrize('shape', [(64, 64), (65, 65), (64, 65), (65, 64)])
def test_phase_randomized_power(shape):
    """a copy has the power spectrum of the field, less its mean, in
    every mode, for even and odd sizes, and is a different field"""
    rng = np.random.RandomState(8)
    noise = make_noise(rng, shape) + 0.3
    copy = _phase_randomized(noise, rng)

    assert copy.shape == shape
    power = np.abs(np.fft.fft2(noise - noise.mean())) ** 2
    assert np.allclose(
        np.abs(np.fft.fft2(copy)) ** 2, power, rtol=1.0e-8,
        atol=1.0e-10 * power.max(),
    )
    assert np.isclose(copy.std(), noise.std())
    corr = np.corrcoef(copy.ravel(), noise.ravel())[0, 1]
    assert abs(corr) < 0.2


def test_phase_randomized_weighted_sums():
    """the variance of a weighted sum over the copies is that of the
    field.  Wide weights use few modes, so a loss of power in the
    modes at kx=0 shows up here"""
    rng = np.random.RandomState(31)
    n = 64
    sigma = 5.0
    noise = make_noise(rng, (n, n))

    x = np.minimum(np.arange(n), n - np.arange(n))
    w1 = np.exp(-0.5 * x ** 2 / sigma ** 2)
    wk = np.fft.rfft2(np.outer(w1, w1))

    def mean_square(im):
        """of the weighted sum at every position"""
        return np.mean(np.fft.irfft2(np.fft.rfft2(im) * wk, s=im.shape) ** 2)

    ratios = [
        mean_square(_phase_randomized(noise, rng))
        / mean_square(noise - noise.mean())
        for _ in range(20)
    ]
    assert np.allclose(ratios, 1, rtol=1.0e-8)


def test_phase_randomized_independent():
    """copies made one after the other are different fields"""
    rng = np.random.RandomState(5)
    noise = make_noise(rng, (64, 64))
    a, b = [_phase_randomized(noise, rng) for _ in range(2)]
    assert abs(np.corrcoef(a.ravel(), b.ravel())[0, 1]) < 0.2
