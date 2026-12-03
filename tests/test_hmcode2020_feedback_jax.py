"""HMcode-2020 baryonic-feedback response in JAX against CAMB's own ratio."""

import numpy as np
import pytest
from scipy import special

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from cloelib.cosmology.hmcode2020_feedback_jax import (  # noqa: E402
    FeedbackResponse,
    nfw_window,
    sici,
    tophat,
)

Z = np.array([0.0, 0.5, 1.0, 2.0])
K = np.geomspace(0.01, 9.9, 60)  # Mpc^-1
LNK_LINEAR = np.linspace(np.log(1e-5), np.log(1e4), 1600)
PLANCK = dict(logA=3.047, omch2=0.1193, ombh2=0.0224, h=0.6766, n_s=0.9665)
FAR = dict(PLANCK, logA=2.2, omch2=0.17, h=0.62)


def test_sici_matches_scipy():
    x = np.geomspace(1e-4, 1e4, 3001)
    si, ci = (np.asarray(v) for v in sici(jnp.asarray(x)))
    si_ref, ci_ref = special.sici(x)
    assert np.max(np.abs(si - si_ref)) < 5e-8
    assert np.max(np.abs(ci - ci_ref)) < 5e-8


def test_sici_derivative_is_closed_form_and_continuous_at_branch():
    for x in (0.3, 7.0, 19.99, 20.01, 150.0):
        d_si, d_ci = (float(jax.grad(lambda t, i=i: sici(t)[i])(x)) for i in (0, 1))
        assert d_si == pytest.approx(np.sin(x) / x, rel=1e-12)
        assert d_ci == pytest.approx(np.cos(x) / x, rel=1e-12)
    lo, hi = (np.asarray(sici(jnp.asarray(20.0 + s))) for s in (-1e-9, 1e-9))
    assert np.max(np.abs(hi - lo)) < 5e-8


def test_nfw_window_and_tophat_limits():
    w = np.asarray(
        nfw_window(jnp.asarray([1e-4, 1.0, 100.0]), jnp.asarray([1.0]), jnp.asarray([5.0]))
    )[:, 0]
    assert w[0] == pytest.approx(1.0, abs=1e-6)
    assert 0 < w[2] < w[1] < 1
    th = np.asarray(tophat(jnp.asarray([1e-5, 1e-3, 1.0])))
    assert th[0] == pytest.approx(1.0, abs=1e-10)
    assert th[1] == pytest.approx(1.0 - 1e-6 / 10.0, rel=1e-9)
    assert 0 < th[2] < 1


def _camb_response_and_jax(theta, mnu=0.06):
    camb = pytest.importorskip("camb")
    h = theta["h"]

    def run(version):
        p = camb.CAMBparams()
        p.set_cosmology(
            H0=100.0 * h,
            ombh2=theta["ombh2"],
            omch2=theta["omch2"],
            mnu=mnu,
            num_massive_neutrinos=1,
        )
        p.InitPower.set_params(As=1e-10 * np.exp(theta["logA"]), ns=theta["n_s"])
        p.set_matter_power(redshifts=list(Z[::-1]), kmax=60.0, nonlinear=True)
        p.NonLinearModel.set_params(halofit_version=version, HMCode_logT_AGN=7.8)
        return p, camb.get_results(p)

    params, gravity = run("mead2020")
    _, feedback = run("mead2020_feedback")
    nl_fb, nl_gr = (
        r.get_matter_power_interpolator(nonlinear=True, hubble_units=False, k_hunit=False)
        for r in (feedback, gravity)
    )
    expected = np.array([np.log(nl_fb.P(z, K) / nl_gr.P(z, K)) for z in Z])

    k = np.exp(LNK_LINEAR)
    inside = k < 50.0
    i0, i1 = np.flatnonzero(inside)[-2:]

    def linear(var):
        it = gravity.get_matter_power_interpolator(
            nonlinear=False, hubble_units=False, k_hunit=False, var1=var, var2=var
        )
        lnp = np.empty_like(k)
        lnp[inside] = np.log(it.P(0.0, k[inside]))
        slope = (lnp[i1] - lnp[i0]) / (LNK_LINEAR[i1] - LNK_LINEAR[i0])
        lnp[~inside] = lnp[i1] + slope * (LNK_LINEAR[~inside] - LNK_LINEAR[i1])
        return jnp.asarray(lnp)

    tot, cb = linear("delta_tot"), linear("delta_nonu")
    response = FeedbackResponse(Z, K, LNK_LINEAR)
    args = (params.omch2 / h ** 2, params.ombh2 / h ** 2, params.omnuh2 / h ** 2, h, 7.8)
    mine = np.asarray(response.ln_response(tot, cb, *args))
    return expected, mine, (response, tot, cb, args)


@pytest.fixture(scope="module")
def responses():
    return {name: _camb_response_and_jax(theta) for name, theta in (("planck", PLANCK), ("far", FAR))}


@pytest.mark.parametrize("name", ["planck", "far"])
def test_response_matches_camb(responses, name):
    camb_ref, mine, _ = responses[name]
    assert np.max(np.abs(camb_ref)) > 0.1
    error = np.max(np.abs(mine - camb_ref)[:, K < 5.0], axis=1)
    assert np.all(error[:3] < 3e-3), error
    assert error[3] < 6e-3, error
    assert np.max(np.abs(mine - camb_ref)) < 1e-2


def test_response_change_with_cosmology_matches_camb(responses):
    camb_p, mine_p, _ = responses["planck"]
    camb_f, mine_f, _ = responses["far"]
    change = (mine_f - mine_p) - (camb_f - camb_p)
    assert np.max(np.abs(camb_f - camb_p)) > 0.03
    assert np.max(np.abs(change[:3])) < 3e-3
    assert np.max(np.abs(change[3])) < 6e-3


def test_response_jit_and_grad(responses):
    _, mine, (response, tot, cb, args) = responses["planck"]
    om_c, om_b, om_nu, h, log_t = args
    jitted = jax.jit(lambda lt: response.ln_response(tot, cb, om_c, om_b, om_nu, h, lt))
    np.testing.assert_allclose(np.asarray(jitted(log_t)), mine, rtol=1e-8, atol=1e-9)
    grad = float(jax.grad(lambda lt: jnp.sum(jitted(lt)))(log_t))
    assert np.isfinite(grad) and grad != 0.0


def test_response_uses_total_linear_and_cold_sigma():
    expected, right, (response, tot, cb, args) = _camb_response_and_jax(PLANCK, mnu=0.3)
    swapped = np.asarray(response.ln_response(cb, tot, *args))
    err_right = np.max(np.abs(right - expected)[:, K < 5.0], axis=1)
    err_swapped = np.max(np.abs(swapped - expected)[:, K < 5.0], axis=1)
    assert np.all(err_right < [2e-4, 8e-4, 1.5e-3, 3e-3]), err_right
    assert np.all(err_swapped > 2.2e-3), err_swapped
