"""Traced CosmoPower-JAX background, perturbations, O(N) lensing efficiency, and
end-to-end Limber C_ell equivalence against cloe-org's CAMB/CosmoPower classes."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from cloelib.auxiliary.math_utils import lensing_efficiency, stacked_simpson  # noqa: E402
from cloelib.cosmology.camb_cosmology import (  # noqa: E402
    CAMBBackground,
    CAMBNonLinearPerturbations,
)
from cloelib.cosmology.cosmopower_jax_traced import (  # noqa: E402
    TracedBackground,
    TracedNonLinearPerturbations,
)
from cloelib.observables.cmb import CMBLensingTracer  # noqa: E402
from cloelib.observables.photo import PositionsTracer, ShearTracer  # noqa: E402
from cloelib.summary_statistics.angular_two_point import AngularTwoPoint  # noqa: E402

jax.config.update("jax_enable_x64", True)

REF_COSMO = dict(
    H0=67.66,
    Omega_b0=0.04897468161869667,
    Omega_cdm0=0.26066675992680977,
    Omega_k0=0.0,
    As=2.1049988209300684e-9,
    ns=0.9665,
    mnu=0.06,
    w0=-1.0,
    wa=0.0,
    gamma_MG=0.545,
    N_mnu=1,
)
SHIFTED_COSMO = dict(
    REF_COSMO,
    H0=70.5,
    Omega_cdm0=0.235,
    Omega_b0=0.046,
    As=1.95e-9,
    ns=0.955,
)
Z_LIMBER = np.linspace(0.01, 2.5, 250)
Z_PK = np.linspace(0.0, 2.5, 40)
ELLS = jnp.asarray(np.geomspace(20.0, 2500.0, 20))


def _tracers_and_params(pert, z):
    nz = np.stack([np.exp(-0.5 * ((z - zc) / 0.15) ** 2) for zc in (0.4, 0.9, 1.5)])
    nz /= np.trapezoid(nz, z, axis=1)[:, None]
    pos = {f"b1_photo_bin{i}": 1.1 + 0.25 * i for i in range(3)}
    for i in range(3):
        pos.update({f"dz_pos_{i + 1}": 0.0, f"width_pos_{i + 1}": 1.0, f"magnification_bias_{i + 1}": 0.5})
    she = {"AIA": 0.6, "CIA": 0.0134, "EtaIA": 1.2, "z0IA": 0.62}
    for i in range(3):
        she.update({f"multiplicative_bias_{i + 1}": 0.01, f"dz_shear_{i + 1}": 0.0, f"width_shear_{i + 1}": 1.0})
    return {
        "G": PositionsTracer(pert, jnp.asarray(nz), z, "per_bin", pos),
        "L": ShearTracer(pert, jnp.asarray(nz), z, she, ia_model="NLA"),
        "K": CMBLensingTracer(pert, z),
    }


def test_traced_background_matches_camb_and_traces():
    bg_camb = CAMBBackground(**REF_COSMO)
    bg_traced = TracedBackground(**REF_COSMO)

    h_camb = np.asarray(bg_camb.hubble_parameter(Z_LIMBER))
    h_traced = np.asarray(bg_traced.hubble_parameter(Z_LIMBER))
    np.testing.assert_allclose(h_traced, h_camb, rtol=1e-5)

    chi_camb = np.asarray(bg_camb.comoving_distance(Z_LIMBER))
    chi_traced = np.asarray(bg_traced.comoving_distance(Z_LIMBER))
    np.testing.assert_allclose(chi_traced, chi_camb, rtol=1e-5)

    # Non-uniform grid goes through Gauss-Legendre directly.
    z_nonuniform = np.array([0.05, 0.2, 0.7, 1.8, 4.0])
    np.testing.assert_allclose(
        np.asarray(bg_traced.comoving_distance(z_nonuniform)),
        np.asarray(bg_camb.comoving_distance(z_nonuniform)),
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        float(bg_traced.comoving_distance(bg_traced.z_star)),
        float(bg_camb.comoving_distance(bg_camb.z_star)),
        rtol=1e-4,
    )
    assert float(bg_traced.Omega_m(0.0)) == pytest.approx(float(bg_camb.Omega_m(0.0)), rel=1e-5)

    # jit, vmap and grad over H0
    def chi_end(h0):
        return TracedBackground(**{**REF_COSMO, "H0": h0}).comoving_distance(Z_LIMBER)[-1]

    vals = np.asarray(jax.jit(jax.vmap(chi_end))(jnp.array([65.0, 67.66, 72.0])))
    assert np.all(np.isfinite(vals)) and np.all(np.diff(vals) < 0)
    g = float(jax.grad(chi_end)(67.66))
    assert np.isfinite(g) and g < 0


@pytest.mark.parametrize("n", [9, 10, 250, 251])
def test_linear_lensing_efficiency_matches_stacked_simpson(n):
    rng = np.random.default_rng(n)
    nz = rng.uniform(size=(3, n))
    chi = np.cumsum(rng.uniform(10.0, 20.0, size=n))
    dense = np.einsum("ik,jk,jk->ij", nz, 1.0 - np.outer(chi, 1.0 / chi), np.asarray(stacked_simpson(n))) * 0.01
    fast = np.asarray(
        jax.jit(lensing_efficiency, static_argnums=2)(jnp.asarray(nz), jnp.asarray(chi), 0.01)
    )
    np.testing.assert_allclose(fast, dense, rtol=0.0, atol=1e-12 * np.abs(dense).max())


def test_traced_perturbations_feedback_matches_cloelib_and_traces():
    bg_camb = CAMBBackground(**REF_COSMO)
    pert_ref = CAMBNonLinearPerturbations(
        bg_camb, None, Z_PK, log10TAGN=7.8, nonlinear_model="mead2020_feedback"
    )
    bg_tr = TracedBackground(**REF_COSMO)
    pert_tr = TracedNonLinearPerturbations(
        bg_tr, None, Z_PK, log10TAGN=7.8, nonlinear_model="mead2020_feedback"
    )

    assert bool(pert_tr.in_box())

    # Out of the training box: refused when concrete (cloelib's check), flagged when traced.
    def in_box(h0):
        bg = TracedBackground(**{**REF_COSMO, "H0": h0})
        return TracedNonLinearPerturbations(
            bg, None, Z_PK, log10TAGN=7.8, nonlinear_model="mead2020_feedback"
        ).in_box()

    with pytest.raises(ValueError):
        in_box(150.0)
    assert not bool(jax.jit(in_box)(150.0))

    k_cmp = pert_tr.k[pert_tr.k < 10.0]
    pk_tr = np.asarray(pert_tr.matter_power_spectrum(pert_tr.z, pert_tr.k))[:, pert_tr.k < 10.0]
    pk_ref = np.asarray(pert_ref.matter_power_spectrum(pert_tr.z, k_cmp))
    np.testing.assert_allclose(pk_tr, pk_ref, rtol=1.5e-2)

    d_tr = np.asarray(pert_tr.growth_factor(Z_LIMBER))
    d_ref = np.asarray(pert_ref.growth_factor(Z_LIMBER, pert_ref.k))[:, 1]
    np.testing.assert_allclose(d_tr, d_ref, rtol=5e-3)

    s8_tr = float(pert_tr.sigma8_0())
    s8_ref = float(pert_ref.sigma8_0())
    assert s8_tr == pytest.approx(s8_ref, rel=5e-3)

    # jit, vmap and grad over log10TAGN
    def eval_s8(lt):
        bg = TracedBackground(**REF_COSMO)
        return TracedNonLinearPerturbations(
            bg, None, Z_PK, log10TAGN=lt, nonlinear_model="mead2020_feedback"
        ).sigma8_0()

    s8s = np.asarray(jax.jit(jax.vmap(eval_s8))(jnp.array([7.5, 7.8, 8.2])))
    assert np.all(np.isfinite(s8s))
    assert np.isfinite(float(jax.grad(eval_s8)(7.8)))


@pytest.mark.parametrize("cosmo,log_t", [(REF_COSMO, 7.8), (SHIFTED_COSMO, 8.1)])
def test_limber_cl_equivalence_traced_vs_cloe_org_feedback(cosmo, log_t):
    """End-to-end 5x2pt Limber C_ell equivalence: TracedBackground + TracedNonLinearPerturbations
    (double and mixed precision) vs cloe-org's CAMBBackground + CAMBNonLinearPerturbations."""
    bg_ref = CAMBBackground(**cosmo)
    pert_ref = CAMBNonLinearPerturbations(
        bg_ref, None, Z_PK, log10TAGN=log_t, nonlinear_model="mead2020_feedback"
    )
    tr_ref = _tracers_and_params(pert_ref, Z_LIMBER)

    bg_tr = TracedBackground(**cosmo)
    for precision, rtol in (("double", 1e-2), ("mixed", 1e-2)):
        pert_tr = TracedNonLinearPerturbations(
            bg_tr,
            None,
            Z_PK,
            log10TAGN=log_t,
            nonlinear_model="mead2020_feedback",
            limber_precision=precision,
        )
        tr_tr = _tracers_and_params(pert_tr, Z_LIMBER)
        for family in ("GG", "GL", "LL", "KG", "KL"):
            a, b = family
            cl_ref = np.asarray(AngularTwoPoint(tr_ref[a], tr_ref[b]).get_Cl_tensor(ELLS, 0, pert_tr.k))
            cl_tr = np.asarray(AngularTwoPoint(tr_tr[a], tr_tr[b]).get_Cl_tensor(ELLS, 0, pert_tr.k))
            scale = np.max(np.abs(cl_ref))
            assert np.max(np.abs(cl_tr - cl_ref)) / scale < rtol, (family, precision)


def test_limber_cl_equivalence_traced_vs_camb_mead2020():
    """Dark-matter-only mead2020: TracedNonLinearPerturbations (feedback network - HMcode response
    + CAMB correction at reference) reproduces CAMBNonLinearPerturbations at reference and off it."""
    ref_dict = dict(
        Omega_c=REF_COSMO["Omega_cdm0"],
        Omega_b=REF_COSMO["Omega_b0"],
        h=REF_COSMO["H0"] / 100.0,
        n_s=REF_COSMO["ns"],
        A_s=REF_COSMO["As"],
    )
    for cosmo, rtol in ((REF_COSMO, 2e-3), (SHIFTED_COSMO, 1e-2)):
        bg_ref = CAMBBackground(**cosmo)
        pert_ref = CAMBNonLinearPerturbations(bg_ref, None, Z_PK, nonlinear_model="mead2020")
        tr_ref = _tracers_and_params(pert_ref, Z_LIMBER)

        bg_tr = TracedBackground(**cosmo)
        pert_tr = TracedNonLinearPerturbations(
            bg_tr,
            None,
            Z_PK,
            nonlinear_model="mead2020",
            correction_reference=ref_dict,
        )
        tr_tr = _tracers_and_params(pert_tr, Z_LIMBER)
        for family in ("GG", "LL", "KL"):
            a, b = family
            cl_ref = np.asarray(AngularTwoPoint(tr_ref[a], tr_ref[b]).get_Cl_tensor(ELLS, 0, pert_tr.k))
            cl_tr = np.asarray(AngularTwoPoint(tr_tr[a], tr_tr[b]).get_Cl_tensor(ELLS, 0, pert_tr.k))
            scale = np.max(np.abs(cl_ref))
            assert np.max(np.abs(cl_tr - cl_ref)) / scale < rtol, family


def test_limber_cl_jit_vmap_grad():
    def cl_ll(as_val, a_ia):
        bg = TracedBackground(**{**REF_COSMO, "As": as_val})
        pert = TracedNonLinearPerturbations(
            bg, None, Z_PK, log10TAGN=7.8, nonlinear_model="mead2020_feedback"
        )
        nz = np.stack([np.exp(-0.5 * ((Z_LIMBER - zc) / 0.15) ** 2) for zc in (0.5, 1.1)])
        nz /= np.trapezoid(nz, Z_LIMBER, axis=1)[:, None]
        she = {
            "AIA": a_ia,
            "CIA": 0.0134,
            "EtaIA": 1.0,
            "z0IA": 0.62,
            "multiplicative_bias_1": 0.0,
            "dz_shear_1": 0.0,
            "width_shear_1": 1.0,
            "multiplicative_bias_2": 0.0,
            "dz_shear_2": 0.0,
            "width_shear_2": 1.0,
        }
        sh = ShearTracer(pert, jnp.asarray(nz), Z_LIMBER, she, ia_model="NLA")
        return AngularTwoPoint(sh, sh).get_Cl_tensor(ELLS, 0, pert.k)

    single = np.asarray(jax.jit(cl_ll)(2.1e-9, 0.5))
    batched = np.asarray(jax.jit(jax.vmap(cl_ll))(jnp.array([2.0e-9, 2.1e-9]), jnp.array([0.4, 0.5])))
    np.testing.assert_allclose(batched[1], single, rtol=1e-6)
    grad_as, grad_aia = jax.grad(lambda a, b: jnp.sum(cl_ll(a, b)), argnums=(0, 1))(2.1e-9, 0.5)
    assert np.isfinite(float(grad_as)) and float(grad_as) > 0
    assert np.isfinite(float(grad_aia))


def test_out_of_box_all_faces_flagged_and_concrete_nonfinite_rejected():
    """Every face of CP_EMULATOR_BOUNDS sets in_box() == False under jit, and NaN/Inf fails
    concrete check_emulator_bounds."""
    from cloelib.cosmology.cosmopower_jax_cosmology import (
        CP_EMULATOR_BOUNDS,
        check_emulator_bounds,
    )

    with pytest.raises(ValueError):
        check_emulator_bounds({"H0": np.nan})
    with pytest.raises(ValueError):
        check_emulator_bounds({"H0": np.inf})

    def eval_in_box(ombh2, omch2, h0, ns, ln_as, mnu, log_t):
        h = h0 / 100.0
        bg = TracedBackground(
            H0=h0,
            Omega_b0=ombh2 / h**2,
            Omega_cdm0=omch2 / h**2,
            Omega_k0=0.0,
            As=1e-10 * jnp.exp(ln_as),
            ns=ns,
            mnu=mnu,
            w0=-1.0,
            wa=0.0,
            gamma_MG=0.545,
            N_mnu=1,
        )
        return TracedNonLinearPerturbations(
            bg, None, Z_PK, log10TAGN=log_t, nonlinear_model="mead2020_feedback"
        ).in_box()

    jit_in_box = jax.jit(eval_in_box, static_argnums=(5,))
    base = [0.0224, 0.12, 67.66, 0.9665, 3.047, 0.06, 7.8]
    assert bool(jit_in_box(*base))
    keys = ["ombh2", "omch2", "H0", "ns", "lnAs", "mnu", "logT_AGN"]
    for idx, key in enumerate(keys):
        lo, hi = CP_EMULATOR_BOUNDS[key]
        span = hi - lo
        for val in (lo - 1e-3 * span, hi + 1e-3 * span):
            args = list(base)
            args[idx] = float(val)
            if key == "mnu":
                if val <= 0.0:
                    continue
                try:
                    assert not bool(jit_in_box(*args)), f"in_box() missed {key}={val}"
                except ValueError:
                    pass
            else:
                assert not bool(jit_in_box(*args)), f"in_box() missed {key}={val} (bounds {lo}..{hi})"
