"""Flat LCDM background and a CosmoPower-JAX P(k) table for a compiled, vectorised likelihood.

cloelib's CosmoPower-JAX classes (:mod:`cloelib.cosmology.cosmopower_jax_cosmology`) trace
under ``jax.jit``. This module adds what a Limber likelihood compiled as
``jax.jit(jax.vmap(loglike))`` needs on top of them: a background with radiation and a
massive neutrino, a P(k) table on which the Limber gather is arithmetic, and the
dark-matter-only HMcode-2020 that no emulator covers. Everything that does not depend on the
sampled cosmology (the CAMB density tables, the k and z maps, the dark-matter-only correction)
is built once per configuration and cached.

:class:`TracedBackground`: flat LCDM (w0 = -1, wa = 0) with photons, massless neutrinos and
one massive neutrino species of fixed mass. The radiation and massive-neutrino densities
depend only on T_CMB, N_eff and m_nu, so they are taken once from CAMB
(``get_background_densities``); H(z) is then closed form and chi(z) a 64-node Gauss-Legendre
quadrature in ln(1 + z) (on a uniform grid: to its first node, then by the quadratic through
neighbouring nodes over each interval); the CMB source is at z* = 1089. Omega_m includes the
massive neutrinos, as CAMB's.

:class:`TracedNonLinearPerturbations`: ln P(k, z) on a fixed table, ``z`` = the requested
redshifts by ``k`` = ``N_K`` wavenumbers uniform in ln k on ``K_RANGE``:

- ``nonlinear_model="mead2020_feedback"``: ``CosmoPowerJAXLCDMPerturbations.NonLinear``
  (HMcode-2020 + feedback) read on the table: its network up to z = 5, its logk2 and
  power-law extensions beyond, linear in k and z between its nodes. The networks are
  evaluated in float32, their weights' precision;
- ``nonlinear_model="mead2020"`` (dark matter only): the same at log T_AGN = 7.8 less
  HMcode-2020's feedback response ln S(k, z) (:mod:`cloelib.cosmology.hmcode2020_feedback_jax`,
  from ``CosmoPowerJAXLCDMPerturbations.Linear``'s total and cold spectra at z = 0), plus
  ln[P_CAMB / P] tabulated once from CAMB's mead2020 at ``correction_reference``; away from
  that cosmology this approximates CAMB.

The growth factor (the NLA amplitude's D) is the emulator class's sqrt[P(z, k_1)/P(0, k_1)] at
its second mode k_1, and sigma8 its ``sigma8_0`` (under mead2020, the linear sector's, at
log T_AGN = 7.6).

:meth:`TracedNonLinearPerturbations.limber_matter_power_spectrum` gathers P at the Limber
wavenumbers of :class:`~cloelib.summary_statistics.angular_two_point.AngularTwoPoint` from ln P
itself: a fixed not-a-knot cubic spline in z onto the Limber redshifts, then four-point
Lagrange in ln k with the interval found arithmetically; beyond the table ln P continues
linearly in ln k with the edge slope. It replaces the 2-D Akima search of ``Pkl_interp``,
which is most of a Limber evaluation's cost.
"""

import copy
from functools import lru_cache

import numpy as np
import jax
import jax.numpy as jnp

from cloelib.auxiliary.units import SPEED_OF_LIGHT
from cloelib.cosmology.cosmopower_jax_cosmology import (
    CP_EMULATOR_BOUNDS,
    CosmoPowerJAXLCDMPerturbations,
)

jax.config.update("jax_enable_x64", True)

C_KMS = SPEED_OF_LIGHT / 1000.0
#: Wavenumbers of the P(k) table (Mpc^-1), uniform in ln k.
K_RANGE = (1e-4, 50.0)
N_K = 400
#: The log T_AGN of the dark-matter-only model's emulator rows.
MEAD2020_LOG_T_AGN = 7.8
#: The feedback response's k nodes (uniform in ln k from RESPONSE_K_MIN to the emulator's top
#: mode), halo masses, and the top of its linear-spectrum grid (Mpc^-1).
RESPONSE_K_MIN = 0.01
RESPONSE_N_K = 32
RESPONSE_N_MASS = 48
RESPONSE_K_LINEAR_MAX = 1e4
#: The CMB source redshift of the CMB-lensing kernel.
Z_STAR = 1089.0
#: Gauss-Legendre nodes of chi(z) in ln(1 + z).
N_CHI = 64
#: The massive-neutrino density table: uniform in ln a on [LN_A_MIN, 0].
LN_A_MIN = -9.0
N_LN_A = 4097


# --------------------------------------------------------------------------- #
# numerics on fixed nodes
# --------------------------------------------------------------------------- #
def spline_matrix(x_nodes, x_eval):
    """Matrix of SciPy's not-a-knot cubic spline through ``x_nodes``, evaluated at ``x_eval``."""
    from scipy.interpolate import CubicSpline
    spline = CubicSpline(np.asarray(x_nodes, float), np.eye(len(x_nodes)), axis=0)
    return np.asarray(spline(np.asarray(x_eval, float)))


def lagrange4(table, x):
    """Four-point Lagrange interpolation of ``table`` (..., n) on unit-spaced nodes at
    fractional index ``x`` (..., m), interval held inside the table."""
    n = table.shape[-1]
    i = jnp.clip(jnp.floor(x).astype(int), 1, n - 3)
    t = x - i
    if table.ndim == 1:
        take = lambda j: table[i + j]
    else:
        take = lambda j: jnp.take_along_axis(table, i + j, axis=-1)
    return (-t * (t - 1) * (t - 2) / 6 * take(-1) + (t + 1) * (t - 1) * (t - 2) / 2 * take(0)
            - (t + 1) * t * (t - 2) / 2 * take(1) + (t + 1) * t * (t - 1) / 6 * take(2))


# --------------------------------------------------------------------------- #
# background
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=None)
def density_tables(mnu, n_mnu):
    """(omega_r today, a^4 omega_nu(a) on the ln a table) from CAMB, omega in units of
    (100 km/s/Mpc)^2 / (8 pi G / 3): the radiation (photons, massless neutrinos) scales as
    a^-4; the massive neutrinos are tabulated."""
    from cloelib.cosmology.camb_cosmology import CAMBBackground
    background = CAMBBackground(H0=70.0, Omega_b0=0.05, Omega_cdm0=0.25, Omega_k0=0.0, As=2e-9,
                                ns=0.96, mnu=mnu, w0=-1.0, wa=0.0, gamma_MG=0.545, N_mnu=n_mnu)
    a = np.exp(np.linspace(LN_A_MIN, 0.0, N_LN_A))
    d = background.results.get_background_densities(a, vars=["photon", "neutrino", "nu"])
    scale = 3.0 * (100.0 / C_KMS) ** 2
    radiation = np.asarray(d["photon"] + d["neutrino"]) / scale
    return float(radiation[-1]), np.asarray(d["nu"]) / scale


class TracedBackground:
    """Flat LCDM background, traceable (see the module docstring). The constructor takes
    :class:`cloelib.cosmology.cosmology.Background`'s arguments; ``Omega_k0``, ``w0``, ``wa``,
    ``mnu`` and ``N_mnu`` must be concrete, the rest may be traced."""

    def __init__(self, H0, Omega_b0, Omega_cdm0, Omega_k0, As, ns, mnu, w0, wa, gamma_MG,
                 N_mnu, N_ur=None, alpha_s=0.0, **kwargs):
        if Omega_k0 != 0 or w0 != -1 or wa != 0 or alpha_s != 0:
            raise ValueError("TracedBackground is flat LCDM without running")
        if N_mnu not in (0, 1):
            raise ValueError("TracedBackground has at most one massive neutrino species")
        self.H0, self.h = H0, H0 / 100.0
        self.Omega_b0, self.Omega_cdm0, self.Omega_k0 = Omega_b0, Omega_cdm0, 0.0
        self.As, self.ns, self.alpha_s = As, ns, 0.0
        self.mnu, self.N_mnu = float(mnu) if N_mnu else 0.0, int(N_mnu)
        self.w0, self.wa, self.gamma_MG = -1.0, 0.0, gamma_MG
        self._omega_r, nu_table = density_tables(self.mnu, self.N_mnu)
        self._nu_table = jnp.asarray(nu_table)
        h2 = self.h ** 2
        self._omega_cb = (Omega_b0 + Omega_cdm0) * h2
        self._omega_nu0 = float(nu_table[-1])
        self.Omega_nu0 = self._omega_nu0 / h2
        self._omega_l = h2 - self._omega_cb - self._omega_r - self._omega_nu0
        self.Omega_m0 = (self._omega_cb + self._omega_nu0) / h2
        self.z_star = Z_STAR
        self._memo = {}

    def _omega_nu(self, a):
        x = (jnp.log(a) - LN_A_MIN) / ((0.0 - LN_A_MIN) / (N_LN_A - 1))
        return lagrange4(self._nu_table, x) / a ** 4

    def dimensionless_hubble(self, a):
        return jnp.sqrt(self._omega_cb / a ** 3 + self._omega_r / a ** 4 + self._omega_nu(a)
                        + self._omega_l) / self.h

    def _once(self, name, zs, compute):
        """``compute(zs)``, kept per (quantity, redshifts) for this background: the tracers and
        every Limber pair ask for the same grids many times in one evaluation."""
        try:
            key = (name, np.shape(zs), np.asarray(zs, float).tobytes())
        except Exception:  # traced redshifts
            return compute(zs)
        if key not in self._memo:
            self._memo[key] = compute(zs)
        return self._memo[key]

    def hubble_parameter(self, zs, units="km/s/Mpc"):
        hz = self._once("H", zs, lambda z: self.H0 * self.dimensionless_hubble(
            1.0 / (1.0 + jnp.asarray(z, float))))
        return hz if units == "km/s/Mpc" else hz / C_KMS

    def comoving_distance(self, zs):
        """chi(z) in Mpc, 64-node Gauss-Legendre in ln(1 + z), for any shape of ``zs``."""
        return self._once("chi", zs, self._comoving_distance)

    def _comoving_distance(self, zs):
        z = np.asarray(zs, float) if not isinstance(zs, jax.core.Tracer) else None
        if z is not None and z.ndim == 1 and len(z) > 2 and z[0] > 0:
            step = np.diff(z)
            if np.allclose(step, step[0], rtol=1e-10, atol=0):
                # A uniform grid: Gauss-Legendre to its first node, then each interval by the
                # quadratic through three neighbouring nodes.
                f = 1.0 / self.dimensionless_hubble(1.0 / (1.0 + z))
                h = step[0]
                first = h / 12.0 * (5.0 * f[:1] + 8.0 * f[1:2] - f[2:3])
                rest = h / 12.0 * (-f[:-2] + 8.0 * f[1:-1] + 5.0 * f[2:])
                cum = jnp.concatenate([jnp.zeros(1), jnp.cumsum(jnp.concatenate([first, rest]))])
                return self._gauss_legendre_distance(z[:1])[0] + C_KMS / self.H0 * cum
        return self._gauss_legendre_distance(zs)

    def _gauss_legendre_distance(self, zs):
        x, w = np.polynomial.legendre.leggauss(N_CHI)
        top = jnp.log1p(jnp.asarray(zs, float))[..., None]
        u = 0.5 * top * (x + 1.0)
        a = jnp.exp(-u)
        return C_KMS / self.H0 * 0.5 * top[..., 0] * jnp.sum(
            w / (a * self.dimensionless_hubble(a)), axis=-1)

    def Omega_m(self, zs):
        a = 1.0 / (1.0 + jnp.asarray(zs, float))
        om = self._omega_cb / a ** 3 + self._omega_nu(a)
        return om / (self.h * self.dimensionless_hubble(a)) ** 2


class TracedLinearPerturbations:
    """Placeholder linear sector: :class:`TracedNonLinearPerturbations` needs none, and nothing
    of the NLA photometric likelihoods reads it."""

    def __init__(self, background, redshifts, **kwargs):
        self.background, self.z = background, np.asarray(redshifts, float)

    def matter_power_spectrum(self, zs, ks):
        raise NotImplementedError("TracedLinearPerturbations holds no linear P(k)")


# --------------------------------------------------------------------------- #
# P(k)
# --------------------------------------------------------------------------- #
def _single(background):
    """``background`` with the emulator's inputs in float32, the precision of the networks'
    weights: a forward pass on float64 inputs runs in float64 and takes about twice as long."""
    single = copy.copy(background)
    for name in ("H0", "h", "Omega_b0", "Omega_cdm0", "As", "ns", "mnu"):
        setattr(single, name, jnp.asarray(getattr(background, name), jnp.float32))
    return single


def _emulator(background, redshifts, log_t):
    """cloelib's CosmoPower-JAX HMcode-2020 + feedback P(k) on ``redshifts``, its networks
    evaluated in float32."""
    return CosmoPowerJAXLCDMPerturbations.NonLinear(
        _single(background), None, np.asarray(redshifts, np.float32),
        jnp.asarray(log_t, jnp.float32))


def _linear(background):
    """cloelib's CosmoPower-JAX linear P(k) (total and cold), read at z = 0 (built on two
    redshifts: the class needs at least two), its networks evaluated in float32."""
    return CosmoPowerJAXLCDMPerturbations.Linear(_single(background),
                                                 np.array([0.0, 1.0], np.float32))


def _linear_weights(nodes, x):
    """(i, t) with f(x) = (1 - t) f[i] + t f[i + 1], linear between ``nodes`` and held at
    their ends."""
    nodes = np.asarray(nodes, float)
    i = np.clip(np.searchsorted(nodes, x, side="right") - 1, 0, len(nodes) - 2)
    return i, np.clip((x - nodes[i]) / (nodes[i + 1] - nodes[i]), 0.0, 1.0)


def sigma8(background, log10TAGN=None, nonlinear_model="mead2020_feedback"):
    """sigma8 at z = 0 of :class:`TracedNonLinearPerturbations` at ``background``, without
    its P(k) table: the emulator class's sigma8/fsigma8 network alone, on two redshifts
    (under mead2020 the linear sector's, at log T_AGN = 7.6)."""
    if nonlinear_model == "mead2020":
        return _linear(background).sigma8_0()
    log_t = MEAD2020_LOG_T_AGN if log10TAGN is None else log10TAGN
    return _emulator(background, np.array([0.0, 1.0]), log_t).sigma8_0()


class _Table:
    """What a P(k) table needs that does not depend on the sampled cosmology: its nodes and,
    under mead2020, the feedback response's maps and the CAMB correction."""

    def __init__(self, redshifts, background_class, mnu, nonlinear_model, reference):
        self.z = np.asarray(redshifts, float)
        self.k = np.exp(np.linspace(np.log(K_RANGE[0]), np.log(K_RANGE[1]), N_K))
        self.feedback = {"mead2020_feedback": True, "mead2020": False}[nonlinear_model]
        self.ln_correction = 0.0
        if not self.feedback:
            reference = dict(reference)
            h = reference["h"]
            ref = background_class(H0=100.0 * h, Omega_b0=reference["Omega_b"],
                                   Omega_cdm0=reference["Omega_c"], Omega_k0=0.0,
                                   As=reference["A_s"], ns=reference["n_s"], mnu=mnu, w0=-1.0,
                                   wa=0.0, gamma_MG=0.545, N_mnu=int(mnu > 0))
            linear = _linear(ref)
            self._build_response(linear.k_emu)
            model = np.asarray(self.lnp_table(ref, _emulator(ref, self.z, MEAD2020_LOG_T_AGN), linear))
            self.ln_correction = np.log(self.camb_rows(reference, mnu)) - model

    def camb_rows(self, reference, mnu):
        """CAMB's mead2020 P on (z, k) at the reference cosmology, through cloelib; kept in the
        temporary directory, so the processes of one machine run CAMB once."""
        import hashlib
        import os
        import tempfile
        key = hashlib.sha1(repr((self.z.tolist(), self.k.tolist(), mnu,
                                 sorted(reference.items()))).encode()).hexdigest()
        path = os.path.join(tempfile.gettempdir(), f"cloelib-mead2020-table-{key}.npy")
        if os.path.exists(path):
            return np.load(path)
        from cloelib.cosmology.camb_cosmology import CAMBBackground, CAMBNonLinearPerturbations
        background = CAMBBackground(H0=100 * reference["h"], Omega_b0=reference["Omega_b"],
                                    Omega_cdm0=reference["Omega_c"], Omega_k0=0.0,
                                    As=reference["A_s"], ns=reference["n_s"], mnu=mnu, w0=-1.0,
                                    wa=0.0, gamma_MG=0.545, N_mnu=int(mnu > 0))
        state = CAMBNonLinearPerturbations(background, None, self.z, nonlinear_model="mead2020")
        rows = np.asarray(state.matter_power_spectrum(self.z, self.k))
        partial = f"{path}.{os.getpid()}.npy"
        np.save(partial, rows)
        os.replace(partial, path)
        return rows

    def _build_response(self, k_emu):
        from cloelib.cosmology.hmcode2020_feedback_jax import FeedbackResponse
        self.k_emu = k_emu
        lnk = np.log(k_emu)
        lnk_linear = np.arange(np.log(1e-5), np.log(RESPONSE_K_LINEAR_MAX), 0.01)
        inside = lnk_linear <= lnk[-1]
        linear_map = np.zeros((len(lnk_linear), len(lnk)))
        linear_map[inside] = spline_matrix(lnk, lnk_linear[inside])
        t = (lnk_linear[~inside] - lnk[-1]) / (lnk[-1] - lnk[-2])
        linear_map[~inside, -1] = 1.0 + t
        linear_map[~inside, -2] = -t
        self.linear_map = linear_map
        lnk_r = np.linspace(np.log(RESPONSE_K_MIN), lnk[-1], RESPONSE_N_K)
        self.response = FeedbackResponse(self.z, np.exp(lnk_r), lnk_linear, n_mass=RESPONSE_N_MASS)
        lnq = np.log(self.k)
        above = lnq >= lnk_r[0]
        self.response_k = np.zeros((len(self.k), RESPONSE_N_K))
        self.response_k[above] = spline_matrix(lnk_r, np.minimum(lnq[above], lnk_r[-1]))

    def ln_response(self, background, linear):
        """ln S of HMcode-2020 at log T_AGN = 7.8 on (z, k), from the linear total and cold
        spectra at z = 0 on the emulator's modes."""
        tot, cb = (jnp.log(p(0.0, self.k_emu)[0]) @ self.linear_map.T
                   for p in (linear.matter_power_spectrum, linear.matter_power_spectrum_cb))
        h = background.h
        ln_s = self.response.ln_response(tot, cb, background.Omega_cdm0, background.Omega_b0,
                                         background.Omega_nu0, h, MEAD2020_LOG_T_AGN)
        return ln_s @ self.response_k.T

    def lnp_table(self, background, emulator, linear=None):
        """ln P on (z, k): the emulator's P on its own (z, k) nodes read on the table, linear
        in k and z between them as its ``matter_power_spectrum`` is, by constant weights; less the feedback response under mead2020 (``linear``: the linear sector at
        z = 0), plus the CAMB correction."""
        p = jnp.asarray(emulator.Pk, float)
        i, t = _linear_weights(emulator.k, self.k)
        p = (1.0 - t) * p[:, i] + t * p[:, i + 1]
        if p.shape[0] != len(self.z) or not np.allclose(emulator.z, self.z, rtol=1e-6, atol=0):
            i, t = _linear_weights(emulator.z, self.z)
            p = (1.0 - t)[:, None] * p[i] + t[:, None] * p[i + 1]
        lnp = jnp.log(p)
        if self.feedback:
            return lnp
        return lnp - self.ln_response(background, linear) + self.ln_correction


@lru_cache(maxsize=None)
def _table(redshifts, background_class, mnu, nonlinear_model, reference):
    # Concrete, also when first asked for while a likelihood is being traced.
    with jax.ensure_compile_time_eval():
        return _Table(np.frombuffer(redshifts), background_class, mnu, nonlinear_model, reference)


@lru_cache(maxsize=None)
def _limber_maps(z_table, z_limber):
    """The spline from the table's redshifts onto the Limber redshifts (None when equal)."""
    zt, zl = np.frombuffer(z_table), np.frombuffer(z_limber)
    if zt.shape == zl.shape and np.array_equal(zt, zl):
        return None
    with jax.ensure_compile_time_eval():
        return jnp.asarray(spline_matrix(zt, zl))


class TracedNonLinearPerturbations:
    """Nonlinear P(k, z) from CosmoPower-JAX on a uniform-ln-k table, traceable (see the module
    docstring). The growth factor is held at its value at the table's top redshift above it, so
    the table should reach the top of the Limber grid; inside ``jax.jit`` the emulator runs
    unclamped outside its training box (:meth:`in_box` says when).

    Args:
        background: a flat LCDM background with at most one massive neutrino species, scalar
            ``mnu`` and ``Omega_nu0`` (:class:`TracedBackground`).
        linearperturbations: unused (kept for the interface).
        redshifts: the table's redshifts (concrete).
        log10TAGN: log10 T_AGN/K of the feedback model (default 7.8).
        nonlinear_model: ``"mead2020_feedback"`` (default) or ``"mead2020"``.
        correction_reference: under mead2020, the cosmology (``Omega_c, Omega_b, h, n_s, A_s``)
            at which ln[P_CAMB / P] is tabulated.
        limber_precision: ``"mixed"`` gathers the Limber P in float32 and sets
            :attr:`limber_dtype`, with which cloelib's Limber sums run in float32 too;
            ``"double"`` (default) keeps both in float64.
    """

    limber_dtype = None

    def __init__(self, background, linearperturbations, redshifts, log10TAGN=None,
                 nonlinear_model="mead2020_feedback", correction_reference=None,
                 limber_precision="double", **kwargs):
        self.background = background
        self.linearperturbations = linearperturbations
        self.limber_dtype = {"double": None, "mixed": jnp.float32}[limber_precision]
        reference, mnu = None, None
        if nonlinear_model == "mead2020":
            if correction_reference is None:
                raise ValueError("nonlinear_model='mead2020' needs a correction_reference")
            if log10TAGN is not None:
                raise ValueError("log10TAGN is not a parameter of mead2020")
            reference = tuple(sorted((k, float(v)) for k, v in correction_reference.items()))
            # The correction's neutrino mass: the background's, which must be concrete.
            mnu = float(np.sum(np.asarray(background.mnu))) if background.N_mnu else 0.0
        table = _table(np.asarray(redshifts, float).tobytes(), type(background), mnu,
                       nonlinear_model, reference)
        self.z, self.k = table.z, table.k
        self.log_t = MEAD2020_LOG_T_AGN if log10TAGN is None else log10TAGN
        # The growth factor and sigma8 are the emulator class's own; under mead2020 the
        # emulator rows are log T_AGN = 7.8's and sigma8 is the linear sector's (7.6).
        self._emulator = _emulator(background, self.z, self.log_t)
        linear = None if table.feedback else _linear(background)
        self.lnp = table.lnp_table(background, self._emulator, linear)
        self.nonlinear_model = nonlinear_model

    def _on_table(self, zs, ks):
        if np.shape(zs) != np.shape(self.z) or np.shape(ks) != np.shape(self.k):
            raise ValueError("TracedNonLinearPerturbations is evaluated on its table only")

    def log_matter_power_spectrum(self, zs, ks):
        self._on_table(zs, ks)
        return self.lnp

    def matter_power_spectrum(self, zs, ks):
        return jnp.exp(self.log_matter_power_spectrum(zs, ks))

    def limber_matter_power_spectrum(self, k_lz, z_l):
        """P(k_lz, z_l), shape ``(n_ell, len(z_l))``: see the module docstring."""
        lnp = self.lnp if self.limber_dtype is None else self.lnp.astype(self.limber_dtype)
        spline = _limber_maps(self.z.tobytes(), np.asarray(z_l, float).tobytes())
        if spline is not None:
            lnp = spline.astype(lnp.dtype) @ lnp
        lnk_u = np.log(self.k)
        dlnk = float((lnk_u[-1] - lnk_u[0]) / (len(lnk_u) - 1))
        lnk = jnp.log(k_lz).T
        x = (jnp.clip(lnk, lnk_u[0], lnk_u[-1]) - lnk_u[0]) / dlnk
        i = jnp.clip(jnp.floor(x), 1, len(lnk_u) - 3)
        x = i + (x - i).astype(lnp.dtype)  # the interval in float64, the weights in lnp's
        lnk = lnk.astype(lnp.dtype)
        value = lagrange4(lnp, x)
        hi = (lnp[:, -1] - lnp[:, -2])[:, None] / dlnk * jnp.maximum(lnk - float(lnk_u[-1]), 0.0)
        lo = (lnp[:, 1] - lnp[:, 0])[:, None] / dlnk * jnp.minimum(lnk - float(lnk_u[0]), 0.0)
        return jnp.exp(value + hi + lo).T

    def growth_factor(self, zs, ks=None):
        """D(z), scale independent: the emulator class's sqrt[P(z, k_1)/P(0, k_1)] at its second
        mode k_1."""
        d = self._emulator.growth_factor(zs, self._emulator.k_emu[1:2])[:, 0]
        return d.reshape(jnp.shape(zs))

    def sigma8_0(self):
        """sigma8 at z = 0 from the emulator class's sigma8/fsigma8 network (:func:`sigma8`)."""
        return sigma8(self.background, self.log_t, self.nonlinear_model)

    def in_box(self):
        """True when the cosmology lies inside the emulator's training box."""
        bg = self.background
        h = bg.h
        values = {"ombh2": bg.Omega_b0 * h ** 2, "omch2": bg.Omega_cdm0 * h ** 2, "H0": bg.H0,
                  "ns": bg.ns, "lnAs": jnp.log(1e10 * bg.As), "logT_AGN": self.log_t}
        if bg.N_mnu:
            values["mnu"] = jnp.sum(jnp.asarray(bg.mnu))
        ok = jnp.array(True)
        for name, value in values.items():
            lo, hi = CP_EMULATOR_BOUNDS[name]
            ok = ok & (value >= lo) & (value <= hi)
        return ok
