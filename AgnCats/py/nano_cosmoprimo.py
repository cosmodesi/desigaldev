"""
nano_cosmoprimo.py
Author: Benjamin Floyd

This contains a stripped down version of the TabulatedDESI class originally from DESI's cosmoprimo library.
This version is minimally sufficient to allow for converting little-h quantities between the FastSpec/FastPhot
cosmology (with H0 = 100 km/s/Mpc) to a cosmology using standard Astropy cosmology classes.
"""
from importlib import resources

import numpy as np
from astropy.cosmology import FlatLambdaCDM
from astropy.table import Table
from numpy.typing import ArrayLike, NDArray


class FastTabulatedDESI:
    """Tabulated DESI fiducial cosmology for fast redshift interpolation.

    Loads tabulated :math:`E(z)` and comoving radial distance as a function of redshift and performs linear
    interpolation. The cosmology parameters are defined by the AbacusSummit baseline (Planck 2018 ΛCDM).

    This specific implementation of the cosmology is based on the version used by FastSpecFit which sets the Hubble
    constant to :math:`H_0` = 100 km/s/Mpc.

    Attributes:
        file: Path to the tabulated cosmology file.
        H0: Hubble constant in km/s/Mpc.
        h: Dimensionless Hubble parameter.

    Notes:
        Redshift interpolation range is [0, 100]. Cosmology defined by AbacusSummit_; tabulated file generated with
        CosmoPrimo_.

    .. _AbacusSummit: https://github.com/abacusorg/AbacusSummit
    .. _CosmoPrimo: https://github.com/adematti/cosmoprimo
    """

    def __init__(self):
        cosmo_filepath = resources.files('AgnCats.py.resources').joinpath('desi_fiducial_cosmology.dat')
        self.file = cosmo_filepath

        with cosmo_filepath.open('rb') as cosmofile:
            self._z, self._efunc, self._comoving_radial_distance = np.loadtxt(cosmofile, comments='#', unpack=True)

        self.H0 = 100.
        self.h = self.H0 / 100

    def __repr__(self) -> str:
        return f"TabulatedDESI(H0 = {self.H0} km/s/Mpc, file = {self.file})"

    def efunc(self, z: float | ArrayLike) -> float | NDArray[np.float64]:
        r"""Dimensionless Hubble Parameter :math:`E(z) = H(z) / H_0`.

        Args:
            z: Redshift

        Returns:
            Dimensionless Hubble parameter at the given redshift(s).
        """

        z  = np.asarray(z)

        # Check that evaluation redshift is within interpolation bounds
        mask = (z < self._z[0]) | (z > self._z[-1])

        if mask.any():
            raise ValueError(f'Input {z = } outside of tabulated range [0, 100].')

        return np.interp(z, self._z, self._efunc, left=None, right=None)

    def comoving_radial_distance(self, z: float | ArrayLike) -> float | NDArray[np.float64]:
        r"""Comoving radial distance.

        Args:
            z: Redshift

        Returns:
            Comoving radial distance in :math:`\mathrm{Mpc} / h`.
        """

        z = np.asarray(z)

        # Check that evaluation redshift is within interpolation bounds
        mask = (z < self._z[0]) | (z > self._z[-1])

        if mask.any():
            raise ValueError(f'Input {z = } outside of tabulated range [0, 100].')

        return np.interp(z, self._z, self._comoving_radial_distance, left=None, right=None)

    def luminosity_distance(self, z: float | NDArray | Table) -> float | NDArray[np.float64]:
        r"""Luminosity distance

        Args:
            z: Redshift

        Returns:
            Luminosity distance in :math:`\mathrm{Mpc} / h`.
        """

        return self.comoving_radial_distance(z) * (1 + z)


# To represent the fiducial cosmology we use a standard Astropy Cosmology instance with parameters that match the
# official CLASS-based cosmology class This implementation maintains agreement for luminosity distances to within 1e-5
# for redshifts in [0, 1100].
# DESI fiducial = AbacusSummit c000 = Planck 2018 plikHM TTTEEE+lowl+lowE+lensing mean
_desi_fid_h, _desi_fid_omega_b, _desi_fid_omega_cdm = 0.6736, 0.02237, 0.1200
DesiFiducial = FlatLambdaCDM(
    H0=100 * _desi_fid_h,                                               # 67.36 km/s/Mpc
    Om0=(_desi_fid_omega_b + _desi_fid_omega_cdm) / _desi_fid_h ** 2,   # 0.31377: CDM + baryons only, NOT including neutrinos
    Ob0=_desi_fid_omega_b / _desi_fid_h ** 2,
    Tcmb0=2.7255,                                                       # required, otherwise Astropy drops radiation and neutrinos
    Neff=3.046,                                                         # total N_eff
    m_nu=[0.06, 0., 0.],                                                # one 0.06 eV massive species + two massless
    name='DESI Fiducial'
)