"""
util.py
Author: Benjamin Floyd

This library collects miscellaneous utility functions that are useful for DESI AGN/Galaxy Classification VAC.
"""
from pathlib import Path

import fitsio
import numpy as np
from astropy.cosmology import FlatLambdaCDM, Cosmology
from astropy.table import Table, hstack, vstack
from astropy.units import Quantity
from numpy.typing import NDArray

from AgnCats.py.nano_cosmoprimo import FastTabulatedDESI


def plot_nii_bpt_lines(x_axes: NDArray[float]) -> tuple[NDArray[float], NDArray[float], NDArray[float]]:
    r"""This function draws the lines for the BPT regions in the [NII] BPT plot

    BPT regions are defined as:
        [Kew01]_ Kewley et al. (2001): Starburst vs AGN classification.
            ``kew01_nii``:
            :math:`\log_10(flux_{[OIII]_\lambda5006} / flux_{H\beta}) =
            \frac{0.61}{\log_10(flux_{[NII]_\lambda6583} / flux_{H\alpha}) - 0.47} + 1.19`

        [Ka03]_ Kauffmann et al. (2003): Starburst vs composite classification.
            ``ka03``:
            :math:`\log_10(flux_{[OIII]_\lambda5006} / flux_{H\beta}) =
            \frac{0.61}{\log_10(flux_{[NII]_\lambda6583} / flux_{H\alpha}) - 0.05} + 1.3`

        [Scha07]_ Schawinski et al. (2007): Seyferts vs LINERs
            ``scha07``:
            :math:`\log_10(flux_{[OIII]_\lambda5006} / flux_{H\beta}) =
            1.05 * \log_10(flux_{[NII]_\lambda6583} / flux_{H\alpha}) + 0.45`

    Other BPT regions not implemented here:
        [Law21]_ Law et al. 2021: Proposed revised lines based on MaNGA observation (not implemented because similar
        to [Ka03]_):
            :math:`\log_10(flux_{[OIII]_\lambda5006} / flux_{H\beta}) =
            \frac{0.438}{\log_10(flux_{[NII]_\lambda6583} / flux_{H\alpha}) + 0.023} + 1.222`

        Law et al. define an extra "intermediate" region (not yet implemented)

    Args:
        x_axes: Array over range of values to plot. Should correspond to the :math:`\log_10([NII] / H\alpha) line flux
            ratio.

    Returns:
        Tuple of three arrays ``kew01_nii``, ``ka03``, ``scha07`` corresponding to the Kewley+01, Kauffmann+03, and
        Schawinski+07 selection lines respectively.

    .. [Law21] 2021ApJ...915...35L
    .. [Ka03]  2003MNRAS.346.1055K
    .. [Kew01] 2001ApJ...556..121K
    .. [Scha07] 2007MNRAS.382.1415S
    """

    kew01_nii = 0.61 / (x_axes - 0.47) + 1.19
    kew01_nii[x_axes >= 0.47] = np.nan

    ka03 = 0.61 / (x_axes - 0.05) + 1.3
    ka03[x_axes >= 0.05] = np.nan

    scha07 = 1.05 * x_axes + 0.45
    scha07[scha07 < kew01_nii] = np.nan

    return kew01_nii, ka03, scha07


def decode_bitmask(maskbit_num: int) -> NDArray[int]:
    """Simple utility function that when given a maskbit number, will decode the combined binary mask to the individual
    factors.

    Note:
        This function's utility is limited and users should just use the ``desiutil.bitmask.BitMask`` method ``names()``
        which provides a list of bit labels corresponding to the component bits contained in the input bit value.

    Args:
        maskbit_num:
            The combined binary number that encodes many mask bits.

    Returns:
        An array of the component bit values found in the total bit.
    """
    powers = []
    i = 1
    while i <= maskbit_num:
        if i & maskbit_num:  # Checks to see if ``i`` is "in" num
            powers.append(i)
        i <<= 1  # Left bitwise shift. Essentially iterate the binary number up by one bit. 1 -> 2 -> 4 -> ...
    return np.array(powers)


def read_catalogs(catalog_dir: Path | str, ext1_cols: list[str], ext2_cols: list[str]) -> Table:
    """
    Function to read in specified columns in all survey-program catalogs in a directory, merge them into a single table
    and return the table to work with. Note, this only returns the catalog in memory, it does not write out any files.

    Args:
        catalog_dir:
            Path to directory holding all survey-program catalogs.
        ext1_cols:
            List of column names to include from the ``AGNCAT`` extension in the catalog.
        ext2_cols:
            List of column names to include from the ``AUXDATA`` extension in the catalog.

    Returns:
        A stacked table of all specified columns across all rows of the survey-program catalogs.
    """

    # Ensure directory is a Path object
    catalog_dir = Path(catalog_dir)

    # Iterate through all survey-program catalogs and merge them into a single table
    agngal = []
    for fname in catalog_dir.iterdir():
        subcat_ext1 = Table(fitsio.read(str(fname), ext=1, columns=ext1_cols))
        subcat_ext2 = Table(fitsio.read(str(fname), ext=2, columns=ext2_cols))

        subcat = hstack([subcat_ext1, subcat_ext2])
        agngal.append(subcat)

    agngal = vstack(agngal)

    return agngal

def little_h_conversion(z: float | Table | NDArray, /,
                        input_cosmo: FastTabulatedDESI | FlatLambdaCDM | Cosmology,
                        target_cosmo: Cosmology | FlatLambdaCDM) -> float | NDArray:
    r"""Provides conversion factor needed to convert little-h quantities from one cosmology to a target cosmology.

    In practice, this uses the ratio of luminosity distances at the given redshift to compute the needed conversion
    factor for :math:`h^{-1}` quantities like stellar mass.

    .. math::

        M_{*, \mathrm{new}} = M_{*, \mathrm{old}} \left( \frac{d_{L, \mathrm{new}}(z)}{d_{L, \mathrm{old}}(z)} \right)^2

    Args:
        z:
            Column of redshifts to compute the needed little-h factor.
        input_cosmo:
            Input cosmology for which the quantity we wish to convert is defined in. This must be a cosmology object
            with the method ``luminosity_distance`` available. This should typically be either a ``TabulatedDESI`` or
            an Astropy ``FlatLambdaCDM`` object.
        target_cosmo:
            Target cosmology for which we wish to redefine the little-h quantity into. This must be an Astropy
            ``FlatLambdaCDM`` object with the ``luminosity_distance`` method available.

    Returns:
        Array of conversion factors to convert the little-h quantities between.
    """

    h_correction = (target_cosmo.luminosity_distance(z) / input_cosmo.luminosity_distance(z)) ** 2

    if isinstance(h_correction, Quantity):
        h_correction = h_correction.value

    return h_correction