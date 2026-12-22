"""
uv_opt_agn_diagnostics.py

Library containing all AGN/Galaxy diagnostic functions used in the DESI AGN/Galaxy Classification VAC.

Original Authors:
Becky Canning (University of Portsmouth)
Stephanie Juneau (NOIRlab)
Mar Mezcula (Institut de Ciencies de l'Espai)

Revised by:
Benjamin Floyd (University of Portsmouth)
"""
from typing import Literal

import numpy as np
from astropy.table import MaskedColumn, Table
from numpy.typing import NDArray


# notes for us:
# Find/replace: Mar_&_Steph_2025 with correct reference
# Find/replace: Summary_ref_2025 with correct reference
# Find/replace: FastSpecFit_ref with correct reference

def broad_line(input_table: Table, snr: int | float = 3, mask: MaskedColumn | None = None, vel_thresh: float = 1200.) -> (
        tuple[NDArray[np.bool], NDArray[np.bool], NDArray[np.bool], NDArray[np.bool], NDArray[np.bool]]):
    r"""Provides mask indicating that a galaxy has at least one broad emission line.

    This function will produce a boolean mask to any object that has a FWHM of at least the value defined by
    ``vel_thresh`` in km/s for *any* of the following lines: :math:`H\alpha`, :math:`H\beta`, Mg II], C IV.

    Notes:
        If using these diagnostic functions please ref the appropriate references given below.

        If using DESI please reference Summary_ref_2023 and the appropriate emission line catalog
        (e.g. FastSpecFit ref FastSpecFit_ref)

    Args:
        input_table: Table including H⍺, Hβ, MgII], and CIV emission lines (fluxes and widths).
        snr: The Signal-to-noise cut applied to all axes. Default is ``3``.
        mask: Optional mask (e.g., from the masked column array). Default is ``None``.
        vel_thresh: Velocity threshold definition in km/s for broad line of FWHM in H⍺, Hβ,
            Mg II] and/or C IV line. Default is ``1200.`` km/s.

    Returns:
        Vectors of same dimension as rows in ``input_table`` which include flags for ``broad_line``
    """

    # Mask for quality assurance for each line separately
    # Check to see if the line is in observed spectral window and check for mask value indicating that the FastSpecFit
    # measurement is unreliable.
    qa_mask_ha = (input_table['HALPHA_BROAD_FLUX'] == 0) | (input_table['HALPHA_BROAD_FLUX_IVAR'] == 0)
    qa_mask_hb = (input_table['HBETA_BROAD_FLUX'] == 0) | (input_table['HBETA_BROAD_FLUX_IVAR'] == 0)
    qa_mask_mgii = ((input_table['MGII_2796_FLUX'] == 0) | (input_table['MGII_2803_FLUX'] == 0)
                    | (input_table['MGII_2803_FLUX_IVAR'] == 0) | (input_table['MGII_2803_FLUX_IVAR'] == 0))
    qa_mask_civ = (input_table['CIV_1549_FLUX'] == 0) | (input_table['CIV_1549_FLUX_IVAR'] == 0)

    # Apply user defined masking if provided
    if mask is not None:
        qa_mask_ha |= mask
        qa_mask_hb |= mask
        qa_mask_mgii |= mask
        qa_mask_civ |= mask

    # If inverse variance = 0 set it to NaN to avoid infinities when computing the error:
    mgii_2796_flux_ivar = np.where(input_table['MGII_2796_FLUX_IVAR'] == 0, np.nan, input_table['MGII_2796_FLUX_IVAR'])
    mgii_2803_flux_ivar = np.where(input_table['MGII_2803_FLUX_IVAR'] == 0, np.nan, input_table['MGII_2803_FLUX_IVAR'])

    # Broad components for Balmer lines
    snr_ha = input_table['HALPHA_BROAD_FLUX'] * np.sqrt(input_table['HALPHA_BROAD_FLUX_IVAR'])
    snr_hb = input_table['HBETA_BROAD_FLUX'] * np.sqrt(input_table['HBETA_BROAD_FLUX_IVAR'])

    # For MgII, sum the doublet
    mgii_flux = input_table['MGII_2796_FLUX'] + input_table['MGII_2803_FLUX']
    mgii_flux_ivar = 1. / (1. / mgii_2796_flux_ivar + 1. / mgii_2803_flux_ivar)
    snr_mgii = mgii_flux * np.sqrt(mgii_flux_ivar)

    # CIV
    snr_civ = input_table['CIV_1549_FLUX'] * np.sqrt(input_table['CIV_1549_FLUX_IVAR'])

    # Factor to convert from Gaussian sigma to FWHM
    sig2fwhm = 2. * np.sqrt(2. * np.log(2.))

    # Define breadth in FWHM in km/s
    broad_fwhm_ha = input_table['HALPHA_BROAD_SIGMA'] * sig2fwhm
    broad_fwhm_hb = input_table['HBETA_BROAD_SIGMA'] * sig2fwhm
    broad_fwhm_mgii_2796 = input_table['MGII_2796_SIGMA'] * sig2fwhm
    broad_fwhm_civ = input_table['CIV_1549_SIGMA'] * sig2fwhm

    # Check for each line separately first
    is_broad_halpha = (snr_ha >= snr) & (broad_fwhm_ha >= vel_thresh) & (~qa_mask_ha)
    is_broad_hbeta = (snr_hb >= snr) & (broad_fwhm_hb >= vel_thresh) & (~qa_mask_hb)
    is_broad_mgii = (snr_mgii >= snr) & (broad_fwhm_mgii_2796 >= vel_thresh) & (~qa_mask_mgii)
    is_broad_civ = (snr_civ >= snr) & (broad_fwhm_civ >= vel_thresh) & (~qa_mask_civ)

    # Decision: flag a BL if any of the 4 lines meet the criteria
    is_broad = is_broad_halpha | is_broad_hbeta | is_broad_mgii | is_broad_civ

    return is_broad, is_broad_halpha, is_broad_hbeta, is_broad_mgii, is_broad_civ


def nii_bpt(input_table: Table, snr: int | float = 3, mask: MaskedColumn | None = None) -> (
        tuple[NDArray[np.bool], NDArray[np.bool], NDArray[np.bool], NDArray[np.bool], NDArray[np.bool]]):
    r"""[NII] BPT diagnostic originally from [BPT81]_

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
            ``scha07_nii``:
            :math:`\log_10(flux_{[OIII]_\lambda5006} / flux_{H\beta}) =
            1.05 * \log_10(flux_{[NII]_\lambda6583} / flux_{H\alpha}) + 0.45`

    Other BPT regions not implemented here:
        [Law21]_ Law et al. 2021: Proposed revised lines based on MaNGA observation (not implemented because similar
        to [Ka03]_):
            :math:`\log_10(flux_{[OIII]_\lambda5006} / flux_{H\beta}) =
            \frac{0.438}{\log_10(flux_{[NII]_\lambda6583} / flux_{H\alpha}) + 0.023} + 1.222`

        Law et al. define an extra "intermediate" region (not yet implemented)

    Notes:
        If using these diagnostic functions please ref the appropriate references given below.

        If using DESI please reference Summary_ref_2023 and the appropriate emission line catalog
        (e.g. FastSpecFit ref FastSpecFit_ref)

        On Output Classifications:
            ``nii_bpt_avail``: Flag for SNR in all lines higher than ``snr`` and no zero fluxes.

            ``sf_nii``: Flag for SNR > ``snr`` and not in any of ``agn_nii`` or ``liner_nii`` or ``composite_nii``.

            ``agn_nii``: Flag for a Kew01 AGN and Scha07 Seyfert.
                Flag SNR > ``snr`` & [ log(OIII / Hb) >= ``kew01_nii`` & log(OIII / Hb) > ``scha07`` | log(NII / Ha) >= 0.47 ]

            ``liner_nii``: Flag for a Kew01 AGN and Scha07 LINER.
                Flag SNR > ``snr`` & [ log(OIII / Hb) >= ``kew01_nii`` & log(OIII / Hb) < ``scha07`` | log(NII / Ha) >= 0.47 ]

            ``composite_nii``: Flag for a ka03 composite but not an ``agn_nii``.
                Flag SNR > ``snr`` & not ``agn_nii`` & [ log(OIII / Hb) >= ``ka03`` | log(NII / Ha) >= 0.05 ]

    Args:
        input_table: Table including [NII], H⍺, [OIII], Hβ fluxes and associated inverse variances.
        snr: Signal-to-noise cut applied to all axes. Default is ``3``.
        mask: Optional mask (e.g., from masked column array). Default is ``None``.

    Returns:
        Tuple of arrays of same dimension as rows in ``input_table`` which include flags for
         ``nii_bpt_avail``, ``sf_nii``, ``agn_nii``, ``liner_nii``, ``composite_nii``.
         See note for more information on the definitions of these flags.

    .. [BPT81] 1981PASP...93....5B
    .. [Law21] 2021ApJ...915...35L
    .. [Ka03]  2003MNRAS.346.1055K
    .. [Kew01] 2001ApJ...556..121K
    .. [Scha07] 2007MNRAS.382.1415S
    """

    # Mask for quality assurance for each line separately
    # Check to see if the line is in observed spectral window and check for mask value indicating that the FastSpecFit
    # measurement is unreliable.
    qa_mask_nii = ((input_table['HALPHA_FLUX'] == 0) | (input_table['HALPHA_FLUX_IVAR'] == 0)
                   | (input_table['HBETA_FLUX'] == 0) | (input_table['HBETA_FLUX_IVAR'] == 0)
                   | (input_table['OIII_5007_FLUX'] == 0) | (input_table['OIII_5007_FLUX_IVAR'] == 0)
                   | (input_table['NII_6584_FLUX'] == 0) | (input_table['NII_6584_FLUX_IVAR'] == 0))

    # Apply user defined masking if provided
    if mask is not None:
        qa_mask_nii |= mask

    # Mask for SNR. Default is NII-BPT is available if all SNR >= 3
    snr_ha = input_table['HALPHA_FLUX'] * np.sqrt(input_table['HALPHA_FLUX_IVAR'])
    snr_hb = input_table['HBETA_FLUX'] * np.sqrt(input_table['HBETA_FLUX_IVAR'])
    snr_oiii = input_table['OIII_5007_FLUX'] * np.sqrt(input_table['OIII_5007_FLUX_IVAR'])
    snr_nii = input_table['NII_6584_FLUX'] * np.sqrt(input_table['NII_6584_FLUX_IVAR'])

    # Define regions
    log_nii_ha = np.log10(input_table['NII_6584_FLUX'] / input_table['HALPHA_FLUX'])
    log_oiii_hb = np.log10(input_table['OIII_5007_FLUX'] / input_table['HBETA_FLUX'])
    kew01_nii = 0.61 / (log_nii_ha - 0.47) + 1.19
    scha07 = 1.05 * log_nii_ha + 0.45
    ka03 = 0.61 / (log_nii_ha - 0.05) + 1.3

    # NII-BPT is available (All lines SNR >= 3) and quality cuts pass
    nii_bpt_avail = (snr_ha >= snr) & (snr_hb >= snr) & (snr_oiii >= snr) & (snr_nii >= snr) & (~qa_mask_nii)

    # NII-AGN, LINER, COMP, SF
    agnliner_nii = nii_bpt_avail & ((log_oiii_hb >= kew01_nii) | (log_nii_ha >= 0.47))
    agn_nii = agnliner_nii & (log_oiii_hb >= scha07)
    liner_nii = agnliner_nii & (log_oiii_hb < scha07)
    composite_nii = nii_bpt_avail & ((log_oiii_hb >= ka03) | (log_nii_ha >= 0.05)) & (~agnliner_nii)
    sf_nii = nii_bpt_avail & (~agnliner_nii) & (~composite_nii)

    return nii_bpt_avail, sf_nii, agn_nii, liner_nii, composite_nii


def sii_bpt(input_table: Table, snr: int | float = 3, kewley01: bool = False, mask: MaskedColumn | None = None) -> (
        tuple[NDArray[np.bool], NDArray[np.bool], NDArray[np.bool], NDArray[np.bool]]):
    r"""[SII] BPT diagnostic originally from [VO87]_.

    By default, here we use the [Law21]_ line for SF/AGN separation and the [Kew06]_ line for LINER/Seyfert separation
    on the AGN side. Optionally, can set :code:`kewley01=True` to use the [Kew01]_ line instead of [Law21]_.

    BPT regions defined as:
        [Law21]_ Law et al. 2021: Proposed revised lines based on MaNGA observation.
            ``law21_sii``:
            :math:`\log_10(flux_{[OIII]_\lambda5006} / flux_{H\beta}) =
            \frac{0.648}{\log_10(flux_{[SII]_\lambda\lambda6716,6731} / flux_{H\alpha}) - 0.324} + 1.349`

        [Kew06]_ Kewley et al. 2006: Seyferts vs LINERs
            ``kew06_sii``:
            :math:`\log_10(flux_{[OIII]_\lambda5006} / flux_{H\beta}) =
            1.89 \log_10(flux_{[SII]_\lambda\lambda6716,6731} / flux_{H\alpha}) + 0.76`

    Optional BPT region definition:
        [Kew01]_ Kewley et al. 2001: Starburst vs AGN classification. Solid lines in BPT
            ``kew01_sii``:
            :math:`\log_10(flux_{[OIII]_\lambda5006} / flux_{H\beta}) =
            \frac{0.72}{\log_10(flux_{[SII]_\lambda\lambda6716,6731}/flux_{H\alpha}) - 0.32} + 1.30`

    Other BPT regions not implemented here:
        Law et al. define an extra "intermediate" region (not yet implemented)

    Notes:
        If using these diagnostic functions please ref the appropriate references given below.

        If using DESI please reference Summary_ref_2023 and the appropriate emission line catalog
        (e.g. FastSpecFit ref FastSpecFit_ref)

    Args:
        input_table: Table including [SII], H⍺, [OIII], Hβ fluxes and inverse variances.
        snr: The SNR cut applied to all axes. Default is ``3``.
        kewley01: Optional flag to use Kewley+01 lines for SF/AGN classification instead of Law+21 lines.
            Default is ``False``.
        mask: Optional mask (e.g., from masked column array). Default is ``None``.

    Returns:
        Tuple of arrays of same dimension as rows in ``input_table`` which include flags for
        ``sii_bpt_avail``, ``sf_sii``, ``agn_sii``, ``liner_sii``.

    .. [Law21] 2021ApJ...915...35L
    .. [Kew01] 2001ApJ...556..121K
    .. [Kew06] 2006MNRAS.372..961K
    .. [VO87] 1987ApJS...63..295V
    """

    # Mask for quality assurance for each line separately
    # Check to see if the line is in observed spectral window and check for mask value indicating that the FastSpecFit
    # measurement is unreliable.
    qa_mask_sii = ((input_table['HALPHA_FLUX'] == 0) | (input_table['HALPHA_FLUX_IVAR'] == 0)
                   | (input_table['HBETA_FLUX'] == 0) | (input_table['HBETA_FLUX_IVAR'] == 0)
                   | (input_table['OIII_5007_FLUX'] == 0) | (input_table['OIII_5007_FLUX_IVAR'] == 0)
                   | (input_table['SII_6716_FLUX'] == 0) | (input_table['SII_6716_FLUX_IVAR'] == 0)
                   | (input_table['SII_6731_FLUX'] == 0) | (input_table['SII_6731_FLUX_IVAR'] == 0))

    # Apply user defined masking if provided
    if mask is not None:
        qa_mask_sii |= mask

    # If inverse variance = 0 set it to NaN to avoid infinities when computing the error:
    sii_6716_flux_ivar = np.where(input_table['SII_6716_FLUX_IVAR'] == 0, np.nan, input_table['SII_6716_FLUX_IVAR'])
    sii_6731_flux_ivar = np.where(input_table['SII_6731_FLUX_IVAR'] == 0, np.nan, input_table['SII_6731_FLUX_IVAR'])
    sii_flux = input_table['SII_6716_FLUX'] + input_table['SII_6731_FLUX']
    sii_flux_ivar = 1 / (1 / sii_6716_flux_ivar + 1 / sii_6731_flux_ivar)

    # Mask for SNR. Default is SII-BPT is available if all SNR >= 3
    snr_ha = input_table['HALPHA_FLUX'] * np.sqrt(input_table['HALPHA_FLUX_IVAR'])
    snr_hb = input_table['HBETA_FLUX'] * np.sqrt(input_table['HBETA_FLUX_IVAR'])
    snr_oiii = input_table['OIII_5007_FLUX'] * np.sqrt(input_table['OIII_5007_FLUX_IVAR'])
    snr_sii = sii_flux * np.sqrt(sii_flux_ivar)

    # Define regions    
    log_sii_ha = np.log10((input_table['SII_6716_FLUX'] + input_table['SII_6731_FLUX']) / input_table['HALPHA_FLUX'])
    log_oiii_hb = np.log10(input_table['OIII_5007_FLUX'] / input_table['HBETA_FLUX'])
    kew01_sii = 0.72 / (log_sii_ha - 0.32) + 1.30
    kew06_sii = 1.89 * log_sii_ha + 0.76
    law21_sii = 0.648 / (log_sii_ha - 0.324) + 1.43  # modified (+1.349 was original)
    if kewley01:
        line_sii = kew01_sii
    else:
        line_sii = law21_sii

    ## SII-BPT is available (All lines SNR >= 3)
    sii_bpt_avail = (snr_ha >= snr) & (snr_hb >= snr) & (snr_oiii >= snr) & (snr_sii >= snr) & (~qa_mask_sii)

    ## SII-AGN, LINER, SF
    agnliner_sii = sii_bpt_avail & ((log_oiii_hb >= line_sii) | (log_sii_ha >= 0.32))
    agn_sii = agnliner_sii & (log_oiii_hb >= kew06_sii)
    liner_sii = agnliner_sii & (log_oiii_hb < kew06_sii)
    sf_sii = sii_bpt_avail & (~agnliner_sii)

    return sii_bpt_avail, sf_sii, agn_sii, liner_sii


def oi_bpt(input_table: Table, snr: int | float = 3, snr_oi: int | float = 3, kewley01: bool = False,
           mask: MaskedColumn | None = None) -> tuple[NDArray[np.bool], NDArray[np.bool], NDArray[np.bool], NDArray[np.bool]]:
    r"""[OI] diagnostic originally from [VO87]_.

    By default, here we use the [Law21]_ line for SF/AGN separation and the [Kew06]_ line for LINER/Seyfert separation
    on the AGN side. Optionally, can set :code:`kewley01=True` to use the [Kew01]_ line instead of [Law21]_.

    BPT regions defined as:
        [Law21]_ Law et al. 2021: By default, use the Law+21 line for SF/AGN separation
            ``law21_oi``:
            :math:`\log_10(flux_{[OIII]_\lambda5006} / flux_{H\beta}) =
            \frac{0.884}{\log_10(flux_{[OI]_\lambda6300} / flux_{H\alpha}) + 0.124} + 1.291`

        [Kew06]_ Kewley et al. 2006: By default Kewley+06 line for LINER/Seyfert separation on the AGN side
            ``kew06_oi``:
            :math:`\log_10(flux_{[OIII]_5006} / flux_{H\beta}) =
            1.18 \log_10(flux_{[OI]_\lambda6300} / flux_{H\alpha}) + 1.30`

    Optional BPT region definition:
        [Kew01]_ Kewley et al. 2001: starburst vs AGN classification. Solid lines in BPT
            ``kew01_oi``:
            :math:`\log_10(flux_{[OIII]_\lambda5006} / flux_{H\beta}) =
            \frac{0.73}{\log_10(flux_{[OI]_\lambda6300} / flux_{H\alpha}) + 0.59} + 1.33`

    Other BPT regions not implemented here:
        Law et al. define an extra "intermediate" region (not yet implemented)

    Notes:
        If using these diagnostic functions please ref the appropriate references given below.

        If using DESI please reference Summary_ref_2023 and the appropriate emission line catalog
        (e.g. FastSpecFit ref FastSpecFit_ref)

    Args:
        input_table: Table including [O I], H⍺, [OIII], Hβ fluxes and inverse variances.
        snr: SNR cut applied to H⍺, Hβ, and [OIII]. Default is ``3``.
        snr_oi: SNR cut applied to the [OI]λ6300 emission line. Default is ``3``.
        kewley01: Optional flag to use Kewley+01 lines for SF/AGN classification instead of Law+21 lines.
            Default is ``False``.
        mask: Optional mask (e.g., from masked column array). Default is ``None``.

    Returns:
        Tuple of arrays of same dimension as rows in ``input_table`` which include flags for
        ``oi_bpt_avail``, ``sf_oi``, ``agn_oi``, ``liner_oi``.

    .. [Law21] 2021ApJ...915...35L
    .. [Kew01] 2001ApJ...556..121K
    .. [Kew06] 2006MNRAS.372..961K
    .. [VO87] 1987ApJS...63..295V
    """

    # Mask for zero fluxes
    qa_mask_oi = ((input_table['HALPHA_FLUX'] == 0) | (input_table['HALPHA_FLUX_IVAR'] == 0)
                  | (input_table['HBETA_FLUX'] == 0) | (input_table['HBETA_FLUX_IVAR'] == 0)
                  | (input_table['OIII_5007_FLUX'] == 0) | (input_table['OIII_5007_FLUX_IVAR'] == 0)
                  | (input_table['OI_6300_FLUX'] == 0) | (input_table['OI_6300_FLUX_IVAR'] == 0))

    # Apply user defined masking if provided
    if mask is not None:
        # Mask for flux availability - included as fastspecfit columns are MaskedColumn data
        qa_mask_oi |= mask

    # Mask for SNR. Default is OI-BPT is available if Ha, Hb, OIII SNR >= 3 and OI SNR >= 1.
    snr_ha = input_table['HALPHA_FLUX'] * np.sqrt(input_table['HALPHA_FLUX_IVAR'])
    snr_hb = input_table['HBETA_FLUX'] * np.sqrt(input_table['HBETA_FLUX_IVAR'])
    snr_oiii = input_table['OIII_5007_FLUX'] * np.sqrt(input_table['OIII_5007_FLUX_IVAR'])
    snr_oi_ = input_table['OI_6300_FLUX'] * np.sqrt(input_table['OI_6300_FLUX_IVAR'])

    # Define regions
    log_oi_ha = np.log10(input_table['OI_6300_FLUX'] / input_table['HALPHA_FLUX'])
    log_oiii_hb = np.log10(input_table['OIII_5007_FLUX'] / input_table['HBETA_FLUX'])
    kew01_oi = 0.73 / (log_oi_ha + 0.59) + 1.33
    kew06_oi = 1.18 * log_oi_ha + 1.30
    law21_oi = 0.884 / (log_oi_ha + 0.124) + 1.4  # modified (original was +1.291)
    if kewley01:
        line_oi = kew01_oi
    else:
        line_oi = law21_oi

    ## OI-BPT is available (SNR for the 3 lines other than OI >= 3)
    oi_bpt_avail = (snr_ha >= snr) & (snr_hb >= snr) & (snr_oiii >= snr) & (snr_oi_ >= snr_oi) & (~qa_mask_oi)

    ## OI-AGN, LINER, SF
    agnliner_oi = oi_bpt_avail & ((log_oiii_hb >= line_oi) | (log_oi_ha >= -0.59))
    agn_oi = agnliner_oi & (log_oiii_hb >= kew06_oi)
    liner_oi = agnliner_oi & (log_oiii_hb < kew06_oi)
    sf_oi = oi_bpt_avail & (~agnliner_oi)

    return oi_bpt_avail, sf_oi, agn_oi, liner_oi


def whan(input_table: Table, snr: int | float = 3, snr_ew: int | float = 1, mask: MaskedColumn | None = None) -> (
        tuple[NDArray[np.bool], NDArray[np.bool], NDArray[np.bool], NDArray[np.bool], NDArray[np.bool], NDArray[np.bool]]):
    r"""WHAN diagnostic originally from [CidFer11]_

    WHAN regions defined as:
        [CidFer11]_ Cid Fernandes et al. 2011

        Pure star-forming galaxies:
            ``whan_sf``:
            :math:`\log_10(flux_{[NII]_\lambda6583} / flux_{H\alpha}) < -0.4 \wedge EW_{H\alpha_\lambda6562} > 3\AA`

        Strong AGN (e.g. Seyferts):
            ``whan_sagn``:
            :math:`\log_10(flux_{[NII]_\lambda6583} / flux_{H\alpha}) > -0.4 \wedge EW_{H\alpha_\lambda6562} > 6\AA`

        Weak AGN:
            ``whan_wagn``:
            :math:`\log_10(flux_{[NII]_\lambda6583} / flux_{H\alpha}) > -0.4 \wedge 3\AA < EW_{H\alpha_\lambda6562} < 6\AA`

        Retired galaxies (fake AGN, i.e. galaxies that have stopped forming stars and are ionized by their hot low-mass evolved stars):
            ``whan_retired``:
            :math:`0.5\AA < EW_{H\alpha_\lambda6562} < 3\AA`

        Passive:
            ``whan_passive``:
            :math:`EW_{H\alpha_\lambda6562} < 0.5\AA`

    Notes:
        If using these diagnostic functions please ref Mar_&_Steph_2025
        and the appropriate references given below.

        If using DESI please reference Summary_ref_2025 and the appropriate emission line catalog
        (e.g. FastSpecFit ref FastSpecFit_ref)

    Args:
        input_table: Table including H⍺, [NII] fluxes, H⍺ equivalent width and inverse variances.
        snr: SNR cut applied to all axes. Default is ``3``.
        snr_ew: SNR cut applied to the H⍺ equivalent width. Default is ``1``.
        mask: Optional mask (e.g., from masked column array). Default is ``None``.

    Returns:
        Tuple of arrays of same dimension as rows in ``input_table`` which include flags for
        ``whan_avail``, ``whan_sf``, ``whan_sagn``, ``whan_wagn``, ``whan_retired``, ``whan_passive``.

    .. [CidFer11] 2011MNRAS.413.1687C
    """

    # Mask for zero fluxes (separated for Ha and [NII])
    qa_mask_ha = (input_table['HALPHA_FLUX'] == 0) | (input_table['HALPHA_FLUX_IVAR'] == 0)
    qa_mask_nii = (input_table['NII_6584_FLUX'] == 0) | (input_table['NII_6584_FLUX_IVAR'] == 0)

    # Apply user defined masking if provided
    if mask is not None:
        # Mask for flux availability - included as fastspecfit columns are MaskedColumn data
        qa_mask_ha |= mask
        qa_mask_nii |= mask

    # Combined mask for the flux-ratio diagnostics that require both lines
    zero_flux_whan = qa_mask_ha | qa_mask_nii
    
    # Mask for SNR. Default is WHAN is available if Ha, NII SNR >= 3.
    snr_ha = input_table['HALPHA_FLUX'] * np.sqrt(input_table['HALPHA_FLUX_IVAR'])
    snr_nii = input_table['NII_6584_FLUX'] * np.sqrt(input_table['NII_6584_FLUX_IVAR'])
    snr_ha_ew = input_table['HALPHA_EW'] * np.sqrt(input_table['HALPHA_EW_IVAR'])
    snr_nii_ew = input_table['NII_6584_EW'] * np.sqrt(input_table['NII_6584_EW_IVAR'])

    # Define regions
    ew_ha_6562 = input_table['HALPHA_EW']
    ew_nii_6584 = input_table['NII_6584_EW']
    log_nii_ha = np.log10(input_table['NII_6584_FLUX'] / input_table['HALPHA_FLUX'])

    ## WHAN is available: 
    # - NII and Halpha line flux SNR >= snr (=3 by default) when using the [NII]/Ha ratio
    # - Halpha EW measured at > snr_ew (=1 by default) sigma significance when cutting just on EW
    whan_ew_cut = (snr_ha_ew >= snr_ew) & (snr_nii_ew >= snr_ew) & (~qa_mask_ha)
    whan_flux_cut = (snr_ha >= snr) & (snr_nii >= snr) & (~zero_flux_whan)

    ## WHAN-SF, strong AGN, weak AGN, retired, passive
    whan_sf = whan_flux_cut & (log_nii_ha < -0.4) & (ew_ha_6562 >= 3)
    whan_sagn = whan_flux_cut & (log_nii_ha >= -0.4) & (ew_ha_6562 >= 6)
    whan_wagn = whan_flux_cut & (log_nii_ha >= -0.4) & (ew_ha_6562 < 6) & (ew_ha_6562 >= 3)
    whan_retired = whan_ew_cut & (ew_ha_6562 < 3) & (ew_ha_6562 >= 0.5) & (ew_nii_6584 >= 0.5)
    whan_passive = whan_ew_cut & ((ew_ha_6562 < 0.5) | (ew_nii_6584 < 0.5))

    ## Re-define WHAN is available to strictly mean one of the classes was met
    whan_avail = whan_sf | whan_sagn | whan_wagn | whan_retired | whan_passive
    
    return whan_avail, whan_sf, whan_sagn, whan_wagn, whan_retired, whan_passive


def blue(input_table: Table, snr: int | float = 3, mask: MaskedColumn | None = None) -> (
        tuple[NDArray[np.bool], NDArray[np.bool], NDArray[np.bool], NDArray[np.bool], NDArray[np.bool], NDArray[np.bool]]):
    r"""BLUE diagnostic originally from [Lam04]_ and [Lam10]_.

    Blue diagram regions defined as:
        Main division between SF/AGN (Eq. 1 of [Lam10]_):
            :math:`\log_10(EW_{[OIII]_\lambda5006} / EW_{H\beta}) =
            \frac{0.11}{\log_10(EW_{[OII]_\lambda3727} / EW_{H\beta_\lambda4861}) - 0.92} + 0.85`

        Division between SF and "mixed" SF/Sy2 (Eq. 2 of [Lam10]_):
            :math:`\log_10(EW_{[OIII]_\lambda5006} / EW_{H\beta}) > 0.3`

        Divisions for the SF-LIN/Comp overlap region (Eq. 3 of [Lam10]_):
            ``blue1``:
            :math:`y = - (x - 1.0)^2 - 0.1 x + 0.25`

            ``blue2``:
            :math:`y = (x - 0.2)^2 - 0.6`

            where :math:`y = \log_10(EW_{[OIII]_\lambda5006} / EW_{H\beta})` and
            :math:`x = \log_10(EW_{[OII]_\lambda3727} / EW_{H\beta_\lambda4861})`

        Division between Sy2/LINER (Eq. 4 of [Lam10]_):
            :math:`\log_10(flux_{[OIII]_\lambda5006} / flux_{H\beta}) =
            0.95 * \log_10(EW_{[OII]_\lambda3727} / EW_{H\beta_\lambda4861}) - 0.4`

    Notes:
        If using these diagnostic functions please ref the appropriate references given below.

        If using DESI please reference Summary_ref_2023 and the appropriate emission line catalog
        (e.g. FastSpecFit ref FastSpecFit_ref)

    Args:
        input_table: Table including [OII], [OIII], and Hβ equivalent widths and associated inverse variances.
        snr: SNR cut applied to the Hβ, [O II] doublet, and [O III] equivalent widths. Default is ``3``.
        mask: Optional mask (e.g., from masked column array). Default is ``None``.

    Returns:
        Tuple of arrays of same dimension as rows in ``input_table`` which include flags for
        ``blue_avail``, ``agn_blue``, ``sflin_blue``, ``liner_blue``, ``sf_blue``, ``sfagn_blue``.

    .. [Lam04] 2004MNRAS.350..396L
    .. [Lam10] 2010A&A...509A..53L
    """

    # Mask for zero equivalent widths
    qa_mask_blue = ((input_table['HBETA_EW'] == 0) | (input_table['HBETA_FLUX_IVAR'] == 0)
                    | (input_table['OIII_5007_EW'] == 0) | (input_table['OIII_5007_FLUX_IVAR'] == 0)
                    | (input_table['OII_3726_EW'] == 0) | (input_table['OII_3726_FLUX_IVAR'] == 0)
                    | (input_table['OII_3729_EW'] == 0) | (input_table['OII_3729_FLUX_IVAR'] == 0))

    # Apply user defined masking if provided
    if mask is not None:
        # Mask for EW availability - included as fastspecfit columns are MaskedColumn data
        qa_mask_blue |= mask

    # Mask for SNR. Default is BLUE is available if Hb, OIII SNR >= 3 and OII SNR >= 1.
    snr_hb_ew = input_table['HBETA_EW'] * np.sqrt(input_table['HBETA_EW_IVAR'])
    snr_oiii_ew = input_table['OIII_5007_EW'] * np.sqrt(input_table['OIII_5007_EW_IVAR'])

    # If ivar = 0 set it to NaN to avoid infinities when computing the error:
    oii_3726_ew_ivar = np.where(input_table['OII_3726_EW_IVAR'] == 0,
                                   np.nan, input_table['OII_3726_EW_IVAR'])
    oii_3729_ew_ivar = np.where(input_table['OII_3729_EW_IVAR'] == 0,
                                   np.nan, input_table['OII_3729_EW_IVAR'])
    
    # [OII]3727 is the sum of the doublet [OII]3726,3729
    oii_ew = input_table['OII_3726_EW'] + input_table['OII_3729_EW']
    oii_ew_ivar = 1. / (1. / oii_3726_ew_ivar + 1. / oii_3729_ew_ivar)
    snr_oii_ew = oii_ew * np.sqrt(oii_ew_ivar)

    # Parameters for horizontal and vertical axes
    log_ewoii_ewhb = np.log10(oii_ew / input_table['HBETA_EW'])
    log_ewoiii_ewhb = np.log10(input_table['OIII_5007_EW'] / input_table['HBETA_EW'])

    # Define regions
    main_blue = 0.11 / (log_ewoii_ewhb - 0.92) + 0.85

    # Mixed region
    eq3_blue1 = -(log_ewoii_ewhb - 1.0) ** 2 - 0.1 * log_ewoii_ewhb + 0.25
    eq3_blue2 = (log_ewoii_ewhb - 0.2) ** 2 - 0.6

    # Seyfert/LINER
    eq4_blue = 0.95 * log_ewoii_ewhb - 0.4

    ## BLUE is available (SNR for the 3 lines other than OII >= 3)
    blue_avail = (snr_hb_ew >= snr) & (snr_oiii_ew >= snr) & (snr_hb_ew >= snr) & (snr_oii_ew >= snr) & (~qa_mask_blue)

    ## BLUE-AGN, SF/LINER/Composite, LINER, SF, SF/AGN
    # Region that overlaps with other classes (set an extra bit for info)
    sflin_blue = blue_avail & ((log_ewoiii_ewhb <= eq3_blue1) & (log_ewoiii_ewhb >= eq3_blue2))

    # AGN will be subdivided between Seyfert2 & LINER
    agnlin_blue = blue_avail & ((log_ewoiii_ewhb >= main_blue) | (log_ewoii_ewhb >= 0.92))
    agn_blue = agnlin_blue & (log_ewoiii_ewhb >= eq4_blue)
    liner_blue = agnlin_blue & (log_ewoiii_ewhb < eq4_blue)

    # SF 
    sf_blue = blue_avail & (~agnlin_blue) & (log_ewoiii_ewhb < 0.3)
    sfagn_blue = blue_avail & (~agnlin_blue) & (log_ewoiii_ewhb >= 0.3)

    return blue_avail, agn_blue, sflin_blue, liner_blue, sf_blue, sfagn_blue


def mex(input_table: Table, snr: int | float = 3, mstar_catname: Literal['FASTSPEC', 'FASTPHOT', 'CIGALE'] = 'FASTPHOT',
        mask: MaskedColumn | None = None) -> tuple[NDArray[np.bool], NDArray[np.bool], NDArray[np.bool], NDArray[np.bool]]:
    r"""MEx diagnostic originally by [Jun14]_

    MeX diagram regions defined as:
        Top division between SF/AGN (Eq. 1 of [Jun14]_):
            ``mex_upper``:
            :math:` y =
            \begin{cases}
            0.375 / (x - 10.5) + 1.14 & x \leq 10 \\
            a_0 + a_1 x + a_2 x^2 + a_3 x^3 & \text{otherwise}
            \end{cases}`
            with :math:`(a_0, a_1, a_2, a_3) = (410.24, -109.333, 9.71731, -0.288244)`.

        Lower division between SF and "intermediate" (Eq. 2 of [Jun14]_):
            ``mex_lower``:
            :math:`y =
            \begin{cases}
            0.375 / (x - 10.5) + 1.14 & x \leq 9.6 \\
            a_0 + a_1 x + a_2 x^2 + a_3 x^3 & \text{otherwise}
            \end{cases}`
            with :math:`(a_0, a_1, a_2, a_3) = (352.066, -93.8249, 8.32651, -0.246416)`

        Where in both divisions, :math:`y = \log_10(flux_{[OIII]_\lambda5006} / flux_{H\beta})`
        and :math:`x = \log_10(M_*)`

    Notes:
        In addition to the diagnostic by [Jun14]_ we apply a redshift correction to the stellar masses as defined in
        [Arn25]_.

        If using these diagnostic functions please ref the appropriate references given below.

        If using DESI please reference Summary_ref_2023 and the appropriate emission line catalog
        (e.g. FastSpecFit ref FastSpecFit_ref)

    Args:
        input_table: Table including [OIII] and Hβ fluxes, their associated inverse variances and stellar mass
            (derived using either a Chabrier or Kroupa IMF)
        snr: SNR cut applied to the Hβ and [O III] fluxes. Default is ``3``.
        mstar_catname: Name for the catalog from which to use a log-Stellar Mass measurement. Typically, the catalog
            will include stellar mass measurements for FastSpec, FastPhot, and CIGALE. Default is FastPhot, ``FASTPHOT``.
            This string will be appended to ``LOGMSTAR_CATNAME`` to query the appropriate stellar mass column.
        mask: Optional mask (e.g., from masked column array). Default is ``None``.

    Returns:
        Tuple of arrays of same dimension as rows in ``input_table`` which include flags for
        ``mex_avail``, ``mex_agn``, ``mex_sf``, ``mex_interm``.

    .. [Jun14] 2014ApJ...788...88J
    .. [Arn25] 2025MNRAS.542.2245A
    """

    # Mask for zero fluxes
    qa_mask_mex = ((input_table['HBETA_FLUX'] == 0) | (input_table['HBETA_FLUX_IVAR'] == 0)
                   | (input_table['OIII_5007_FLUX'] == 0) | (input_table['OIII_5007_FLUX_IVAR'] == 0))

    # Apply user defined masking if provided
    if mask is not None:
        # Mask for flux availability - included as fastspecfit columns are MaskedColumn data
        qa_mask_mex |= mask

    # Mask for SNR. Default is MEx is available if all SNR >= 3
    snr_hb = input_table['HBETA_FLUX'] * np.sqrt(input_table['HBETA_FLUX_IVAR'])
    snr_oiii = input_table['OIII_5007_FLUX'] * np.sqrt(input_table['OIII_5007_FLUX_IVAR'])

    # MEx is available (line fluxes SNR >= 3 (typical), valid mass, and quality checks)
    mex_avail: NDArray[np.bool] = ((snr_hb >= snr) & (snr_oiii >= snr)
                                   & (input_table[f'LOGMSTAR_{mstar_catname}'] > 4.)
                                   & (~qa_mask_mex))

    # Define variables for equations 1 & 2
    x = input_table[f'LOGMSTAR_{mstar_catname}']
    y = np.log10(input_table['OIII_5007_FLUX'] / input_table['HBETA_FLUX'])

    # Apply the redshift correction from Arnudova+25 to the selection
    z = input_table['Z']
    x = x - (1 - np.exp(-1.2 * z))

    # upper MEx
    a0, a1, a2, a3 = 410.24, -109.333, 9.71731, -0.288244
    mex_agn: NDArray[np.bool] = (((y >= 0.375 / (x - 10.5) + 1.14) & (x <= 10)) |
               ((y >= a0 + a1 * x + a2 * x ** 2 + a3 * x ** 3) & (x > 10)))

    # lower MEx
    a0, a1, a2, a3 = 352.066, -93.8249, 8.32651, -0.246416
    mex_sf: NDArray[np.bool] = (((y < 0.375 / (x - 10.5) + 1.14) & (x <= 9.6)) |
              ((y < a0 + a1 * x + a2 * x ** 2 + a3 * x ** 3) & (x > 9.6)))

    # MEX intermediate
    mex_interm: NDArray[np.bool] = (x > 9.6) & (y >= a0 + a1 * x + a2 * x ** 2 + a3 * x ** 3) & (~mex_agn)

    # Define final output flags by combining the divisions above with the available flag.
    mex_agn &= mex_avail
    mex_sf &= mex_avail
    mex_interm &= mex_avail

    # Return whether it's available and then the 3 classes when also available
    return mex_avail, mex_agn, mex_sf, mex_interm


def kex(input_table: Table, snr: int | float = 3, mask: MaskedColumn | None = None) -> (
        tuple[NDArray[np.bool], NDArray[np.bool], NDArray[np.bool], NDArray[np.bool]]):
    r"""KEx diagnostic originally by [Zha18]_.

    KEx diagnostic regions defined as:
        Main division between SF/AGN (Eq. 1 of [Zha18]_):
            ``kex_agn``:
            :math:`log_10(flux_{[OIII]_\lambda5006}/flux_{H\beta}) = -2*\sigma_{[OIII]} + 4.2`

        Division between SF and "intermediate" (Eq. 2 of [Zha18]_):
            ``kex_interm``:
            :math:`log_10(flux_{[OIII]_\lambda5006}/flux_{H\beta}) = 0.3`

    Notes:
        If using these diagnostic functions please ref the appropriate references given below.

        If using DESI please reference Summary_ref_2023 and the appropriate emission line catalog
        (e.g. FastSpecFit ref FastSpecFit_ref)

    Args:
        input_table: Table including [OIII] and Hβ fluxes, their associated inverse variances, and the [OIII]
            equivalent width.
        snr: SNR cut applied to Hβ and [OIII]. Default is ``3``.
        mask: Optional mask (e.g., from masked column array). Default is ``None``.

    Returns:
        Tuple of arrays of same dimension as rows in ``input_table`` which include flags for
        ``kex_avail``, ``kex_agn``, ``kex_sf``, ``kex_interm``.

    .. [Zha18] 2018ApJ...856..171Z
    """

    # Masks for zero fluxes
    qa_mask_kex = ((input_table['HBETA_FLUX'] == 0.) | (input_table['HBETA_FLUX_IVAR'] == 0.)
                   | (input_table['OIII_5007_FLUX'] == 0.) | (input_table['OIII_5007_FLUX_IVAR'] == 0.))

    # Apply user defined masking if provided
    if mask is not None:
        qa_mask_kex |= mask

    # Mask for SNR. Default is KEx is available if all SNR >= 3
    snr_hb = input_table['HBETA_FLUX'] * np.sqrt(input_table['HBETA_FLUX_IVAR'])
    snr_oiii = input_table['OIII_5007_FLUX'] * np.sqrt(input_table['OIII_5007_FLUX_IVAR'])

    ## KEx is available (line fluxes SNR >= 3 and valid OIII width)
    kex_avail = (snr_hb >= snr) & (snr_oiii >= snr) & (input_table['OIII_5007_SIGMA'] > 0) & (~qa_mask_kex)

    # Upper KEX
    kex_agn = ((np.log10(input_table['OIII_5007_FLUX'] / input_table['HBETA_FLUX']) >=
                -2. * np.log10(input_table['OIII_5007_SIGMA']) + 4.2)
               & (np.log10(input_table['OIII_5007_FLUX'] / input_table['HBETA_FLUX']) >= 0.3))

    # Lower KEX
    kex_sf = (np.log10(input_table['OIII_5007_FLUX'] / input_table['HBETA_FLUX']) <
              -2. * np.log10(input_table['OIII_5007_SIGMA']) + 4.2)

    # KEX intermediate
    kex_interm = ((np.log10(input_table['OIII_5007_FLUX'] / input_table['HBETA_FLUX']) >=
                   -2. * np.log10(input_table['OIII_5007_SIGMA']) + 4.2)
                  & (np.log10(input_table['OIII_5007_FLUX'] / input_table['HBETA_FLUX']) < 0.3)
                  & (~kex_agn))

    # Define final output flags by combining the divisions above with the available flag.
    kex_agn &= kex_avail
    kex_sf &= kex_avail
    kex_interm &= kex_avail

    # Return whether it's available and then the 3 classes when also available
    return kex_avail, kex_agn, kex_sf, kex_interm


def heii_bpt(input_table: Table, snr: int | float = 3, mask: MaskedColumn | None = None) -> (
        tuple[NDArray[np.bool], NDArray[np.bool], NDArray[np.bool]]):
    r"""He II BPT diagnostic originally by [Shi12]_

    He II diagnostic regions defined by:
        AGN/SF division:
            :math:`log_10(flux_{HeII_\lambda4685}/flux_{H\beta}) = -1.22 +
            \frac{1}{8.92\log_10(flux_{[NII]_\lambda6583}/flux_{H\alpha}) + 1.32}`

    Notes:
        If using these diagnostic functions please ref Mar_&_Steph_2025 and the appropriate references given below.

        If using DESI please reference Summary_ref_2025 and the appropriate emission line catalog
        (e.g. FastSpecFit ref FastSpecFit_ref)

    Args:
        input_table: Table including H⍺, Hβ, HeII, [NII] fluxes and inverse variances.
        snr: SNR cut applied to all axes. Default is ``3``.
        mask: Optional mask (e.g., from masked column array). Default is ``None``.

    Returns:
        Tuple of arrays of same dimension as rows in ``input_table`` which include flags for
        ``heii_bpt_avail``, ``agn_heii``, ``sf_heii``

    .. [Shi12] 2012MNRAS.421.1043S
    """

    # Mask for zero fluxes
    qa_mask_heii = ((input_table['HALPHA_FLUX'] == 0) | (input_table['HALPHA_FLUX_IVAR'] == 0)
                    | (input_table['HBETA_FLUX'] == 0) | (input_table['HBETA_FLUX_IVAR'] == 0)
                    | (input_table['HEII_4686_FLUX'] == 0) | (input_table['HEII_4686_FLUX_IVAR'] == 0)
                    | (input_table['NII_6584_FLUX'] == 0) | (input_table['NII_6584_FLUX_IVAR'] == 0))

    # Apply user defined masking if provided
    if mask is not None:
        # Mask for flux availability - included as fastspecfit columns are MaskedColumn data
        qa_mask_heii |= mask

    # Mask for SNR. Default is HeII-BPT is available if Ha, Hb, NII, HeII SNR >= 3
    snr_ha = input_table['HALPHA_FLUX'] * np.sqrt(input_table['HALPHA_FLUX_IVAR'])
    snr_hb = input_table['HBETA_FLUX'] * np.sqrt(input_table['HBETA_FLUX_IVAR'])
    snr_heii = input_table['HEII_4686_FLUX'] * np.sqrt(input_table['HEII_4686_FLUX_IVAR'])
    snr_nii = input_table['NII_6584_FLUX'] * np.sqrt(input_table['NII_6584_FLUX_IVAR'])

    # Define regions
    log_nii_ha = np.log10(input_table['NII_6584_FLUX'] / input_table['HALPHA_FLUX'])
    log_heii_hb = np.log10(input_table['HEII_4686_FLUX'] / input_table['HBETA_FLUX'])
    shir12 = -1.22 + 1 / (8.92 * log_nii_ha + 1.32)

    # Value where denominator goes to zero (non-finite)
    log_nii_ha_0 = -1.32 / 8.92

    ## HeII-BPT is available (All lines SNR >= 3)
    heii_bpt_avail = (snr_ha >= snr) & (snr_hb >= snr) & (snr_heii >= snr) & (snr_nii >= snr) & (~qa_mask_heii)

    ## HeII-AGN, SF
    agn_heii = heii_bpt_avail & ((log_heii_hb >= shir12) | (log_nii_ha >= log_nii_ha_0))
    sf_heii = heii_bpt_avail & (~agn_heii)

    return heii_bpt_avail, agn_heii, sf_heii


def nev(input_table: Table, snr: int | float = 3, mask: MaskedColumn | None =  None) -> (
        tuple[NDArray[np.bool], NDArray[np.bool], NDArray[np.bool]]):
    r"""[NeV] diagnostic based on high ionization potential.

    [Ne V] diagnostic is defined by the detection of the [NeV] :math:`\lambda3426` emission line which implies
    hard radiation from photon energies :math:`kT > 96.6` eV, indicating AGN activity. Please see [Ost06]_ for further
    discussion and references within.

    Notes:
        If using these diagnostic functions please ref Mar_&_Steph_2025 and the appropriate references given below.

        If using DESI please reference Summary_ref_2025 and the appropriate emission line catalog
        (e.g. FastSpecFit ref FastSpecFit_ref)

    Args:
        input_table: Table including [NeV] flux and inverse variance.
        snr: SNR cut applied to [NeV]. Default is ``3``.
        mask: Optional mask (e.g., from masked column array). Default is ``None``.

    Returns:
        Tuple of arrays of same dimension as rows in ``input_table`` which include flags for
        ``nev_avail``, ``agn_nev``, ``sf_nev``.

    .. [Ost06] 2006agna.book.....O
    """

    # Mask for zero fluxes
    qa_mask_nev: NDArray[np.bool] = (input_table['NEV_3426_FLUX'] == 0) | (input_table['NEV_3426_FLUX_IVAR'] == 0)

    # Apply user defined masking if provided
    if mask is not None:
        # Mask for flux availability - included as fastspecfit columns are MaskedColumn data
        qa_mask_nev |= mask

    # Flux SNR
    flux_snr = input_table['NEV_3426_FLUX'] * np.sqrt(input_table['NEV_3426_FLUX_IVAR'])

    # NeV diagnostic is available if flux is not zero and if amplitude cuts are satisfied
    nev_avail: NDArray[np.bool] = ~qa_mask_nev

    # We define [Ne V] AGN as those meeting the availability cuts and having a [Ne V] flux SNR above the threshold.
    agn_nev: NDArray[np.bool] = nev_avail & (flux_snr >= snr)

    # All other available galaxy are classified as unknown as we cannot make a determination from our data
    unknown_nev: NDArray[np.bool] = nev_avail & ~agn_nev

    return nev_avail, agn_nev, unknown_nev
