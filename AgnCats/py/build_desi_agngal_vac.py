#!/usr/bin/env python
"""
build_desi_agngal_vac.py
Author: Benjamin Floyd

This top-level script builds the DESI AGN/Galaxy Classification VAC. This supersedes the DR1 00_AGNQSO_summary_cat.ipynb
notebook and provides parallelized computation abilities in constructing the final catalog.
"""
import re
import sys
from typing import Literal

import numpy as np
import yaml

sys.path.append('/global/homes/b/bfloyd/agngal_dr2')

import argparse
import multiprocessing as mp
from pathlib import Path
from dataclasses import dataclass, field, InitVar

import fitsio
from astropy.io import fits
from astropy.table import Table, hstack, join, vstack
from astropy.cosmology import Cosmology, Planck18, WMAP7
from desiutil.annotate import annotate_fits, load_yml_units
from desiutil.log import get_logger

from AgnCats.py import set_agn_masksDESI as agn_masks
from AgnCats.py.nano_cosmoprimo import FastTabulatedDESI, DesiFiducial
from AgnCats.py.util import little_h_conversion

logger = get_logger(level='INFO')

import warnings
warnings.filterwarnings('ignore')


@dataclass(kw_only=True)
class SpecProdInfo:
    """Data class for DESI specprod configuration information."""
    name: str
    agn_bitmask_defs: str
    fast_spec: str
    fast_spec_data_cols: list[str]
    fast_spec_meta_cols: list[str]
    output_cols_ext1: list[str]
    output_cols_ext2: list[str]
    output_ext1_unit_defs: str
    output_ext2_unit_defs: str
    qso_maker: str
    qso_maker_cols: list[str]
    zcat: str
    zcat_cols: list[str]
    fast_phot: str | None = None
    fast_phot_cols: list[str] | None = None
    cigale: str | None = None
    cigale_cols: list[str] | None = None
    fast_spec_specphot_cols: list[str] | None = None
    fast_spec_cosmo: FastTabulatedDESI = field(default_factory=FastTabulatedDESI)
    fast_phot_cosmo: FastTabulatedDESI = field(default_factory=FastTabulatedDESI)
    cigale_cosmo: Cosmology = field(init=False)
    cigale_cosmo_type: InitVar[Literal['WMAP7', 'Planck18', 'DESI_fiducial']]

    def __post_init__(self, cigale_cosmo_type):
        # CIGALE has used different cosmologies depending on the data release. Using the `cigale_cosmo_type`
        # initialization variable we will set the cosmology class appropriately.
        cigale_cosmologies = {'WMAP7': WMAP7, 'Planck18': Planck18, 'DESI_fiducial': DesiFiducial}
        self.cigale_cosmo = cigale_cosmologies[cigale_cosmo_type]


def read_config(config_path: Path | str) -> dict[str, dict[str, SpecProdInfo]]:
    """Read in the configuration file and parse it into a dictionary of data classes containing all configuration
    needed to create the catalog.

    Args:
        config_path:
            Path to the configuration file.
    Returns:
        Dictionary with configuration information with key named after the output catalog or sub-catalog.
    """

    with open(config_path, 'r') as f:
        config_info = yaml.safe_load(f)

    try:
        # Cast the nested dictionary in the configuration info as a SpecProdInfo data class to help with type checking.
        config_info = {survey_name: {survey_program: SpecProdInfo(name=f'{survey_name}_{survey_program}', **config)
                                     for survey_program, config in survey_config.items()}
                       for survey_name, survey_config in config_info.items()}
    except TypeError as e:
        # Casting into a data class also allows us to check all required data is present.
        raise KeyError(f'Required configuration keys were not found in the YAML file.') from e

    logger.debug(config_info)

    return config_info


def read_fastspecfit(specprod_info: SpecProdInfo) -> Table:
    """Reads and merges the FastSpecFit catalog extensions into a single table.

    Args:
        specprod_info:
            Data class with information about the targeted data release. Must include path to FastSpecFit catalog and
            lists of column names for each extension we wish to read in.

    Returns:
        Merged table of the two extensions.
    """

    # Read in the two extensions and cast as a table.
    fastspec_data_catalog = Table(fitsio.read(specprod_info.fast_spec,
                                              columns=specprod_info.fast_spec_data_cols, ext='FASTSPEC'))
    fastspec_meta_catalog = Table(fitsio.read(specprod_info.fast_spec,
                                              columns=specprod_info.fast_spec_meta_cols, ext='METADATA'))

    if specprod_info.fast_spec_specphot_cols is not None:
        # Only DR2/Loa will have this extension. At present, we only need the LOGMSTAR from it.
        fastspec_specphot_catalog = Table(fitsio.read(specprod_info.fast_spec,
                                                      columns=specprod_info.fast_spec_specphot_cols, ext='SPECPHOT'))
    else:
        # For non-DR2 catalogs, we'll just assign this catalog to an empty Table as it will pass through the hstack
        # without issue and minimizes special-case handling.
        fastspec_specphot_catalog = Table(data=None)

    # Remove any common columns between the extensions.
    fastspec_meta_catalog.remove_columns(set(specprod_info.fast_spec_data_cols)
                                         .intersection(specprod_info.fast_spec_meta_cols))

    if specprod_info.fast_spec_specphot_cols is not None:
        fastspec_specphot_catalog.remove_columns(set(specprod_info.fast_spec_data_cols)
                                                 .intersection(specprod_info.fast_spec_specphot_cols))

    # As all the extensions are already row-aligned we can do a fast hstack operation rather than a full join.
    fastspec_catalog = hstack([fastspec_data_catalog, fastspec_meta_catalog, fastspec_specphot_catalog])

    return fastspec_catalog


def read_input_catalogs(specprod_info: SpecProdInfo) -> Table:
    """Reads in the input catalogs and merges them into a single table to be used for AGN/Galaxy classification.

    Args:
        specprod_info:
            Data class with information about the targeted data release. Must include path names to relevant catalogs
            and associated data-release specific column names.

    Returns:
        Joined table of the three input catalogs.

    Raises:
        ValueError: Under any of the following conditions:

            - If the merged FastSpecFit + QSO-Maker catalog contains objects with redshifts :math:`z < 0.001`.
            - If the merged FastSpecFit + QSO-Maker catalog contains objects with zero coadd exposure time.
            - If the merged FastSpecFit + QSO-Maker + Redshift catalog contains non-"TGT" object types.

        OSError: On failure to open an input catalog file.
    """

    # Dummy assignments to protect against an extremely unlikely edge case
    fastphot_catalog = Table(data=None, names=['LOGMSTAR', 'LOGMSTAR_IVAR', 'RCHI2_PHOT'])
    cigale_catalog = Table(data=None, names=['LOGM', 'LOGM_ERR', 'AGNFRAC', 'CHI2', 'FLAG_MASSPDF'])

    try:
        # Read in and merge the FastSpecFit catalog extensions into a combined table
        fastspec_catalog = read_fastspecfit(specprod_info)

        # Read in the FastPhot catalog (Fuji does not have this catalog available)
        if specprod_info.fast_phot is not None:
            fastphot_catalog = Table(fitsio.read(specprod_info.fast_phot, ext=2, columns=specprod_info.fast_phot_cols))

        # Read in the CIGALE catalog (only Iron has this VAC at present)
        if specprod_info.cigale is not None:
            cigale_catalog = Table(fitsio.read(specprod_info.cigale, ext=1, columns=specprod_info.cigale_cols))

        # Read in the QSO-Maker catalog
        qso_maker_catalog = Table(fitsio.read(specprod_info.qso_maker, ext=1, columns=specprod_info.qso_maker_cols))

        # Read in the Redshift catalog (columns used will be the data-release specific columns and global columns)
        redshift_catalog = Table(fitsio.read(specprod_info.zcat, ext=1, columns=specprod_info.zcat_cols))
    except OSError as e:
        raise OSError('Error on reading an input catalog.') from e

    # Add QN_C_LINE_BEST to QSO-Maker catalog if not processing Iron (pre-computed)
    if 'QN_C_LINE_BEST' not in specprod_info.qso_maker_cols:
        qn_c_lines = ['C_LYA', 'C_CIV', 'C_CIII', 'C_MgII', 'C_Hbeta', 'C_Halpha']
        all_c_lines = np.vstack([qso_maker_catalog[c_line_col] for c_line_col in qn_c_lines]).T
        qso_maker_catalog['QN_C_LINE_BEST'] = np.nanmax(all_c_lines, axis=1)

    # Rename FastSpec columns to not clash and be identifiable with the FastPhot or CIGALE versions
    fastspec_catalog.rename_columns(
        ['LOGMSTAR', 'LOGMSTAR_IVAR', 'RCHI2', 'RCHI2_LINE', 'RCHI2_CONT', 'RCHI2_PHOT'],
        ['LOGMSTAR_FASTSPEC', 'LOGMSTAR_IVAR_FASTSPEC',
         'RCHI2_FASTSPEC', 'RCHI2_LINE_FASTSPEC', 'RCHI2_CONT_FASTSPEC', 'RCHI2_PHOT_FASTSPEC'])

    # We want to preserve the redshift columns from QSO-Maker separately from FastSpecFit's columns
    qso_maker_catalog.rename_columns(['Z', 'ZERR', 'SPECTYPE'],
                                     ['Z_QSOM', 'ZERR_QSOM', 'SPECTYPE_QSOM'])

    # Rename the redshift error column from the Redshift catalog to reflect that it's from Redrock
    redshift_catalog.rename_columns(['ZERR'], ['ZERR_RR'])

    # Rename the CIGALE columns
    if specprod_info.cigale is not None:
        cigale_catalog.rename_columns(['LOGM', 'LOGM_ERR', 'AGNFRAC', 'CHI2', 'FLAG_MASSPDF'],
                                      ['LOGMSTAR_CIGALE', 'LOGMSTAR_ERR_CIGALE', 'AGNFRAC_CIGALE', 'CHI2_CIGALE',
                                       'FLAG_MASSPDF_CIGALE'])

    # Rename the FastPhot columns
    if specprod_info.fast_phot is not None:
        fastphot_catalog.rename_columns(['LOGMSTAR', 'LOGMSTAR_IVAR', 'RCHI2_PHOT'],
                                        ['LOGMSTAR_FASTPHOT', 'LOGMSTAR_IVAR_FASTPHOT', 'RCHI2_PHOT_FASTPHOT'])

    # Main identifiers for Joins
    keys_for_join = ['TARGETID', 'SURVEY', 'PROGRAM']

    # Join FastSpecFit with QSO-Maker
    desi_catalog = join(fastspec_catalog, qso_maker_catalog, keys=keys_for_join, join_type='left')
    logger.debug(f'After FSF + QSOM: {np.unique(desi_catalog["SURVEY"])}')

    # Test for consistency
    try:
        assert all(desi_catalog['Z'] > 0.001)
    except AssertionError as e:
        raise ValueError('Joined FastSpecFit + QSO-Maker catalog contains objects z < 0.001') from e

    try:
        assert all(desi_catalog['COADD_EXPTIME'] > 0.0)
    except AssertionError as e:
        raise ValueError('Joined FastSpecFit + QSO-Maker catalog contains objects with zero coadd exposure time') from e

    # Join the FastSpecFit+QSO-Maker catalog with the redshift catalog
    desi_catalog = join(desi_catalog, redshift_catalog, keys=keys_for_join, join_type='left')
    logger.debug(f'After (FSF + QSOM) + Zcatalog : {np.unique(desi_catalog["SURVEY"])}')

    # Join the CIGALE catalog (if available)
    if specprod_info.cigale is not None:
        desi_catalog = join(desi_catalog, cigale_catalog, keys=keys_for_join, join_type='left')

    # Join the FastPhot catalog (if available)
    if specprod_info.fast_phot is not None:
        desi_catalog = join(desi_catalog, fastphot_catalog, keys=keys_for_join, join_type='left')

    # Test for consistency
    try:
        assert all(desi_catalog['OBJTYPE'] == 'TGT')
    except AssertionError as e:
        raise ValueError('Joined FastSpecFit + QSO-Maker + Redshift catalog contains non-"TGT" object types') from e

    return desi_catalog


def apply_cosmology_correction_mstar(input_table: Table, specprod_info: SpecProdInfo) -> Table:
    """Normalizes the cosmologies used to compute the stellar masses in the parent input catalogs to the DESI fiducial
    cosmology

    Args:
        input_table:
            Table containing stellar mass measurements.
        specprod_info:
            Data class with information about the targeted data release. Must include information about the cosmologies
            used for each of the relevant parent input catalogs.

    Returns:
        Table with stellar masses normalized to the same cosmology.
    """

    # Define the cosmologies from the input catalogs
    fastspec_cosmo = specprod_info.fast_spec_cosmo
    fastphot_cosmo = specprod_info.fast_phot_cosmo
    cigale_cosmo = specprod_info.cigale_cosmo

    # Extract the relevant columns from the table
    z = input_table['Z']
    fastspec_log_mstar = input_table['LOGMSTAR_FASTSPEC']
    fastphot_log_mstar = input_table['LOGMSTAR_FASTPHOT']
    cigale_log_mstar = input_table['LOGMSTAR_CIGALE']

    # Normalize all stellar masses to the DESI fiducial cosmology replacing the values in the catalog with the
    # normalized versions
    input_table['LOGMSTAR_FASTSPEC'] = fastspec_log_mstar + np.log10(
        little_h_conversion(z, input_cosmo=fastspec_cosmo, target_cosmo=DesiFiducial))
    input_table['LOGMSTAR_FASTPHOT'] = fastphot_log_mstar + np.log10(
        little_h_conversion(z, input_cosmo=fastphot_cosmo, target_cosmo=DesiFiducial))
    input_table['LOGMSTAR_CIGALE'] = cigale_log_mstar + np.log10(
        little_h_conversion(z, input_cosmo=cigale_cosmo, target_cosmo=DesiFiducial))

    return input_table


def apply_quality_checks(input_table: Table, aon_cut: int | float = 1, mask_value: int | float = 0) -> Table:
    r"""Applies quality checks on the FastSpecFit measurements and applies modifications to the specified table column
    to indicate that given associated measurement from FastSpecFit is not reliable enough to use in AGN/Galaxy
    diagnostics.

    Notes:
        We will apply a mask value on the associated line flux inverse variance column for rows that do not meet our
        quality cut of line amplitude over noise threshold. Amplitude over noise is defined as

        :math:`\text{AoN} = \text{LINENAME\_AMP} \cdot \sqrt{\text{LINENAME\_CONT\_IVAR}}`

        where :math:`\text{LINENAME\_AMP}` is the emission line amplitude and :math:`\text{LINENAME\_CONT\_IVAR}` is
        the inverse variance on the continuum measured at the line center.

    Args:
        input_table:
            Table containing spectroscopic and photometric emission line information.
        aon_cut:
            Amplitude over Noise cut threshold qualifying a line measurement for use in diagnostics.
        mask_value:
            Value to apply to line ``LINENAME_FLUX_IVAR`` entry if a measurement fails the ``aon_cut`` threshold.

    Returns:
        Input table with quality checks applied to the LINENAME_FLUX_IVAR columns.
    """

    # Get a list of all emission line measurements included in the catalog
    line_name_pattern = re.compile(r'.+?(?=_FLUX_IVAR)')

    line_names = []
    for colname in input_table.colnames:
        if (line_name_match := line_name_pattern.search(colname)) is not None:
            line_names.append(line_name_match.group())

    # Go through all lines and apply AoN cut individually
    for line_name in line_names:
        # For each measurement compute the Amplitude over Noise
        aon = input_table[f'{line_name}_AMP'] * np.sqrt(input_table[f'{line_name}_CONT_IVAR'])

        # Apply the mask for all rows that do not meet the AoN threshold
        input_table[f'{line_name}_FLUX_IVAR'] = np.where(aon >= aon_cut, input_table[f'{line_name}_FLUX_IVAR'],
                                                         mask_value)

    return input_table


def apply_agngal_class(input_table: Table, agnmask_defs: Path | str) -> Table:
    """Applies the AGN/Galaxy classification definitions and adds bitmasks to the input table.

    Args:
        input_table:
            Table containing spectroscopic and photometric fluxes and inverse variances.
        agnmask_defs:
            Path to YAML file containing AGN/Galaxy classification definitions.

    Returns:
        Input table with AGN/Galaxy classification bitmask columns added.
    """

    # Define target minimum SNR thresholds
    emission_line_snr = 3
    equivalent_width_snr = 3
    whan_ew_snr = 1
    wise_snr = 3

    # Read in the bit mask definitions
    agn_maskbits, uv_opt_type, ir_type = agn_masks.get_agn_maskbits(agnmask_defs)

    # Apply the AGN_MASKBITS to the catalog
    desi_catalog = agn_masks.update_agn_maskbits(input_table, agn_maskbits, snr=emission_line_snr,
                                                 snr_oi=emission_line_snr, snr_wise=wise_snr, kewley01=False)

    # Apply the BROADLINE maskbits in OPT_UV_TYPE
    desi_catalog = agn_masks.update_broad_lines(desi_catalog, uv_opt_type, snr=emission_line_snr)

    # Apply the BPT UV_OPT_TYPE maskbits
    desi_catalog = agn_masks.update_agntype_nii_bpt(desi_catalog, uv_opt_type, snr=emission_line_snr)
    desi_catalog = agn_masks.update_agntype_sii_bpt(desi_catalog, uv_opt_type, snr=emission_line_snr, kewley01=False)
    desi_catalog = agn_masks.update_agntype_oi_bpt(desi_catalog, uv_opt_type, snr=emission_line_snr,
                                                   snr_oi=emission_line_snr, kewley01=False)

    # Apply the non-BPT optical maskbits
    desi_catalog = agn_masks.update_agntype_whan(desi_catalog, uv_opt_type, snr=emission_line_snr, snr_ew=whan_ew_snr)
    desi_catalog = agn_masks.update_agntype_blue(desi_catalog, uv_opt_type, snr=equivalent_width_snr)
    if 'LOGMSTAR_FASTPHOT' in input_table.colnames:
        desi_catalog = agn_masks.update_agntype_mex(desi_catalog, uv_opt_type, mstar_catname='FASTPHOT',
                                                    snr=emission_line_snr)
    if 'LOGMSTAR_CIGALE' in input_table.colnames:
        desi_catalog = agn_masks.update_agntype_mex(desi_catalog, uv_opt_type, mstar_catname='CIGALE',
                                                    snr=emission_line_snr)
    desi_catalog = agn_masks.update_agntype_kex(desi_catalog, uv_opt_type, snr=emission_line_snr)
    # desi_catalog = agn_masks.update_agntype_heii(desi_catalog, uv_opt_type, snr=emission_line_snr)  # BF: Deactivating until further investigation can be done on this.
    desi_catalog = agn_masks.update_agntype_nev(desi_catalog, uv_opt_type, snr=emission_line_snr)

    # Apply the WISE IR-selection maskbits
    desi_catalog = agn_masks.update_agntype_wise_jarrett11(desi_catalog, ir_type, snr=wise_snr)
    desi_catalog = agn_masks.update_agntype_wise_stern12(desi_catalog, ir_type, snr=wise_snr)
    desi_catalog = agn_masks.update_agntype_wise_mateos12(desi_catalog, ir_type, snr=wise_snr)
    desi_catalog = agn_masks.update_agntype_wise_assef18_r(desi_catalog, ir_type, snr=wise_snr, reliability=90)
    desi_catalog = agn_masks.update_agntype_wise_yao20(desi_catalog, ir_type, snr=wise_snr)
    desi_catalog = agn_masks.update_agntype_wise_hviding22(desi_catalog, ir_type, snr=wise_snr)

    return desi_catalog


def output_processing(input_table: Table, output_filename: str, specprod_info: SpecProdInfo) -> None:
    """Processes catalog for final write out.

    Args:
        input_table:
            Table with AGN/Galaxy classification bit masks present.
        output_filename:
            Path to the output FITS file.
        specprod_info:
            Data class with all information needed for targeted data release. Must include the output column lists and
            the paths to the unit definitions.
    """

    # Create the FITS HDU list structure and write out file
    primary_hdu = fits.PrimaryHDU()
    agn_gal_table_hdu = fits.BinTableHDU(input_table[specprod_info.output_cols_ext1], name='AGNCAT')
    flux_table_hdu = fits.BinTableHDU(input_table[specprod_info.output_cols_ext2], name='AUXDATA')
    hdu_list = fits.HDUList([primary_hdu, agn_gal_table_hdu, flux_table_hdu])
    hdu_list.writeto(output_filename, overwrite=True, checksum=True)

    # Read in unit definitions from file
    out_ext1_units, _ = load_yml_units(specprod_info.output_ext1_unit_defs)
    out_ext2_units, _ = load_yml_units(specprod_info.output_ext2_unit_defs)

    # We will use the ``annotate_fits`` function to add units to the extensions.
    annotate_fits(output_filename, extension=1, output=output_filename, units=out_ext1_units, validate=False,
                  overwrite=True)
    annotate_fits(output_filename, extension=2, output=output_filename, units=out_ext2_units, validate=False,
                  overwrite=True)


def merge_output_catalogs(catalog_directory: Path | str, merged_output_filename: Path | str, ext1_unit_defs: Path | str,
                          ext2_unit_defs: Path | str) -> None:
    """Merges output catalogs into a single FITS file.
    Args:
        catalog_directory:
            Path to directory containing the individual Survey-Program[-HEALPix] catalogs.
        merged_output_filename:
            Path to output the merged catalog as a FITS file.
        ext1_unit_defs:
            Path to YAML file containing the definitions of extension column units we wish to add to the output file.
        ext2_unit_defs:
            Path to YAML file containing the definitions of extension column units we wish to add to the output file.
    """

    # Ensure the directory path is a Path object
    catalog_directory = Path(catalog_directory)

    # Read in and merge the subcatalogs into a single table (per extension)
    full_catalog_ext1 = []
    full_catalog_ext2 = []
    for fname in catalog_directory.iterdir():
        subcat_ext1 = Table(fitsio.read(str(fname), ext=1))
        subcat_ext2 = Table(fitsio.read(str(fname), ext=2))

        full_catalog_ext1.append(subcat_ext1)
        full_catalog_ext2.append(subcat_ext2)

    full_catalog_ext1 = vstack(full_catalog_ext1)
    full_catalog_ext2 = vstack(full_catalog_ext2)

    # Write the file to disk
    primary_hdu = fits.PrimaryHDU()
    full_catalog_ext1_hdu = fits.BinTableHDU(full_catalog_ext1, name='AGNCAT')
    full_catalog_ext2_hdu = fits.BinTableHDU(full_catalog_ext2, name='AUXDATA')
    hdu_list = fits.HDUList([primary_hdu, full_catalog_ext1_hdu, full_catalog_ext2_hdu])
    hdu_list.writeto(merged_output_filename, overwrite=True, checksum=True)

    # We will need to rerun the unit annotations on this new catalog file as they will not be preserved
    out_ext1_units, _ = load_yml_units(ext1_unit_defs)
    out_ext2_units, _ = load_yml_units(ext2_unit_defs)

    annotate_fits(str(merged_output_filename), extension=1, output=str(merged_output_filename), units=out_ext1_units,
                  validate=False, overwrite=True)
    annotate_fits(str(merged_output_filename), extension=2, output=str(merged_output_filename), units=out_ext2_units,
                  validate=False, overwrite=True)


def build_agngal_catalog(specprod_info: SpecProdInfo, output_filename: str) -> None:
    """Builds the DESI AGN/Galaxy Classification VAC.

    Args:
        specprod_info:
            Data class containing all necessary configuration information to build the data release catalog.
        output_filename:
            Path to output FITS file.

    """

    # Build the initial input catalog
    desi_table = read_input_catalogs(specprod_info=specprod_info)

    # Apply the quality cuts to the catalog
    desi_table = apply_quality_checks(desi_table, aon_cut=1, mask_value=0)

    # Apply all AGN/Galaxy classifications and build BitMask columns
    desi_table = apply_agngal_class(input_table=desi_table, agnmask_defs=specprod_info.agn_bitmask_defs)
    logger.debug(f'Before write out: {np.unique(desi_table['SURVEY'])}')

    # Write out file to disk
    output_processing(input_table=desi_table, output_filename=output_filename, specprod_info=specprod_info)


if __name__ == "__main__":
    # Set multiprocessing spawn method per NERSC recommendation.
    mp.set_start_method('spawn')

    # Provide CLI arguments for easy execution via SLURM scripts.
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', required=True, help='Path to configuration file.', type=Path)
    parser.add_argument('-o', '--output', required=True, help='Path to output directory.', type=Path)
    parser.add_argument('-v', '--version', required=True, help='Version number of catalog.', type=float)
    parser.add_argument('--testing', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--testing-pp', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--merge', dest='merge_filename',
                        help='If given, will merge the subcatalogs into a single catalog with the provided filename.',
                        type=Path)
    args = parser.parse_args()

    # Read in the configuration file
    spec_prod_info = read_config(args.config)

    if 'fuji' in spec_prod_info.keys():
        spec_prod = 'fuji'
    elif 'iron' in spec_prod_info.keys():
        spec_prod = 'iron'
    elif 'loa' in spec_prod_info.keys():
        spec_prod = 'loa'
    else:
        raise ValueError(f'Invalid data release in configuration: {list(spec_prod_info.keys())}')

    # Due to size and complexity, DR2/Loa needs to be handled by parallel processing compared to previous DRs.
    if args.testing:
        single_test_info = spec_prod_info['loa']['sv1-bright']
        build_agngal_catalog(single_test_info, args.output)

    elif args.testing_pp:
        # To test parallel processing we will regenerate a Loa version of EDR.
        edr_catalog_set = ['cmx-other',
                           'special-backup', 'special-bright', 'special-dark',
                           'sv1-backup', 'sv1-bright', 'sv1-dark', 'sv1-other',
                           'sv2-backup', 'sv2-bright', 'sv2-dark',
                           'sv3-backup', 'sv3-bright', 'sv3-dark']
        testing_info_set = {'loa': {survey_program: config_info
                                    for survey_program, config_info in spec_prod_info['loa'].items()
                                    if survey_program in edr_catalog_set}}
        output_filenames = [str(args.output / Path(f'desi_agngal_loa_{survey_program}.fits'))
                            for survey_program in testing_info_set['loa'].keys()]

        with mp.Pool() as pool:
            result = pool.starmap_async(build_agngal_catalog,
                                        zip(testing_info_set['loa'].values(), output_filenames))
            result.get()

    else:
        # We need to assign unique output filenames for Loa catalogs based on the input catalog names.
        output_filenames = [str(args.output / Path(f'desi_agngal_{spec_prod}_{survey_program}_v{args.version}.fits'))
                            for survey_program in spec_prod_info[spec_prod].keys()]

        # Run all catalog operations in parallel simultaneously
        with mp.Pool() as pool:
            result = pool.starmap_async(build_agngal_catalog,
                                        zip(spec_prod_info[spec_prod].values(), output_filenames))
            result.get()

        if args.merge_filename is not None:
            # Need to retrieve the unit definition file names stored in the SpecProdInfo object
            subcatalog_name = list(spec_prod_info[spec_prod].keys())[0]
            ext1_unit_defs_fname = spec_prod_info[spec_prod][subcatalog_name].output_ext1_unit_defs
            ext2_unit_defs_fname = spec_prod_info[spec_prod][subcatalog_name].output_ext2_unit_defs

            merge_output_catalogs(catalog_directory=args.output, merged_output_filename=args.merged_filename,
                                  ext1_unit_defs=ext1_unit_defs_fname, ext2_unit_defs=ext2_unit_defs_fname)
