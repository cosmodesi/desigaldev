"""
generate_agngal_config.py
Author: Benjamin Floyd

This script generates the YAML configuration files used to generate the DESI AGN/Galaxy Classification VACs for all
major data releases/specprods.

These files will contain all necessary paths to input files and the required column definitions for each data release.
"""
import os
import re
from itertools import groupby
from pathlib import Path

import yaml

DESI_ROOT_RO = os.getenv('DESI_ROOT_READONLY', None)
DESI_ROOT = os.getenv('DESI_ROOT', None)

# Dictionary containing all the possible catalog directory types in specproc_info
CATALOG_DIR_KEYS: dict[str, str] = {
    'fast_spec': 'fast_spec_dir',
    'qso_maker': 'qso_maker_dir',
    'zcat': 'zcat_dir',
    'fast_phot': 'fast_phot_dir',
    'cigale': 'cigale_dir',
}

def generate_config(specprod_info: dict[str, str | Path | list[str]], universal_info: dict[str, str | list[str]],
                        config_file_name: Path, specprod_name: str):
    """Processes the suite of catalogs into configuration structures.

    Args:
        specprod_info:
            Dictionary containing paths to directories to find the relevant catalogs for the data release. Additionally,
            any associated data-release specific column names that should be included in the final configuration.
        universal_info:
            Dictionary containing paths to find the relevant files or input and output catalog column names that are
            universal to all data releases.
        config_file_name:
            Path to output configuration file containing all relevant information to build the targeted data release
            VAC.
        specprod_name:
            Name to assign the top-level label of the dictionary/yaml file.

    Returns:
        Configuration information matching required path names and column names for catalog input.
        Each configuration structure is identified by the DESI ``<Survey>-<Program>[-nside1-hp<HEALPix>]`` naming scheme
         e.g., "main-dark-nside1-hp00" or "sv1-bright".
    """

    # Define a RegEx pattern for the file grouping names
    file_pattern = re.compile(r'(cmx|main|special|sv1|sv2|sv3)[-_](backup|bright|dark|other)([-_]nside1[-_]hp[0-9]*)?')

    # Collect the paths to all the main input catalogs
    all_catalogs = [*list(specprod_info['fast_spec_dir'].glob('*.fits')),
                    *list(specprod_info['qso_maker_dir'].glob('*.fits')),
                    *list(specprod_info['zcat_dir'].glob('*.fits'))]

    # Add the additional input catalogs if they exist for the specprod
    if 'fast_phot_dir' in specprod_info:
        all_catalogs.extend(specprod_info['fast_phot_dir'].glob('*.fits'))
    if 'cigale_dir' in specprod_info:
        all_catalogs.extend(specprod_info['cigale_dir'].glob('*.fits'))

    # Group all the input catalogs by survey-program-healpix into a dictionary of lists of file paths
    all_catalogs = sorted([file_path for file_path in all_catalogs if file_pattern.search(str(file_path))],
                          key=lambda f: file_pattern.search(str(f).replace('_', '-')).group(0))
    all_catalogs_grp = groupby(all_catalogs, key=lambda f: file_pattern.search(str(f).replace('_', '-')).group(0))
    all_catalogs_dict = {catalog_name: list(file_paths) for catalog_name, file_paths in all_catalogs_grp}

    # Remove the full "main-bright" and "main-dark" entries in our grouped dictionary.
    # Due to extra files being present in QSO-Maker directory.
    if ('main-bright' in all_catalogs_dict) or ('main-dark' in all_catalogs_dict):
        del all_catalogs_dict['main-bright']
        del all_catalogs_dict['main-dark']

    # Convert the lists of file paths into dictionaries sorted by catalog type
    data_release_info = {survey_program: catalog_paths(cat_paths, specprod_info)
                         for survey_program, cat_paths in all_catalogs_dict.items()}

    # Add any other keys specific to a data release but not a catalog path or columns
    extra_data_release_info = {label: info for label, info, in specprod_info.items()
                               if ('dir' not in label) and ('cols' not in label)}

    # Extract all data for all the column data common to all survey-program(-healpix) subcatalogs
    all_survey_program_info = {label: info for label, info in specprod_info.items() if 'cols' in label}

    # Merge the column lists between the data release-specific and universal lists.
    merged_column_lists = {list_name: [*universal_info[list_name], *all_survey_program_info[list_name],]
                           for list_name in set(all_survey_program_info.keys()).intersection(universal_info.keys())}

    # To each survey-program(-healpix) subcatalog, union the universal info dictionary.
    data_release_info = {f'{specprod_name}': {survey_program: survey_program_info | all_survey_program_info
                                                              | universal_info | merged_column_lists
                                                              | extra_data_release_info
                                              for survey_program, survey_program_info in data_release_info.items()}}

    # Write the configuration to file
    with open(config_file_name, 'w') as config_file:
        yaml.safe_dump(data_release_info, config_file)


def catalog_paths(file_paths: list[Path], specprod_info: dict[str, str | Path | list[str]]) -> dict[str, str]:
    """Parse a list of file paths into a dictionary with keys matching the expected dispatch pattern

    Args:
        file_paths:
            A list of file paths describing the path name to the input catalogs.
        specprod_info:
            A dictionary containing keys indicating the paths to the directories for the associated catalogs. This will
            be used to filter the paths into the appropriate categories.

    Returns:
        A dictionary with structure matching the expected dispatch patterns for input catalogs.

    Raises:
        ValueError: If a path not matching the correct parent directories is found.
    """

    # Reverse lookup: directory -> catalog name, only for directories that are present
    dir_to_catalog = {Path(specprod_info[dir_key]): catalog
                      for catalog, dir_key in CATALOG_DIR_KEYS.items()
                      if specprod_info.get(dir_key) is not None}

    file_dict = {}
    for file_path in file_paths:
        catalog = dir_to_catalog.get(file_path.parent)
        if catalog is None:
            raise ValueError(f'Unknown path: {file_path}')
        file_dict[catalog] = str(file_path)

    return file_dict


# First we want to build a dispatch pattern to handle the various file selections between data releases
# EDR
fuji_info = {
    # QSO-Maker catalog from Edmonds catalog keeping all columns
    # 'qso_maker': f'{DESI_ROOT_RO}/users/edmondc/QSO_catalog/fuji/QSO_cat_fuji_healpix_all_targets_v2.fits',
    'qso_maker_dir': Path(f'{DESI_ROOT_RO}/science/gqp/agncatalog/edr/input_catalogs/qsom'),

    # FastSpecFit catalog
    # 'fast_spec': f'{DESI_ROOT_RO}/spectro/fastspecfit/fuji/v3.2/catalogs/fastspec-fuji.fits',
    'fast_spec_dir': Path(f'{DESI_ROOT_RO}/public/edr/vac/edr/fastspecfit/fuji/v3.2/catalogs'),
    'fast_spec_data_cols': ['LOGMSTAR',  'RCHI2', 'RCHI2_LINE', 'RCHI2_CONT', 'RCHI2_PHOT'],

    # CIGALE catalog
    'cigale_dir': Path(f'{DESI_ROOT_RO}/science/gqp/agncatalog/edr/input_catalogs/cigale'),
    'cigale_cols': ['TARGETID', 'SURVEY', 'PROGRAM', 'LOGM', 'LOGM_ERR', 'AGNFRAC', 'CHI2', 'FLAG_MASSPDF'],

    # Redshift catalog
    # 'zcat': f'{DESI_ROOT_RO}/public/edr/vac/edr/zcat/fuji/v1.0/zall-pix-edr-vac.fits',
    'zcat_dir': Path(f'{DESI_ROOT_RO}/science/gqp/agncatalog/edr/input_catalogs/zcat'),
    'zcat_cols': ['TARGETID', 'SURVEY', 'PROGRAM', 'HEALPIX', 'ZERR', 'TSNR2_LRG', 'SV_NSPEC', 'SV_PRIMARY',
                  'ZCAT_NSPEC', 'ZCAT_PRIMARY', 'MIN_MJD', 'MEAN_MJD', 'MAX_MJD', 'OBJTYPE'],

    # Output catalog extension 1 column names
    'output_cols_ext1': ['TARGETID', 'SURVEY', 'PROGRAM', 'HEALPIX',
                         'Z', 'ZWARN', 'Z_RR', 'ZERR_RR', 'Z_QSOM', 'ZERR_QSOM', 'Z_QN', 'QN_C_LINE_BEST',
                         'DELTACHI2',
                         'SPECTYPE',
                         'AGN_MASKBITS', 'OPT_UV_TYPE', 'IR_TYPE',
                         'COADD_FIBERSTATUS', 'TARGET_RA', 'TARGET_DEC', 'LS_ID',
                         'MIN_MJD', 'MEAN_MJD', 'MAX_MJD', 'COADD_NUMEXP', 'COADD_EXPTIME',
                         'SV_PRIMARY', 'ZCAT_PRIMARY',
                         'DESI_TARGET', 'SCND_TARGET', 'BGS_TARGET', 'CMX_TARGET',
                         'SV1_DESI_TARGET', 'SV2_DESI_TARGET', 'SV3_DESI_TARGET',
                         'SV1_BGS_TARGET', 'SV2_BGS_TARGET', 'SV3_BGS_TARGET',
                         'SV1_SCND_TARGET', 'SV2_SCND_TARGET', 'SV3_SCND_TARGET'],

    # Set cosmology used for CIGALE
    'cigale_cosmo_type': 'WMAP7'
}

# DR1
iron_info = {
    # QSO-Maker catalog
    'qso_maker_dir': Path(f'{DESI_ROOT_RO}/science/gqp/agncatalog/dr1/input_catalogs/qsom'),

    # FastSpecFit catalog
    'fast_spec_dir': Path(f'{DESI_ROOT_RO}/public/dr1/vac/dr1/fastspecfit/iron/v4.0/catalogs'),
    'fast_spec_specphot_cols': ['TARGETID', 'PROGRAM', 'SURVEY', 'LOGMSTAR', 'LOGMSTAR_IVAR',
                                'RCHI2', 'RCHI2_LINE', 'RCHI2_CONT', 'RCHI2_PHOT'],

    # FastPhot Catalog
    'fast_phot_dir': Path(f'{DESI_ROOT_RO}/public/dr1/vac/dr1/fastphot/iron/v2.0/catalogs'),
    'fast_phot_cols': ['TARGETID', 'SURVEY', 'PROGRAM', 'LOGMSTAR', 'LOGMSTAR_IVAR', 'RCHI2_PHOT'],

    # CIGALE catalog
    'cigale_dir': Path(f'{DESI_ROOT_RO}/science/gqp/agncatalog/dr1/input_catalogs/cigale'),
    'cigale_cols': ['TARGETID', 'SURVEY', 'PROGRAM', 'LOGM', 'LOGM_ERR', 'AGNFRAC', 'CHI2', 'FLAG_MASSPDF'],

    # Redshift catalog
    'zcat_dir': Path(f'{DESI_ROOT_RO}/science/gqp/agncatalog/dr1/input_catalogs/zcat'),
    'zcat_cols': ['TARGETID', 'SURVEY', 'PROGRAM', 'HEALPIX', 'ZERR', 'TSNR2_LRG', 'ZCAT_NSPEC',
                  'ZCAT_PRIMARY', 'SV_NSPEC', 'SV_PRIMARY', 'MAIN_PRIMARY', 'MAIN_NSPEC', 'MIN_MJD', 'MEAN_MJD',
                  'MAX_MJD', 'OBJTYPE'],

    # Output catalog extension 1 column names
    'output_cols_ext1': ['TARGETID', 'SURVEY', 'PROGRAM', 'HEALPIX',
                         'Z', 'ZWARN', 'Z_RR', 'ZERR_RR', 'Z_QSOM', 'ZERR_QSOM', 'Z_QN', 'QN_C_LINE_BEST',
                         'DELTACHI2',
                         'SPECTYPE',
                         'AGN_MASKBITS', 'OPT_UV_TYPE', 'IR_TYPE',
                         'COADD_FIBERSTATUS', 'TARGET_RA', 'TARGET_DEC', 'LS_ID',
                         'MIN_MJD', 'MEAN_MJD', 'MAX_MJD', 'COADD_NUMEXP', 'COADD_EXPTIME',
                         'SV_PRIMARY', 'MAIN_PRIMARY', 'ZCAT_PRIMARY',
                         'DESI_TARGET', 'SCND_TARGET', 'BGS_TARGET', 'CMX_TARGET',
                         'SV1_DESI_TARGET', 'SV2_DESI_TARGET', 'SV3_DESI_TARGET',
                         'SV1_BGS_TARGET', 'SV2_BGS_TARGET', 'SV3_BGS_TARGET',
                         'SV1_SCND_TARGET', 'SV2_SCND_TARGET', 'SV3_SCND_TARGET'],

    # Output catalog extension 2 column names
    'output_cols_ext2': ['LOGMSTAR_IVAR_FASTSPEC',
                         'LOGMSTAR_FASTPHOT', 'LOGMSTAR_IVAR_FASTPHOT', 'RCHI2_PHOT_FASTPHOT',
                         'LOGMSTAR_CIGALE', 'LOGMSTAR_ERR_CIGALE', 'AGNFRAC_CIGALE', 'CHI2_CIGALE',
                         'FLAG_MASSPDF_CIGALE'],

    # Set cosmology used for CIGALE
    'cigale_cosmo_type': 'Planck18'
}

# DR2
loa_base_info = {
    # QSO-Maker
    'qso_maker_dir': Path(f'{DESI_ROOT_RO}/science/gqp/agncatalog/qsomaker/loa'),

    # FastSpecFit Catalog
    'fast_spec_dir': Path(f'{DESI_ROOT_RO}/vac/dr2/fastspecfit/loa/v2.0/catalogs'),
    'fast_spec_specphot_cols': ['TARGETID', 'PROGRAM', 'SURVEY', 'LOGMSTAR', 'LOGMSTAR_IVAR',
                                'RCHI2', 'RCHI2_LINE', 'RCHI2_CONT', 'RCHI2_PHOT'],

    # FastPhot Catalog
    'fast_phot_dir': Path(f'{DESI_ROOT_RO}/vac/dr2/fastphot/loa/v2.0/catalogs'),
    'fast_phot_cols': ['TARGETID', 'SURVEY', 'PROGRAM', 'LOGMSTAR', 'LOGMSTAR_IVAR', 'RCHI2_PHOT'],

    # CIGALE catalog
    'cigale_dir': Path(f'{DESI_ROOT_RO}/science/gqp/stellar_masses_sed_cigale_agn/loa/v1.0'),
    'cigale_cols': ['TARGETID', 'SURVEY', 'PROGRAM', 'LOGM', 'LOGM_ERR', 'AGNFRAC', 'CHI2', 'FLAG_MASSPDF'],

    # Redshift Catalog
    'zcat_dir': Path(f'{DESI_ROOT_RO}/science/gqp/agncatalog/zpix_nside1/loa/v1'),
    'zcat_cols': ['TARGETID', 'SURVEY', 'PROGRAM', 'HEALPIX', 'ZERR', 'TSNR2_LRG', 'ZCAT_NSPEC',
                  'ZCAT_PRIMARY', 'SV_NSPEC', 'SV_PRIMARY', 'MAIN_PRIMARY', 'MAIN_NSPEC', 'MIN_MJD', 'MEAN_MJD',
                  'MAX_MJD', 'OBJTYPE'],

    # Output catalog extension 1 column names
    'output_cols_ext1': ['TARGETID', 'SURVEY', 'PROGRAM', 'HEALPIX',
                         'Z', 'ZWARN', 'Z_RR', 'ZERR_RR', 'Z_QSOM', 'ZERR_QSOM', 'Z_QN', 'QN_C_LINE_BEST',
                         'DELTACHI2',
                         'SPECTYPE',
                         'AGN_MASKBITS', 'OPT_UV_TYPE', 'IR_TYPE',
                         'COADD_FIBERSTATUS', 'TARGET_RA', 'TARGET_DEC', 'LS_ID',
                         'MIN_MJD', 'MEAN_MJD', 'MAX_MJD', 'COADD_NUMEXP', 'COADD_EXPTIME',
                         'SV_PRIMARY', 'MAIN_PRIMARY', 'ZCAT_PRIMARY',
                         'DESI_TARGET', 'SCND_TARGET', 'BGS_TARGET', 'CMX_TARGET',
                         'SV1_DESI_TARGET', 'SV2_DESI_TARGET', 'SV3_DESI_TARGET',
                         'SV1_BGS_TARGET', 'SV2_BGS_TARGET', 'SV3_BGS_TARGET',
                         'SV1_SCND_TARGET', 'SV2_SCND_TARGET', 'SV3_SCND_TARGET'],

    # Output catalog extension 2 column names
    'output_cols_ext2': ['LOGMSTAR_IVAR_FASTSPEC',
                         'LOGMSTAR_FASTPHOT', 'LOGMSTAR_IVAR_FASTPHOT', 'RCHI2_PHOT_FASTPHOT',
                         'LOGMSTAR_CIGALE', 'LOGMSTAR_ERR_CIGALE', 'AGNFRAC_CIGALE', 'CHI2_CIGALE',
                         'FLAG_MASSPDF_CIGALE'],

    # Set cosmology used for CIGALE
    'cigale_cosmo_type': 'DESI_fiducial'
}

all_data_release_info = {
    # AGN BitMask Definitions file
    'agn_bitmask_defs': f'{DESI_ROOT_RO}/science/gqp/agncatalog/code/AgnCats/py/configs/agnmask.yaml',

    # Output file unit definitions files
    'output_ext1_unit_defs': f'{DESI_ROOT_RO}/science/gqp/agncatalog/code/AgnCats/py/configs/ext1_units.yaml',
    'output_ext2_unit_defs': f'{DESI_ROOT_RO}/science/gqp/agncatalog/code/AgnCats/py/configs/ext2_units.yaml',

    # Universal input catalog column names
    'fast_spec_data_cols': ['TARGETID', 'PROGRAM', 'SURVEY',
                            'CIV_1549_FLUX', 'CIV_1549_FLUX_IVAR', 'CIV_1549_SIGMA', 'CIV_1549_AMP', 'CIV_1549_CONT_IVAR',
                            'MGII_2796_FLUX', 'MGII_2796_FLUX_IVAR', 'MGII_2796_SIGMA', 'MGII_2796_AMP', 'MGII_2796_CONT_IVAR',
                            'MGII_2803_FLUX', 'MGII_2803_FLUX_IVAR', 'MGII_2803_SIGMA', 'MGII_2803_AMP', 'MGII_2803_CONT_IVAR',
                            'NEV_3426_FLUX', 'NEV_3426_FLUX_IVAR', 'NEV_3426_AMP', 'NEV_3426_CONT_IVAR',
                            'OII_3726_FLUX', 'OII_3726_FLUX_IVAR', 'OII_3726_EW', 'OII_3726_EW_IVAR', 'OII_3726_AMP', 'OII_3726_CONT_IVAR',
                            'OII_3729_FLUX', 'OII_3729_FLUX_IVAR', 'OII_3729_EW', 'OII_3729_EW_IVAR', 'OII_3729_AMP', 'OII_3729_CONT_IVAR',
                            'HEII_4686_FLUX', 'HEII_4686_FLUX_IVAR', 'HEII_4686_AMP', 'HEII_4686_CONT_IVAR',
                            'HBETA_FLUX', 'HBETA_FLUX_IVAR', 'HBETA_EW', 'HBETA_EW_IVAR', 'HBETA_AMP', 'HBETA_CONT_IVAR',
                            'HBETA_BROAD_FLUX', 'HBETA_BROAD_FLUX_IVAR', 'HBETA_BROAD_SIGMA', 'HBETA_BROAD_AMP', 'HBETA_BROAD_CONT_IVAR',
                            'OIII_5007_FLUX', 'OIII_5007_FLUX_IVAR', 'OIII_5007_EW', 'OIII_5007_EW_IVAR', 'OIII_5007_SIGMA', 'OIII_5007_AMP', 'OIII_5007_CONT_IVAR',
                            'OI_6300_FLUX', 'OI_6300_FLUX_IVAR', 'OI_6300_AMP', 'OI_6300_CONT_IVAR',
                            'HALPHA_FLUX', 'HALPHA_FLUX_IVAR', 'HALPHA_EW', 'HALPHA_EW_IVAR', 'HALPHA_AMP', 'HALPHA_CONT_IVAR',
                            'HALPHA_BROAD_FLUX', 'HALPHA_BROAD_FLUX_IVAR', 'HALPHA_BROAD_SIGMA', 'HALPHA_BROAD_AMP', 'HALPHA_BROAD_CONT_IVAR',
                            'NII_6584_FLUX', 'NII_6584_FLUX_IVAR', 'NII_6584_EW', 'NII_6584_EW_IVAR', 'NII_6584_AMP', 'NII_6584_CONT_IVAR',
                            'SII_6716_FLUX', 'SII_6716_FLUX_IVAR', 'SII_6716_AMP', 'SII_6716_CONT_IVAR',
                            'SII_6731_FLUX', 'SII_6731_FLUX_IVAR', 'SII_6731_AMP', 'SII_6731_CONT_IVAR',],

    'fast_spec_meta_cols': ['TARGETID', 'PROGRAM', 'SURVEY', 'LS_ID',
                            'PHOTSYS', 'SPECTYPE', 'DELTACHI2',
                            'Z', 'ZWARN', 'Z_RR',
                            'FLUX_W1', 'FLUX_W2', 'FLUX_W3',
                            'FLUX_IVAR_W1', 'FLUX_IVAR_W2', 'FLUX_IVAR_W3',
                            'EBV',
                            'MW_TRANSMISSION_W1', 'MW_TRANSMISSION_W2', 'MW_TRANSMISSION_W3'],

    'qso_maker_cols': ['TARGETID', 'Z', 'ZERR', 'SPECTYPE', 'COADD_FIBERSTATUS', 'TARGET_RA', 'TARGET_DEC',
                       'MORPHTYPE', 'MASKBITS', 'COADD_NUMEXP', 'COADD_EXPTIME', 'TSNR2_LYA', 'TSNR2_QSO',
                       'Z_QN', 'C_LYA', 'C_CIV', 'C_CIII', 'C_MgII', 'C_Hbeta', 'C_Halpha',
                       'QSO_MASKBITS', 'SURVEY', 'PROGRAM'],

    'zcat_cols': ['DESI_TARGET', 'BGS_TARGET', 'SCND_TARGET', 'CMX_TARGET',
                  'SV1_DESI_TARGET', 'SV1_BGS_TARGET', 'SV1_SCND_TARGET',
                  'SV2_DESI_TARGET', 'SV2_BGS_TARGET', 'SV2_SCND_TARGET',
                  'SV3_DESI_TARGET', 'SV3_BGS_TARGET', 'SV3_SCND_TARGET'],

    # Universal output catalog column names
    'output_cols_ext2': ['TARGETID', 'SURVEY', 'PROGRAM',
                         'FLUX_W1', 'FLUX_W2', 'FLUX_W3',
                         'FLUX_IVAR_W1', 'FLUX_IVAR_W2', 'FLUX_IVAR_W3',
                         'CIV_1549_FLUX', 'CIV_1549_FLUX_IVAR', 'CIV_1549_SIGMA',
                         'MGII_2796_FLUX', 'MGII_2796_FLUX_IVAR', 'MGII_2796_SIGMA',
                         'MGII_2803_FLUX', 'MGII_2803_FLUX_IVAR', 'MGII_2803_SIGMA',
                         'OII_3726_FLUX', 'OII_3726_FLUX_IVAR', 'OII_3726_EW', 'OII_3726_EW_IVAR',
                         'OII_3729_FLUX', 'OII_3729_FLUX_IVAR', 'OII_3729_EW', 'OII_3729_EW_IVAR',
                         'NEV_3426_FLUX', 'NEV_3426_FLUX_IVAR',
                         'HEII_4686_FLUX', 'HEII_4686_FLUX_IVAR',
                         'HBETA_FLUX', 'HBETA_FLUX_IVAR', 'HBETA_EW', 'HBETA_EW_IVAR',
                         'HBETA_BROAD_FLUX', 'HBETA_BROAD_FLUX_IVAR', 'HBETA_BROAD_SIGMA',
                         'OIII_5007_FLUX', 'OIII_5007_FLUX_IVAR', 'OIII_5007_SIGMA', 'OIII_5007_EW', 'OIII_5007_EW_IVAR',
                         'OI_6300_FLUX', 'OI_6300_FLUX_IVAR',
                         'HALPHA_FLUX', 'HALPHA_FLUX_IVAR', 'HALPHA_EW', 'HALPHA_EW_IVAR',
                         'HALPHA_BROAD_FLUX', 'HALPHA_BROAD_FLUX_IVAR', 'HALPHA_BROAD_SIGMA',
                         'NII_6584_FLUX', 'NII_6584_FLUX_IVAR', 'NII_6584_EW', 'NII_6584_EW_IVAR',
                         'SII_6716_FLUX', 'SII_6716_FLUX_IVAR',
                         'SII_6731_FLUX', 'SII_6731_FLUX_IVAR',
                         'RCHI2_FASTSPEC', 'RCHI2_LINE_FASTSPEC', 'RCHI2_CONT_FASTSPEC', 'RCHI2_PHOT_FASTSPEC',
                         'LOGMSTAR_FASTSPEC',]
}

if __name__ == '__main__':
    generate_config(specprod_info=fuji_info, universal_info=all_data_release_info,
                    config_file_name=Path(f'{DESI_ROOT}/science/gqp/agncatalog/code/AgnCats/py/configs/fuji_config.yaml'),
                    specprod_name='fuji')
    generate_config(specprod_info=iron_info, universal_info=all_data_release_info,
                    config_file_name=Path(f'{DESI_ROOT}/science/gqp/agncatalog/code/AgnCats/py/configs/iron_config.yaml'),
                    specprod_name='iron')
    generate_config(specprod_info=loa_base_info, universal_info=all_data_release_info,
                    config_file_name=Path(f'{DESI_ROOT}/science/gqp/agncatalog/code/AgnCats/py/configs/loa_config.yaml'),
                    specprod_name='loa')
