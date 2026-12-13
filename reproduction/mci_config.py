"""mci_config.py -- single source of truth for MCI formula versions, product identity and validity.

MCI = R709 - R680 - alpha * (R745 - R680)
  corrected (official) : alpha = (709-680)/(745-680) = 29/65  -- the GOCI-II band centres actually used
  legacy               : alpha = (709-681)/(753-681) = 28/72  -- MERIS/OLCI geometry; what the existing
                         2023/2024 files and the submitted Appendix H numbers were computed with
R = remote-sensing reflectance Rrs (sr^-1), GOCI-II L2 LA_S010_AC, KOSC standard AC
(verified from DAS: radiation_wavelength 680/709/745, units sr^-1, scale 1, offset 0, fill -999).
NOT "surface reflectance" (rho_w = pi * Rrs).

Validity (identical to the legacy pipeline; verified against 4,024 legacy files, 1 differing pixel):
  any band == fill (-999)  OR  outside the static water mask  -> invalid.  No flag bits, no valid-range
  clip (tested: adding the product valid range gives 9,787 mismatches, an exact-zero rule 40,864).
  The single unexplained pixel: 20240909_081530 row 184 col 238 (perceiverab file NaN, current NOSC file
  valid: Rrs680 -0.0108, Rrs709 -0.0069, Rrs745 0.0). Out-of-valid-range pixels are counted as a diagnostic.
"""
from fractions import Fraction
from pathlib import Path
from _paths import INPUTS, RUNS

VERSIONS = {
    "goci2_corrected_29_65": dict(alpha=Fraction(709 - 680, 745 - 680), wl=(680, 709, 745),
                                  note="GOCI-II band centres; official for all new analyses"),
    "meris_coefficient_28_72": dict(alpha=Fraction(709 - 681, 753 - 681), wl=(681, 709, 753),
                                    note="legacy; reproduces existing files / submitted Appendix H"),
}
OFFICIAL = "goci2_corrected_29_65"

PRODUCT = dict(platform="GK-2B", instrument="GOCI-II", level="L2", mode="LA", slot="S010", product="AC",
               variable_fmt="/geophysical_data/Rrs/Rrs_{wl}", bands=(680, 709, 745), units="sr^-1",
               scale_factor=1.0, add_offset=0.0, fill=-999.0, valid_min=-0.01, valid_max=0.1,
               source="https://www.nosc.go.kr/opendap/ (NOSC Hyrax OPeNDAP, anonymous)")
CROP = dict(row_min=2443, row_max=2682, col_min=1479, col_max=1795)        # S010 2780x2780 -> 239x316
BENCH_IN_CROP = (slice(12, 227), slice(22, 294))                           # benchmark 215x272 grid
WATER_MASK = INPUTS / "mci/static_union_mask_2023_2024.npy"
ROOT = RUNS / "mci"
BANDS_DIR = ROOT / "bands_raw"


def mci(r680, r709, r745, version: str):
    a = float(VERSIONS[version]["alpha"])
    return r709 - r680 - a * (r745 - r680)


def valid(r680, r709, r745, water):
    ok = water.copy()
    for r in (r680, r709, r745):
        ok &= r > PRODUCT["fill"] + 1
    return ok


def in_valid_range(r680, r709, r745):
    ok = True
    for r in (r680, r709, r745):
        ok = ok & (r >= PRODUCT["valid_min"]) & (r <= PRODUCT["valid_max"])
    return ok
