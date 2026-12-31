"""Settings of a run (input.salvador -> cfg), warnings policy, constants, paths and the
matplotlib backend. Other modules import cfg and plt from here.

Importing salvador has no side effects: input.salvador is read at the first use of a setting
(or by cfg.load), and the warnings policy and the matplotlib backend are set by the salvador
command (configure_warnings, select_backend), not at import.
"""
import matplotlib
import difflib
import math
import os
import re
import sys
import warnings
from dataclasses import dataclass
from typing import Optional
from pathlib import Path

### WARNINGS
### Before, every warning was hidden (warnings.filterwarnings('ignore')), including the ones that
### signal a problem in a fit (division by zero, NaN, a fit that did not converge). Now each kind of
### warning is shown once (per place in the code) in one short line, and only harmless ones are
### hidden: library deprecation notices and the messages listed in HARMLESS_WARNINGS. To hide
### another warning you know is harmless, add the beginning of its message to the list.
HARMLESS_WARNINGS = [
    'No artists with labels found to put in legend',
]


def _short_warning(message, category, filename, lineno, line=None):
    """Format of the warnings: one short line with the type, the file and the line of code."""
    return f'WARNING ({category.__name__}, {os.path.basename(filename)}:{lineno}): {message}\n'


def configure_warnings() -> None:
    """Warnings policy of a salvador run (see HARMLESS_WARNINGS). Called by the salvador command;
    it changes the global warning filters, so it is not done at import."""
    warnings.filterwarnings('ignore', category=DeprecationWarning)
    warnings.filterwarnings('ignore', category=PendingDeprecationWarning)
    warnings.filterwarnings('ignore', category=FutureWarning)
    for msg in HARMLESS_WARNINGS:
        warnings.filterwarnings('ignore', message=re.escape(msg))
    warnings.formatwarning = _short_warning


# --------------- important values
c = 299792.458  # speed of light in km/s
# NEW (1.4.0): largest reduced EW, log(EW/lambda), of the lines used for the abundances when
# EWR_MAX is not given in input.salvador. It removes the very strong lines, dominated by the
# damping wings (with COG_SLOPE_MIN: whose slope rises again in the damping part of the curve of
# growth, S = 0.4-0.5 at EW ~ 450-700 mA); with a grid of synthetics (PATH_SYN) it is the EWR_MAX
# used. Change this value to change that limit.
EWR_MAX_DEFAULT = -4.4
ksize = 101 # kernel size for the median filter used to find the continuum points in the spectrum.
init_ans = 'zzz'

### CONFIGURATION: the keywords of input.salvador
###
### Every setting of a run lives in one object, cfg (class Config), read by load_config(). In the
### code a setting is always written cfg.<name> (cfg.window, cfg.type_norm, ...), so it cannot be
### confused with a local variable or a parameter with a similar name.
### To add a keyword: one row in KEYWORDS and one field in Config.

#       keyword in input.salvador: (field of Config, conversion, default; None = mandatory)
KEYWORDS = {
    # --- mandatory
    'OBS':          ('input_stars',    str,   None),    # file with the spectra and their parameters (lista.stars)
    'NORM':         ('type_norm',      int,   None),    # normalization: 0 none, 1 scaled to a synthetic, 2 continuum windows, 3 to be implemented
    'WINDOW':       ('window',         int,   None),    # width [A] of the region around each line
    'INTER':        ('inter',          str,   None),    # y = interactive, n = automatic
    'SCLIP':        ('sclip',          float, None),    # sigma-clipping of the line abundances in the final mean
    # --- optional
    'PATH_SYN':     ('path_syn',       str,   None),    # list of a grid of precomputed synthetic spectra (grid mode)
    'SOLAR_REF':    ('solar_ref',      int,   2),       # column of solar_abu.txt used as solar reference
    'LIMIT_ABU':    ('limit_abu',      int,   3),       # automatic mode: max variation [+-dex] before skipping a line
    'CALC_BEST':    ('calc_best',      str,   'y'),     # y = compute the +-0.2 dex synthetics for the plot
    'EWR_MIN':      ('ewr_min',        float, -6.0),    # minimum reduced EW, log(EW/lambda)
    'EWR_MAX':      ('ewr_max',        float, None),    # maximum reduced EW; if given, it replaces COG_SLOPE_MIN (1.4.0)
    'COG_SLOPE_MIN': ('cog_slope_min', float, None),    # minimum slope of the curve of growth (K2), when EWR_MAX is not given (optional)
    'SIGMA_FIT_MAX': ('sigma_fit_max', float, 0.20),    # largest error [dex] of the abundance from the noise of the profile (0 = not used)
    'Q_MAX':        ('q_max',          float, 5.0),     # NEW (1.6.0): largest fit-quality ratio rms(obs - best fit) x SNR (0 = not used)
    'ISOR_NSIG':    ('isor_nsig',      float, 2.0),     # NEW (1.8.0; default 3 before 1.9.0): ISOR: detection of the minor isotope [sigma] for a measured ratio (0 = not used)
    'EP_MIN':       ('ep_min',         float, 0.0),     # minimum excitation potential [eV]
    'EP_MAX':       ('ep_max',         float, 10.0),    # maximum excitation potential [eV]
    'VERBOSE':      ('verbose',        int,   0),       # 0 or 1
    'AUTO_RES':     ('auto_res_limit', lambda v: float(v) / 100.0, 0.0),    # automatic resolution within +-X %
    'NPIX_RV':      ('n_pix_rv',       float, 0.0),     # local RV correction: tolerance [pixels]
    'PLOT_TYPE':    ('plot_type',      int,   0),       # style of the observed spectrum in the plots
    'NPROC':        ('nproc',          int,   1),       # lines analysed in parallel (automatic mode only)
    'ROT_ABU_SPAN': ('rot_abu_span',   float, 0.5),     # ROTAT: abundance range [+-dex] (0 = fixed)
    'ROT_MIN':      ('rot_min',        float, 0.0),     # ROTAT: minimum rotation [km/s]
    'ROT_MAX':      ('rot_max',        float, 60.0),    # ROTAT: maximum rotation [km/s]
    'ROT_NMC':      ('rot_nmc',        int,   100),     # ROTAT: Monte Carlo iterations
    'ROT_STEP':     ('rot_step',       float, 1.0),     # ROTAT: step of the v sin i grid [km/s] (1.3.0: 1, was 10 for the interpolation nodes)
    'ROT_VMAC':     ('rot_vmac',       lambda v: _vmac_setting(v), None),  # ROTAT: macroturbulence [km/s], or VF05, D14, B16, C08 (mandatory with ROTAT lines)
    'ROT_VMAC_ERR': ('rot_vmac_err',   lambda v: _nonnegative(v), None),   # ROTAT: error of vmac [km/s] (default: scatter of the relation)
    'ROT_LD':       ('rot_ld',         float, 0.6),     # ROTAT: linear limb-darkening coefficient
    'ROT_UL_FWHM':  ('rot_ul_fwhm',    float, 0.5),     # ROTAT: v sin i below this fraction of the instrumental FWHM is an upper limit
}


@dataclass
class Config:
    """Settings of a salvador run (see KEYWORDS for the meaning of each one)."""
    input_stars: str
    type_norm: int
    window: int
    inter: str
    sclip: float
    path_syn: Optional[str] = None
    solar_ref: int = 2
    limit_abu: int = 3
    calc_best: str = 'y'
    ewr_min: float = -6.0
    ewr_max: Optional[float] = None
    cog_slope_min: Optional[float] = None
    sigma_fit_max: float = 0.20
    q_max: float = 5.0
    isor_nsig: float = 2.0
    ep_min: float = 0.0
    ep_max: float = 10.0
    verbose: int = 0
    auto_res_limit: float = 0.0
    n_pix_rv: float = 0.0
    plot_type: int = 0
    nproc: int = 1
    rot_abu_span: float = 0.5
    rot_min: float = 0.0
    rot_max: float = 60.0
    rot_nmc: int = 100
    rot_step: float = 1.0
    rot_vmac: float | str | None = None
    rot_vmac_err: float | None = None
    rot_ld: float = 0.6
    rot_ul_fwhm: float = 0.5

    @property
    def grid(self):
        """'y' when a grid of precomputed synthetic spectra is used (PATH_SYN given)."""
        return 'y' if self.path_syn else 'n'

    def ew_selection(self) -> tuple[float, float, Optional[float]]:
        """Limits of the selection of the lines by their strength (see summary.ew_selection_flag):
        (minimum EWR, maximum EWR, minimum COG slope or None).

        NEW (1.4.0): EWR_MAX given -> EWR_MIN and EWR_MAX, the slope is not used; otherwise
        EWR_MIN, EWR_MAX_DEFAULT (only against the very strong lines) and COG_SLOPE_MIN if given
        (None by default since the profile sensitivity, SIGMA_FIT_MAX). With a grid of synthetics
        (no slope): EWR_MIN and EWR_MAX (EWR_MAX_DEFAULT if not given).
        """
        if self.ewr_max is not None:
            return self.ewr_min, self.ewr_max, None
        if self.grid == 'y':
            return self.ewr_min, EWR_MAX_DEFAULT, None
        return self.ewr_min, EWR_MAX_DEFAULT, self.cog_slope_min

    def sigma_selection(self) -> Optional[float]:
        """NEW: largest error of the abundance due to the noise of the profile (SIGMA_FIT_MAX, see
        fitting.profile_sigma); None if SIGMA_FIT_MAX = 0 (not used)."""
        return self.sigma_fit_max if self.sigma_fit_max > 0 else None

    def q_selection(self) -> Optional[float]:
        """NEW (1.6.0): largest fit-quality ratio Q (Q_MAX, see fitting.fit_quality); None if
        Q_MAX = 0 (not used)."""
        return self.q_max if self.q_max > 0 else None


VMAC_NAMES = ('VF05', 'D14', 'B16', 'C08')     # relations of rotation.VMAC_RELATIONS
SOLAR_REF_COLUMNS = {2: 'CL', 3: 'GS98', 4: 'Magg22', 5: 'Asplund09'}     # SOLAR_REF: columns of solar_abu.txt


def _nonnegative(value: str) -> float:
    """A number >= 0 (ValueError otherwise)."""
    number = float(value)
    if number < 0:
        raise ValueError(value)
    return number


def _vmac_setting(value: str) -> float | str:
    """Value of ROT_VMAC: a macroturbulence >= 0 in km/s, or the name of a relation: VF05 (Valenti &
    Fischer 2005), D14 (Doyle et al. 2014), B16 (Brewer et al. 2016), C08 (Carney et al. 2008)."""
    if value.strip().upper() in VMAC_NAMES:
        return value.strip().upper()
    return _nonnegative(value)


def load_config(path='input.salvador'):
    """Read, convert and check the keywords of input.salvador. Stops with a clear message if a
    mandatory keyword is missing or a value is not valid; warns about unknown keywords."""
    raw = {}
    try:
        with open(path, 'r') as file:
            for row in file:
                if not row.strip() or row.strip().startswith('#'):
                    continue
                parts = row.split('=', 1)
                # CHECK (1.9.3): before, silently
                if len(parts) != 2:
                    print(f"WARNING ({path}): the row '{row.strip()}' has no '=' and is ignored (KEYWORD = value)")
                    continue
                key, value = parts[0].strip(), parts[1].strip()
                if key in raw:
                    print(f"WARNING ({path}): keyword '{key}' given more than once: the last value is used ({value})")
                raw[key] = value
    except FileNotFoundError:
        sys.exit(f'Error: the input file {path} does not exist in {Path.cwd()}')

    # a misspelled keyword was silently ignored before (e.g. CAL_BEST for CALC_BEST)
    for key in raw:
        if key not in KEYWORDS:
            close = difflib.get_close_matches(key.upper(), list(KEYWORDS), n=1)
            hint = f' Did you mean {close[0]}?' if close else ''
            print(f"WARNING ({path}): unknown keyword '{key}' is ignored.{hint}")

    values = {}
    for key, (field, convert, default) in KEYWORDS.items():
        if key not in raw:
            if default is None and key not in ('PATH_SYN', 'ROT_VMAC', 'ROT_VMAC_ERR', 'EWR_MAX', 'COG_SLOPE_MIN'):    # optional, default None
                sys.exit(f"Error: mandatory keyword '{key}' not found in {path}!")
            values[field] = default
            continue
        try:
            values[field] = convert(raw[key])
        except ValueError:
            sys.exit(f"Error: {key} = '{raw[key]}' in {path} is not a valid value")
        # CHECK (1.9.3): before, nan passed all the checks and the selection with this keyword was not done
        if isinstance(values[field], float) and math.isnan(values[field]):
            sys.exit(f"Error: {key} = '{raw[key]}' in {path} is not a valid value")
    cfg = Config(**values)
    # FIX: absolute path, so the grid is found also by the parallel workers (NPROC > 1), which run
    # in their own directories (before: every line was rejected with a relative PATH_SYN)
    if cfg.path_syn:
        cfg.path_syn = str(Path(cfg.path_syn).resolve())

    cfg.inter = cfg.inter.strip().lower()
    cfg.calc_best = cfg.calc_best.strip().lower()
    if cfg.inter not in ('y', 'n'):
        sys.exit(f"Error: INTER must be y or n in {path} (found '{cfg.inter}')")
    if cfg.calc_best not in ('y', 'n'):
        sys.exit(f"Error: CALC_BEST must be y or n in {path} (found '{cfg.calc_best}')")
    if cfg.type_norm not in (0, 1, 2, 3):
        sys.exit(f"Error: NORM must be 0, 1, 2 or 3 in {path} (found {cfg.type_norm})")
    if cfg.type_norm == 3:
        sys.exit('Error: NORM = 3 is still under development and cannot be used yet (use NORM = 0, 1 or 2)')
    if not 0.0 <= cfg.rot_ld <= 1.0:
        sys.exit(f"Error: ROT_LD must be between 0 and 1 in {path} (found {cfg.rot_ld})")
    if cfg.rot_ul_fwhm < 0:
        sys.exit(f"Error: ROT_UL_FWHM cannot be negative in {path} (found {cfg.rot_ul_fwhm})")
    if cfg.rot_step <= 0:
        sys.exit(f"Error: ROT_STEP must be positive in {path} (found {cfg.rot_step})")
    if cfg.cog_slope_min is not None and cfg.cog_slope_min < 0:
        sys.exit(f"Error: COG_SLOPE_MIN cannot be negative in {path} (found {cfg.cog_slope_min})")
    if cfg.sigma_fit_max < 0:
        sys.exit(f"Error: SIGMA_FIT_MAX cannot be negative in {path} (found {cfg.sigma_fit_max})")
    if cfg.q_max < 0:
        sys.exit(f"Error: Q_MAX cannot be negative in {path} (found {cfg.q_max})")
    if cfg.isor_nsig < 0:
        sys.exit(f"Error: ISOR_NSIG cannot be negative in {path} (found {cfg.isor_nsig})")
    # CHECK (1.9.1): before, these values were accepted: every line rejected or stopped with an error
    for key, value, ok, rule in (('WINDOW', cfg.window, cfg.window > 0, 'must be positive'),
                                 ('SCLIP', cfg.sclip, cfg.sclip > 0, 'must be positive'),
                                 ('LIMIT_ABU', cfg.limit_abu, cfg.limit_abu >= 1, 'must be 1 or more'),
                                 ('AUTO_RES', 100 * cfg.auto_res_limit, cfg.auto_res_limit >= 0, 'cannot be negative'),
                                 ('NPIX_RV', cfg.n_pix_rv, cfg.n_pix_rv >= 0, 'cannot be negative'),
                                 ('EP_MAX', cfg.ep_max, cfg.ep_max >= cfg.ep_min, f'cannot be smaller than EP_MIN ({cfg.ep_min:g})'),
                                 ('ROT_MIN', cfg.rot_min, cfg.rot_min >= 0, 'cannot be negative'),
                                 ('ROT_MAX', cfg.rot_max, cfg.rot_max >= cfg.rot_min, f'cannot be smaller than ROT_MIN ({cfg.rot_min:g})'),
                                 ('ROT_ABU_SPAN', cfg.rot_abu_span, cfg.rot_abu_span >= 0, 'cannot be negative'),
                                 ('ROT_NMC', cfg.rot_nmc, cfg.rot_nmc >= 0, 'cannot be negative')):
        if not ok:
            sys.exit(f"Error: {key} {rule} in {path} (found {value:g})")
    if cfg.rot_nmc < 2:
        print(f'WARNING ({path}): ROT_NMC = {cfg.rot_nmc}: no Monte Carlo errors of the rotation (written as 0)')
    if cfg.auto_res_limit > 0 and cfg.path_syn:
        print(f'WARNING ({path}): AUTO_RES is not used with a grid of synthetic spectra (PATH_SYN): the resolution is that of the linelist')
    if cfg.ewr_max is not None and cfg.ewr_max <= cfg.ewr_min:
        sys.exit(f"Error: EWR_MAX ({cfg.ewr_max}) must be larger than EWR_MIN ({cfg.ewr_min}) in {path}")
    # CHECK: before, these values were accepted and every line stopped with an error (SOLAR_REF,
    # PLOT_TYPE), or they were used silently as another value (VERBOSE, NPROC)
    if cfg.solar_ref not in SOLAR_REF_COLUMNS:
        choices = ', '.join(f'{k} ({v})' for k, v in SOLAR_REF_COLUMNS.items())
        sys.exit(f"Error: SOLAR_REF must be one of {choices} in {path} (found {cfg.solar_ref})")
    if cfg.plot_type not in (0, 1, 2):
        sys.exit(f"Error: PLOT_TYPE must be 0, 1 or 2 in {path} (found {cfg.plot_type})")
    if cfg.verbose not in (0, 1):
        sys.exit(f"Error: VERBOSE must be 0 or 1 in {path} (found {cfg.verbose})")
    if cfg.nproc < 1:
        sys.exit(f"Error: NPROC must be 1 or more in {path} (found {cfg.nproc})")
    return cfg


class LazyConfig:
    """The settings of the run (a Config), read from input.salvador at the first use.

    Every module imports this one object (from .config import cfg) and reads cfg.<setting>, so
    importing salvador needs no input file. cfg.load(path) reads a given file; cfg.use(config)
    sets the settings directly (e.g. in tests).
    """

    def __init__(self) -> None:
        object.__setattr__(self, '_config', None)

    def load(self, path: str | Path = 'input.salvador') -> Config:
        """Read the settings from path (see load_config) and use them."""
        object.__setattr__(self, '_config', load_config(path))
        return self._config

    def use(self, config: Config) -> None:
        """Use the given settings."""
        object.__setattr__(self, '_config', config)

    @property
    def loaded(self) -> bool:
        """True once the settings have been read or set."""
        return self._config is not None

    def __getattr__(self, name: str):
        # copy/pickle protocols and private names: no file reading for them (FIX: pytest >= 9.2
        # looks for private attributes of the objects of conftest.py while collecting the tests)
        if name.startswith('_'):
            raise AttributeError(name)
        if self._config is None:
            self.load()
        return getattr(self._config, name)

    def __setattr__(self, name: str, value) -> None:
        if self._config is None:
            self.load()
        setattr(self._config, name, value)

    def __repr__(self) -> str:
        return f'LazyConfig({self._config!r})'


cfg = LazyConfig()


def select_backend(inter: str) -> None:
    """Non-interactive matplotlib backend (Agg) for automatic runs (INTER = n). Called by the
    salvador command before any figure is created; interactive runs keep the default backend."""
    if inter == 'n':
        matplotlib.use('Agg')


import matplotlib.pyplot as plt # noqa: E402, F401 -- other modules import plt from config

### The default solar references are those by Caffau & Lodders (COL = 2). They can be changed.


### DIRECTORIES
path_tmp = Path.cwd() / 'tmp_plots'
### Working directory of the run. Shared files are addressed with absolute paths, so they stay
### correct when parallel workers run in their own scratch directories (see NPROC).
BASE_DIR = Path.cwd()
SYNTH_OUT = BASE_DIR / 'synth_out'
WORK_DIR = BASE_DIR / 'salvador_work'

plot_file = 'nomi_plot.txt'
path_plot_file = path_tmp / plot_file

### unnecessary files to be deleted at the end of the execution of the program
patterns_to_delete = ["guess*", "input.cog", "output.cog", "tmp.78", "interpol.odfbig", "interpol.ros", "interpol.sh", "xatlas9.sh", "*_cl_*", "hammer.nb", "iso.tmp", \
        "Abundances_log", "info_ew.txt", "single.cog*", "abu_var_k2.tmp"]

### temporary copy of the abundance-variation file passed to K2 (see autok)
abu_var_tmp_name = 'abu_var_k2.tmp'
