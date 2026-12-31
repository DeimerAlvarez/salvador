"""Plots of each line: PlotManager (and NullPlotter for runs that save no plot), plot style."""
from pathlib import Path
import numpy as np
from matplotlib.ticker import AutoMinorLocator, FormatStrFormatter, MultipleLocator

from .config import cfg, plt
from .fitting import isor_text

class NullPlotter:
    """SPEED: stand-in for PlotManager in automatic runs whose plot is never saved
    (parameter-error reruns). Before, those runs drew a full figure at every iteration
    and never closed it."""
    def update(self, plot_data):
        """Nothing to draw."""
        pass
    def save(self, path_tmp, line):
        """Nothing to save."""
        return None
    def write_log(self, path_plot_file, filename):
        """Nothing to record."""
        pass
    def close(self):
        """Nothing to close."""
        pass


def apply_plot_style(ax, xlabel, ylabel):
    """
    Apply the requested aesthetic settings to a given axis (ax).
    """
    ax.set_xlabel(xlabel, fontsize=15)
    ax.set_ylabel(ylabel, fontsize=15)

    # Ticks
    ax.tick_params(which='major', direction='in', length=8, top=True, right=True, labelsize=14)
    ax.tick_params(which='minor', direction='in', length=4, top=True, right=True)
    ax.minorticks_on()

    # Axes (spines)
    for spine in ax.spines.values():
        spine.set_linewidth(1.75)


def wavelength_ticks(x0: float, x1: float, max_labels: int = 10) -> tuple[np.ndarray, float | None]:
    """Major ticks of the wavelength axis of the main panel, and the step of the minor ticks
    (None: automatic). Windows up to ~20 A as before: a tick every 1 A, or every 2 A from the first
    integer when there are 10 or more. NEW (1.4.0): for wider windows (up to WINDOW = 50 A), where the
    labels overlapped, a tick every 5 or 10 A (multiples of the step, at most max_labels labels) with
    minor ticks every 1 A."""
    ticks = np.arange(int(np.ceil(x0)), int(np.floor(x1)) + 1)
    if ticks.size < 10:
        return ticks, None
    if ticks[::2].size <= max_labels:
        return ticks[::2], None
    for step in (5, 10, 20):
        aligned = np.arange(int(np.ceil(x0 / step)) * step, int(np.floor(x1 / step)) * step + 1, step)
        if aligned.size <= max_labels:
            return aligned, 1.0
    return aligned, 5.0


# steps [A] of the ticks of the zoom panel and decimals of their labels
ZOOM_STEPS = ((0.01, 2), (0.02, 2), (0.05, 2), (0.1, 1), (0.2, 1), (0.25, 2), (0.5, 1), (1.0, 0), (2.0, 0))
LABEL_GAP = 1.2         # distance between two labels of the zoom panel, in label widths
DIGIT_EM = 0.64         # width of a digit in units of the font size (DejaVu Sans: 0.636)


def label_width(value: float, decimals: int, fontsize: float) -> float:
    """Width [pt] of a tick label: digits DIGIT_EM wide, the point half of it."""
    text = f'{value:.{decimals}f}'
    return fontsize * DIGIT_EM * (len(text) - 0.5 * text.count('.'))


def zoom_ticks(x0: float, x1: float, width_pt: float, fontsize: float = 12.0) -> tuple[list[float], int]:
    """Major ticks of the wavelength axis of the zoom panel and the decimals of their labels.

    NEW: the step is the smallest of ZOOM_STEPS whose labels, centred on the ticks, are separated by
    LABEL_GAP labels and are inside the panel, with at least two ticks; if no
    step gives two, the one tick nearest to the centre. Before, three ticks at multiples of 0.1 (first,
    middle, last): in the narrow regions of the weak lines (e.g. 0.25 A for Sm II 4642.2) the labels,
    0.05 A apart, overlapped, and below 0.2 A the ticks coincided.

    Args:
        x0, x1: Limits of the axis [A].
        width_pt: Width of the panel [pt].
        fontsize: Size of the labels [pt].

    Returns:
        (ticks, decimals of the labels).
    """
    single = None
    for step, decimals in ZOOM_STEPS:
        label = label_width(x1, decimals, fontsize) * (x1 - x0) / width_pt     # width of a label [A]
        k0 = int(np.ceil((x0 + label / 2) / step - 1e-9))
        k1 = int(np.floor((x1 - label / 2) / step + 1e-9))
        ticks = [round(k * step, 4) for k in range(k0, k1 + 1)]
        if len(ticks) >= 2 and step >= LABEL_GAP * label:
            return ticks, decimals
        if single is None and len(ticks) == 1:
            single = (ticks, decimals)
    if single is not None:
        return single
    centre = (x0 + x1) / 2
    return [round(centre, 2)], 2


def format_axes(ax):
    """Style of an axis: ticks inside on all sides, minor ticks, thick frame."""
    ax.tick_params(which='major', direction='in', length=8, top=True, right=True, labelsize=12)
    ax.tick_params(which='minor', direction='in', length=4, top=True, right=True)
    ax.minorticks_on()
    for spine in ax.spines.values():
        spine.set_linewidth(1.75)

class PlotManager:
    """Plot of a line, created once and updated after every fit: spectrum and synthetics (left),
    zoom on the line (top right), chi2 against abundance, or against rotation, for ROTAT (bottom right)."""
    def __init__(self, star_title, tana='ABU'):
        """creates the elements for the plot once"""

        self.tana = tana
        plt.ion()
        self.fig = plt.figure(figsize=(12, 6.75))

        # --- The 3 panels ---
        self.ax1 = self.fig.add_axes([0.075, 0.1, 0.52, 0.85])
        self.ax2 = self.fig.add_axes([0.68, 0.1, 0.3, 0.3])
        self.ax3 = self.fig.add_axes([0.68, 0.5, 0.3, 0.45])

        # --- Fixed settings of the main plot (ax1) ---
        self.ax1.set_xlabel(r'Wavelength [$\AA$]', fontsize=15)
        self.ax1.set_ylabel('Normalized flux', fontsize=15)
        self.ax1.set_title(f'{star_title}', fontsize=12)
        format_axes(self.ax1)
        self.ax1.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))

        # Lines created with empty data, filled by update()
        self.line_syn1, = self.ax1.plot([], [], c='limegreen', zorder=2)
        self.line_syn2, = self.ax1.plot([], [], c='red', zorder=2)
        self.line_bestfit, = self.ax1.plot([], [], c='blue', zorder=3)
        if cfg.plot_type == 0:
            self.line_spec, = self.ax1.plot([], [], c='k', zorder=1)
        elif cfg.plot_type == 1:
            self.line_spec, = self.ax1.plot([], [], 'ko', markersize=4, zorder=1)
        elif cfg.plot_type == 2:
            self.line_spec, = self.ax1.step([], [], c='k', zorder=1)

        self.scatter_cont_reg = self.ax1.scatter([], [], marker='x', c='r', zorder=5, s=10)
        self.vline1 = self.ax1.axvline(0, c='k', ls='--')
        self.vline2 = self.ax1.axvline(0, c='k', ls='--')
        self.fill_regions = []
        self.vline_new1 = self.ax1.axvline(0, c='k', ls='--', visible=False)
        self.vline_new2 = self.ax1.axvline(0, c='k', ls='--', visible=False)

        # --- Fixed settings of ax2, depending on 'tana' ---
        format_axes(self.ax2)
        if self.tana in ['ABU', 'ABU2', 'ABUF', 'ABU_GF', 'ISOR', 'MOLEC']:     # FIX: MOLEC had no labels
            if self.tana == 'ISOR':
                self.ax2.set_xlabel('Isotopic ratio', fontsize=15)
            else:
                self.ax2.set_xlabel('Abu', fontsize=15)
            self.ax2.set_ylabel(r'$\chi^2$', fontsize=15)
        elif self.tana == 'ROTAT':
            self.ax2.set_xlabel('Rotational Velocity [km/s]', fontsize=15)
            self.ax2.set_ylabel('Abundance [dex]', fontsize=15)
            # For the contour plot only the marker of the minimum is created:
            # the contours are redrawn at every update.
            self.scatter_minimo_rotat = self.ax2.scatter([], [], marker='+', color='red', s=80)
            self.colorbar = None # No colorbar at the start

        # --- Fixed settings of the chi-square plot (ax2) ---
        self.ax2.yaxis.set_major_formatter(FormatStrFormatter('%.4f'))

        # --- EMPTY scatter elements: one for the curve, one for the minimum ---
        self.scatter_chi_curva = self.ax2.scatter([], [], c='r', s=30, ec='k', lw=0.5)
        self.scatter_chi_minimo = self.ax2.scatter([], [], c='b', s=40, ec='k', lw=0.5, zorder=3, label='_nolegend_')

        # --- Fixed settings of the zoom plot (ax3) ---
        self.ax3.set_xlabel(r'Wavelength [$\AA$]', fontsize=15)
        self.ax3.set_ylabel('Norm flux', fontsize=15)
        format_axes(self.ax3)
        self.ax3.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        self.line_zoom_fit, = self.ax3.plot([], [], c='blue', zorder=2)
        self.line_zoom_spec, = self.ax3.plot([], [], c='k', zorder=1)
        self.vline_zoom = self.ax3.axvline(0, c='k', ls='--', label='_nolegend_') # Etichetta temporanea

        # SPEED: render on screen only in interactive mode. In automatic mode savefig() renders
        # the figure anyway (saved PDFs are pixel-identical); draw + pause cost ~0.35 s per figure.
        if cfg.inter == 'y':
            self.fig.canvas.draw()
            plt.pause(0.1)


    def update(self, plot_data):
        """Redraw the plot with the data of the last fit (dictionary plot_data from the fit)."""
        wl_syn = plot_data['wl_syn']
        fl_syn1 = plot_data['fl_syn1']
        fl_syn2 = plot_data['fl_syn2']
        xfit = plot_data['xfit']
        bestfit = plot_data['bestfit']
        xspec = plot_data['xspec']
        yspec = plot_data['yspec']
        fit1 = plot_data['fit1']
        fit2 = plot_data['fit2']
        line = plot_data['line']
        window = plot_data['window']
        type_norm = plot_data['type_norm']
        wv_left = plot_data['wv_left']
        wv_right = plot_data['wv_right']
        elem = plot_data['elem']
        #
        fit1_new = plot_data.get('fit1_new')
        fit2_new = plot_data.get('fit2_new')


        """Update the plot"""
        # --- Update of the main plot (ax1) ---
        self.line_syn1.set_data(wl_syn, fl_syn1)
        self.line_syn2.set_data(wl_syn, fl_syn2)
        self.line_bestfit.set_data(xfit, bestfit)
        self.line_spec.set_data(xspec, yspec)

        if fit1_new is not None and fit2_new is not None:
            # If present: update the data and show the lines
            self.vline_new1.set_xdata([fit1_new, fit1_new])
            self.vline_new2.set_xdata([fit2_new, fit2_new])
            self.vline_new1.set_visible(True)
            self.vline_new2.set_visible(True)
        else:
            # If not present: hide the lines
            self.vline_new1.set_visible(False)
            self.vline_new2.set_visible(False)

        self.vline1.set_xdata([fit1, fit1])
        self.vline2.set_xdata([fit2, fit2])

        # NEW (1.4.0): legend with the resolution used for this line (with AUTO_RES, the measured one)
        resol = plot_data.get('resol')
        if resol is not None:
            self.ax1.legend([self.line_bestfit], [f'R = {int(round(float(resol)))}'], loc='lower left',
                            frameon=True, edgecolor='k', fontsize=11)

        # Elements such as fill_between and text are easier to remove and create again
        for fill in self.fill_regions:
                fill.remove()
        self.fill_regions = []
        for txt in self.ax1.texts:
            txt.remove()


        # Update limits and ticks
        mask_line = (np.array(wl_syn) > line - window / 2) & (np.array(wl_syn) < line + window / 2)
        B = np.array(fl_syn2[mask_line])
        X0 = line - (window / 2)
        X1 = line + (window / 2)
        # NEW (1.4.0): fewer labels for the wide windows (see wavelength_ticks)
        xticks, minor_step = wavelength_ticks(X0, X1)
        self.ax1.xaxis.set_minor_locator(MultipleLocator(minor_step) if minor_step else AutoMinorLocator())
        # labels of the continuum regions: inside the first and last tick as before (wide windows: inside
        # the first and last integer wavelength, the ticks there are 5-10 A apart)
        lab0, lab1 = (xticks[0], xticks[-1]) if minor_step is None else (np.ceil(X0), np.floor(X1))

        if type_norm == 2:
            for l, (wleft, wright) in enumerate(zip(wv_left, wv_right)):
                fill_obj = self.ax1.fill_between([wleft, wright], [0.0, 0.0], [1.2, 1.2], color='yellow', alpha=0.9, zorder=0)
                self.fill_regions.append(fill_obj)

                if wleft > lab0 - 0.4 and wright < lab1 + 0.4:
                    self.ax1.text((wleft + wright) / 2, 1.1, l + 1, ha='center', weight='bold')
                elif wleft < lab0 and wright > lab0:
                    self.ax1.text(wright - 0.1, 1.1, l + 1, ha='center', weight='bold')
                elif wright > lab1 and wleft < lab1:
                    self.ax1.text(wleft + 0.1, 1.1, l + 1, ha='center', weight='bold')


        self.ax1.set_xlim(X0, X1)
        self.ax1.set_ylim(min(B) - 0.1, 1.2)
        self.ax1.set_xticks(xticks)

        # --- Update of the second panel (ax2), depending on the mode ---
        if self.tana.startswith(('ABU', 'ABU2', 'MOLEC', 'ABU_GF', 'ABUF', 'ISOR')):
            self._update_ax2_abundance(plot_data)
        elif self.tana == 'ROTAT':
            self._update_ax2_rotation(plot_data)

        # --- Update of the zoom plot (ax3) ---
        xspec_vals = xspec.value if hasattr(xspec, 'value') else xspec
        yspec = yspec.value if hasattr(yspec, 'value') else yspec

        mask_reg1_fit = (xfit > fit1) & (xfit < fit2)
        mask_reg1_spec = (xspec_vals > fit1) & (xspec_vals < fit2)
        if fit1_new is not None:
            mask_reg2_fit = (xfit > fit1_new) & (xfit < fit2_new)
            mask_fit = mask_reg1_fit | mask_reg2_fit
            mask_reg2_spec = (xspec_vals > fit1_new) & (xspec_vals < fit2_new)
            mask_spec = mask_reg1_spec | mask_reg2_spec
        else:
            mask_fit = mask_reg1_fit
            mask_spec = mask_reg1_spec

        xfit_cut, bestfit_cut = np.where(mask_fit, xfit, np.nan), np.where(mask_fit, bestfit, np.nan)
        xspec_cut, yspec_cut = np.where(mask_spec, xspec, np.nan), np.where(mask_spec, yspec, np.nan)

        # Update the lines of the zoom plot
        self.line_zoom_fit.set_data(xfit_cut, bestfit_cut)
        self.line_zoom_spec.set_data(xspec_cut, yspec_cut)

        # Update the position of the vertical line and its label for the legend
        self.vline_zoom.set_xdata([line, line]) # The position is passed as a list
        self.vline_zoom.set_label(f'{elem} {line:.3f}')
        self.ax3.legend(loc='best', frameon=True, edgecolor='k')

        # 4. Update the limits and ticks of the x axis. NEW: ticks whose labels do not overlap
        # (zoom_ticks), centred and inside the panel
        x0, x1 = fit1 - 0.01, (fit2_new if fit1_new is not None else fit2) + 0.01
        self.ax3.set_xlim(x0, x1)
        width_pt = self.fig.get_figwidth() * self.ax3.get_position().width * 72
        xticks, decimals = zoom_ticks(x0, x1, width_pt)
        self.ax3.set_xticks(xticks)
        self.ax3.xaxis.set_major_formatter(FormatStrFormatter(f'%.{decimals}f'))
        self.ax3.xaxis.set_minor_locator(AutoMinorLocator())
        for tick in self.ax3.xaxis.get_major_ticks():
            tick.label1.set_horizontalalignment('center')

        overall_min = np.nanmin(np.concatenate((yspec_cut, bestfit_cut)))
        overall_max = np.nanmax(np.concatenate((yspec_cut, bestfit_cut)))
        self.ax3.set_ylim(overall_min - 0.02, overall_max + 0.02)

        # Draw the changes
        # SPEED: only in interactive mode (~90 ms per update otherwise)
        if cfg.inter == 'y':
            self.fig.canvas.draw()
            self.fig.canvas.flush_events()

    def _update_ax2_abundance(self, data):
        """Bottom-right panel for abundances: chi2 against abundance near the minimum."""
        abund, chi, abu_fin, elem = data['abund'], data['chi'], data['abu_fin'], data['elem']
        if data['type_abu'] != 'ISOR':
            mask_abu = (abund > np.mean(abund) - 0.2) & (abund < np.mean(abund) + 0.2)
        elif data['type_abu'] == 'ISOR':
            mask_abu = np.ones(abund.size, dtype=bool)      # (1.9.3) the range of the synthetics shown (fitting.isor_around)

        abund_cut, chi_cut = abund[mask_abu], chi[mask_abu]

        padding = (np.max(chi_cut) - np.min(chi_cut)) * 0.10

        self.scatter_chi_curva.set_offsets(np.c_[abund_cut, chi_cut])
        # the point on the curve at the abundance found (with CALC_BEST = n it is the minimum of the curve)
        self.scatter_chi_minimo.set_offsets(np.c_[[abu_fin], [chi[np.argmin(np.abs(abund - abu_fin))]]])
        if data['type_abu'] != 'ISOR':
            self.scatter_chi_minimo.set_label(f'A({elem})={abu_fin:.2f}')
        elif data['type_abu'] == 'ISOR':
            # NEW (1.8.0): a lower or upper limit (line_analysis.classify_isor)
            self.scatter_chi_minimo.set_label(data.get('isor_label', f'ISOR ({elem})={isor_text(abu_fin)}'))
        self.ax2.legend(loc='best', frameon=True, edgecolor='k')
        self.ax2.set_xlim(abund_cut[0], abund_cut[-1])
        self.ax2.set_ylim(min(chi_cut) - padding, max(chi_cut) + padding)

    def _update_ax2_rotation(self, data):
        """Bottom-right panel for ROTAT: contour plot of chi2 (abundance x rotation), or chi2 against
        rotation if the abundance is fixed; best fit with the Monte Carlo errors."""
        # Data needed for this plot
        rot_vals = np.asarray(data['finer_rotations'])
        abu_vals = np.asarray(data['finer_abundances'])
        chi_grid = np.atleast_2d(data['min_chi2_fine']) # chi-square grid
        best_rot = data['best_rot_fine']
        best_abu = data['best_abu_fine']
        # Monte Carlo errors (shown in the legend)
        err_rot = data.get('err_rot')
        err_abu = data.get('err_abu')
        rot_txt = f'{best_rot:.0f}' + (f' $\\pm$ {np.floor(err_rot + 0.5):.0f}' if err_rot is not None else '') + ' km/s'
        if data.get('limit') == 'UL':
            rot_txt = f'< {np.floor(data["rot_value"] + 0.5):.0f} km/s'
        elif data.get('limit') == 'LL':
            rot_txt = f'> {data["rot_value"]:.0f} km/s'
        if data.get('vmac') is not None:
            vmac_err = data.get('vmac_err') or 0.0
            rot_txt += f'\n$v_{{mac}}$ = {data["vmac"]:.1f}' + (f' $\\pm$ {vmac_err:.1f}' if vmac_err else '') + ' km/s'

        # Clear the axis before drawing again
        self.ax2.clear()
        format_axes(self.ax2) # Apply the formatting again
        self.ax2.set_xlabel('Rotational Velocity [km/s]', fontsize=12)

        # More than one abundance?
        if len(abu_vals) > 1:
            # ==========================================
            # 2D CASE: contour plot (abundance free)
            # ==========================================
            self.ax2.set_ylabel('Abundance [dex]', fontsize=12)
            self.ax2.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))

            # Logarithmically spaced levels: the region of the minimum is better resolved (with linear
            # levels the large values far from the minimum squeeze the valley into a few colours)
            chi_min, chi_max = np.nanmin(chi_grid), np.nanmax(chi_grid)
            if chi_min > 0 and chi_max > chi_min:
                levels = np.geomspace(chi_min, chi_max, 21)
            else:
                levels = 20

            # New contours
            self.ax2.contourf(rot_vals, abu_vals, chi_grid, levels=levels, cmap='viridis')
            self.ax2.contour(rot_vals, abu_vals, chi_grid, levels=levels, colors='white', linewidths=0.5)

            # Minimum, with the Monte Carlo error bars
            abu_txt = f'{best_abu:.2f}' + (f' $\\pm$ {err_abu:.2f}' if err_abu is not None else '')
            self.ax2.errorbar(best_rot, best_abu, xerr=err_rot or 0, yerr=err_abu or 0, fmt='+', color='red',
                    ms=10, mew=1.5, elinewidth=1, capsize=2, zorder=5, label=f'rot = {rot_txt}\nA = {abu_txt}')

        else:
            # ==========================================
            # 1D CASE: line plot (abundance fixed)
            # ==========================================
            self.ax2.set_ylabel(r'$\chi^2$', fontsize=12)

            # chi_grid has shape (1, len(rot_vals)): take the 1D array
            chi_1d = chi_grid[0, :]

            # chi-square as a function of the rotation
            self.ax2.scatter(rot_vals, chi_1d, color='r', ec='k', lw=0.5, s=30)

            # Minimum of the curve (nanargmin: robust to NaN)
            min_chi2_val = chi_1d[np.nanargmin(chi_1d)]
            self.ax2.scatter(best_rot, min_chi2_val, color='b', s=40, zorder=5, ec='k', lw=0.5,
                             label=f'rot = {rot_txt}\nA = {best_abu:.2f} (fixed)')

            # Dashed vertical line and Monte Carlo error band
            self.ax2.axvline(best_rot, color='red', linestyle='--', alpha=0.5)
            if err_rot:
                self.ax2.axvspan(best_rot - err_rot, best_rot + err_rot, color='red', alpha=0.12, lw=0)

        # Legend in both cases
        self.ax2.legend(loc='best', frameon=True, edgecolor='k', fontsize=9)

    def save(self, path_tmp, line):
        """Save the plot as line_<wavelength>.pdf in path_tmp. Returns the file name."""
        self.filename = f'line_{line}.pdf'
        filepath = Path(path_tmp) / self.filename
        self.fig.savefig(filepath)
        return self.filename

    def write_log(self, path_plot_file, filename):
        """Record the name of the saved plot, for the final PDF with all the lines."""
        with open(path_plot_file, 'a') as text_file:
            text_file.write(filename + "\n")

    def close(self):
        """Close the plot window."""
        plt.ioff()
        plt.close(self.fig)


### =============================================================================================
### Fe diagnostic plot (salvador and salvador-merge)
### =============================================================================================
def _reduced_ew(df):
    """log(EW / lambda) of the lines with a positive EW; NaN for the others (EW <= 0 or 99.99),
    which cannot be shown in the reduced-EW panel."""
    ok = (df['EW'] > 0) & (df['EW'] != 99.99)
    return np.log10((df['EW'].where(ok) / 1000) / df['LINE'])


def fe_diagnostic_plot(fit_file, pdf_file, ewr_range=None) -> bool:
    """Fe I (and Fe II) abundances of a .fit file against wavelength, excitation potential and
    reduced EW, with linear fits of the Fe I lines used (3 or more). The same plot for salvador
    and salvador-merge (before, two versions of it).

    Args:
        fit_file: .fit file with the flag column (flag_line).
        pdf_file: Name of the PDF to write.
        ewr_range: (min, max) of the reduced-EW axis (salvador: EWR_MIN, EWR_MAX); None: from the data.

    Returns:
        True if the plot was written (there are Fe I lines with an abundance).
    """
    import pandas as pd
    from .fit_files import get_header_names
    from .summary import get_coeffs

    column_names = get_header_names(fit_file)
    if not column_names:
        print("No column names.")
        return False
    data = pd.read_csv(fit_file, sep=r"\s+", comment='#', header=None, names=column_names)
    if data.empty or not {'ELEM', 'ABU', 'LINE', 'EW', 'EP', 'flag_line'} <= set(data.columns):
        return False

    fe_data = data[(data['ELEM'] == 26.00) & (data['ABU'] != 99.99)].copy()
    feii_data = data[(data['ELEM'] == 26.01) & (data['ABU'] != 99.99)].copy()
    if fe_data.empty:       # without Fe I nothing can be done
        return False

    fe_data['reduced_ew'] = _reduced_ew(fe_data)
    used_data = fe_data[fe_data['flag_line'] == 1]
    discarded_data = fe_data[fe_data['flag_line'] != 1]
    has_feii = not feii_data.empty
    if has_feii:
        feii_data['reduced_ew'] = _reduced_ew(feii_data)
        used_feii = feii_data[feii_data['flag_line'] == 1]
        discarded_feii = feii_data[feii_data['flag_line'] != 1]
    all_data = pd.concat([fe_data, feii_data]) if has_feii else fe_data

    def known_ep(df):
        """Lines with a known excitation potential (99.999 = not available, e.g. grid)."""
        return df[df['EP'] != 99.999]

    def fit_line(ax, x, y, fmt_m, fmt_c):
        """Linear fit, only with 3 or more points and more than one x value."""
        if len(x) >= 3 and x.nunique() > 1:
            y_fit, m, c, em, ec = get_coeffs(x, y)
            ax.plot(x.to_numpy(), y_fit.to_numpy(), c='red',
                    label=rf'$y = ({m:{fmt_m}} \pm {em:{fmt_m}})x + ({c:{fmt_c}} \pm {ec:{fmt_c}})$')

    def scatter(ax, column, used, discarded, used_ii=None, discarded_ii=None, labels=False):
        """Fe I (used: blue, discarded: grey) and Fe II (triangles)."""
        ax.scatter(discarded[column].to_numpy(), discarded['ABU'].to_numpy(), color='gray', alpha=0.5, lw=0.35,
                   label='Discarded' if labels else None)
        ax.scatter(used[column].to_numpy(), used['ABU'].to_numpy(), color='blue', ec='k', lw=0.35,
                   label='Used' if labels else None)
        if used_ii is not None:
            ax.scatter(discarded_ii[column].to_numpy(), discarded_ii['ABU'].to_numpy(), color='lightcoral', marker='^', alpha=0.5, lw=0.35)
            ax.scatter(used_ii[column].to_numpy(), used_ii['ABU'].to_numpy(), color='red', ec='k', marker='^', lw=0.35,
                       label='Fe II' if labels else None)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12, 6.75), sharey=True)

    # --- Panel 1: wavelength
    fit_line(ax1, used_data['LINE'], used_data['ABU'], '.3f', '.2f')
    scatter(ax1, 'LINE', used_data, discarded_data, *((used_feii, discarded_feii) if has_feii else ()), labels=True)
    ax1.set_ylim(all_data['ABU'].min() - 0.2, all_data['ABU'].max() + 0.2)
    ax1.set_xlim(all_data['LINE'].min() - 50, all_data['LINE'].max() + 50)
    apply_plot_style(ax1, r'Wavelength [$\AA$]', 'A(Fe)')
    ax1.legend(fontsize=7)

    # --- Panel 2: excitation potential (only the lines where it is known)
    used_ep = known_ep(used_data)
    fit_line(ax2, used_ep['EP'], used_ep['ABU'], '.2f', '.2f')
    scatter(ax2, 'EP', used_ep, known_ep(discarded_data),
            *((known_ep(used_feii), known_ep(discarded_feii)) if has_feii else ()))
    valid_ep = known_ep(all_data)['EP']
    if valid_ep.empty:
        ax2.text(0.5, 0.5, 'EP not available', transform=ax2.transAxes, ha='center', va='center')
    else:
        ax2.set_xlim(valid_ep.min() - 0.2, valid_ep.max() + 0.2)
    apply_plot_style(ax2, 'Excitation Potential [eV]', '')
    if ax2.get_legend_handles_labels()[0]:
        ax2.legend(fontsize=7)

    # --- Panel 3: reduced EW (only the lines with a positive EW)
    used_ewr = used_data.dropna(subset=['reduced_ew'])
    fit_line(ax3, used_ewr['reduced_ew'], used_ewr['ABU'], '.2f', '.2f')
    scatter(ax3, 'reduced_ew', used_data, discarded_data, *((used_feii, discarded_feii) if has_feii else ()))
    if ewr_range is None:
        all_ewr = all_data['reduced_ew'].dropna()
        ewr_range = (all_ewr.min(), all_ewr.max()) if not all_ewr.empty else (-6.0, -4.4)
    ax3.set_xlim(ewr_range[0] - 0.1, ewr_range[1] + 0.1)
    apply_plot_style(ax3, r'log(EW / $\lambda$)', '')
    if ax3.get_legend_handles_labels()[0]:
        ax3.legend(fontsize=7)

    plt.subplots_adjust(left=0.07, right=0.98, bottom=0.25, top=0.75, wspace=0.1)
    fig.savefig(pdf_file)
    plt.close(fig)
    return True
