import colorsys
from pathlib import Path

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).parent / "plot_style.yaml"

# name of a solver in legends and tick labels, shared by the thesis figures of the randomized
# OCP-QP benchmark (generate_thesis_figures.py) and of the DAOCP MPC examples
# (daocp_ocps/plot_boxplots.py); solvers not listed keep their log name
SOLVER_LABELS = {
    'fatrop': 'Fatrop', 'fatrop-qp': 'Fatrop-QP', 'fatrop-qp-fast': 'Fatrop-QP-relaxed',
    'hpipm-speed': 'HPIPM-Speed', 'hpipm-balance': 'HPIPM-Balance', 'hpipm-robust': 'HPIPM-Robust',
    'daocp': 'DAOCP', 'piqp': 'PIQP', 'proxqp': 'ProxQP', 'osqp': 'OSQP',
    'ipopt': 'IPOPT', 'ipopt-accurate': 'IPOPT-accurate', 'clarabel': 'Clarabel', 'qpoases': 'qpOASES',
}


def solver_label(name):
    """The display name of a solver (SOLVER_LABELS), e.g. 'fatrop-qp' -> 'Fatrop-QP'."""
    return SOLVER_LABELS.get(name, name)


def load_style_config(path=DEFAULT_CONFIG_PATH):
    with open(path) as f:
        return yaml.safe_load(f)


def _hex_to_hsv(hex_color):
    hex_color = hex_color.lstrip('#')
    r, g, b = (int(hex_color[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    return colorsys.rgb_to_hsv(r, g, b)


def _hsv_to_hex(h, s, v):
    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    return '#{:02x}{:02x}{:02x}'.format(round(r * 255), round(g * 255), round(b * 255))


def _shade(base_hex, index, n):
    """Return the index-th of n shades of base_hex, varying brightness only."""
    if n <= 1:
        return base_hex
    h, s, v = _hex_to_hsv(base_hex)
    v_min, v_max = 0.45, 0.95
    v_new = v_min + (v_max - v_min) * index / (n - 1)
    return _hsv_to_hex(h, s, v_new)


def get_solver_styles(solver_names, config=None):
    """Compute {solver_name: {'color', 'linestyle', 'linewidth', 'marker', 'fillstyle'}}
    for solver_names.

    Solvers are grouped by family (the token before the first '-'). Within a
    family, the remaining name tokens - minus any tokens listed in
    config['linestyle_map'] (e.g. condensing variants) - define a "mode";
    distinct modes get distinct shades of the family's base color, so e.g.
    hpipm-speed-partial and hpipm-speed-full share a shade while hpipm-robust-*
    gets a different one. Shades run dark to light in the order given by
    config['mode_order'][family] (unlisted modes follow alphabetically).
    linestyle_map tokens set the linestyle directly
    (e.g. 'partial' -> dashed), independent of color. Set
    config['shade_modes'] to false to give all modes of a family the base color.
    config['markers'] maps a solver to {'marker', 'fillstyle'}; it is looked up
    by full name, then by name without linestyle_map tokens (e.g. 'hpipm-speed'),
    then by family. Explicit per-solver entries in config['overrides'] take
    precedence over all of the above.
    """
    if config is None:
        config = load_style_config()

    families = config.get('families', {})
    linestyle_map = config.get('linestyle_map', {})
    mode_order = config.get('mode_order', {})
    overrides = config.get('overrides', {})
    default_color = config.get('default_color', '#333333')
    default_linestyle = config.get('default_linestyle', 'solid')
    default_linewidth = config.get('default_linewidth', 1.5)
    shade_modes = config.get('shade_modes', True)
    markers = config.get('markers', {})

    by_family = {}
    for name in solver_names:
        tokens = name.split('-')
        family = tokens[0] if tokens[0] in families else name
        mode_tokens = [t for t in tokens[1:] if t not in linestyle_map]
        mode = '-'.join(mode_tokens)
        by_family.setdefault(family, {})[name] = mode

    def _marker(name, family, mode):
        for key in (name, f'{family}-{mode}' if mode else family, family):
            if key in markers:
                return markers[key]
        return {}

    styles = {}
    for family, members in by_family.items():
        base_color = families.get(family, default_color)
        order = mode_order.get(family, [])
        modes = sorted(set(members.values()),
                       key=lambda m: (order.index(m) if m in order else len(order), m))
        n = len(modes)
        for name, mode in members.items():
            color = _shade(base_color, modes.index(mode), n) if shade_modes else base_color
            tokens = name.split('-')
            linestyle = default_linestyle
            for t in tokens:
                if t in linestyle_map:
                    linestyle = linestyle_map[t]
                    break
            marker = _marker(name, family, mode)
            styles[name] = {'color': color, 'linestyle': linestyle, 'linewidth': default_linewidth,
                            'marker': marker.get('marker'), 'fillstyle': marker.get('fillstyle', 'full')}

    for name, override in overrides.items():
        styles.setdefault(name, {'color': default_color, 'linestyle': default_linestyle,
                                 'linewidth': default_linewidth, 'marker': None, 'fillstyle': 'full'})
        styles[name].update(override)

    return styles

def line_kwargs(style, index=0, nb_markers=10):
    """Matplotlib Line2D kwargs for a style from get_solver_styles().

    Markers are spaced evenly along the drawn line (nb_markers per line), and
    the start is shifted by `index` so markers of different solvers do not
    stack on top of each other where curves overlap. Marked lines are drawn
    below unmarked ones, so the unmarked (focus) solvers stay on top.
    """
    kwargs = {'color': style.get('color'), 'linestyle': style.get('linestyle', 'solid'),
              'linewidth': style.get('linewidth', 1.5)}
    if style.get('marker'):
        spacing = 1.0 / nb_markers
        hollow = style.get('fillstyle') == 'none'
        kwargs.update(marker=style['marker'], markersize=6,
                      markerfacecolor='white' if hollow else style.get('color'),
                      markeredgecolor=style.get('color'),
                      markevery=(spacing * (0.2 + 0.13 * index) % spacing, spacing), zorder=2)
    else:
        kwargs['zorder'] = 3
    return kwargs

def get_legend_elements(solver_names, **kwargs):
    """Return a legend for the given solver_names, using the same color/style
    logic as get_solver_styles() and the same config as plot_style.py. The entries
    are labeled with solver_label().
    """
    from matplotlib.lines import Line2D

    style_config = kwargs.get('style_config', None)
    if style_config is None:
        style_config = load_style_config()
    styles = get_solver_styles(solver_names, config=style_config)

    legend_elements = []
    for name in solver_names:
        style = styles.get(name, {})
        kwargs = line_kwargs(style)
        kwargs.pop('markevery', None)
        
        # if name contains partial, drop it
        if 'partial' in name:
            name = name.replace('-partial', '')
        
        legend_elements.append(Line2D([0], [0], label=solver_label(name), **kwargs))
    return legend_elements