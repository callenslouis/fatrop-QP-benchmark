import colorsys
from pathlib import Path

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).parent / "plot_style.yaml"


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
    """Compute {solver_name: {'color': hex, 'linestyle': str}} for solver_names.

    Solvers are grouped by family (the token before the first '-'). Within a
    family, the remaining name tokens - minus any tokens listed in
    config['linestyle_map'] (e.g. condensing variants) - define a "mode";
    distinct modes get distinct shades of the family's base color, so e.g.
    hpipm-speed-partial and hpipm-speed-full share a shade while hpipm-robust-*
    gets a different one. linestyle_map tokens set the linestyle directly
    (e.g. 'partial' -> dashed), independent of color. Explicit per-solver
    entries in config['overrides'] take precedence over all of the above.
    """
    if config is None:
        config = load_style_config()

    families = config.get('families', {})
    linestyle_map = config.get('linestyle_map', {})
    overrides = config.get('overrides', {})
    default_color = config.get('default_color', '#333333')
    default_linestyle = config.get('default_linestyle', 'solid')

    by_family = {}
    for name in solver_names:
        tokens = name.split('-')
        family = tokens[0] if tokens[0] in families else name
        mode_tokens = [t for t in tokens[1:] if t not in linestyle_map]
        mode = '-'.join(mode_tokens)
        by_family.setdefault(family, {})[name] = mode

    styles = {}
    for family, members in by_family.items():
        base_color = families.get(family, default_color)
        modes = sorted(set(members.values()))
        n = len(modes)
        for name, mode in members.items():
            color = _shade(base_color, modes.index(mode), n)
            tokens = name.split('-')
            linestyle = default_linestyle
            for t in tokens:
                if t in linestyle_map:
                    linestyle = linestyle_map[t]
                    break
            styles[name] = {'color': color, 'linestyle': linestyle}

    for name, override in overrides.items():
        styles.setdefault(name, {'color': default_color, 'linestyle': default_linestyle})
        styles[name].update(override)

    return styles
