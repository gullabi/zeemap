"""`zeemap map`: the surface field of one parameter set (SPEC.md CLI-5).

The field vector is the configuration's [parameters] values, or with `modes` the `vector` of one mode of a fit's
modes.json. Nothing else of the configuration is read beyond the field model, the phases and `model.phase_offset`, so
no library or data is loaded. Writes:
  - map.dat: the field on a latitude-longitude grid of the star's frame (z the rotation axis, longitude from +x), with
    n . p for the observer n of each phase (phase + phase_offset, surface.observers);
  - map.json: the field model, its vector, where it came from, the inclination and the range of |B|;
  - map.png when matplotlib can be imported (the optional extra `plot`; the fit does not need it): |B| in a Hammer
    projection with the magnetic equator (B_r = 0) and each phase's sub-observer point and limb; below, per phase,
    the disc as the observer sees it (rotation axis projected upwards), in |B| and in cos psi = B . n / |B|. Every
    pixel is the field model evaluated at its own point, nothing is interpolated.
"""

import json
import math
from pathlib import Path

import numpy as np

from . import atomic
from .field import get_model
from .config import ConfigError
from .problem import _groups
from .report import phase_tag, versions
from .surface import observers

NLAT, NLON, NDISC = 90, 180, 241


def field_vector(cfg: dict, modes: str | None = None, mode: int = 1) -> tuple[np.ndarray, str]:
    """The field vector of mode `mode` (ids from 1, as modes.json) or of the configuration's [parameters]."""
    field = get_model(cfg["model"]["field"])
    if modes is not None:
        entries = {m["id"]: m for m in json.loads(Path(modes).read_text())["modes"]}
        if mode not in entries:
            raise ConfigError(f"--mode {mode}: no such mode in {modes} (ids {', '.join(map(str, sorted(entries)))})")
        vec = np.array([entries[mode]["vector"][n] for n in field.names], dtype=float)
        return vec, f"{Path(modes).name} mode {mode}"
    params = cfg.get("parameters", {}) or {}
    t = []
    for g, idx in _groups(field.names):  # absent groups as Problem._build_parameters: md and u required, aq [0, 0, 1]
        if g not in params and g in ("md", "u"):
            raise ConfigError(f"missing required key parameters.{g}")
        v = params[g]["value"] if g in params else ([0.0, 0.0, 1.0] if g == "aq" else [0.0] * len(idx))
        t.extend(np.atleast_1d(np.asarray(v, dtype=float)).tolist())
    return np.array(t, dtype=float), "configuration"


def _unit(lat, lon):
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


def write_map(outdir, cfg: dict, modes: str | None = None, mode: int = 1) -> dict:
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    field = get_model(cfg["model"]["field"])
    theta, source = field_vector(cfg, modes, mode)
    phases = np.array([p["phase"] for p in cfg["data"]["phase"]], dtype=float)
    u = float(theta[field.names.index("u")])
    incl = math.degrees(math.acos(max(-1.0, min(1.0, u))))
    obs = observers(u, phases + float(cfg["model"].get("phase_offset", 0.0)))
    lat = np.radians(-90.0 + (np.arange(NLAT) + 0.5) * 180.0 / NLAT)
    lon = np.radians(-180.0 + (np.arange(NLON) + 0.5) * 360.0 / NLON)
    LAT, LON = np.meshgrid(lat, lon, indexing="ij")
    pts = _unit(LAT, LON).reshape(-1, 3)
    B = field.evaluate(pts, theta)
    babs = np.linalg.norm(B, axis=1)
    br = np.sum(B * pts, axis=1)
    cols = [np.degrees(LAT).ravel(), np.degrees(LON).ravel(), *B.T, babs, br, *(pts @ obs.T).T]
    head = "lat_deg lon_deg Bx_MG By_MG Bz_MG B_MG Br_MG " + " ".join(f"mu_ph{phase_tag(p)}" for p in phases)
    atomic.savetxt(out / "map.dat", np.column_stack(cols), fmt="%.8g", header=head)
    info = {"field": field.name, "names": list(field.names), "theta": theta.tolist(), "source": source,
            "phases": phases.tolist(), "incl_deg": incl,
            "B_min_MG": float(babs.min()), "B_max_MG": float(babs.max()), "versions": versions()}
    try:
        import matplotlib
    except ImportError:
        info["png"] = None
    else:
        matplotlib.use("Agg")
        _plot(out / "map.png", field, theta, incl, obs, phases, LAT, LON, babs.reshape(LAT.shape),
              br.reshape(LAT.shape))
        info["png"] = "map.png"
    atomic.write_text(out / "map.json", json.dumps(info, indent=1) + "\n")
    return info


def _disc(field, theta, n):
    """|B| and cos psi on the observer's disc: screen y = the rotation axis projected on the sky, x = y x n."""
    z = np.array([0.0, 0.0, 1.0])
    ey = z - (z @ n) * n
    ey = ey / np.linalg.norm(ey) if np.linalg.norm(ey) > 1e-9 else np.array([1.0, 0.0, 0.0])
    ex = np.cross(ey, n)
    s = np.linspace(-1.0, 1.0, NDISC)
    X, Y = np.meshgrid(s, s)
    inside = X * X + Y * Y < 1.0
    P = (X[inside, None] * ex + Y[inside, None] * ey + np.sqrt(1.0 - X[inside] ** 2 - Y[inside] ** 2)[:, None] * n)
    B = field.evaluate(P, theta)
    b = np.linalg.norm(B, axis=1)
    babs, cpsi = np.full(X.shape, np.nan), np.full(X.shape, np.nan)
    babs[inside], cpsi[inside] = b, (B @ n) / np.where(b > 0, b, 1.0)
    return babs, cpsi


def _plot(path, field, theta, incl, obs, phases, LAT, LON, babs, br):
    import matplotlib
    import matplotlib.pyplot as plt

    P = len(phases)
    fig = plt.figure(figsize=(3.0 * max(2, P) + 0.8, 6.6), layout="constrained")
    gs = fig.add_gridspec(2, 2 * P, height_ratios=[1.3, 1.0])
    ax = fig.add_subplot(gs[0, :], projection="hammer")
    vmin, vmax = float(np.nanmin(babs)), float(np.nanmax(babs))
    im = ax.pcolormesh(LON, LAT, babs, shading="auto", cmap="viridis", vmin=vmin, vmax=vmax, rasterized=True)
    ax.contour(LON, LAT, br, levels=[0.0], colors="w", linewidths=1.0, linestyles="--")
    for k, (n, ph) in enumerate(zip(obs, phases)):
        c = f"C{k + 1}"
        ax.plot(math.atan2(n[1], n[0]), math.asin(max(-1.0, min(1.0, n[2]))), "o", color=c, mec="k",
                label=f"phase {ph:g}: sub-observer point, limb")
        ax.contour(LON, LAT, _unit(LAT, LON) @ n, levels=[0.0], colors=c, linewidths=1.0)
    ax.grid(True, alpha=0.4)
    lons = np.arange(-150, 151, 30)
    ax.set_xticks(np.radians(lons), [f"{v:+d}°" if abs(v) == 90 else "" for v in lons])
    for t in ax.get_xticklabels():
        t.set_bbox(dict(facecolor="w", edgecolor="none", alpha=0.8, pad=1.0))
    ax.tick_params(labelsize=7)
    ax.set_title(f"|B| (MG) on the surface; dashed: magnetic equator (B_r = 0); i = {incl:.1f} deg; "
                 "longitude from +x, 0 at the centre", fontsize=9, pad=14)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=min(P, 3), fontsize=7, frameon=False)
    fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02, label="|B| (MG)")
    for k, (n, ph) in enumerate(zip(obs, phases)):
        b, c = _disc(field, theta, n)
        for j, (img, kw, lab) in enumerate(((b, dict(cmap="viridis", vmin=vmin, vmax=vmax), "|B| (MG)"),
                                            (c, dict(cmap="RdBu_r", vmin=-1.0, vmax=1.0), "cos psi"))):
            a = fig.add_subplot(gs[1, 2 * k + j])
            m = a.imshow(img, origin="lower", extent=(-1, 1, -1, 1), **kw)
            a.set_axis_off()
            a.set_title(f"phase {ph:g}: {lab}" + ("\n(rotation axis up)" if j == 0 else "\n"), fontsize=8)
            cb = fig.colorbar(m, ax=a, shrink=0.7, orientation="horizontal", pad=0.03)
            cb.ax.tick_params(labelsize=7)
            cb.locator = matplotlib.ticker.MaxNLocator(3)
            cb.update_ticks()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
