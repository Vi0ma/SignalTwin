"""SignalTwin: local simulation and Streamlit decision dashboard."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "signaltwin_results"
CONFIG = dict(frequency=3.5e9, area_center=[0, 40, 1.5],
              area_size=[200, 200], cell_size=[5, 5],
              signal_threshold=-90, samples=1_000_000, max_depth=3)
CANDIDATES = {
    "Reference": [8.5, 21, 27], "North-West": [-60, 100, 60],
    "North-East": [60, 100, 60], "South-West": [-60, -20, 60],
    "South-East": [60, -20, 60],
}
POWER_LEVELS = [23, 30]
REFERENCE = "Reference | 30 dBm"
METRICS = ["Global coverage (%)", "Priority coverage (%)", "Power (W)", "Score"]


def extent(config):
    cx, cy, _ = config["area_center"]
    sx, sy = config["area_size"]
    return [cx-sx/2, cx+sx/2, cy-sy/2, cy+sy/2]


def make_priorities(shape, config):
    xmin, xmax, ymin, ymax = extent(config)
    ny, nx = shape
    dx, dy = config["cell_size"]
    x, y = np.meshgrid(xmin+(np.arange(nx)+.5)*dx,
                       ymin+(np.arange(ny)+.5)*dy)
    weights = np.ones(shape)
    weights[(x >= -80) & (x <= -20) & (y >= 60) & (y <= 120)] = 3
    weights[(x >= 20) & (x <= 80) & (y >= -40) & (y <= 20)] = 2
    return weights


def optimize_scenarios(maps, priorities, threshold=-90, weights=(55, 35, 10)):
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (3,) or not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("Select at least one positive decision weight.")
    wg, wp, we = weights / weights.sum()
    mask = priorities > 1
    if not mask.any():
        raise ValueError("No priority cells found.")
    rows = []
    for name, position in CANDIDATES.items():
        for power in POWER_LEVELS:
            scenario = f"{name} | {power} dBm"
            covered = maps[scenario] >= threshold
            global_cov = float(covered.mean()*100)
            priority_cov = float(np.average(covered[mask], weights=priorities[mask])*100)
            watts = float(10**((power-30)/10))
            power_score = float(100*np.clip(1-watts, 0, 1))
            score = wg*global_cov + wp*priority_cov + we*power_score
            rows.append({"Scenario": scenario, "Location": name, "Position": position,
                         "Power (dBm)": power, "Power (W)": watts,
                         "Global coverage (%)": global_cov,
                         "Priority coverage (%)": priority_cov, "Score": float(score)})
    return pd.DataFrame(rows).sort_values("Score", ascending=False, kind="stable").reset_index(drop=True)


def compare(ranking):
    initial = ranking.loc[ranking["Scenario"] == REFERENCE].iloc[0]
    best = ranking.iloc[0]
    table = pd.DataFrame({"Initial": initial[METRICS], "Optimized": best[METRICS]}).astype(float)
    table["Difference"] = table["Optimized"] - table["Initial"]
    return table


def validate(maps, priorities, config):
    expected = {f"{name} | {power} dBm" for name in CANDIDATES for power in POWER_LEVELS}
    sx, sy = config["area_size"]
    dx, dy = config["cell_size"]
    shape = (int(np.ceil(sy/dy)), int(np.ceil(sx/dx)))
    if set(maps) != expected or priorities.shape != shape:
        raise ValueError("Unexpected scenario IDs or grid size.")
    if not np.isfinite(priorities).all() or not (priorities > 1).any():
        raise ValueError("Invalid priority map.")
    if any(a.shape != shape or np.isnan(a).any() or np.isposinf(a).any() for a in maps.values()):
        raise ValueError("Invalid coverage maps.")


def load_results():
    with np.load(DATA / "coverage_maps.npz", allow_pickle=False) as archive:
        maps = {k: archive[k] for k in archive.files}
    priorities = np.load(DATA / "priority_weights.npy", allow_pickle=False)
    config = json.loads((DATA / "config.json").read_text(encoding="utf-8"))
    validate(maps, priorities, config)
    return maps, priorities, config


def simulate():
    # Only this command requires Sionna RT and its rendering backend.
    import sionna.rt as rt
    import mitsuba as mi
    print("Rendering backend:", mi.variant())
    scene = rt.load_scene(rt.scene.munich)
    scene.frequency = CONFIG["frequency"]
    scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    tx = rt.Transmitter(name="tx", position=CANDIDATES["Reference"], power_dbm=30, display_radius=3)
    scene.add(tx)
    solver = rt.RadioMapSolver()
    camera = rt.Camera(position=[-250, 250, 150], look_at=[-15, 30, 28])

    def radio_map(position, power):
        tx.position, tx.power_dbm = position, float(power)
        return solver(scene=scene, center=CONFIG["area_center"], orientation=[0, 0, 0],
                      size=CONFIG["area_size"], cell_size=CONFIG["cell_size"],
                      samples_per_tx=CONFIG["samples"], max_depth=CONFIG["max_depth"], seed=42)

    maps = {}
    for name, position in CANDIDATES.items():
        print("Simulating:", name, flush=True)
        watts = np.asarray(radio_map(position, 30).rss.numpy()[0])
        if np.isnan(watts).any() or np.isinf(watts).any() or (watts < 0).any():
            raise ValueError("Invalid simulated received power.")
        dbm = np.full(watts.shape, -np.inf)
        positive = watts > 0
        dbm[positive] = 10*np.log10(watts[positive]*1000)
        for power in POWER_LEVELS:
            maps[f"{name} | {power} dBm"] = dbm + power - 30
    priorities = make_priorities(maps[REFERENCE].shape, CONFIG)
    validate(maps, priorities, CONFIG)
    ranking = optimize_scenarios(maps, priorities, CONFIG["signal_threshold"])
    DATA.mkdir(exist_ok=True)
    np.savez_compressed(DATA / "coverage_maps.npz", **maps)
    np.save(DATA / "priority_weights.npy", priorities)
    (DATA / "config.json").write_text(json.dumps(CONFIG, indent=2), encoding="utf-8")
    ranking.to_csv(DATA / "scenario_ranking.csv", index=False)
    compare(ranking).to_csv(DATA / "performance_comparison.csv")
    print("Simulation data exported successfully.")
    # Optional static 3D renders; the exported numerical results survive rendering errors.
    try:
        scene.render_to_file(camera=camera, filename=str(DATA / "scene_3d.png"), resolution=(1200, 900), num_samples=128, show_devices=False)
        rx = rt.Receiver(name="rx", position=[45, 90, 1.5], display_radius=2)
        tx.position, tx.power_dbm = CANDIDATES["Reference"], 30.
        scene.add(rx)
        paths = rt.PathSolver()(scene=scene, max_depth=5, los=True, specular_reflection=True,
                               diffuse_reflection=False, refraction=True, synthetic_array=True, seed=42)
        scene.render_to_file(camera=camera, filename=str(DATA / "radio_paths.png"), paths=paths, resolution=(1200, 900), num_samples=128)
        scene.remove("rx")
    except Exception as exc:
        print("Optional scene/path render failed:", exc)
        if "rx" in scene.receivers:
            scene.remove("rx")
    try:
        best = ranking.iloc[0]
        rm = radio_map(best["Position"], best["Power (dBm)"])
        scene.render_to_file(camera=camera, filename=str(DATA / "optimized_coverage_3d.png"),
                             radio_map=rm, rm_metric="rss", rm_vmin=-120, rm_vmax=-40,
                             show_devices=True, resolution=(1200, 900), num_samples=128)
        (DATA / "rendered_scenario.txt").write_text(best["Scenario"], encoding="utf-8")
    except Exception as exc:
        print("Optional coverage render failed:", exc)
    print(ranking.to_string(index=False))


def coverage_figure(maps, best, config, threshold):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for ax, key, label in zip(axes, [REFERENCE, best], ["Initial", "Recommended"]):
        rss = maps[key]
        image = ax.imshow(np.clip(rss, -120, -40), origin="lower", extent=extent(config),
                          cmap="RdYlGn", vmin=-120, vmax=-40)
        ax.set(title=f"{label}: {(rss >= threshold).mean()*100:.1f}% coverage", xlabel="X (m)", ylabel="Y (m)")
        for xy, color, name in [((-80, 60), "cyan", "Hospital"), ((20, -40), "blue", "Business")]:
            ax.add_patch(Rectangle(xy, 60, 60, fill=False, edgecolor=color, linewidth=2, label=name))
        ax.legend(loc="upper right")
    fig.colorbar(image, ax=axes, label="Received signal (dBm)")
    return fig


def explain(ranking, threshold, weights):
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    a, b = ranking.iloc[0], ranking.iloc[1]
    columns = ["Scenario", "Power (dBm)", *METRICS]
    context = {"recommended": {key: str(a[key]) if key == "Scenario" else float(a[key]) for key in columns}, "alternative": {key: str(b[key]) if key == "Scenario" else float(b[key]) for key in columns},
               "threshold_dbm": float(threshold), "weights": dict(zip(["global", "priority", "low_power"], (np.asarray(weights)/sum(weights)).tolist())),
               "differences": {"global_coverage_points": float(a[METRICS[0]]-b[METRICS[0]]),
                               "priority_coverage_points": float(a[METRICS[1]]-b[METRICS[1]]),
                               "transmit_power_change_percent": float(100*(a["Power (W)"]/b["Power (W)"]-1)),
                               "score_points": float(a["Score"]-b["Score"])}}
    if "Custom layout" in (str(a["Scenario"]), str(b["Scenario"])):
        context["custom_layout_notes"] = "Custom layout coverage uses the strongest transmitter per cell; power is total transmitted power across antennas. Interference is not modeled."
    d = context["differences"]
    fallback = (f"**{a['Scenario']}** scores {a['Score']:.2f}/100 versus {b['Score']:.2f}/100 for {b['Scenario']}. "
                f"Global coverage changes by {d['global_coverage_points']:+.2f} percentage points, priority coverage by "
                f"{d['priority_coverage_points']:+.2f} points, and transmit power by {d['transmit_power_change_percent']:+.2f}%. "
                + ("Both scenarios are tied. " if np.isclose(d['score_points'], 0, atol=1e-6) else "The selected scenario has the highest weighted score. ")
                + "These are simulated results; transmit power is not total electricity consumption.")
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        return fallback, "Python fallback (no Groq API key)"

    model = os.getenv("LLM_MODEL", "openai/gpt-oss-20b").strip() or "openai/gpt-oss-20b"
    system_prompt = """You are SignalTwin's AI decision-support assistant for radio network planning.
Explain the trade-offs between the two highest-ranked antenna configurations.
Respond exclusively in English, using at most 150 words.
Use only the supplied simulation metrics, threshold, and decision weights.
Never change the ranking, invent statistics, or guarantee real-world coverage.
Explain any coverage losses, transmit power changes, and score ties.
A negative transmit power change means a reduction; a positive change means an increase.
Distinguish transmit power from total electricity consumption.
Use these headings:
### Recommended Configuration
### Performance Comparison
### Trade-off Analysis
### Final Recommendation
"""
    try:
        from openai import OpenAI
        client = OpenAI(
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1",
            timeout=30,
            max_retries=0,
        )
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(context, allow_nan=False)},
            ],
            reasoning_effort="low",
            max_completion_tokens=2000,
        )
        text = response.choices[0].message.content
        if not text or not text.strip():
            raise ValueError("Empty model response")
        return text.strip(), f"{model} | Groq"
    except Exception as exc:
        return fallback, f"Python fallback ({type(exc).__name__})"


def load_city_mesh(path):
    """Read the geometry exported from the original Sionna RT scene."""
    with np.load(path, allow_pickle=False) as archive:
        vertices = np.asarray(archive["vertices"], dtype=np.float32)
        faces = np.asarray(archive["faces"])
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices)
            or not np.isfinite(vertices).all()):
        raise ValueError("Invalid city vertices.")
    if (faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
            or not np.issubdtype(faces.dtype, np.integer)
            or faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError("Invalid city triangle indices.")
    return vertices, faces.astype(np.int32, copy=False)


def city_figure(vertices, faces, rss, position, config, threshold,
                scenario, layer="Received signal", show_city=True, antennas=None):
    import plotly.graph_objects as go

    xmin, xmax, ymin, ymax = extent(config)
    _, _, z = config["area_center"]
    ny, nx = rss.shape if rss is not None else (int(np.ceil(config["area_size"][1] / config["cell_size"][1])), int(np.ceil(config["area_size"][0] / config["cell_size"][0])))
    # Use actual cell boundaries and independent triangles for each cell.
    # This avoids interpolating RSS between neighboring measurements.
    dx, dy = config["cell_size"]
    x_edges = np.minimum(xmin + np.arange(nx + 1) * dx, xmax)
    y_edges = np.minimum(ymin + np.arange(ny + 1) * dy, ymax)
    left, bottom = np.meshgrid(x_edges[:-1], y_edges[:-1])
    right, top = np.meshgrid(x_edges[1:], y_edges[1:])
    vx = np.stack([left, right, right, left], axis=-1).ravel()
    vy = np.stack([bottom, bottom, top, top], axis=-1).ravel()
    indices = np.arange(nx * ny, dtype=np.int32) * 4
    i = np.column_stack([indices, indices]).ravel()
    j = np.column_stack([indices + 1, indices + 2]).ravel()
    k = np.column_stack([indices + 2, indices + 3]).ravel()

    fig = go.Figure()
    if show_city:
        # Keep triangles intersecting the neighborhood to reduce browser load.
        margin = 35
        coords = vertices[faces]
        keep = ((coords[:, :, 0].max(axis=1) >= xmin - margin)
                & (coords[:, :, 0].min(axis=1) <= xmax + margin)
                & (coords[:, :, 1].max(axis=1) >= ymin - margin)
                & (coords[:, :, 1].min(axis=1) <= ymax + margin))
        local_faces = faces[keep]
        if len(local_faces):
            used, inverse = np.unique(local_faces.ravel(), return_inverse=True)
            v = vertices[used]
            f = inverse.reshape(-1, 3)
            fig.add_trace(go.Mesh3d(
                x=v[:, 0], y=v[:, 1], z=v[:, 2],
                i=f[:, 0], j=f[:, 1], k=f[:, 2],
                color="#a6afbc", flatshading=True,
                lighting=dict(ambient=0.75, diffuse=0.65),
                name="Urban geometry", showlegend=True, hoverinfo="skip"
            ))

    if rss is not None:
        if layer == "Coverage status":
            values = (rss >= threshold).astype(float)
            colors = [[0, "#dc2626"], [0.499, "#dc2626"],
                      [0.5, "#16a34a"], [1, "#16a34a"]]
            cmin, cmax = 0, 1
            colorbar = dict(title="Coverage", tickvals=[0, 1],
                            ticktext=["Below threshold", "Covered"])
        else:
            values = np.clip(rss, -120, -40)
            colors = "RdYlGn"
            cmin, cmax = -120, -40
            colorbar = dict(title="RSS (dBm)")
        # Exact RSS text, including cells with no simulated received power.
        labels = np.array([f"{val:.2f} dBm" if np.isfinite(val)
                           else "No simulated received power" for val in rss.ravel()])
        fig.add_trace(go.Mesh3d(
            x=vx, y=vy, z=np.full(vx.shape, z, dtype=float),
            i=i, j=j, k=k, intensity=np.repeat(values.ravel(), 2),
            intensitymode="cell", colorscale=colors, cmin=cmin, cmax=cmax,
            showscale=True, colorbar=colorbar, flatshading=True,
            lighting=dict(ambient=1, diffuse=0, specular=0),
            text=np.repeat(labels, 4),
            hovertemplate="RSS: %{text}<extra></extra>",
            name=layer, showlegend=True
        ))
    if antennas is None:
        antennas = [dict(position=position, name="TX")]
    for index, antenna in enumerate(antennas):
        px, py, pz = antenna["position"]
        name = antenna.get("name", f"TX {index + 1}")
        power = antenna.get("power_dbm")
        detail = f"<br>Power: {power:g} dBm" if power is not None else ""
        fig.add_trace(go.Scatter3d(
            x=[px], y=[py], z=[pz], mode="markers+text",
            marker=dict(size=7, color="#ffb000", line=dict(color="white", width=1)),
            text=[name], textposition="top center", name=name,
            hovertemplate=f"{name}<br>X: %{{x}} m<br>Y: %{{y}} m<br>Z: %{{z}} m{detail}<extra></extra>"
        ))
    fig.update_layout(
        title=f"3D coverage | {scenario}" if rss is not None else "3D antenna placement | not simulated", height=650,
        margin=dict(l=0, r=0, t=50, b=0),
        scene=dict(xaxis=dict(title="X (m)", range=[xmin-35, xmax+35]),
                   yaxis=dict(title="Y (m)", range=[ymin-35, ymax+35]),
                   zaxis=dict(title="Z (m)"), aspectmode="data",
                   camera=dict(eye=dict(x=1.5, y=-1.5, z=1.4)),
                   uirevision="signaltwin-camera"),
        legend=dict(orientation="h", y=1.02), uirevision="signaltwin-3d"
    )
    return fig


def simulate_custom(antennas, config):
    """Compute a real strongest-server RSS map, not an interpolated estimate."""
    import sionna.rt as rt
    scene = rt.load_scene(rt.scene.munich)
    scene.frequency = config["frequency"]
    scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    for idx, antenna in enumerate(antennas):
        scene.add(rt.Transmitter(name=f"custom_{idx}", position=antenna["position"],
                                 power_dbm=float(antenna["power_dbm"])))
    radio_map = rt.RadioMapSolver()(
        scene=scene, center=config["area_center"], orientation=[0, 0, 0],
        size=config["area_size"], cell_size=config["cell_size"],
        samples_per_tx=int(config["samples"]), max_depth=int(config["max_depth"]), seed=42)
    watts = np.asarray(radio_map.rss.numpy(), dtype=float)
    expected_shape = (len(antennas), int(np.ceil(config["area_size"][1]/config["cell_size"][1])),
                      int(np.ceil(config["area_size"][0]/config["cell_size"][0])))
    if watts.shape != expected_shape or not np.isfinite(watts).all() or (watts < 0).any():
        raise ValueError(f"Unexpected RSS output: {watts.shape}; expected {expected_shape}.")
    strongest = watts.max(axis=0)
    dbm = np.full(strongest.shape, -np.inf)
    mask = strongest > 0
    dbm[mask] = 10 * np.log10(strongest[mask] * 1000)
    return dbm


def custom_metrics(rss, antennas, priorities, threshold, weights):
    covered = rss >= threshold
    mask = priorities > 1
    global_cov = float(covered.mean() * 100)
    priority_cov = float(np.average(covered[mask], weights=priorities[mask]) * 100)
    total_watts = float(sum(10 ** ((a["power_dbm"] - 30) / 10) for a in antennas))
    power_score = float(100 * np.clip(1 - total_watts, 0, 1))
    normalized = np.asarray(weights, dtype=float) / sum(weights)
    score = float(normalized @ [global_cov, priority_cov, power_score])
    return {"Scenario": "Custom layout", "Location": "Custom layout",
            "Position": [a["position"] for a in antennas],
            "Power (dBm)": float(10 * np.log10(total_watts * 1000)),
            "Power (W)": total_watts, "Global coverage (%)": global_cov,
            "Priority coverage (%)": priority_cov, "Score": score}


def custom_dashboard(st, maps, priorities, config, threshold, weights, ranking):
    st.header("Custom Simulation Mode")
    st.caption("Place one to four antennas using local scene coordinates. Run a real Sionna RT simulation to calculate coverage.")
    st.info("Coverage uses the strongest transmitter at each cell. It does not model interference, capacity or guaranteed service. Antenna placement feasibility is not checked.")
    xmin, xmax, ymin, ymax = extent(config)
    count = st.slider("Number of antennas", 1, 4, 1, key="custom_count")
    antennas = []
    defaults = list(CANDIDATES.values())
    for idx in range(count):
        st.markdown(f"**Antenna {idx + 1}**")
        cols = st.columns(4)
        x, y, z = defaults[idx]
        x = cols[0].number_input("X (m)", min_value=float(xmin), max_value=float(xmax), value=float(np.clip(x,xmin,xmax)), step=1.0, key=f"custom_x_{idx}")
        y = cols[1].number_input("Y (m)", min_value=float(ymin), max_value=float(ymax), value=float(np.clip(y,ymin,ymax)), step=1.0, key=f"custom_y_{idx}")
        z = cols[2].number_input("Z (m)", min_value=2.0, max_value=150.0, value=float(z), step=1.0, key=f"custom_z_{idx}")
        power = cols[3].number_input("Transmit power (dBm)", min_value=0.0, max_value=40.0, value=23.0, step=1.0, key=f"custom_p_{idx}")
        antennas.append(dict(name=f"TX {idx+1}", position=[x,y,z], power_dbm=power))
    fingerprint = json.dumps({"antennas": antennas, "config": config}, sort_keys=True)
    if st.button("Run Simulation", type="primary"):
        st.session_state.pop("custom_result", None)
        try:
            if len({tuple(a["position"]) for a in antennas}) != len(antennas):
                raise ValueError("Choose distinct antenna positions.")
            with st.spinner("Running Sionna RT radio simulation..."):
                rss = simulate_custom(antennas, config)
            st.session_state["custom_result"] = (fingerprint, rss)
            st.success("Simulation completed successfully.")
        except Exception as exc:
            st.error(f"Simulation failed ({type(exc).__name__}): {exc}")
            st.code("python -m pip install sionna-rt")
            st.caption("Sionna RT requires a supported NVIDIA GPU/driver or a working LLVM CPU backend. Optimization Mode remains available without it.")
    result = st.session_state.get("custom_result")
    rss = result[1] if result is not None and result[0] == fingerprint else None
    if rss is None:
        st.warning("Placement preview only. Run Simulation to obtain coverage for these coordinates.")
    layer = st.radio("Coverage layer", ["Received signal", "Coverage status"], horizontal=True, key="custom_layer")
    show_city = st.checkbox("Show urban geometry", value=True, key="custom_city")
    try:
        vertices, faces = st.cache_data(show_spinner=False)(load_city_mesh)(DATA / "city_mesh.npz")
        fig = city_figure(vertices, faces, rss, antennas[0]["position"], config, threshold,
                          "Custom layout", layer, show_city, antennas=antennas)
        st.plotly_chart(fig, use_container_width=True, key="custom_3d")
    except (ImportError, OSError, ValueError, KeyError) as exc:
        st.warning(f"3D visualization unavailable: {exc}")
    if rss is None:
        return
    custom = custom_metrics(rss, antennas, priorities, threshold, weights)
    for col, label, value in zip(st.columns(4), ["Global coverage", "Priority coverage", "Total transmit power", "Decision score"],
                                 [f"{custom[METRICS[0]]:.2f}%", f"{custom[METRICS[1]]:.2f}%", f"{custom['Power (W)']:.3f} W", f"{custom['Score']:.2f}/100"]):
        col.metric(label, value)
    custom_maps = {**maps, "Custom layout": rss}
    fig = coverage_figure(custom_maps, "Custom layout", config, threshold)
    st.pyplot(fig)
    plt.close(fig)
    st.subheader("Compare and optimize")
    combined = pd.concat([ranking, pd.DataFrame([custom])], ignore_index=True).sort_values("Score", ascending=False, kind="stable").reset_index(drop=True)
    st.success(f"Recommended among tested layouts: {combined.iloc[0]['Scenario']}")
    st.dataframe(combined[["Scenario", *METRICS]].round(2), hide_index=True)
    st.caption("The custom layout is compared with ten cached single-antenna scenarios. The original power score uses total emitted watts and saturates at 1 W. Multi-antenna interference is not evaluated. The combined dBm value is total transmit power, not per-antenna power.")
    st.download_button("Download current ranking", combined.to_csv(index=False), "custom_ranking.csv", "text/csv")
    st.subheader("AI Insights")
    if st.button("Explain recommendation", key="custom_explain"):
        with st.spinner("Preparing explanation..."):
            text, source = explain(combined, threshold, weights)
        st.caption(f"Explanation engine: {source}")
        st.markdown(text)


def dashboard():
    import streamlit as st
    st.set_page_config(page_title="SignalTwin", layout="wide")
    st.title("SignalTwin | Radio Network Planning")
    st.caption("NVIDIA Sionna RT · Multi-criteria optimization · AI Insights")
    try:
        maps, priorities, config = load_results()
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Simulation data unavailable: {exc}")
        st.code("python signaltwin.py --simulate")
        st.stop()
    threshold = st.sidebar.slider("Signal threshold (dBm)", -110, -60, int(config["signal_threshold"]), 5)
    weights = tuple(st.sidebar.slider(label, 0, 100, value) for label, value in
                    [("Global coverage", 55), ("Priority coverage", 35), ("Low transmit power", 10)])
    if sum(weights) == 0:
        st.warning("Select at least one positive weight.")
        st.stop()
    ranking = optimize_scenarios(maps, priorities, threshold, weights)
    mode = st.sidebar.radio("Mode", ["Optimization Mode", "Custom Simulation Mode"])
    if mode == "Custom Simulation Mode":
        custom_dashboard(st, maps, priorities, config, threshold, weights, ranking)
        return
    best = ranking.iloc[0]
    st.subheader(f"Recommended: {best['Scenario']}")
    for col, label, value in zip(st.columns(4), ["Global coverage", "Priority coverage", "Transmit power", "Decision score"],
                               [f"{best[METRICS[0]]:.2f}%", f"{best[METRICS[1]]:.2f}%", f"{best['Power (W)']:.3f} W", f"{best['Score']:.2f}/100"]):
        col.metric(label, value)
    st.dataframe(ranking[["Scenario", "Power (dBm)", *METRICS]].round(2), hide_index=True)
    st.bar_chart(ranking.set_index("Scenario")["Score"], horizontal=True)
    fig = coverage_figure(maps, best["Scenario"], config, threshold)
    st.pyplot(fig)
    plt.close(fig)
    st.subheader("Initial vs. recommended")
    st.dataframe(compare(ranking).round(2))
    st.download_button("Download current ranking", ranking.to_csv(index=False), "scenario_ranking.csv", "text/csv")
    st.subheader("Interactive 3D visualization")
    mesh_path = DATA / "city_mesh.npz"
    if mesh_path.exists():
        try:
            vertices, faces = st.cache_data(show_spinner=False)(load_city_mesh)(mesh_path)
            options = ["Recommended (automatic)"] + ranking["Scenario"].tolist()
            selected = st.selectbox("3D scenario", options)
            selected_id = best["Scenario"] if selected == options[0] else selected
            selected_row = ranking.loc[ranking["Scenario"] == selected_id].iloc[0]
            left, right = st.columns(2)
            layer = left.radio("Coverage layer", ["Received signal", "Coverage status"], horizontal=True)
            show_city = right.checkbox("Show urban geometry", value=True)
            fig3d = city_figure(vertices, faces, maps[selected_id], selected_row["Position"],
                                config, threshold, selected_id, layer, show_city)
            st.plotly_chart(fig3d, use_container_width=True, key="city_3d")
            st.caption("Original Sionna RT geometry and cached radio results. "
                       "Coverage is a horizontal measurement plane, not a rooftop or indoor coverage map. "
                       "Hide urban geometry to inspect cells obscured by buildings. "
                       "Signal values below -120 dBm are shown at the minimum color.")
        except (ImportError, OSError, ValueError, KeyError) as exc:
            st.warning(f"Interactive 3D visualization unavailable: {exc}")
    else:
        st.info("Place city_mesh.npz in signaltwin_results to enable interactive 3D.")
    with st.expander("Original Sionna RT renders"):
        image = DATA / "optimized_coverage_3d.png"
        label_file = DATA / "rendered_scenario.txt"
        rendered = label_file.read_text(encoding="utf-8").strip() if label_file.exists() else optimize_scenarios(maps, priorities, config["signal_threshold"]).iloc[0]["Scenario"]
        if image.exists():
            st.image(str(image), caption=f"Static Sionna RT render — {rendered}")
            if rendered != best["Scenario"]:
                st.info("The saved 3D image is for the original recommendation; the 2D maps above reflect your current selection.")
        else:
            st.info("No saved 3D render found. Run the simulation command to generate it.")
        for name, label in [("scene_3d.png", "Urban scene"), ("radio_paths.png", "Example radio paths")]:
            if (DATA / name).exists():
                with st.expander(label):
                    st.image(str(DATA / name))
    st.subheader("AI Insights")
    if st.button("Explain recommendation"):
        with st.spinner("Preparing explanation..."):
            text, source = explain(ranking, threshold, weights)
        st.caption(f"Explanation engine: {source}")
        st.markdown(text)
    st.caption("Research prototype: fictional priority zones, unverified candidate locations, simulated RSS rather than guaranteed service quality.")


if __name__ == "__main__":
    if "--simulate" in sys.argv:
        simulate()
    else:
        dashboard()
