#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path


HTML_TEMPLATE = """<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Cloud Chamber CV Viewer</title>
  <style>
    :root {{
      color-scheme: dark;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: #111318;
      color: #eceff4;
    }}
    body {{ margin: 0; }}
    header {{
      padding: 18px 24px;
      border-bottom: 1px solid #2b303a;
      background: #151923;
      position: sticky;
      top: 0;
      z-index: 2;
    }}
    h1 {{ font-size: 20px; margin: 0 0 4px; font-weight: 650; }}
    .subtle {{ color: #a9b2c3; font-size: 13px; }}
    main {{ padding: 20px 24px 32px; }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(280px, 1fr));
      gap: 18px;
      align-items: start;
    }}
    section {{
      border: 1px solid #2b303a;
      border-radius: 8px;
      background: #181d27;
      overflow: hidden;
    }}
    section h2 {{ margin: 0; padding: 12px 14px; font-size: 15px; border-bottom: 1px solid #2b303a; }}
    video {{ display: block; width: 100%; max-height: 72vh; background: #050608; }}
    .metrics {{
      display: grid;
      grid-template-columns: repeat(5, minmax(120px, 1fr));
      gap: 12px;
      margin: 18px 0;
    }}
    .metric {{
      border: 1px solid #2b303a;
      border-radius: 8px;
      background: #181d27;
      padding: 12px;
    }}
    .metric b {{ display: block; font-size: 24px; margin-bottom: 4px; }}
    .controls {{ display: flex; gap: 10px; align-items: center; margin: 18px 0 10px; flex-wrap: wrap; }}
    select, input, button {{
      background: #10131a;
      border: 1px solid #394150;
      border-radius: 6px;
      color: #eceff4;
      padding: 8px 10px;
      font-size: 14px;
    }}
    button {{ cursor: pointer; }}
    button.active {{ border-color: #2fd17c; color: #9ff2bd; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th, td {{ border-bottom: 1px solid #2b303a; padding: 8px 10px; text-align: right; }}
    th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) {{ text-align: left; }}
    th {{ color: #a9b2c3; font-weight: 600; position: sticky; top: 61px; background: #181d27; }}
    .note {{ max-width: 980px; line-height: 1.45; color: #c5ccda; margin: 0 0 18px; }}
    @media (max-width: 900px) {{
      .grid, .metrics {{ grid-template-columns: 1fr; }}
      th {{ position: static; }}
    }}
  </style>
</head>
<body>
  <header>
    <h1>Cloud Chamber CV Viewer</h1>
    <div class="subtle">Inferencia visual probabilística sobre trazas de condensación, no identificación definitiva de partículas.</div>
  </header>
  <main>
    <p class="note">
      El detector realza contraste, estima fondo temporal, segmenta trazas brillantes, mide geometría y agrupa detecciones cercanas en eventos.
      Las etiquetas <code>*_like</code> indican parecido visual: deben calibrarse con fuentes conocidas antes de usarlas como identificación física.
    </p>
    <div class="grid">
      <section>
        <h2>Video original</h2>
        <video controls muted src="{original_video}"></video>
      </section>
      <section>
        <h2>Video anotado</h2>
        <video id="annotatedVideo" controls muted src="{annotated_video}"></video>
      </section>
    </div>
    <div class="metrics" id="metrics"></div>
    <div class="controls">
      <button id="soundButton" type="button">Activar sonido</button>
      <label>Etiqueta
        <select id="labelFilter">
          <option value="">Todas</option>
        </select>
      </label>
      <label>Buscar evento
        <input id="search" placeholder="event_id o frame">
      </label>
    </div>
    <section>
      <h2>Eventos detectados</h2>
      <table>
        <thead>
          <tr>
            <th>event_id</th>
            <th>label_rule</th>
            <th>conf.</th>
            <th>length_px</th>
            <th>thickness</th>
            <th>straight</th>
            <th>duration</th>
            <th>first</th>
            <th>last</th>
          </tr>
        </thead>
        <tbody id="rows"></tbody>
      </table>
    </section>
  </main>
  <script>
    const csvPath = "{events_csv}";
    const frameRate = {frame_rate};
    const labels = ["alpha_like", "beta_like", "muon_like", "unknown"];
    const numberFields = new Set(["event_id", "label_rule_confidence", "length_px", "average_thickness", "straightness", "duration_frames", "first_frame_index", "last_frame_index"]);
    const soundByLabel = {{
      alpha_like: {{ freq: 180, duration: 0.11, type: "sawtooth", gain: 0.09 }},
      beta_like: {{ freq: 560, duration: 0.055, type: "square", gain: 0.055 }},
      muon_like: {{ freq: 920, duration: 0.075, type: "sine", gain: 0.06 }},
      unknown: {{ freq: 360, duration: 0.045, type: "triangle", gain: 0.04 }}
    }};
    let audioContext = null;
    let soundEnabled = false;
    let eventsByStartFrame = new Map();
    let firedEvents = new Set();
    let lastFrame = -1;

    function parseCsv(text) {{
      const lines = text.trim().split(/\\r?\\n/);
      const headers = lines.shift().split(",");
      return lines.filter(Boolean).map(line => {{
        const values = line.split(",");
        const row = Object.fromEntries(headers.map((h, i) => [h, values[i] ?? ""]));
        for (const key of numberFields) row[key] = Number(row[key]);
        return row;
      }});
    }}

    function fmt(value, digits = 2) {{
      return Number.isFinite(value) ? value.toFixed(digits) : "";
    }}

    function renderMetrics(data) {{
      const counts = Object.fromEntries(labels.map(label => [label, data.filter(row => row.label_rule === label).length]));
      const cards = [
        ["Eventos", data.length],
        ...labels.map(label => [label, counts[label]])
      ];
      document.getElementById("metrics").innerHTML = cards.map(([label, value]) =>
        `<div class="metric"><b>${{value}}</b><span>${{label}}</span></div>`
      ).join("");
    }}

    function renderRows(data) {{
      const label = document.getElementById("labelFilter").value;
      const query = document.getElementById("search").value.trim();
      const filtered = data.filter(row => {{
        if (label && row.label_rule !== label) return false;
        if (!query) return true;
        return String(row.event_id).includes(query) || String(row.first_frame_index).includes(query) || String(row.last_frame_index).includes(query);
      }}).slice(0, 500);
      document.getElementById("rows").innerHTML = filtered.map(row => `
        <tr>
          <td>${{row.event_id}}</td>
          <td>${{row.label_rule}}</td>
          <td>${{fmt(row.label_rule_confidence, 3)}}</td>
          <td>${{fmt(row.length_px)}}</td>
          <td>${{fmt(row.average_thickness)}}</td>
          <td>${{fmt(row.straightness, 3)}}</td>
          <td>${{row.duration_frames}}</td>
          <td>${{row.first_frame_index}}</td>
          <td>${{row.last_frame_index}}</td>
        </tr>
      `).join("");
    }}

    function enableSound() {{
      const AudioCtor = window.AudioContext || window.webkitAudioContext;
      audioContext = audioContext || new AudioCtor();
      audioContext.resume();
      soundEnabled = true;
      const button = document.getElementById("soundButton");
      button.textContent = "Sonido activo";
      button.classList.add("active");
      document.getElementById("annotatedVideo").muted = true;
    }}

    function playDetectionSound(label, confidence) {{
      if (!soundEnabled || !audioContext) return;
      const cfg = soundByLabel[label] || soundByLabel.unknown;
      const now = audioContext.currentTime;
      const osc = audioContext.createOscillator();
      const gain = audioContext.createGain();
      const filter = audioContext.createBiquadFilter();
      osc.type = cfg.type;
      osc.frequency.setValueAtTime(cfg.freq, now);
      if (label === "beta_like") {{
        osc.frequency.exponentialRampToValueAtTime(cfg.freq * 1.35, now + cfg.duration);
      }}
      filter.type = "lowpass";
      filter.frequency.setValueAtTime(2400, now);
      const level = cfg.gain * Math.max(0.35, Math.min(1, confidence || 0.5));
      gain.gain.setValueAtTime(0.0001, now);
      gain.gain.exponentialRampToValueAtTime(level, now + 0.008);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + cfg.duration);
      osc.connect(filter);
      filter.connect(gain);
      gain.connect(audioContext.destination);
      osc.start(now);
      osc.stop(now + cfg.duration + 0.02);
    }}

    function indexEventsByFrame(data) {{
      eventsByStartFrame = new Map();
      data.forEach(row => {{
        const frame = Math.max(0, Math.round(row.first_frame_index));
        if (!eventsByStartFrame.has(frame)) eventsByStartFrame.set(frame, []);
        eventsByStartFrame.get(frame).push(row);
      }});
    }}

    function watchVideoForDetections() {{
      const video = document.getElementById("annotatedVideo");
      function tick() {{
        if (!video.paused && !video.ended && soundEnabled) {{
          const frame = Math.floor(video.currentTime * frameRate);
          if (frame < lastFrame) firedEvents.clear();
          const from = lastFrame < 0 ? frame : Math.max(0, lastFrame + 1);
          const to = Math.max(frame, from);
          for (let f = from; f <= to; f++) {{
            const events = eventsByStartFrame.get(f) || [];
            events.slice(0, 8).forEach(row => {{
              if (firedEvents.has(row.event_id)) return;
              firedEvents.add(row.event_id);
              playDetectionSound(row.label_rule, row.label_rule_confidence);
            }});
          }}
          lastFrame = frame;
        }} else if (video.paused) {{
          lastFrame = Math.floor(video.currentTime * frameRate) - 1;
        }}
        requestAnimationFrame(tick);
      }}
      video.addEventListener("seeked", () => {{
        firedEvents.clear();
        lastFrame = Math.floor(video.currentTime * frameRate) - 1;
      }});
      requestAnimationFrame(tick);
    }}

    fetch(csvPath)
      .then(response => response.text())
      .then(text => {{
        const data = parseCsv(text);
        const select = document.getElementById("labelFilter");
        labels.forEach(label => select.insertAdjacentHTML("beforeend", `<option value="${{label}}">${{label}}</option>`));
        renderMetrics(data);
        renderRows(data);
        indexEventsByFrame(data);
        watchVideoForDetections();
        document.getElementById("soundButton").addEventListener("click", enableSound);
        select.addEventListener("change", () => renderRows(data));
        document.getElementById("search").addEventListener("input", () => renderRows(data));
      }});
  </script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a static HTML viewer for a Cloud Chamber CV run.")
    parser.add_argument("--project-root", default=".", help="Project root served by the HTTP server.")
    parser.add_argument("--original-video", required=True, help="Original video path, relative to project root or absolute.")
    parser.add_argument("--annotated-video", required=True, help="Annotated video path, relative to project root or absolute.")
    parser.add_argument("--events-csv", required=True, help="Events CSV path, relative to project root or absolute.")
    parser.add_argument("--out", required=True, help="Output HTML file.")
    parser.add_argument("--fps", type=float, default=30.0, help="Frame rate used to align CSV frame indices to video time.")
    args = parser.parse_args()

    root = Path(args.project_root).resolve()

    def web_path(path_value: str) -> str:
        path = Path(path_value)
        if not path.is_absolute():
            path = (root / path).resolve()
        return "/" + path.relative_to(root).as_posix()

    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"Refusing to overwrite existing file: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    html = HTML_TEMPLATE.format(
        original_video=web_path(args.original_video),
        annotated_video=web_path(args.annotated_video),
        events_csv=web_path(args.events_csv),
        frame_rate=f"{args.fps:.6f}",
    )
    out.write_text(html, encoding="utf-8")
    print(f"Wrote viewer: {out}")


if __name__ == "__main__":
    main()
