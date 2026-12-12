"""Interactive 6-Stage Greenery Cartographic Study-Area Navigator (Leaflet + Sentinel-2 Twin)."""

import streamlit.components.v1 as components


_NAVIGATOR_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" crossorigin="" />
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js" crossorigin=""></script>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 100%;
    height: 100%;
    background: transparent;
    font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
    color: #ecfdf5;
    overflow: hidden;
  }
  .nav-shell {
    width: 100%;
    height: 100%;
    display: flex;
    flex-direction: column;
    border-radius: 18px;
    background: linear-gradient(155deg, #041710 0%, #07281b 55%, #04150e 100%);
    border: 1px solid rgba(52, 211, 153, 0.34);
    box-shadow: 0 18px 42px rgba(2, 26, 17, 0.38);
    padding: 12px 14px 14px 14px;
    gap: 10px;
  }
  .nav-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
    padding: 0 4px;
  }
  .nav-title-wrap {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }
  .nav-dot {
    width: 10px;
    height: 10px;
    border-radius: 999px;
    background: #34d399;
    box-shadow: 0 0 10px rgba(52, 211, 153, 0.85);
  }
  .nav-heading {
    font-size: 0.98rem;
    font-weight: 700;
    color: #ecfdf5;
    letter-spacing: 0.01em;
  }
  .nav-sub-pill {
    font-size: 0.72rem;
    color: #a7f3d0;
    background: rgba(16, 185, 129, 0.14);
    border: 1px solid rgba(52, 211, 153, 0.28);
    padding: 2px 10px;
    border-radius: 999px;
  }
  .nav-badge-right {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    color: #38bdf8;
    background: rgba(15, 23, 42, 0.65);
    border: 1px solid rgba(56, 189, 248, 0.35);
    padding: 4px 11px;
    border-radius: 999px;
  }
  .map-viewport {
    position: relative;
    flex: 1;
    width: 100%;
    min-height: 460px;
    border-radius: 14px;
    overflow: hidden;
    border: 1px solid rgba(52, 211, 153, 0.26);
    background: #051d13;
  }
  #ag-leaflet-map {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    background: #051d13;
  }
  .control-dock {
    position: absolute;
    top: 12px;
    left: 12px;
    right: 12px;
    z-index: 800;
    display: flex;
    flex-direction: column;
    gap: 8px;
    padding: 10px 12px;
    border-radius: 14px;
    background: rgba(6, 36, 24, 0.86);
    border: 1px solid rgba(52, 211, 153, 0.32);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    box-shadow: 0 10px 26px rgba(0, 0, 0, 0.42);
  }
  .dock-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
  }
  .dock-actions {
    display: flex;
    align-items: center;
    gap: 7px;
    flex-wrap: wrap;
  }
  .pill-btn {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 12px;
    border-radius: 999px;
    border: 1px solid rgba(167, 243, 208, 0.25);
    background: rgba(12, 54, 37, 0.78);
    color: #d1fae5;
    font-size: 0.75rem;
    font-weight: 600;
    cursor: pointer;
    transition: all 160ms ease;
  }
  .pill-btn:hover {
    background: rgba(16, 185, 129, 0.28);
    border-color: rgba(52, 211, 153, 0.65);
    color: #ffffff;
  }
  .pill-btn.active {
    background: linear-gradient(135deg, #10b981 0%, #34d399 100%);
    color: #022c22;
    border-color: #6ee7b7;
    box-shadow: 0 0 14px rgba(16, 185, 129, 0.45);
  }
  .pill-btn.sat-active {
    background: rgba(14, 165, 233, 0.22);
    border-color: rgba(56, 189, 248, 0.6);
    color: #bae6fd;
  }
  .basemap-sel {
    padding: 5px 11px;
    border-radius: 999px;
    border: 1px solid rgba(167, 243, 208, 0.28);
    background: #06281b;
    color: #ecfdf5;
    font-size: 0.74rem;
    font-weight: 600;
    outline: none;
    cursor: pointer;
  }
  .stage-strip {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
  }
  .stage-pill {
    padding: 5px 11px;
    border-radius: 999px;
    border: 1px solid transparent;
    background: rgba(255, 255, 255, 0.05);
    color: #cbd5e1;
    font-size: 0.74rem;
    font-weight: 600;
    cursor: pointer;
    transition: all 160ms ease;
    white-space: nowrap;
  }
  .stage-pill:hover {
    background: rgba(52, 211, 153, 0.16);
    color: #ecfdf5;
  }
  .stage-pill.active {
    background: linear-gradient(135deg, #10b981 0%, #34d399 100%);
    color: #022c22;
    font-weight: 700;
    box-shadow: 0 0 16px rgba(52, 211, 153, 0.5);
  }
  .info-card {
    position: absolute;
    left: 14px;
    bottom: 24px;
    z-index: 800;
    width: min(355px, calc(100% - 28px));
    padding: 13px 15px;
    border-radius: 14px;
    background: rgba(4, 22, 15, 0.88);
    border: 1px solid rgba(52, 211, 153, 0.34);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    box-shadow: 0 12px 30px rgba(0, 0, 0, 0.52);
  }
  .info-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 5px;
  }
  .info-eyebrow {
    font-size: 0.67rem;
    font-weight: 700;
    letter-spacing: 0.07em;
    color: #6ee7b7;
    text-transform: uppercase;
  }
  .info-badge {
    font-size: 0.64rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    padding: 2px 8px;
    border-radius: 999px;
    color: #fde68a;
    background: rgba(245, 158, 11, 0.18);
    border: 1px solid rgba(251, 191, 36, 0.4);
    white-space: nowrap;
  }
  .info-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: #ffffff;
    margin-bottom: 4px;
  }
  .info-desc {
    font-size: 0.77rem;
    color: #cbd5e1;
    line-height: 1.42;
    margin-bottom: 9px;
  }
  .info-meta {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 8px;
    padding-top: 8px;
    border-top: 1px solid rgba(167, 243, 208, 0.16);
    font-size: 0.69rem;
    color: #94a3b8;
  }
  .info-meta strong {
    display: block;
    color: #d1fae5;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.72rem;
    margin-top: 2px;
  }
  .tether-pill {
    position: absolute;
    right: 54px;
    bottom: 26px;
    z-index: 800;
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 6px 12px;
    border-radius: 999px;
    background: rgba(4, 22, 15, 0.88);
    border: 1px solid rgba(52, 211, 153, 0.34);
    color: #d1fae5;
    font-size: 0.72rem;
    font-weight: 600;
    box-shadow: 0 8px 20px rgba(0, 0, 0, 0.45);
    pointer-events: none;
  }
  .tether-dot {
    width: 8px;
    height: 8px;
    border-radius: 999px;
    background: #10b981;
    box-shadow: 0 0 8px #34d399;
  }
  .leaflet-control-zoom {
    margin-bottom: 26px !important;
    margin-right: 12px !important;
    border: 1px solid rgba(52, 211, 153, 0.35) !important;
    border-radius: 10px !important;
    overflow: hidden;
  }
  .leaflet-control-zoom a {
    background: rgba(5, 30, 20, 0.9) !important;
    color: #d1fae5 !important;
    border-bottom: 1px solid rgba(52, 211, 153, 0.25) !important;
  }
  .leaflet-control-zoom a:hover {
    background: rgba(16, 185, 129, 0.35) !important;
    color: #ffffff !important;
  }
  .gis-tooltip {
    background: rgba(4, 22, 15, 0.94) !important;
    color: #ecfdf5 !important;
    border: 1px solid rgba(52, 211, 153, 0.5) !important;
    border-radius: 10px !important;
    padding: 6px 10px !important;
    box-shadow: 0 8px 20px rgba(0, 0, 0, 0.45) !important;
  }
  .gis-tooltip::before { display: none !important; }
  @media (max-width: 720px) {
    .info-card { display: none; }
    .tether-pill { right: 12px; bottom: 26px; }
  }
</style>
</head>
<body>
  <div class="nav-shell">
    <div class="nav-top">
      <div class="nav-title-wrap">
        <span class="nav-dot"></span>
        <span class="nav-heading">Interactive 6-Stage Cartographic Navigator</span>
        <span class="nav-sub-pill">From 786 km Sentinel-2 Orbit to Godagari Root Zones</span>
      </div>
      <span class="nav-badge-right">AEZ-26 · SENTINEL-2 STUDY TWIN</span>
    </div>

    <div class="map-viewport">
      <div id="ag-leaflet-map"></div>

      <div class="control-dock">
        <div class="dock-row">
          <div class="dock-actions">
            <button id="btn-autotour" class="pill-btn" type="button">▶ Auto Tour</button>
            <button id="btn-reset" class="pill-btn" type="button" title="Reset to Earth Orbit">&#8634;</button>
            <button id="btn-sat" class="pill-btn sat-active" type="button">🛰️ Satellite Swath: ON</button>
            <select id="sel-basemap" class="basemap-sel" aria-label="Basemap style">
              <option value="satellite" selected>Esri True Color</option>
              <option value="carto-dark">Carto Dark Emerald</option>
              <option value="street">OpenStreetMap</option>
            </select>
          </div>
          <div id="stage-strip" class="stage-strip"></div>
        </div>
      </div>

      <div class="info-card">
        <div class="info-head">
          <span id="card-eyebrow" class="info-eyebrow">STAGE 01 · GLOBAL SATELLITE</span>
          <span id="card-badge" class="info-badge">SENTINEL-2 · 786 KM</span>
        </div>
        <div id="card-title" class="info-title">Earth Orbit</div>
        <div id="card-desc" class="info-desc"></div>
        <div class="info-meta">
          <div>Target<strong id="meta-target">21.500°N, 82.000°E</strong></div>
          <div>Cursor<strong id="meta-cursor">24.469°N, 88.330°E</strong></div>
          <div>Zoom<strong id="meta-zoom">3x</strong></div>
        </div>
      </div>

      <div class="tether-pill">
        <span class="tether-dot"></span>
        <span>Godagari Study Centroid · 6,000 Holdout Pixels Mapped</span>
      </div>
    </div>
  </div>

<script>
(function () {
  const STAGES = [
    {
      num: '01',
      short: '01. Earth Orbit',
      title: 'Earth Orbit',
      subtitle: 'Global Satellite Perspective',
      badge: 'SENTINEL-2 · 786 KM',
      center: [21.5, 82.0],
      zoom: 3,
      desc: 'Copernicus Sentinel-2 MSI tracks 10m multispectral reflectance across South Asian agro-ecosystems.'
    },
    {
      num: '02',
      short: '02. South Asia',
      title: 'South Asia & Bay of Bengal',
      subtitle: 'Monsoonal Climatology',
      badge: 'REGIONAL BASIN',
      center: [22.5, 88.5],
      zoom: 5,
      desc: 'South Asian monsoon rainfall drives annual aquifer recharge across the Ganges-Brahmaputra basin.'
    },
    {
      num: '03',
      short: '03. Bangladesh',
      title: 'Bangladesh',
      subtitle: 'Delta & Agro-Ecological Zones',
      badge: 'BARC AEZ-30 FRAMEWORK',
      center: [23.85, 89.85],
      zoom: 7,
      desc: '30 distinct Agro-Ecological Zones capture Bangladesh crop phenology across floodplains and terraces.'
    },
    {
      num: '04',
      short: '04. Rajshahi',
      title: 'Rajshahi Division',
      subtitle: 'High Barind Tract (AEZ 26)',
      badge: 'AEZ 26 PLEISTOCENE TERRACE',
      center: [24.45, 88.55],
      zoom: 10,
      desc: 'Uplifted clay terraces experiencing ~0.65 m/year dry-season groundwater decline under Rabi irrigation.'
    },
    {
      num: '05',
      short: '05. Godagari',
      title: 'Godagari Upazila',
      subtitle: 'Primary ML Study Corridor',
      badge: 'CENTROID · 24.469°N, 88.330°E',
      center: [24.469, 88.33],
      zoom: 13,
      desc: 'Study corridor bordering the Padma River where 6,000 stratified Sentinel-2 pixels are evaluated.'
    },
    {
      num: '06',
      short: '06. Field Parcels',
      title: 'Godagari Validation Plots',
      subtitle: 'Multi-Class Agronomic Plots',
      badge: '4-CLASS LULC + FAO-56',
      center: [24.469, 88.33],
      zoom: 15,
      desc: 'Plot-level signatures separating Boro Cropland, Mango Orchards, Padma Water, and Rural Settlements.'
    }
  ];

  const STUDY_PLOTS = [
    {
      name: 'Plot A-01 · Irrigated Boro Cropland',
      cls: 'Cropland',
      color: '#10b981',
      ndvi: '0.72',
      note: 'High seasonal amplitude · FAO-56 demand ~1,245 mm/ha',
      coords: [
        [24.4742, 88.3210],
        [24.4742, 88.3285],
        [24.4692, 88.3285],
        [24.4692, 88.3210]
      ]
    },
    {
      name: 'Plot B-02 · Barind Mango Orchard',
      cls: 'Tree_Cover',
      color: '#14b8a6',
      ndvi: '0.64',
      note: 'Low seasonal swing · Perennial canopy conserves aquifer',
      coords: [
        [24.4738, 88.3322],
        [24.4738, 88.3396],
        [24.4688, 88.3396],
        [24.4688, 88.3322]
      ]
    },
    {
      name: 'Plot C-03 · Padma / Beel Reserve',
      cls: 'Permanent_Water',
      color: '#0ea5e9',
      ndvi: '-0.18',
      note: 'Positive NDWI > +0.30 · Non-vegetated surface reserve',
      coords: [
        [24.4665, 88.3215],
        [24.4665, 88.3292],
        [24.4618, 88.3292],
        [24.4618, 88.3215]
      ]
    },
    {
      name: 'Plot D-04 · Rural Homestead Zone',
      cls: 'Built_Up',
      color: '#f59e0b',
      ndvi: '0.19',
      note: 'Elevated SWIR/NDBI · Mixed village edge pixels',
      coords: [
        [24.4668, 88.3325],
        [24.4668, 88.3395],
        [24.4622, 88.3395],
        [24.4622, 88.3325]
      ]
    }
  ];

  const SATELLITE_SVG = `
    <div style="width:88px;height:88px;position:relative;display:flex;flex-direction:column;align-items:center;justify-content:center;pointer-events:none;">
      <div style="position:absolute;width:74px;height:74px;left:7px;top:7px;border-radius:9999px;border:1.5px solid rgba(52,211,153,0.65);background:radial-gradient(circle,rgba(16,185,129,0.26) 0%,rgba(56,189,248,0.08) 58%,transparent 75%);"></div>
      <svg width="74" height="74" viewBox="0 0 120 120" fill="none" style="position:relative;z-index:2;filter:drop-shadow(0 6px 14px rgba(0,0,0,0.72));transform:rotate(-16deg);">
        <defs>
          <linearGradient id="wingGrad" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stop-color="#38BDF8"/>
            <stop offset="55%" stop-color="#0284C7"/>
            <stop offset="100%" stop-color="#065F46"/>
          </linearGradient>
          <linearGradient id="busGrad" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stop-color="#FEF08A"/>
            <stop offset="55%" stop-color="#F59E0B"/>
            <stop offset="100%" stop-color="#92400E"/>
          </linearGradient>
        </defs>
        <rect x="6" y="45" width="38" height="24" rx="2.5" fill="url(#wingGrad)" stroke="#A7F3D0" stroke-width="1.3"/>
        <line x1="18" y1="45" x2="18" y2="69" stroke="#BAE6FD" stroke-opacity="0.65" stroke-width="0.9"/>
        <line x1="31" y1="45" x2="31" y2="69" stroke="#BAE6FD" stroke-opacity="0.65" stroke-width="0.9"/>
        <rect x="76" y="45" width="38" height="24" rx="2.5" fill="url(#wingGrad)" stroke="#A7F3D0" stroke-width="1.3"/>
        <line x1="89" y1="45" x2="89" y2="69" stroke="#BAE6FD" stroke-opacity="0.65" stroke-width="0.9"/>
        <line x1="102" y1="45" x2="102" y2="69" stroke="#BAE6FD" stroke-opacity="0.65" stroke-width="0.9"/>
        <rect x="44" y="54" width="32" height="6" rx="1.5" fill="#CBD5E1"/>
        <rect x="50" y="42" width="20" height="30" rx="4" fill="url(#busGrad)" stroke="#FEF3C7" stroke-width="1.2"/>
        <circle cx="60" cy="57" r="5.5" fill="#06281B" stroke="#34D399" stroke-width="1.5"/>
        <circle cx="60" cy="57" r="2.2" fill="#34D399"/>
      </svg>
      <div style="margin-top:-6px;background:rgba(4,22,15,0.9);border:1px solid rgba(52,211,153,0.6);color:#A7F3D0;padding:2px 8px;border-radius:9999px;font-size:9px;font-weight:800;letter-spacing:0.06em;white-space:nowrap;box-shadow:0 4px 12px rgba(0,0,0,0.55);font-family:monospace;">
        SENTINEL-2 MSI · 786 KM ORBIT
      </div>
    </div>
  `;

  if (typeof L === 'undefined') {
    document.getElementById('card-desc').textContent = 'Map tiles require an active browser connection to load Leaflet basemaps.';
    return;
  }

  let stageIdx = 0;
  let autoTour = false;
  let tourTimer = null;
  let showSat = true;
  let tileLayer = null;

  const map = L.map('ag-leaflet-map', {
    center: STAGES[0].center,
    zoom: STAGES[0].zoom,
    zoomControl: false,
    attributionControl: true,
    minZoom: 2,
    maxZoom: 18,
    worldCopyJump: true
  });
  L.control.zoom({ position: 'bottomright' }).addTo(map);

  function setBasemap(mode) {
    if (tileLayer) map.removeLayer(tileLayer);
    let url = 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}';
    let attr = 'Tiles &copy; Esri &mdash; Source: Esri, Maxar, Earthstar Geographics';
    if (mode === 'carto-dark') {
      url = 'https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png';
      attr = '&copy; OpenStreetMap &copy; CARTO';
    } else if (mode === 'street') {
      url = 'https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png';
      attr = '&copy; OpenStreetMap contributors';
    }
    tileLayer = L.tileLayer(url, { maxZoom: 18, attribution: attr }).addTo(map);
  }
  setBasemap('satellite');

  const stripEl = document.getElementById('stage-strip');
  STAGES.forEach((st, idx) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'stage-pill' + (idx === 0 ? ' active' : '');
    b.textContent = st.short;
    b.onclick = () => {
      stopAutoTour();
      goToStage(idx);
    };
    stripEl.appendChild(b);
  });

  // Render Centroid, Agro-Climatic Reference Tether & Godagari Plot Vectors
  const parcelGroup = L.layerGroup().addTo(map);
  const GODAGARI_CENTROID = [24.469, 88.33];
  const METEO_REF = [24.3636, 88.6241];

  const centroidPin = L.circleMarker(GODAGARI_CENTROID, {
    radius: 8,
    color: '#ffffff',
    weight: 2,
    fillColor: '#10b981',
    fillOpacity: 0.95
  }).bindTooltip('<strong>Godagari Primary Study Area</strong><br/>24.469°N, 88.330°E · AEZ-26', {
    className: 'gis-tooltip'
  });
  centroidPin.addTo(parcelGroup);

  L.polyline([GODAGARI_CENTROID, METEO_REF], {
    color: '#34d399',
    weight: 2,
    dashArray: '6, 6',
    opacity: 0.72
  }).bindTooltip('Rajshahi AEZ-26 Meteorological Station Grid (~34.8 km ESE)', {
    className: 'gis-tooltip'
  }).addTo(parcelGroup);

  STUDY_PLOTS.forEach((plot) => {
    L.polygon(plot.coords, {
      color: '#ecfdf5',
      weight: 2,
      fillColor: plot.color,
      fillOpacity: 0.45
    })
      .bindTooltip(
        `<div style="font-size:12px;">
          <strong>${plot.name}</strong><br/>
          Class: <span style="color:#34d399;font-weight:700;">${plot.cls}</span> · Mean NDVI: <strong>${plot.ndvi}</strong><br/>
          ${plot.note}
        </div>`,
        { sticky: true, className: 'gis-tooltip' }
      )
      .addTo(parcelGroup);
  });

  // Animated Sentinel-2 Orbit Track & Scan Swath
  let orbitTrack = null;
  let swathPoly = null;
  let scanCone = null;
  let nadirRing = null;
  let satMarker = null;
  let satRaf = null;

  function rebuildSatellite() {
    if (satRaf) cancelAnimationFrame(satRaf);
    [orbitTrack, swathPoly, scanCone, nadirRing, satMarker].forEach((lyr) => {
      if (lyr) map.removeLayer(lyr);
    });
    orbitTrack = swathPoly = scanCone = nadirRing = satMarker = null;
    if (!showSat) return;

    const st = STAGES[stageIdx];
    const [cLat, cLon] = st.center;
    const spanLat = Math.max(0.0022, 28 / Math.pow(2, st.zoom - 2));
    const spanLon = spanLat * 0.72;
    const pStart = [cLat + spanLat * 0.44, cLon + spanLon * 0.56];
    const pEnd = [cLat - spanLat * 0.36, cLon - spanLon * 0.38];

    orbitTrack = L.polyline([pStart, pEnd], {
      color: '#34d399',
      weight: 2,
      dashArray: '7, 6',
      opacity: 0.8
    }).addTo(map);

    const halfLat = spanLat * 0.095;
    const halfLon = spanLon * 0.095;
    const altLat = spanLat * 0.16;
    const altLon = spanLon * 0.16;

    const getCoords = (u) => {
      const nadir = [
        pStart[0] + (pEnd[0] - pStart[0]) * u,
        pStart[1] + (pEnd[1] - pStart[1]) * u
      ];
      const sat = [nadir[0] + altLat, nadir[1] + altLon];
      const box = [
        [nadir[0] + halfLat * 0.85, nadir[1] - halfLon * 0.9],
        [nadir[0] + halfLat * 0.85, nadir[1] + halfLon * 0.9],
        [nadir[0] - halfLat * 0.85, nadir[1] + halfLon * 0.9],
        [nadir[0] - halfLat * 0.85, nadir[1] - halfLon * 0.9]
      ];
      const cone = [
        sat,
        [nadir[0] + halfLat * 0.75, nadir[1] - halfLon * 0.8],
        [nadir[0] - halfLat * 0.75, nadir[1] + halfLon * 0.8]
      ];
      return { nadir, sat, box, cone };
    };

    const init = getCoords(0.45);
    swathPoly = L.polygon(init.box, {
      color: '#34d399',
      weight: 1.5,
      fillColor: '#10b981',
      fillOpacity: 0.2,
      dashArray: '4, 3'
    }).addTo(map);

    scanCone = L.polygon(init.cone, {
      color: '#38bdf8',
      weight: 1,
      opacity: 0.45,
      fillColor: '#34d399',
      fillOpacity: 0.15
    }).addTo(map);

    nadirRing = L.circleMarker(init.nadir, {
      radius: 7,
      color: '#34d399',
      weight: 2,
      fillColor: '#38bdf8',
      fillOpacity: 0.45
    }).addTo(map);

    const icon = L.divIcon({
      className: 'sentinel-icon',
      html: SATELLITE_SVG,
      iconSize: [88, 88],
      iconAnchor: [44, 44]
    });
    satMarker = L.marker(init.sat, { icon, zIndexOffset: 900, interactive: false }).addTo(map);

    const t0 = performance.now();
    const tick = (now) => {
      const sec = (now - t0) * 0.001;
      const u = 0.44 + Math.sin(sec * 0.55) * 0.24;
      const nxt = getCoords(u);
      satMarker && satMarker.setLatLng(nxt.sat);
      nadirRing && nadirRing.setLatLng(nxt.nadir);
      swathPoly && swathPoly.setLatLngs(nxt.box);
      scanCone && scanCone.setLatLngs(nxt.cone);
      satRaf = requestAnimationFrame(tick);
    };
    satRaf = requestAnimationFrame(tick);
  }

  function updateCard(st) {
    document.getElementById('card-eyebrow').textContent = `STAGE ${st.num} · ${st.subtitle}`;
    document.getElementById('card-badge').textContent = st.badge;
    document.getElementById('card-title').textContent = st.title;
    document.getElementById('card-desc').textContent = st.desc;
    document.getElementById('meta-target').textContent = `${st.center[0].toFixed(3)}°N, ${st.center[1].toFixed(3)}°E`;
    document.getElementById('meta-zoom').textContent = `${st.zoom}x`;
    Array.from(stripEl.children).forEach((el, i) => {
      el.classList.toggle('active', i === stageIdx);
    });
  }

  function goToStage(idx) {
    stageIdx = idx;
    const st = STAGES[idx];
    updateCard(st);
    map.flyTo(st.center, st.zoom, { duration: 1.45, easeLinearity: 0.25 });
    rebuildSatellite();
  }

  function stopAutoTour() {
    autoTour = false;
    if (tourTimer) clearInterval(tourTimer);
    tourTimer = null;
    const btn = document.getElementById('btn-autotour');
    btn.textContent = '▶ Auto Tour';
    btn.classList.remove('active');
  }

  document.getElementById('btn-autotour').onclick = () => {
    if (autoTour) {
      stopAutoTour();
      return;
    }
    autoTour = true;
    const btn = document.getElementById('btn-autotour');
    btn.textContent = '⏸ Pause Tour';
    btn.classList.add('active');
    goToStage((stageIdx + 1) % STAGES.length);
    tourTimer = setInterval(() => {
      const next = stageIdx + 1;
      if (next >= STAGES.length) {
        stopAutoTour();
      } else {
        goToStage(next);
      }
    }, 3200);
  };

  document.getElementById('btn-reset').onclick = () => {
    stopAutoTour();
    goToStage(0);
  };

  const satBtn = document.getElementById('btn-sat');
  satBtn.onclick = () => {
    showSat = !showSat;
    satBtn.textContent = showSat ? '🛰️ Satellite Swath: ON' : '🛰️ Satellite Swath: OFF';
    satBtn.classList.toggle('sat-active', showSat);
    rebuildSatellite();
  };

  document.getElementById('sel-basemap').onchange = (e) => setBasemap(e.target.value);

  map.on('mousemove', (e) => {
    document.getElementById('meta-cursor').textContent = `${e.latlng.lat.toFixed(4)}°N, ${e.latlng.lng.toFixed(4)}°E`;
  });

  updateCard(STAGES[0]);
  rebuildSatellite();
})();
</script>
</body>
</html>
"""


def render_cartographic_navigator() -> None:
    """Render the interactive 6-stage greenery Leaflet navigator embedded cleanly inside Spatial Map tab."""
    components.html(_NAVIGATOR_HTML, height=610, scrolling=False)
