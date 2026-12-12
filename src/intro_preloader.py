"""Interactive HTML5 Canvas Particle Morphing Preloader for AgriSense ML (CSE431 Group 02)."""

import streamlit as st
import streamlit.components.v1 as components


_PRELOADER_CSS = """
<style>
html, body, [data-testid="stAppViewContainer"], .stApp {
    background-color: #030705 !important;
    overflow: hidden !important;
}
[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stDecoration"],
[data-testid="stStatusWidget"],
#MainMenu,
footer {
    display: none !important;
    visibility: hidden !important;
}
[data-testid="stMainBlockContainer"],
.main .block-container {
    padding: 0 !important;
    margin: 0 !important;
    max-width: 100vw !important;
}
[data-testid="stIFrame"],
[data-testid="stCustomComponentV1"],
iframe[title="streamlit.components.v1.html_v1"],
iframe[srcdoc] {
    position: fixed !important;
    inset: 0 !important;
    width: 100vw !important;
    height: 100vh !important;
    border: none !important;
    margin: 0 !important;
    padding: 0 !important;
    z-index: 999990 !important;
    background: #030705 !important;
}
div[data-testid="stButton"] {
    position: fixed !important;
    bottom: 68px !important;
    right: 22px !important;
    z-index: 999999 !important;
    width: auto !important;
    margin: 0 !important;
}
div[data-testid="stButton"] > button {
    background: rgba(10, 21, 16, 0.82) !important;
    color: #a7f3d0 !important;
    border: 1px solid rgba(52, 211, 153, 0.38) !important;
    border-radius: 999px !important;
    padding: 0.44rem 1.05rem !important;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.03em !important;
    backdrop-filter: blur(12px) !important;
    -webkit-backdrop-filter: blur(12px) !important;
    box-shadow: 0 8px 26px rgba(0, 0, 0, 0.52) !important;
    transition: all 180ms ease !important;
    min-height: 0 !important;
}
div[data-testid="stButton"] > button:hover {
    background: rgba(16, 44, 30, 0.94) !important;
    border-color: rgba(52, 211, 153, 0.78) !important;
    color: #ecfdf5 !important;
    transform: translateY(-1px) !important;
}
</style>
"""


_PRELOADER_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 100%;
    height: 100%;
    overflow: hidden;
    background: #030705;
    font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
    user-select: none;
  }
  #intro-stage {
    position: fixed;
    inset: 0;
    overflow: hidden;
    background: radial-gradient(circle at 50% 45%, #071912 0%, #030705 70%);
    transition: opacity 540ms cubic-bezier(0.22, 1, 0.36, 1),
                transform 540ms cubic-bezier(0.22, 1, 0.36, 1);
  }
  #intro-stage.warp-out {
    opacity: 0;
    transform: scale(1.05);
    pointer-events: none;
  }
  #particle-canvas {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    display: block;
    cursor: crosshair;
  }
  #telemetry-pill {
    position: fixed;
    left: 50%;
    bottom: 22px;
    transform: translateX(-50%);
    z-index: 25;
    max-width: min(560px, calc(100vw - 190px));
    padding: 0.58rem 1.2rem;
    border-radius: 12px;
    background: rgba(6, 14, 10, 0.76);
    border: 1px solid rgba(52, 211, 153, 0.28);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.5);
    color: #e2e8f0;
    text-align: center;
    font-size: 0.84rem;
    font-weight: 500;
    line-height: 1.38;
    letter-spacing: 0.01em;
    pointer-events: none;
  }
  #telemetry-pill span.accent {
    color: #34d399;
    font-weight: 600;
  }
  #progress-track {
    position: fixed;
    left: 0;
    right: 0;
    bottom: 0;
    height: 2.5px;
    background: rgba(255, 255, 255, 0.07);
    z-index: 30;
    pointer-events: none;
  }
  #progress-fill {
    height: 100%;
    width: 0%;
    background: linear-gradient(90deg, #059669 0%, #38bdf8 52%, #34d399 100%);
    transition: width 120ms linear;
  }
  @media (max-width: 640px) {
    #telemetry-pill {
      left: 16px;
      right: 16px;
      bottom: 118px;
      transform: none;
      max-width: none;
      font-size: 0.76rem;
    }
  }
</style>
</head>
<body>
  <div id="intro-stage" role="dialog" aria-label="AgriSense ML Particle Intro">
    <canvas id="particle-canvas"></canvas>
    <div id="telemetry-pill">
      Barind groundwater sits <span class="accent">1.6 meters</span> above pump failure &middot;
      Meet <span class="accent">AgriSense ML</span>
    </div>
    <div id="progress-track"><div id="progress-fill"></div></div>
  </div>

<script>
(function () {
  const DESKTOP_PARTICLES = 8600;
  const MOBILE_PARTICLES = 4200;

  const STAGES = [
    { id: 'FULL_SCATTER_1', range: [0, 8] },
    { id: 'AGRISENSE_CREST', range: [8, 50] },
    { id: 'FULL_SCATTER_2', range: [50, 57] },
    { id: 'AGRISENSE_TEXT', range: [57, 100] }
  ];

  const STAGE_CAPTIONS = {
    early: 'Barind groundwater sits <span class="accent">1.6 meters</span> above pump failure &middot; Fusing Sentinel-2 &amp; SHAP',
    late:  '8 ML Models &middot; 5 Algorithm Families &middot; <span class="accent">91.54% Holdout Accuracy</span> &middot; Godagari Tract'
  };

  const canvas = document.getElementById('particle-canvas');
  const stageEl = document.getElementById('intro-stage');
  const pillEl = document.getElementById('telemetry-pill');
  const fillEl = document.getElementById('progress-fill');
  const ctx = canvas.getContext('2d');

  let particles = [];
  let formations = {};
  let currentStage = 'FULL_SCATTER_1';
  let progress = 0;
  let isWarpingOut = false;
  let isClosing = false;
  let width = window.innerWidth;
  let height = window.innerHeight;
  let timeCounter = 0;
  let mouse = { x: -9999, y: -9999, active: false };

  function notifyStreamlitDone() {
    try {
      const parentDoc = window.parent && window.parent.document;
      if (!parentDoc) return;
      const btn =
        parentDoc.querySelector('div[data-testid="stButton"] button') ||
        Array.from(parentDoc.querySelectorAll('button')).find((b) =>
          /skip intro|enter agrisense/i.test(b.innerText || '')
        );
      if (btn) btn.click();
    } catch (_) {
      /* Fallback: user can click the visible native Skip Intro button directly */
    }
  }

  function triggerExit(delayMs) {
    if (isClosing) return;
    isClosing = true;
    isWarpingOut = true;
    stageEl.classList.add('warp-out');
    setTimeout(notifyStreamlitDone, delayMs);
  }

  function sampleLayerPixels(srcCanvas, step) {
    const w = srcCanvas.width;
    const h = srcCanvas.height;
    const data = srcCanvas.getContext('2d').getImageData(0, 0, w, h).data;
    const pts = [];
    for (let y = 0; y < h; y += step) {
      for (let x = 0; x < w; x += step) {
        const a = data[(y * w + x) * 4 + 3];
        if (a > 85) {
          pts.push({ x: x - w / 2, y: y - h / 2 });
        }
      }
    }
    return pts;
  }

  function generateScatterTargets(count, w, h, variant) {
    const out = new Array(count);
    const palette = ['#065f46', '#10b981', '#34d399', '#38bdf8', '#94a3b8'];
    for (let i = 0; i < count; i++) {
      out[i] = {
        x: (Math.random() - 0.5) * w * 1.16,
        y: (Math.random() - 0.5) * h * 1.16,
        z: (Math.random() - 0.5) * (variant === 1 ? 260 : 210),
        brandColor: palette[i % palette.length],
        sizeMult: 0.65 + Math.random() * 0.6,
        layerPriority: 0
      };
    }
    return out;
  }

  function generateCrestTargets(count, w, h) {
    const cw = Math.max(700, Math.min(1300, Math.floor(w)));
    const ch = Math.max(520, Math.min(900, Math.floor(h)));
    const cx = cw / 2;
    const cy = ch / 2;
    const R = Math.min(cw, ch) * 0.31;

    const makeCanvas = () => {
      const c = document.createElement('canvas');
      c.width = cw;
      c.height = ch;
      return c;
    };

    // Layer 1: Tilted Sentinel-2 earth-observation orbital ellipse
    const orbitCanvas = makeCanvas();
    const oCtx = orbitCanvas.getContext('2d');
    oCtx.save();
    oCtx.translate(cx, cy);
    oCtx.rotate(-0.42);
    oCtx.lineWidth = Math.max(4, R * 0.045);
    oCtx.strokeStyle = '#38bdf8';
    oCtx.beginPath();
    oCtx.ellipse(0, 0, R * 1.24, R * 0.38, 0, 0, Math.PI * 2);
    oCtx.stroke();
    oCtx.restore();
    const orbitPts = sampleLayerPixels(orbitCanvas, 2);

    // Layer 2: Stylized Botanical Leaf Emblem
    const leafCanvas = makeCanvas();
    const lCtx = leafCanvas.getContext('2d');
    lCtx.save();
    lCtx.fillStyle = '#34d399';
    lCtx.beginPath();
    lCtx.moveTo(cx - R * 0.42, cy + R * 0.48);
    lCtx.bezierCurveTo(
      cx - R * 0.72, cy - R * 0.16,
      cx - R * 0.08, cy - R * 0.78,
      cx + R * 0.54, cy - R * 0.62
    );
    lCtx.bezierCurveTo(
      cx + R * 0.62, cy + R * 0.08,
      cx + R * 0.16, cy + R * 0.62,
      cx - R * 0.42, cy + R * 0.48
    );
    lCtx.closePath();
    lCtx.fill();
    lCtx.restore();
    const leafPts = sampleLayerPixels(leafCanvas, 2);

    // Layer 3: Midrib & Precision ML Telemetry Nodes inside the leaf
    const veinCanvas = makeCanvas();
    const vCtx = veinCanvas.getContext('2d');
    vCtx.save();
    vCtx.strokeStyle = '#ffffff';
    vCtx.lineWidth = Math.max(3, R * 0.036);
    vCtx.lineCap = 'round';
    vCtx.beginPath();
    vCtx.moveTo(cx - R * 0.48, cy + R * 0.56);
    vCtx.quadraticCurveTo(cx + R * 0.02, cy + R * 0.04, cx + R * 0.42, cy - R * 0.48);
    vCtx.stroke();

    const branches = [
      [[cx - R * 0.12, cy + R * 0.14], [cx - R * 0.36, cy - R * 0.14]],
      [[cx + R * 0.05, cy - R * 0.05], [cx - R * 0.14, cy - R * 0.38]],
      [[cx - R * 0.08, cy + R * 0.12], [cx + R * 0.28, cy + R * 0.16]],
      [[cx + R * 0.12, cy - R * 0.12], [cx + R * 0.36, cy - R * 0.02]]
    ];
    vCtx.lineWidth = Math.max(2, R * 0.022);
    branches.forEach(([a, b]) => {
      vCtx.beginPath();
      vCtx.moveTo(a[0], a[1]);
      vCtx.lineTo(b[0], b[1]);
      vCtx.stroke();
      vCtx.fillStyle = '#fde047';
      vCtx.beginPath();
      vCtx.arc(b[0], b[1], Math.max(4, R * 0.045), 0, Math.PI * 2);
      vCtx.fill();
    });
    vCtx.restore();
    const veinPts = sampleLayerPixels(veinCanvas, 2);

    const veinQuota = Math.floor(count * 0.24);
    const leafQuota = Math.floor(count * 0.36);
    const orbitQuota = Math.floor(count * 0.14);

    const targets = new Array(count);
    for (let i = 0; i < count; i++) {
      if (i < veinQuota && veinPts.length > 0) {
        const pt = veinPts[(i * 73) % veinPts.length];
        targets[i] = {
          x: pt.x + (Math.random() - 0.5) * 2.0,
          y: pt.y + (Math.random() - 0.5) * 2.0,
          z: 24 + (Math.random() - 0.5) * 6,
          brandColor: i % 5 === 0 ? '#fde047' : '#ffffff',
          sizeMult: 1.24,
          layerPriority: 3
        };
      } else if (i < veinQuota + leafQuota && leafPts.length > 0) {
        const pt = leafPts[(i * 89) % leafPts.length];
        targets[i] = {
          x: pt.x + (Math.random() - 0.5) * 2.6,
          y: pt.y + (Math.random() - 0.5) * 2.6,
          z: 10 + (Math.random() - 0.5) * 8,
          brandColor: i % 4 === 0 ? '#6ee7b7' : i % 2 === 0 ? '#34d399' : '#10b981',
          sizeMult: 1.12,
          layerPriority: 2
        };
      } else if (i < veinQuota + leafQuota + orbitQuota && orbitPts.length > 0) {
        const pt = orbitPts[(i * 53) % orbitPts.length];
        targets[i] = {
          x: pt.x + (Math.random() - 0.5) * 2.4,
          y: pt.y + (Math.random() - 0.5) * 2.4,
          z: 18 + (Math.random() - 0.5) * 6,
          brandColor: i % 3 === 0 ? '#bae6fd' : '#38bdf8',
          sizeMult: 1.06,
          layerPriority: 2
        };
      } else {
        const isRim = i % 5 === 0;
        const angle = ((i * 137.508) % 360) * (Math.PI / 180);
        const normR = isRim ? 0.94 + Math.random() * 0.06 : Math.pow(Math.random(), 0.5) * 0.93;
        const r = R * normR;
        targets[i] = {
          x: Math.cos(angle) * r,
          y: Math.sin(angle) * r,
          z: -14 + (Math.random() - 0.5) * 14,
          brandColor: isRim ? '#34d399' : i % 3 === 0 ? '#065f46' : '#064e3b',
          sizeMult: isRim ? 0.98 : 0.85,
          layerPriority: 1
        };
      }
    }
    return targets;
  }

  function generateWordmarkTargets(count, w, h) {
    const off = document.createElement('canvas');
    const cw = Math.max(780, Math.min(1440, Math.floor(w)));
    const ch = Math.max(420, Math.min(800, Math.floor(h)));
    off.width = cw;
    off.height = ch;
    const oCtx = off.getContext('2d');
    const cx = cw / 2;
    const cy = ch / 2;

    const fullText = 'AGRISENSE ML';
    const maxW = cw * 0.86;
    let fontSize = Math.floor(cw * 0.115);
    oCtx.font = `900 ${fontSize}px "Arial Black", "Inter", "Segoe UI", sans-serif`;
    const measured = oCtx.measureText(fullText).width;
    if (measured > maxW) fontSize = Math.floor(fontSize * (maxW / measured));

    oCtx.font = `900 ${fontSize}px "Arial Black", "Inter", "Segoe UI", sans-serif`;
    oCtx.textAlign = 'center';
    oCtx.textBaseline = 'middle';

    const chars = fullText.split('');
    const charSpacing = fontSize * 0.035;
    const widths = chars.map((c) => oCtx.measureText(c).width);
    const totalW = widths.reduce((a, b) => a + b, 0) + charSpacing * (chars.length - 1);

    let cursorX = cx - totalW / 2;
    chars.forEach((chStr, idx) => {
      const cwChar = widths[idx];
      oCtx.fillStyle = idx < 4 ? 'rgb(255, 255, 255)' : 'rgb(80, 250, 180)';
      oCtx.fillText(chStr, cursorX + cwChar / 2, cy - fontSize * 0.08);
      cursorX += cwChar + charSpacing;
    });

    const subFont = Math.max(17, Math.floor(fontSize * 0.24));
    oCtx.font = `900 ${subFont}px "Arial Black", "Inter", "Segoe UI", sans-serif`;
    oCtx.fillStyle = 'rgb(56, 189, 248)';
    oCtx.fillText('C S E 4 3 1  \u00b7  M A C H I N E  L E A R N I N G  \u00b7  D I U', cx, cy + fontSize * 0.76);

    const imgData = oCtx.getImageData(0, 0, cw, ch).data;
    const mainPts = [];
    const subPts = [];
    const step = 2;
    for (let y = 0; y < ch; y += step) {
      for (let x = 0; x < cw; x += step) {
        const idx = (y * cw + x) * 4;
        const r = imgData[idx];
        const g = imgData[idx + 1];
        const b = imgData[idx + 2];
        const a = imgData[idx + 3];
        if (a > 80) {
          if (r < 100 && g > 150 && b > 220) {
            subPts.push({ x: x - cw / 2, y: y - ch / 2, isSub: true, brandColor: '#38bdf8' });
          } else {
            const brandColor = (r < 140 && g > 220)
              ? (Math.random() > 0.3 ? '#34d399' : '#ecfdf5')
              : '#ffffff';
            mainPts.push({ x: x - cw / 2, y: y - ch / 2, isSub: false, brandColor });
          }
        }
      }
    }

    const targets = new Array(count);
    const scaleFactor = Math.min(w / cw, h / ch) * 0.96;
    const mainQuota = Math.floor(count * 0.68);
    const subQuota = Math.floor(count * 0.24);
    for (let i = 0; i < count; i++) {
      if (i < mainQuota && mainPts.length > 0) {
        const pt = mainPts[(i * 97) % mainPts.length];
        targets[i] = {
          x: (pt.x + (Math.random() - 0.5) * 3.4) * scaleFactor,
          y: (pt.y + (Math.random() - 0.5) * 3.4) * scaleFactor,
          z: (Math.random() - 0.5) * 22,
          brandColor: pt.brandColor,
          sizeMult: 0.88 + Math.random() * 0.42,
          layerPriority: 2
        };
      } else if (i < mainQuota + subQuota && subPts.length > 0) {
        const pt = subPts[(i * 79) % subPts.length];
        targets[i] = {
          x: (pt.x + (Math.random() - 0.5) * 0.95) * scaleFactor,
          y: (pt.y + (Math.random() - 0.5) * 0.95) * scaleFactor,
          z: (Math.random() - 0.5) * 8,
          brandColor: i % 4 === 0 ? '#bae6fd' : '#38bdf8',
          sizeMult: 0.94,
          layerPriority: 3
        };
      } else {
        targets[i] = {
          x: (Math.random() - 0.5) * w * 1.05,
          y: (Math.random() - 0.5) * h * 1.05,
          z: (Math.random() - 0.5) * 180,
          brandColor: '#334155',
          sizeMult: 0.6,
          layerPriority: 0
        };
      }
    }
    return targets;
  }

  function createParticles(scatter) {
    return scatter.map((s) => ({
      x: s.x,
      y: s.y,
      z: s.z,
      vx: (Math.random() - 0.5) * 2.5,
      vy: (Math.random() - 0.5) * 2.5,
      vz: (Math.random() - 0.5) * 2.5,
      tx: s.x,
      ty: s.y,
      tz: s.z,
      baseSize: 0.85 + Math.random() * 1.1,
      sizeMult: s.sizeMult || 1,
      phase: Math.random() * Math.PI * 2,
      phaseSpeed: 0.03 + Math.random() * 0.05,
      brandColor: s.brandColor,
      layerPriority: s.layerPriority || 0
    }));
  }

  function buildAllFormations(w, h) {
    const count = w < 768 ? MOBILE_PARTICLES : DESKTOP_PARTICLES;
    const s1 = generateScatterTargets(count, w, h, 1);
    formations = {
      FULL_SCATTER_1: s1,
      AGRISENSE_CREST: generateCrestTargets(count, w, h),
      FULL_SCATTER_2: generateScatterTargets(count, w, h, 2),
      AGRISENSE_TEXT: generateWordmarkTargets(count, w, h)
    };
    if (particles.length !== count) {
      particles = createParticles(s1);
    }
  }

  function handleResize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    width = window.innerWidth;
    height = window.innerHeight;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    buildAllFormations(width, height);
  }

  handleResize();
  window.addEventListener('resize', handleResize);

  const onPointerMove = (e) => {
    const pt = e.touches ? e.touches[0] : e;
    if (!pt) return;
    mouse.x = pt.clientX;
    mouse.y = pt.clientY;
    mouse.active = true;
  };
  const onPointerLeave = () => {
    mouse.active = false;
    mouse.x = -9999;
    mouse.y = -9999;
  };
  stageEl.addEventListener('mousemove', onPointerMove);
  stageEl.addEventListener('touchmove', onPointerMove, { passive: true });
  stageEl.addEventListener('mouseleave', onPointerLeave);
  stageEl.addEventListener('touchend', onPointerLeave);

  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      e.preventDefault();
      triggerExit(420);
    }
  });

  // Auto progression timer (~4.5s active morph + 1.2s hold -> ~5.7s total)
  const progTimer = setInterval(() => {
    if (isClosing) {
      clearInterval(progTimer);
      return;
    }
    progress = Math.min(100, +(progress + 0.92).toFixed(2));
    fillEl.style.width = progress + '%';

    const match = STAGES.find((st) => progress >= st.range[0] && progress <= st.range[1]);
    if (match && match.id !== currentStage) {
      currentStage = match.id;
    }
    if (progress >= 52) {
      pillEl.innerHTML = STAGE_CAPTIONS.late;
    } else {
      pillEl.innerHTML = STAGE_CAPTIONS.early;
    }

    if (progress >= 100) {
      clearInterval(progTimer);
      setTimeout(() => triggerExit(520), 1150);
    }
  }, 38);

  function renderFrame() {
    timeCounter += 0.016;
    ctx.fillStyle = '#030705';
    ctx.fillRect(0, 0, width, height);

    const targets = formations[currentStage] || formations.FULL_SCATTER_1;
    const isScatter = currentStage === 'FULL_SCATTER_1' || currentStage === 'FULL_SCATTER_2';
    const springStrength = isWarpingOut ? 0.032 : isScatter ? 0.044 : 0.092;
    const damping = isScatter ? 0.89 : 0.80;
    const fov = 780;
    const centerX = width / 2;
    const centerY = height / 2;
    const mx = mouse.x - centerX;
    const my = mouse.y - centerY;
    const repR = 115;

    for (let i = particles.length - 1; i >= 0; i--) {
      const p = particles[i];
      const t = targets ? targets[i] : null;
      if (t) {
        if (isScatter) {
          p.tx = t.x + Math.sin(timeCounter * 0.9 + p.phase) * 24;
          p.ty = t.y + Math.cos(timeCounter * 0.8 + p.phase) * 24;
          p.tz = t.z;
        } else {
          const jitter = t.layerPriority === 3 ? 0.55 : 0.95;
          p.tx = t.x + Math.sin(timeCounter * 5.2 + p.phase) * jitter;
          p.ty = t.y + Math.cos(timeCounter * 4.8 + p.phase) * jitter;
          p.tz = t.z + Math.sin(timeCounter * 2.5 + p.phase) * 1.8;
        }
        p.brandColor = t.brandColor;
        p.sizeMult = t.sizeMult || 1;
        p.layerPriority = t.layerPriority || 0;
      }

      if (isWarpingOut) {
        p.tx *= 2.5;
        p.ty *= 2.5;
        p.tz += 460;
      }

      p.vx += (p.tx - p.x) * springStrength;
      p.vy += (p.ty - p.y) * springStrength;
      p.vz += (p.tz - p.z) * springStrength;

      if (mouse.active) {
        const dx = p.x - mx;
        const dy = p.y - my;
        const distSq = dx * dx + dy * dy;
        if (distSq < repR * repR && distSq > 0.01) {
          const dist = Math.sqrt(distSq);
          const force = Math.pow((repR - dist) / repR, 1.6);
          const ang = Math.atan2(dy, dx);
          p.vx += Math.cos(ang) * force * 15.0;
          p.vy += Math.sin(ang) * force * 15.0;
          p.vz += Math.sin(p.phase) * force * 10.5;
        }
      }

      p.vx *= damping;
      p.vy *= damping;
      p.vz *= damping;
      p.x += p.vx;
      p.y += p.vy;
      p.z += p.vz;
      p.phase += p.phaseSpeed;

      const depth = fov + p.z;
      if (depth <= 60) continue;

      const scale = fov / depth;
      const sx = centerX + p.x * scale;
      const sy = centerY + p.y * scale;
      if (sx < -10 || sx > width + 10 || sy < -10 || sy > height + 10) continue;

      const radius = Math.max(0.6, p.baseSize * p.sizeMult * scale);
      const shimmer = p.layerPriority === 3
        ? 0.88 + 0.12 * Math.sin(p.phase)
        : 0.65 + 0.35 * Math.sin(p.phase);
      const alpha = Math.min(1, Math.max(0.22, (scale - 0.3) * 1.15));

      ctx.globalAlpha = shimmer * alpha;
      ctx.fillStyle = p.brandColor;
      if (radius < 1.35) {
        const d = radius * 1.95;
        ctx.fillRect(sx - radius, sy - radius, d, d);
      } else {
        ctx.beginPath();
        ctx.arc(sx, sy, radius, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    ctx.globalAlpha = 1;
    requestAnimationFrame(renderFrame);
  }

  requestAnimationFrame(renderFrame);
})();
</script>
</body>
</html>
"""


def render_intro_preloader() -> bool:
    """Render the full-screen interactive particle preloader; return True when skipped or completed."""
    st.markdown(_PRELOADER_CSS, unsafe_allow_html=True)
    components.html(_PRELOADER_HTML, height=820, scrolling=False)
    return st.button("Skip Intro  »", key="agrisense_intro_skip_btn")
